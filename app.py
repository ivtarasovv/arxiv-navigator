"""Локальный HTTP-сервис. Один процесс, сериализация изменений в рамках сессии."""
import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, StrictBool

import agent
import llm
from papers import ROOT

app = FastAPI(title="arXiv Research Navigator")
DB = os.getenv("NAV_DB", str(ROOT / "navigator.sqlite"))
locks = [threading.Lock() for _ in range(64)]


class Confirmation(agent.Strict):
    action_id: str = Field(min_length=1, max_length=80)
    approve: StrictBool


def owner(auth: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False))):
    if not auth or len(auth.credentials) < 24:
        raise HTTPException(401, "bearer_token_required")
    return hashlib.sha256(auth.credentials.encode()).hexdigest()


@contextmanager
def database():
    con = sqlite3.connect(DB, timeout=5)
    con.execute("CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, owner TEXT, data TEXT)")
    try:
        yield con
    finally:
        con.close()


def save(con, sid, state):
    con.execute("UPDATE sessions SET data=? WHERE id=?", (json.dumps(state, ensure_ascii=False), sid))
    con.commit()


@contextmanager
def session(sid, user):
    lock = locks[hash(sid) % len(locks)]
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "session_busy")
    try:
        with database() as con:
            row = con.execute("SELECT data FROM sessions WHERE id=? AND owner=?", (sid, user)).fetchone()
            if not row:
                raise HTTPException(404, "session_not_found")
            state = json.loads(row[0])
            yield state, lambda: save(con, sid, state)
            save(con, sid, state)
    finally:
        lock.release()


def public(state):
    return {k: v for k, v in state.items() if k not in ("papers", "last_request")}


@app.exception_handler(Exception)
async def unavailable(request, exc):
    return JSONResponse({"detail": "internal_error"}, status_code=500)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "provider": llm.PROVIDER, "model": llm.MODEL}


@app.post("/sessions")
def create(user: str = Depends(owner)):
    sid = secrets.token_urlsafe(24)
    with database() as con:
        con.execute("INSERT INTO sessions VALUES(?,?,?)", (sid, user, json.dumps(agent.initial())))
        con.commit()
    return {"session_id": sid}


@app.get("/sessions/{sid}")
def get_state(sid: str, user: str = Depends(owner)):
    with session(sid, user) as (state, _):
        return public(state)


@app.post("/sessions/{sid}/messages")
def message(sid: str, msg: agent.Message, user: str = Depends(owner),
            idempotency_key: Optional[str] = Header(None, max_length=100)):
    with session(sid, user) as (state, checkpoint):
        digest = hashlib.sha256(msg.model_dump_json().encode()).hexdigest()
        last = state.get("last_request")
        if idempotency_key and last and last[0] == idempotency_key and state["status"] != "running":
            if last[1] != digest:
                raise HTTPException(409, "key_reused")
            return public(state)
        state["last_request"] = [idempotency_key, digest]
        return public(agent.run(state, msg, checkpoint))


@app.post("/sessions/{sid}/confirm")
def confirm(sid: str, body: Confirmation, user: str = Depends(owner)):
    with session(sid, user) as (state, _):
        card = state["pending"]
        if not card or body.action_id != card["action_id"]:
            raise HTTPException(409, "invalid_action")
        if card["expires"] <= time.time():
            raise HTTPException(410, "expired")
        if body.approve:
            state["saved"].append(dict(**card, rows=state["rows"], filters=state["filters"]))
        state.update(pending=None, status="saved" if body.approve else "cancelled",
                     message="Обзор сохранён." if body.approve else "Сохранение отменено.")
        state["trace"].append(dict(step=len(state["trace"])+1, tool="confirm",
                                   result=state["status"], tokens=0))
        return public(state)
