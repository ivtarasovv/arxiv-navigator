"""Два источника с одним форматом результата. URL всегда строит сервер."""
import json
import re
import threading
import time
from pathlib import Path
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
API = "https://export.arxiv.org/api/query"
ID = re.compile(r"[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?")
LOCK = threading.Lock()
last_request = 0.0


def clean(text):
    return " ".join(text.split())


def parse_feed(xml):
    root = ElementTree.fromstring(xml)
    if not root.tag.endswith("}feed"):
        raise ValueError("invalid feed")
    papers = []
    for entry in root.findall("{*}entry"):
        pid = entry.findtext("{*}id", "").split("/")[-1]
        if not ID.fullmatch(pid):
            if entry.findtext("{*}title") == "Error":
                raise ValueError("arxiv error")
            continue
        papers.append(dict(id=pid, title=clean(entry.findtext("{*}title", ""))[:400],
                           abstract=clean(entry.findtext("{*}summary", ""))[:4000],
                           date=entry.findtext("{*}published", "")[:10],
                           categories=[c.get("term") for c in entry.findall("{*}category")]))
    return papers


def fetch(url, deadline, params=None):
    global last_request
    with LOCK:
        wait = max(0, last_request + 3.1 - time.monotonic())
        if time.monotonic() + wait >= deadline:
            raise TimeoutError
        time.sleep(wait)
        last_request = time.monotonic()
        headers = {"User-Agent": "arXiv-Research-Navigator/1.0 (student project)"}
        with httpx.stream("GET", url, params=params, headers=headers,
                          timeout=min(10, max(.1, deadline - last_request))) as response:
            response.raise_for_status()
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > 6_000_000 or time.monotonic() > deadline:
                    raise TimeoutError
                body.extend(chunk)
            return bytes(body)


def search(query, filters, deadline):
    start, end = filters["start"], filters["end"]
    cat = filters["category"]
    if filters["source"] == "demo":
        papers = json.loads((ROOT / "data/papers.json").read_text(encoding="utf-8"))
        words = query.lower().split()
        papers = [p for p in papers if all(w in (p["title"] + " " + p["abstract"]).lower()
                                           for w in words)]
    else:
        clauses = ['(ti:"{0}" OR abs:"{0}")'.format(w) for w in query.split()]
        if cat:
            clauses.append("cat:" + cat)
        clauses.append(f"submittedDate:[{start.replace('-', '')}0000 TO {end.replace('-', '')}2359]")
        params = dict(search_query=" AND ".join(clauses), max_results=filters["limit"],
                      sortBy="submittedDate", sortOrder="descending")
        papers = parse_feed(fetch(API, deadline, params))
    matches = [p for p in papers if start <= p["date"] <= end and
               (not cat or cat in p["categories"])]
    return sorted(matches, key=lambda p: p["date"], reverse=True)[:filters["limit"]]


def open_text(pid, deadline):
    """HTML arXiv содержит устойчивые якоря абзацев. Без открытой лицензии остаётся аннотация."""
    if not ID.fullmatch(pid):
        raise ValueError
    page = BeautifulSoup(fetch("https://arxiv.org/abs/" + pid, deadline), "html.parser")
    link = page.select_one(".abs-license a[href]")
    license_url = link["href"] if link else ""
    if not re.fullmatch(r"https?://creativecommons.org/(licenses/by/[1-4]\.0|publicdomain/zero/1\.0)/?", license_url):
        return [], "Только аннотация · нет разрешённой лицензии"
    if not page.select_one(f'a[href$="/html/{pid}"]'):
        return [], "Только аннотация · нет HTML"
    html = BeautifulSoup(fetch("https://arxiv.org/html/" + pid, deadline), "html.parser")
    fragments = []
    for para in html.select("section .ltx_para[id]"):
        text = clean(para.get_text(" ", strip=True))
        if text:
            fragments.append((para["id"], text[:2200]))
        if len(fragments) >= 300:
            break
    return (fragments, license_url) if fragments else ([], "Только аннотация · HTML не распознан")
