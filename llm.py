"""Провайдеры модели — GigaChat, локальная MLX или совместимый Chat Completions."""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WorkerTimeout
from functools import lru_cache
from importlib.util import find_spec

import httpx
from dotenv import load_dotenv

from gigachat_api import GigaChat
from papers import ROOT

load_dotenv(ROOT / ".env")
local = (ROOT / ".local/qwen/model.safetensors").exists() and find_spec("mlx_lm")
PROVIDER = os.getenv("PROVIDER", "mlx" if local else "rules")
DEFAULT_MODELS = {"gigachat": "GigaChat-3-Ultra", "mlx": ".local/qwen", "openai": "gpt-4o-mini"}
MODEL = "extractive" if PROVIDER == "rules" else os.getenv("MODEL", DEFAULT_MODELS.get(PROVIDER))
gigachat = GigaChat() if PROVIDER == "gigachat" else None
JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)
# Один поток владеет состоянием Metal и освобождает его до завершения Python.
WORKER = ThreadPoolExecutor(max_workers=1)
MAX_TOKENS = 18000


class Limit(Exception):
    pass


@lru_cache(maxsize=2)
def load_model(name):
    from mlx_lm import load
    return load(name)


def local_completion(model, messages, limit, deadline, remaining):
    from mlx_lm import stream_generate
    weights, tokenizer = load_model(model)
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           enable_thinking=False)
    if len(prompt) + limit > remaining:
        raise Limit
    result = []
    for piece in stream_generate(weights, tokenizer, prompt, max_tokens=limit):
        if time.monotonic() > deadline:
            raise TimeoutError
        result.append(piece.text)
    return "".join(result), len(prompt), piece.generation_tokens


def complete(system, data, usage, deadline, *, judge=False, limit=220):
    model = JUDGE_MODEL if judge else MODEL
    messages = [dict(role="system", content=system),
                dict(role="user", content=json.dumps(data, ensure_ascii=False))]
    left = MAX_TOKENS - sum(usage.values())
    if time.monotonic() >= deadline:
        raise TimeoutError
    if PROVIDER == "mlx":
        future = WORKER.submit(local_completion, model, messages, limit, deadline, left)
        try:
            raw, n_in, n_out = future.result(timeout=max(.1, deadline - time.monotonic()))
        except WorkerTimeout as exc:
            future.cancel()
            raise TimeoutError from exc
    elif PROVIDER in ("openai", "gigachat"):
        # Верхняя оценка по байтам до отправки, затем учёт по показаниям API.
        if len(json.dumps(messages, ensure_ascii=False).encode()) + 64 + limit > left:
            raise Limit
        payload = dict(model=model, messages=messages, temperature=0, max_tokens=limit)
        if PROVIDER == "gigachat":
            body = gigachat.chat(payload, deadline)
        else:
            url = os.getenv("BASE_URL", "https://api.openai.com/v1").rstrip("/")
            key = os.getenv("API_KEY")
            headers = {"Authorization": f"Bearer {key}"} if key else {}
            response = httpx.post(url + "/chat/completions", headers=headers, json=payload,
                                  timeout=min(30, max(.1, deadline - time.monotonic())))
            response.raise_for_status()
            body = response.json()
        raw = body["choices"][0]["message"]["content"]
        stats = body.get("usage") or {}
        n_in = stats.get("prompt_tokens", len(json.dumps(messages)) // 3)
        n_out = stats.get("completion_tokens", len(raw) // 3 + 1)
    else:
        raise ValueError("provider")
    usage["input"] += n_in
    usage["output"] += n_out
    if sum(usage.values()) > MAX_TOKENS:
        raise Limit
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    if not isinstance(obj, dict):
        raise ValueError
    return obj


def cost(usage):
    if PROVIDER in ("mlx", "rules"):
        return 0
    if not all(name in os.environ for name in ("INPUT_USD_PER_MILLION", "OUTPUT_USD_PER_MILLION")):
        return None
    return (usage["input"] * float(os.environ["INPUT_USD_PER_MILLION"]) +
            usage["output"] * float(os.environ["OUTPUT_USD_PER_MILLION"])) / 1e6
