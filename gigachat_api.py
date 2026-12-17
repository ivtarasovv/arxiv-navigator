"""Доступ к GigaChat по ключу авторизации. Токен живёт только в памяти."""
import os
import ssl
import threading
import time
import uuid
from pathlib import Path

import httpx

OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CHAT_URL = "https://api.giga.chat/v1/chat/completions"
CA = Path(__file__).parent / "data/russian_trusted_root_ca.pem"


class GigaChatError(RuntimeError):
    """Только безопасные для показа сообщения, без ответов API и заголовков."""


def timeout(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return min(30, remaining)


class GigaChat:
    def __init__(self):
        self.token = None
        self.expires = 0
        self.lock = threading.Lock()
        # Отдельное хранилище доверия для двух фиксированных адресов GigaChat.
        self.client = httpx.Client(verify=ssl.create_default_context(cafile=str(CA)),
                                   trust_env=False, headers={"Accept": "application/json"})

    def authorize(self, deadline):
        key = os.getenv("GIGACHAT_CREDENTIALS", "").strip()
        if not key:
            raise GigaChatError("Не задан ключ GIGACHAT_CREDENTIALS в .env.")
        response = self.client.post(
            OAUTH_URL, headers={"Authorization": "Basic " + key, "RqUID": str(uuid.uuid4())},
            data={"scope": os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")},
            timeout=timeout(deadline))
        if response.status_code in (400, 401, 403):
            raise GigaChatError("Ошибка авторизации GigaChat. Проверьте ключ и GIGACHAT_SCOPE.")
        response.raise_for_status()
        try:
            auth = response.json()
            expires = float(auth["expires_at"])
            token = auth["access_token"]
            if not isinstance(token, str) or not token:
                raise ValueError
        except (ValueError, KeyError, TypeError) as exc:
            raise GigaChatError("GigaChat не вернул токен доступа.") from exc
        self.expires = expires / 1000 if expires > 10**11 else expires
        self.token = token

    def chat(self, payload, deadline):
        # Один поток запросов для персонального аккаунта.
        if not self.lock.acquire(timeout=max(0, deadline - time.monotonic())):
            raise TimeoutError
        try:
            for attempt in range(2):
                if not self.token or self.expires <= time.time() + 60:
                    self.authorize(deadline)
                response = self.client.post(
                    CHAT_URL, headers={"Authorization": "Bearer " + self.token},
                    json=payload, timeout=timeout(deadline))
                if response.status_code != 401:
                    break
                self.token = None
            if response.status_code in (401, 403):
                raise GigaChatError("Нет доступа к выбранной модели GigaChat. Проверьте ключ и модель.")
            if response.status_code in (402, 429):
                raise GigaChatError("GigaChat ограничил запросы. Проверьте квоту и повторите позже.")
            response.raise_for_status()
            body = response.json()
            if body["choices"][0].get("finish_reason") == "blacklist":
                raise GigaChatError("Фильтр GigaChat отклонил запрос. Уточните формулировку.")
            return body
        finally:
            self.lock.release()
