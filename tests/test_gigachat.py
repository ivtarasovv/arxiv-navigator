import os
import time
import unittest
from unittest.mock import patch
from uuid import UUID

import httpx

import llm
from gigachat_api import CHAT_URL, OAUTH_URL, GigaChat, GigaChatError


class GigaChatTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, GIGACHAT_CREDENTIALS="test-key",
                         GIGACHAT_SCOPE="GIGACHAT_API_PERS")
        env.start()
        self.addCleanup(env.stop)
        self.api = GigaChat()
        self.addCleanup(self.api.client.close)
        self.deadline = time.monotonic() + 10

    def mock_responses(self, replies):
        requests = []

        def handler(request):
            requests.append(request)
            status, body = replies.pop(0)
            return httpx.Response(status, json=body)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        self.api.client = client
        return requests

    @staticmethod
    def auth(token, scale=1000):
        return 200, {"access_token": token, "expires_at": int((time.time() + 1800) * scale)}

    @staticmethod
    def answer():
        return 200, {"choices": [{"message": {"content": '{"tool":"refuse"}'}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 40, "completion_tokens": 8}}

    def test_request_and_reuse(self):
        calls = self.mock_responses([self.auth("first"), self.answer(), self.answer()])
        usage = {"input": 0, "output": 0}
        with patch.multiple(llm, PROVIDER="gigachat", MODEL="GigaChat-3-Ultra", gigachat=self.api):
            for _ in range(2):
                reply = llm.complete("Test", {"text": "Test"}, usage, self.deadline)
                self.assertEqual(reply["tool"], "refuse")
        self.assertEqual(usage, {"input": 80, "output": 16})
        self.assertEqual([str(r.url) for r in calls], [OAUTH_URL, CHAT_URL, CHAT_URL])
        self.assertEqual(UUID(calls[0].headers["RqUID"]).version, 4)
        self.assertEqual(calls[0].headers["Authorization"], "Basic test-key")
        self.assertEqual(calls[0].content, b"scope=GIGACHAT_API_PERS")
        for r in calls[1:]:
            self.assertEqual(r.headers["Authorization"], "Bearer first")
            self.assertIn(b"GigaChat-3-Ultra", r.content)
            self.assertNotIn(b"test-key", r.content)
            self.assertNotIn(b"first", r.content)

    def test_refresh_before_expiry_and_after_401(self):
        calls = self.mock_responses([self.auth("one", 1), self.answer(), self.auth("two"),
                                     (401, {}), self.auth("three"), self.answer()])
        self.api.chat({}, self.deadline)
        self.assertGreater(self.api.expires, time.time() + 60)
        self.api.expires = time.time() + 15
        self.api.chat({}, self.deadline)
        self.assertEqual([r.headers["Authorization"] for r in calls if str(r.url) == CHAT_URL],
                         ["Bearer one", "Bearer two", "Bearer three"])

    def test_401_retry_is_bounded(self):
        calls = self.mock_responses([self.auth("one"), (401, {}), self.auth("two"), (401, {})])
        with self.assertRaises(GigaChatError):
            self.api.chat({}, self.deadline)
        self.assertEqual(len(calls), 4)

    def test_no_credentials_or_token_in_errors(self):
        calls = self.mock_responses([(401, {"message": "test-key"})])
        with self.assertRaises(GigaChatError) as error:
            self.api.chat({}, self.deadline)
        self.assertNotIn("test-key", str(error.exception))
        with patch.dict(os.environ, GIGACHAT_CREDENTIALS=""), self.assertRaises(GigaChatError):
            self.api.chat({}, self.deadline)
        self.assertEqual(len(calls), 1)
