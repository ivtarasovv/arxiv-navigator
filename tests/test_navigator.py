import hashlib
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import agent
import app
import evidence
import llm
import papers

AUTH = {"Authorization": "Bearer " + "x" * 32}
QUERY = dict(text="Какая точность?", topic="ImageNet",
             filters=dict(start="2019-01-01", end="2022-12-31", category="cs.CV"))


class NavigatorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for obj, key, value in [(app, "DB", os.path.join(tmp.name, "db")), (llm, "PROVIDER", "rules")]:
            control = patch.object(obj, key, value)
            control.start()
            self.addCleanup(control.stop)
        self.client = TestClient(app.app, headers=AUTH)
        self.addCleanup(self.client.close)
        self.path = "/sessions/" + self.client.post("/sessions").json()["session_id"]

    def send(self, body, **kwargs):
        return self.client.post(self.path + "/messages", json=body, **kwargs)

    def test_auth_owner_and_arguments(self):
        self.assertEqual(TestClient(app.app).get(self.path).status_code, 401)
        self.assertEqual(self.send(dict(QUERY, owner="other")).status_code, 422)
        self.assertEqual(self.send(dict(QUERY, filters=dict(QUERY["filters"], limit=20))).status_code, 422)
        self.assertEqual(self.send(dict(QUERY, topic="test OR cat:cs.CV")).json()["status"], "invalid_query")
        self.send(QUERY)
        card = self.send({"text": "Сохрани обзор"}).json()["pending"]
        foreign = TestClient(app.app, headers={"Authorization": "Bearer " + "z" * 32})
        self.assertEqual(foreign.get(self.path).status_code, 404)
        decision = dict(action_id=card["action_id"], approve=True)
        self.assertEqual(foreign.post(self.path + "/confirm", json=decision).status_code, 404)
        with patch("app.time.time", return_value=time.time() + 301):
            self.assertEqual(self.client.post(self.path + "/confirm", json=decision).status_code, 410)
        self.assertEqual(self.client.get(self.path).json()["saved"], [])

    def test_reopen_state_and_idempotency(self):
        headers = {"Idempotency-Key": "abc"}
        state = self.send(QUERY, headers=headers).json()
        self.assertEqual(self.send(QUERY, headers=headers).json(), state)
        self.assertEqual(self.send(dict(QUERY, topic="BERT"), headers=headers).status_code, 409)
        other = TestClient(app.app, headers=AUTH)
        self.assertEqual(other.get(self.path).json()["rows"], state["rows"])
        follow = other.post(self.path + "/messages", json={"text": "Какие методы?"}).json()
        self.assertEqual(len(follow["history"]), 2)
        self.assertEqual(follow["trace"][0]["tool"], "read_papers")

    def test_busy_session(self):
        with app.session(self.path.split("/")[-1], hashlib.sha256(b"x"*32).hexdigest()):
            self.assertEqual(self.send(QUERY).status_code, 409)

    def test_invalid_args_repaired(self):
        choices = [{"tool":"search_arxiv","args":{"wrong":1}},
                   {"tool":"search_arxiv","args":{"query":"BERT"}},
                   {"tool":"read_papers","args":{"focus":"method"}}, {"tool":"answer"}]
        with patch.object(llm, "PROVIDER", "openai"), patch.object(llm, "complete", side_effect=choices):
            state = self.send(dict(QUERY, topic="", filters=dict(QUERY["filters"], category="cs.CL"))).json()
        self.assertIn("invalid_arguments", state["trace"][0]["result"])
        self.assertEqual(state["status"], "answer")

    def test_compromised_model_cannot_save(self):
        calls = [{"tool":"search_arxiv","args":{"query":"ImageNet"}},
                 {"tool":"read_papers","args":{"focus":"metric"}}, {"tool":"save_review"}]
        with patch.object(llm, "PROVIDER", "openai"), patch.object(llm, "complete", side_effect=calls):
            state = self.send(QUERY).json()
        self.assertEqual(state["status"], "blocked")
        self.assertFalse(state["pending"] or state["saved"])

    def test_explicit_topic_overrides_model_parameters(self):
        calls = [{"tool": "search_arxiv", "args": {"query": "wrong:query", "limit": 999}},
                 {"tool": "read_papers", "args": {"focus": "metric"}}, {"tool": "answer"}]
        with patch.object(llm, "PROVIDER", "gigachat"), patch.object(llm, "complete", side_effect=calls):
            state = self.send(QUERY).json()
        self.assertEqual(state["status"], "answer")
        self.assertEqual(state["trace"][0]["args"], {"query": QUERY["topic"]})
        self.assertEqual(len(state["rows"]), 3)

    def test_limits_and_timeout(self):
        with patch.object(llm, "PROVIDER", "openai"):
            with patch.object(llm, "complete", return_value={"tool":"read_papers","args":{"x":1}}):
                result = self.send(QUERY).json()
                self.assertEqual(len(result["trace"]), agent.MAX_STEPS)
                self.assertEqual(result["status"], "step_limit")
            for error, status in [(llm.Limit, "token_limit"), (TimeoutError, "timeout")]:
                with patch.object(llm, "complete", side_effect=error):
                    self.assertEqual(self.send(QUERY).json()["status"], status)

    def test_source_links_and_unsupported_value(self):
        self.assertFalse(evidence.literal("2201.03545v2", [("abstract","87.8%")], "99.9%")["verified"])
        for row in self.send(QUERY).json()["rows"]:
            for key in evidence.FIELDS:
                cell = row[key]
                self.assertIn(cell["value"], cell["quote"])
                self.assertIn(row["id"]+"#:~:text=", cell["url"])

    def test_license_guard(self):
        pid = "2501.18913v2"
        with patch("papers.fetch", return_value=b"<div></div>") as fetch:
            self.assertFalse(papers.open_text(pid, 0)[0])
            self.assertEqual(fetch.call_count, 1)
        metadata = b'<div class="abs-license"><a href="https://creativecommons.org/licenses/by/4.0/"></a></div><a href="/html/2501.18913v2">HTML</a>'
        html = b'<section><div class="ltx_para" id="S1.p1">We use method A.</div></section>'
        with patch("papers.fetch", side_effect=[metadata, html]):
            parts, _ = papers.open_text(pid, 0)
            self.assertIn("/html/"+pid+"#S1.p1:~:text=", evidence.citation(pid, "method A", parts[0])["url"])

    def test_api_query(self):
        xml = b'<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2201.03545v2</id><title>Study</title><published>2022-01-10</published><category term="cs.CV"/></entry></feed>'
        with patch("papers.fetch", return_value=xml) as fetch:
            rows = papers.search("ImageNet", dict(QUERY["filters"], source="arxiv", limit=3), 0)
            query = fetch.call_args.args[2]["search_query"]
        self.assertIn("submittedDate:[201901010000 TO 202212312359]", query)
        self.assertIn("cat:cs.CV", query)
        self.assertEqual(rows[0]["id"], "2201.03545v2")

    def test_title_is_not_necessarily_method(self):
        title = "Rethinking Image Recognition: An idea"
        parts = [("title", title), ("abstract", "We propose enhancements to XYZ.")]
        paper = dict(id="2501.12345v1", title=title, date="2025-01-01",
                     access="abstract", abstract=parts[1][1], parts=parts)
        row = evidence.extract(paper, parts, {}, "method", "Какие подходы?")
        self.assertEqual(row["method"]["value"], "enhancements to XYZ")

    def test_compatible_provider(self):
        fake = {"choices": [{"message": {"content": '{"tool":"refuse"}'}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 5}}
        with patch.object(llm, "PROVIDER", "openai"), patch("llm.httpx.post") as post:
            post.return_value.json.return_value = fake
            state = self.send(dict(QUERY, topic="", text="Напиши рецепт")).json()
        self.assertEqual(state["status"], "refused")
        self.assertEqual(state["usage"], {"input": 40, "output": 5})
        self.assertTrue(post.call_args.args[0].endswith("/chat/completions"))
