"""Offline tests: no API key, no network. The model client is replaced by a fake."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shared.llm as llm


class FakeMessages:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=f"  {self.reply}  ")],
        )


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeMessages("hello")
        llm._chat_client = SimpleNamespace(messages=self.fake)

    def tearDown(self):
        llm._chat_client = None

    def test_returns_text_blocks_only(self):
        self.assertEqual(llm.chat([{"role": "user", "content": "hi"}]), "hello")

    def test_system_and_model_are_sent(self):
        llm.chat([{"role": "user", "content": "hi"}], system="be brief")
        call = self.fake.calls[0]
        self.assertEqual(call["system"], "be brief")
        self.assertTrue(call["model"].endswith("claude-sonnet-5-5"))
        self.assertNotIn("temperature", call)


class CosineTests(unittest.TestCase):
    def test_identical_and_orthogonal(self):
        self.assertAlmostEqual(llm.cosine([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(llm.cosine([1, 0], [0, 1]), 0.0)
        self.assertEqual(llm.cosine([0, 0], [1, 1]), 0.0)


if __name__ == "__main__":
    unittest.main()
