"""Offline tests of the plan -> act -> answer loop with a fake model client."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import shared.agent as agent


class ScriptedMessages:
    """Returns the scripted replies in order, one per messages.create call."""

    def __init__(self, replies):
        self.replies = list(replies)

    def create(self, **kwargs):
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.replies.pop(0))])


class LoopTests(unittest.TestCase):
    def tearDown(self):
        agent._llm = None

    def test_plan_act_answer(self):
        plan = [{"tool": "get_order_status", "args": {"order_id": "1234"}},
                {"tool": "pause_order", "args": {"order_id": "1234"}}]
        agent._llm = SimpleNamespace(messages=ScriptedMessages(
            ["Here is the plan:\n" + json.dumps(plan), "Order 1234 is paused."]))
        out = agent.run_agent("Check order 1234 and pause it if it ships within a week.")
        self.assertEqual(out["plan"], plan)
        self.assertEqual(out["observations"][1]["result"], {"order_id": "1234", "paused": True})
        self.assertEqual(out["answer"], "Order 1234 is paused.")

    def test_unknown_tool_is_reported_not_raised(self):
        obs = agent._act([{"tool": "delete_everything", "args": {}}])
        self.assertEqual(obs[0]["result"], {"error": "no such tool"})


if __name__ == "__main__":
    unittest.main()
