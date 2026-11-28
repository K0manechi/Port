import json
from types import SimpleNamespace

import pytest

from moat.reader import SCHEMA, AnthropicReader, build_user_message


def _walk(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


def test_schema_follows_structured_output_rules():
    # every object: additionalProperties false, and every property required
    objs = list(_walk(SCHEMA))
    assert len(objs) >= 5
    for o in objs:
        assert o["additionalProperties"] is False
        assert set(o["required"]) == set(o["properties"])


class _Client:
    def __init__(self, answers):
        self.answers = list(answers)
        self.kwargs = []
        self.messages = self

    def create(self, **kw):
        self.kwargs.append(kw)
        stop, text = self.answers.pop(0)
        return SimpleNamespace(stop_reason=stop, content=[SimpleNamespace(type="text", text=text)])


def test_request_shape_and_parsing():
    c = _Client([("end_turn", json.dumps({"thesis": "ok"}))])
    r = AnthropicReader("claude-sonnet-5-5", 1000, client=c)
    assert r.read("会社", "10010", {"business": "本文"}) == {"thesis": "ok"}
    kw = c.kwargs[0]
    assert kw["model"] == "claude-sonnet-5-5" and kw["max_tokens"] == 1000
    assert kw["output_config"]["format"]["type"] == "json_schema"
    assert kw["output_config"]["format"]["schema"] is SCHEMA
    assert "Judge ONLY from this text" in kw["system"]
    assert "本文" in kw["messages"][0]["content"]


def test_cut_off_answers_retry_with_more_tokens_and_refusals_raise():
    c = _Client([("max_tokens", "{"), ("end_turn", "{}")])
    assert AnthropicReader("m", 500, client=c).read("n", "10010", {"risks": "x"}) == {}
    assert [k["max_tokens"] for k in c.kwargs] == [500, 1000]
    c = _Client([("refusal", "")])
    with pytest.raises(RuntimeError, match="refused"):
        AnthropicReader("m", 500, client=c).read("n", "10010", {"risks": "x"})


def test_user_message_has_each_section_once():
    msg = build_user_message("会社", "10010", {"business": "A", "risks": "B"})
    assert msg.count("<section") == 2 and 'title="事業等のリスク"' in msg and "(1001)" in msg
