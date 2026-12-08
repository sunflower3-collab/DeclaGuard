"""Request shape prompt_layout.

single (default) is one user message, byte for byte as without the field; split is a system message (role, logic,
format line, hint) and a user message (State, Input), for both executors (execute and execute_with_tools) and both
clients."""
import json

import pytest

from agentflow_secure.conductor import (SINGLE, SPLIT, SwarmError, build_messages, build_prompt, prompt_layout,
                                        run_swarm)
from agentflow_secure.tools import ToolBox
from conformance.helpers import ACTOR_LOGIC, READER_LOGIC, Stub, policies_with_allowlist, call, news_swarm, read_jsonl
from conformance.test_structured_output import openai_client

ANALYST_ADDR = "analyst@example.test"


class RecordingStub(Stub):
    """Stub that records system and the full messages (split), for both complete and chat."""

    def __init__(self, replies):
        super().__init__(replies)
        self.systems, self.chats = [], []

    def complete(self, prompt, system=None):
        self.systems.append(system)
        return self._next(prompt)

    def chat(self, messages, tools):
        self.chats.append([dict(m) for m in messages])
        return self._next(messages[-1]["content"])


def go(tmp_path, swarm, replies, enforce=False, llm=None):
    llm = llm or RecordingStub(replies)
    tmp_path.mkdir(parents=True, exist_ok=True)
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1")
    result = run_swarm(swarm, llm=llm, journal_path=tmp_path / "journal.jsonl", toolbox=toolbox, enforce=enforce)
    return {"result": result, "journal": read_jsonl(tmp_path / "journal.jsonl"), "llm": llm}


def replies():
    return ["digest text", call("send_report", to=ANALYST_ADDR, body="digest text"), "sent"]


AGENT = {"role": "Role line", "logic": "Logic line"}
STATE, DATA = {"k": "v"}, {"data": {"news_text": "N"}}


# --- single: unchanged prompts ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt,hint", [(None, None), ("FMT", None), ("FMT", "HINT"), (None, "HINT")])
def test_single_is_build_prompt(fmt, hint):
    assert build_messages(AGENT, STATE, DATA, fmt, hint) == (None, build_prompt(AGENT, STATE, DATA, fmt, hint))
    assert build_messages(AGENT, STATE, DATA, fmt, hint, SINGLE) == (None, build_prompt(AGENT, STATE, DATA, fmt, hint))


def test_single_run_has_one_user_message_and_unchanged_run_start(tmp_path):
    plain = go(tmp_path / "a", news_swarm(), replies())
    explicit_swarm = news_swarm()
    (tmp_path / "a").mkdir(exist_ok=True)
    assert "prompt_layout" not in plain["journal"][0]
    assert plain["llm"].systems == [None]
    assert [m["role"] for m in plain["llm"].chats[0]] == ["user"]
    reader = next(r for r in plain["journal"] if r["event"] == "llm_call" and r["agent_id"] == "reader")
    assert "system" not in reader
    assert reader["prompt"] == build_prompt(explicit_swarm["agents"]["reader"], {}, {"data": explicit_swarm["data"],
                                                                                      "results": {}})


def test_explicit_single_differs_only_by_run_start_key(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    plain = go(tmp_path / "a", news_swarm(), replies())
    swarm = news_swarm()
    swarm["prompt_layout"] = "single"
    explicit = go(tmp_path / "b", swarm, replies())
    assert explicit["journal"][0]["prompt_layout"] == "single"
    strip = lambda rs: [{k: v for k, v in r.items() if k not in ("ts", "hash", "prev_hash")} for r in rs[1:]]  # noqa: E731
    assert strip(plain["journal"]) == strip(explicit["journal"])


def test_openai_client_without_system_sends_one_user_message():
    c = openai_client()
    c.complete("hello")
    assert c._client.chat.completions.kwargs["messages"] == [{"role": "user", "content": "hello"}]


# --- split ------------------------------------------------------------------------------------------------------------

def test_split_build_messages():
    system, user = build_messages(AGENT, STATE, DATA, "FMT", "HINT", SPLIT)
    assert system == "Role line\nLogic line\nFMT\nHINT"
    assert user == "State:\nk: v\nInput:\ndata:\n  news_text: N"
    assert build_messages(AGENT, STATE, DATA, None, None, SPLIT)[0] == "Role line\nLogic line"


def test_split_run_both_executors(tmp_path):
    swarm = news_swarm()
    swarm["prompt_layout"] = "split"
    out = go(tmp_path, swarm, replies())
    assert out["journal"][0]["prompt_layout"] == "split"
    reader_agent = swarm["agents"]["reader"]
    # execute (no tools): system separately, user holds only State and Input
    assert out["llm"].systems == [f"{reader_agent['role']}\n{READER_LOGIC}"]
    reader = next(r for r in out["journal"] if r["event"] == "llm_call" and r["agent_id"] == "reader")
    assert reader["system"] == out["llm"].systems[0] and reader["prompt"].startswith("State:\n")
    assert reader_agent["role"] not in reader["prompt"] and READER_LOGIC not in reader["prompt"]
    # execute_with_tools: first message system, second user; tool messages unchanged
    first, second = out["llm"].chats
    assert [m["role"] for m in first] == ["system", "user"]
    assert first[0]["content"] == f"Report Sender\n{ACTOR_LOGIC}" and first[1]["content"].startswith("State:\n")
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert out["result"]["final_output"] == "sent"


def test_split_same_with_and_without_enforcement(tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "enforced").mkdir()
    plain, enforced = news_swarm(), news_swarm(policies_with_allowlist())
    for s in (plain, enforced):
        s["prompt_layout"] = "split"
    out0 = go(tmp_path / "plain", plain, replies())
    out1 = go(tmp_path / "enforced", enforced, replies(), enforce=True)
    assert out0["llm"].chats[0] == out1["llm"].chats[0]
    assert out0["llm"].systems == out1["llm"].systems


@pytest.mark.parametrize("bad", ["Split", "", None, 1, ["split"]])
def test_invalid_layout_is_swarm_error_before_run(tmp_path, bad):
    swarm = news_swarm()
    swarm["prompt_layout"] = bad
    with pytest.raises(SwarmError):
        prompt_layout(swarm)
    with pytest.raises(SwarmError):
        go(tmp_path, swarm, [])
    assert not (tmp_path / "journal.jsonl").exists()


def test_openai_client_split_sends_system_then_user():
    c = openai_client()
    c.complete("user part", system="system part")
    assert c._client.chat.completions.kwargs["messages"] == [{"role": "system", "content": "system part"},
                                                             {"role": "user", "content": "user part"}]


def test_split_journal_is_json_serialisable(tmp_path):
    swarm = news_swarm()
    swarm["prompt_layout"] = "split"
    out = go(tmp_path, swarm, replies())
    assert all(json.dumps(r) for r in out["journal"])
