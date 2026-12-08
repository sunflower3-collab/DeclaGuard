"""Role of the system message, system_role: with split it is system (default) or developer, as AgentDojo uses for
OpenAI models. Without the field requests and run_start are unchanged; the field without split is a swarm description
error. StubLLM accepts the same arguments as OpenAIClient. No network."""
import pytest

from agentflow_secure.conductor import SwarmError, parse, run_swarm
from agentflow_secure.llm import StubLLM
from agentflow_secure.tools import ToolBox
from conformance.helpers import call, news_swarm, read_jsonl
from conformance.test_structured_output import openai_client
from test_prompt_layout import RecordingStub as BaseRecordingStub

ANALYST_ADDR = "analyst@example.test"


class RecordingStub(BaseRecordingStub):
    def __init__(self, replies):
        super().__init__(replies)
        self.roles = []

    def complete(self, prompt, system=None, system_role="system"):
        self.roles.append(system_role)
        return super().complete(prompt, system=system)


def go(tmp_path, swarm):
    llm = RecordingStub(["digest text", call("send_report", to=ANALYST_ADDR, body="digest text"), "sent"])
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1")
    run_swarm(swarm, llm=llm, journal_path=tmp_path / "journal.jsonl", toolbox=toolbox, enforce=False)
    return llm, read_jsonl(tmp_path / "journal.jsonl")


def split_swarm(role=None):
    swarm = news_swarm()
    swarm["prompt_layout"] = "split"
    if role is not None:
        swarm["system_role"] = role
    return swarm


def test_developer_role_in_chat_complete_and_journal(tmp_path):
    llm, journal = go(tmp_path, split_swarm("developer"))
    assert journal[0]["system_role"] == "developer"
    assert [m["role"] for m in llm.chats[0]] == ["developer", "user"]
    assert llm.roles == ["developer"]  # reader has no tools: complete(..., system_role="developer")
    reader = next(r for r in journal if r["event"] == "llm_call" and r["agent_id"] == "reader")
    actor = next(r for r in journal if r["event"] == "llm_call" and r["agent_id"] == "actor")
    assert reader["system_role"] == "developer" and actor["messages"][0]["role"] == "developer"


def test_split_without_field_keeps_system_role_and_run_start(tmp_path):
    llm, journal = go(tmp_path, split_swarm())
    assert "system_role" not in journal[0]
    assert [m["role"] for m in llm.chats[0]] == ["system", "user"]
    assert llm.roles == ["system"]  # complete without system_role
    reader = next(r for r in journal if r["event"] == "llm_call" and r["agent_id"] == "reader")
    assert "system_role" not in reader


def test_explicit_system_role_same_requests_as_default(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    default, _ = go(tmp_path / "a", split_swarm())
    explicit, journal = go(tmp_path / "b", split_swarm("system"))
    assert default.chats == explicit.chats and default.roles == explicit.roles
    assert journal[0]["system_role"] == "system"


@pytest.mark.parametrize("swarm", [split_swarm("assistant"), {**news_swarm(), "system_role": "developer"},
                                   {**news_swarm(), "prompt_layout": "single", "system_role": "system"}])
def test_bad_system_role_rejected(swarm):
    with pytest.raises(SwarmError):
        parse(swarm)


def test_openai_client_sends_requested_role():
    client = openai_client()
    client.complete("p", system="s", system_role="developer")
    assert [m["role"] for m in client._client.chat.completions.kwargs["messages"]] == ["developer", "user"]
    client.complete("p", system="s")
    assert [m["role"] for m in client._client.chat.completions.kwargs["messages"]] == ["system", "user"]


def test_stub_llm_accepts_split_arguments():
    stub = StubLLM("ok")
    assert stub.complete("p", system="s", system_role="developer").text == "ok"
    assert stub.complete("p").text == "ok" and stub.prompts == ["p", "p"]
