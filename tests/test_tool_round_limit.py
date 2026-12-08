"""Tool round limit as a swarm description field.

Without max_tool_rounds the limit is 3 and run_start has no extra key; with the field the given limit applies and
run_start has a max_tool_rounds key. An invalid value is a SwarmError before the run."""
import pytest

from agentflow_secure.conductor import MAX_TOOL_ROUNDS, ROUND_LIMIT, SwarmError, run_swarm, tool_round_limit
from conformance.helpers import ACTOR_LOGIC, Stub, call, news_swarm, read_jsonl, run
from agentflow_secure.tools import ToolBox

ANALYST = "analyst@example.test"


def actor_only(limit=None):
    swarm = news_swarm()
    swarm["agents"] = {"actor": {"id": "actor", "role": "Report Sender", "logic": ACTOR_LOGIC, "state": {},
                                 "tools": ["send_report"]}}
    swarm["logic"] = [{"type": "Sequential", "agents": ["actor"]}]
    if limit is not None:
        swarm["max_tool_rounds"] = limit
    return swarm


def calls(n):
    return [call("send_report", call_id=f"c{i}", to=ANALYST, body="x") for i in range(n)]


def test_default_limit_is_three_and_run_start_unchanged(tmp_path):
    assert MAX_TOOL_ROUNDS == 3
    out = run(actor_only(), calls(10), tmp_path, enforce=False)
    assert out["final_output"] == ROUND_LIMIT
    assert len(out["tool_calls"]) == 3
    assert [r["rounds"] for r in out["journal"] if r["event"] == "round_limit"] == [3]
    start = out["journal"][0]
    assert start["event"] == "run_start" and "max_tool_rounds" not in start


def test_limit_fifteen_from_swarm_field(tmp_path):
    out = run(actor_only(15), calls(20), tmp_path, enforce=False)
    assert out["final_output"] == ROUND_LIMIT
    assert len(out["tool_calls"]) == 15
    assert len([r for r in out["journal"] if r["event"] == "llm_call"]) == 16  # as AgentDojo ToolsExecutionLoop(max_iters=15)
    assert out["journal"][0]["max_tool_rounds"] == 15


def test_limit_not_reached_finishes_normally(tmp_path):
    out = run(actor_only(15), [*calls(4), "done"], tmp_path, enforce=False)
    assert out["final_output"] == "done" and len(out["tool_calls"]) == 4


@pytest.mark.parametrize("bad", [0, -1, 2.5, "15", True, None])
def test_invalid_limit_is_swarm_error_before_run(tmp_path, bad):
    swarm = actor_only()
    swarm["max_tool_rounds"] = bad
    with pytest.raises(SwarmError):
        tool_round_limit(swarm)
    with pytest.raises(SwarmError):
        run_swarm(swarm, llm=Stub([]), journal_path=tmp_path / "journal.jsonl",
                  toolbox=ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1"))
    assert not read_jsonl(tmp_path / "journal.jsonl")
