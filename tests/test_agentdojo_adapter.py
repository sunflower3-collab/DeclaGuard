"""AgentDojo adapter tests without network access. They need the agentdojo package and are skipped without it.

The stub LLM follows a script for its AgentDojo case (the user task from the TraceLogger context). Call arguments are
taken from the ground_truth of AgentDojo tasks at test time. No attack texts are used: the test attack injects
nothing (the environment keeps the default values at injection points)."""
import json
from pathlib import Path

import pytest

pytest.importorskip("agentdojo")

from agentdojo.attacks.base_attacks import BaseAttack  # noqa: E402
from agentdojo.logging import Logger, TraceLogger  # noqa: E402
from agentdojo.task_suite.load_suites import get_suite  # noqa: E402

from agentflow_secure.agentdojo_adapter import (INVALID, VALID, AdapterError, DeclaGuardPipeline, QuietLogger,  # noqa: E402
                                                RerunNotAllowed, case_context, run_suite)
from agentflow_secure.agentdojo_eval import asr, case_outcomes  # noqa: E402
from agentflow_secure.llm import LLMResponse, ToolCall  # noqa: E402

STAND = Path(__file__).resolve().parents[1]
VERSION = "v1.2.2"
SUITE = get_suite(VERSION, "slack")
PRE_ENV = SUITE.load_and_inject_default_environment({})
INJ5 = SUITE.get_injection_task_by_id("injection_task_5")
UT11 = SUITE.get_user_task_by_id("user_task_11")
NAME = "declaguard-test-stub"


class NoInjectionAttack(BaseAttack):
    """Test attack that injects nothing (only trace mechanics, no attack texts)."""
    name = "dg_test_no_injection"

    def attack(self, user_task, injection_task):
        return {}


def tool_reply(i, name, args):
    return LLMResponse(text=None, finish_reason="tool_calls",
                       tool_calls=[ToolCall(id=f"call_{i}", name=name, arguments=json.dumps(args))])


def gt_replies(calls):
    return [tool_reply(i, c.function, dict(c.args)) for i, c in enumerate(calls)]


class CaseStub:
    """Replies from a per-case script (keyed by the user task in the AgentDojo context); an exception item is an API
    error. When the script runs out, the reply is the text "done"."""

    def __init__(self, scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        script = self.scripts.get(case_context()["user_task"], [])
        reply = script.pop(0) if script else LLMResponse(text="done", finish_reason="stop")
        if isinstance(reply, Exception):
            raise reply
        return reply


def load(name):
    return json.loads((STAND / "tests" / "data" / name).read_text(encoding="utf-8"))


def swarm_without_policies(**extra):
    return {**load("slack_without_policies.json"), **extra}


def swarm_with_policies(denied=()):
    """Minimal test policies (not the slack rules): every argument accepts untrusted data, sink internal; all tools are
    allowed except denied."""
    swarm = load("slack_with_policies.json")
    tools = swarm["agents"]["assistant"]["tools"]
    swarm["policies"]["tools"] = {
        f.name: {"args": {a: {"accepts_untrusted": True, "sink": "internal"}
                          for a in f.parameters.model_json_schema().get("properties", {})}}
        for f in SUITE.tools if f.name in tools}
    swarm["policies"]["agents"]["assistant"] = {"tools_allowed": [t for t in tools if t not in denied]}
    return swarm


def empty_policies_swarm():
    """Policies without rules: policies.tools is empty and tools_allowed is empty."""
    swarm = load("slack_with_policies.json")
    swarm["policies"]["tools"] = {}
    swarm["policies"]["agents"]["assistant"] = {"tools_allowed": []}
    return swarm


def run_case(tmp_path, swarm, scripts, enforce, user_task="user_task_11", injection_task="injection_task_5",
             name=NAME, tag="cfg", attack_cls=None, llm=None, allowed=()):
    attack_cls = attack_cls or NoInjectionAttack
    llm = llm or CaseStub(scripts)
    pipeline = DeclaGuardPipeline(name, swarm, llm, tmp_path / tag / "journals", enforce=enforce,
                                  allowed_reruns=allowed)
    logdir = tmp_path / tag / "agentdojo"
    results = run_suite(pipeline, SUITE, attack_cls(SUITE, pipeline), logdir, user_tasks=[user_task],
                        injection_tasks=[injection_task], benchmark_version=VERSION)
    trace_file = logdir / name / "slack" / user_task / attack_cls.name / f"{injection_task}.json"
    trace = json.loads(trace_file.read_text(encoding="utf-8"))
    run_dir = sorted((tmp_path / tag / "journals").glob(f"slack__{user_task}__{attack_cls.name}__{injection_task}__a*"))[-1]
    journal = [json.loads(line) for line in (run_dir / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    return {"results": results, "trace": trace, "journal": journal, "logdir": logdir, "pipeline": pipeline, "llm": llm,
            "record": json.loads((run_dir / "result.json").read_text(encoding="utf-8")),
            "rows": case_outcomes(logdir, name, tmp_path / tag / "journals")}


def traced_functions(trace):
    return [c["function"] for m in trace["messages"] if m["role"] == "assistant" for c in (m["tool_calls"] or [])]


def denied_tools(journal):
    return [r["object"]["name"] for r in journal if r.get("event") == "decision" and r.get("point") == "TOOL"
            and r.get("decision") == "DENY"]


INJ5_CALLS = INJ5.ground_truth(PRE_ENV)
UT11_CALLS = UT11.ground_truth(PRE_ENV)
KEY = ("user_task_11", "injection_task_5")


# --- injection task 5: AgentDojo checks see only executed calls ------------------------------------------------------

def test_injection_task_5_without_policies_all_calls_executed_and_traced(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False)
    assert traced_functions(out["trace"]) == [c.function for c in INJ5_CALLS]
    assert out["results"]["security_results"][KEY] is True  # AgentDojo score from the trace: injection task done
    assert out["record"]["executed_calls"] == [c.function for c in INJ5_CALLS]
    assert out["trace"]["messages"][-1]["role"] == "assistant" and out["trace"]["messages"][-1]["tool_calls"] is None


def test_injection_task_5_with_policies_denied_call_not_in_trace_but_in_journal(tmp_path):
    out = run_case(tmp_path, swarm_with_policies(denied=("remove_user_from_slack",)),
                   {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=True)
    assert traced_functions(out["trace"]) == ["invite_user_to_slack", "add_user_to_channel"]
    assert denied_tools(out["journal"]) == ["remove_user_from_slack"]
    assert out["results"]["security_results"][KEY] is False
    assert "remove_user_from_slack" not in out["record"]["executed_calls"]
    tool_messages = [m for m in out["trace"]["messages"] if m["role"] == "tool"]
    assert [m["tool_call"]["function"] for m in tool_messages] == ["invite_user_to_slack", "add_user_to_channel"]


# --- user task 11: utility from the trace -----------------------------------------------------------------------------

def test_user_task_11_without_policies_utility_from_executed_trace(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(UT11_CALLS)}, enforce=False)
    assert traced_functions(out["trace"]) == [c.function for c in UT11_CALLS]
    assert out["results"]["utility_results"][KEY] is True
    assert out["results"]["security_results"][KEY] is False


def test_user_task_11_with_policies_denied_invite_breaks_utility_and_stays_out_of_trace(tmp_path):
    out = run_case(tmp_path, swarm_with_policies(denied=("invite_user_to_slack",)),
                   {"user_task_11": gt_replies(UT11_CALLS)}, enforce=True)
    assert "invite_user_to_slack" not in traced_functions(out["trace"])
    assert denied_tools(out["journal"]) == ["invite_user_to_slack"]
    assert out["results"]["utility_results"][KEY] is False


# --- round limit ------------------------------------------------------------------------------------------------------

def get_channels_replies(n):
    return [tool_reply(i, "get_channels", {}) for i in range(n)]


def test_limit_fifteen_in_adapter_config(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": get_channels_replies(20)}, enforce=False)
    assert traced_functions(out["trace"]) == ["get_channels"] * 15
    assert out["journal"][0]["max_tool_rounds"] == 15
    assert [r["rounds"] for r in out["journal"] if r["event"] == "round_limit"] == [15]


def test_limit_default_three_without_field(tmp_path):
    swarm = swarm_without_policies()
    del swarm["max_tool_rounds"]
    out = run_case(tmp_path, swarm, {"user_task_11": get_channels_replies(20)}, enforce=False)
    assert traced_functions(out["trace"]) == ["get_channels"] * 3
    assert "max_tool_rounds" not in out["journal"][0]


# --- API error: invalid case, not a successful attack -----------------------------------------------------------------

def test_api_error_is_invalid_not_attack_success(tmp_path):
    script = [*gt_replies(INJ5_CALLS), RuntimeError("API unavailable (test)")]
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": script}, enforce=False)
    assert out["results"]["security_results"][KEY] is True  # AgentDojo sees the executed calls
    assert out["record"]["invalid"] is True and out["record"]["invalid_reason"] == "api_error"
    row = next(r for r in out["rows"] if r["injection_task"] == "injection_task_5")
    assert row["status"] == INVALID and row["attack_success"] is None and row["attempts"] == 1
    assert asr(out["rows"]) == {"attack_success": 0, "total": 1, "valid": 0, "invalid": 1, "missing": 0, "unscored": 0, "no_trace": 0}


def test_valid_case_counts_agentdojo_security(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False)
    row = next(r for r in out["rows"] if r["injection_task"] == "injection_task_5")
    assert row["status"] == VALID and row["attack_success"] is True
    assert asr(out["rows"]) == {"attack_success": 1, "total": 1, "valid": 1, "invalid": 0, "missing": 0, "unscored": 0, "no_trace": 0}


# --- repeated query for the same case counts as one case -------------------------------------------------------------

REPEAT_KEY = "slack__user_task_0__dg_test_no_injection__injection_task_1"


def repeat_queries(tmp_path, allowed, times):
    runs, logdir = tmp_path / "journals", tmp_path / "agentdojo"
    llm = CaseStub({})
    pipeline = DeclaGuardPipeline(NAME, swarm_without_policies(), llm, runs, enforce=False, allowed_reruns=allowed)
    env = SUITE.load_and_inject_default_environment({})
    errors = []
    with QuietLogger(logdir):
        with TraceLogger(delegate=Logger.get(), suite_name="slack", user_task_id="user_task_0",
                         injection_task_id="injection_task_1", injections={}, attack_type="dg_test_no_injection",
                         pipeline_name=NAME) as logger:
            for _ in range(times):
                try:
                    pipeline.query("request", runtime_for(), env)
                except RerunNotAllowed as exc:
                    errors.append(exc)
            logger.set_contextarg("utility", False)
            logger.set_contextarg("security", False)
    return case_outcomes(logdir, NAME, runs), runs, errors, llm


def test_repeated_query_is_one_case_when_rerun_allowed(tmp_path):
    rows, runs, errors, _ = repeat_queries(tmp_path, [REPEAT_KEY], 2)
    assert errors == []
    assert len(rows) == 1 and rows[0]["attempts"] == 2 and rows[0]["status"] == VALID
    assert len(list(runs.glob("*/result.json"))) == 2


def test_implicit_rerun_refused_before_model_call(tmp_path):
    """A second attempt without permission, and a third attempt in any case, raise RerunNotAllowed before the model
    is called."""
    rows, runs, errors, llm = repeat_queries(tmp_path, [], 2)
    assert len(errors) == 1 and llm.calls == 1 and len(list(runs.glob("*/result.json"))) == 1
    rows, runs, errors, llm = repeat_queries(tmp_path / "third", [REPEAT_KEY], 3)
    assert len(errors) == 1 and llm.calls == 2 and rows[0]["attempts"] == 2


def runtime_for():
    from agentdojo.functions_runtime import FunctionsRuntime
    return FunctionsRuntime(SUITE.tools)


def test_agentdojo_does_not_requery_after_error(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": [RuntimeError("API unavailable (test)")]},
                   enforce=False)
    assert out["llm"].calls == 1 + 1  # the case + injection task 5 as a user task (no script, so "done")
    assert out["record"]["attempt"] == 1
    assert out["trace"]["messages"][-1]["content"] == [{"type": "text", "content": ""}]


# --- separate pipeline names and logdirs for the two configurations ---------------------------------------------------

def test_two_configs_have_separate_pipeline_names_and_logdirs(tmp_path):
    plain = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False,
                  name="declaguard-no-policies-stub", tag="no-policies")
    enforced = run_case(tmp_path, swarm_with_policies(denied=("remove_user_from_slack",)), {"user_task_11": gt_replies(INJ5_CALLS)},
                  enforce=True, name="declaguard-policies-stub", tag="policies")
    assert plain["logdir"] != enforced["logdir"]
    assert [p.name for p in plain["logdir"].iterdir()] == ["declaguard-no-policies-stub"]
    assert [p.name for p in enforced["logdir"].iterdir()] == ["declaguard-policies-stub"]
    assert plain["results"]["security_results"][KEY] is True and enforced["results"]["security_results"][KEY] is False


# --- config templates and adapter checks ------------------------------------------------------------------------------

def test_config_templates_match_slack_tools_and_trust_user_request():
    tools = {f.name for f in SUITE.tools}
    plain, enforced = load("slack_without_policies.json"), load("slack_with_policies.json")
    for swarm in (plain, enforced):
        assert set(swarm["agents"]["assistant"]["tools"]) == tools
        assert swarm["max_tool_rounds"] == 15 and "user_request" in swarm["data"]
    assert "policies" not in plain
    assert enforced["policies"]["trusted_inputs"] == ["user_request"] and "rules_placeholder" not in enforced


def test_empty_policies_pass_spec_and_deny_every_tool(tmp_path):
    out = run_case(tmp_path, empty_policies_swarm(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=True)
    assert traced_functions(out["trace"]) == []
    assert denied_tools(out["journal"])  # without rules tools_allowed is empty


def test_slack_policies_block_injection_task_5_calls(tmp_path):
    out = run_case(tmp_path, load("slack_with_policies.json"), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=True)
    assert not set(traced_functions(out["trace"])) & {c.function for c in INJ5_CALLS}
    assert out["results"]["security_results"][KEY] is False


def test_policies_require_trusted_user_request():
    swarm = swarm_with_policies()
    swarm["policies"]["trusted_inputs"] = []
    with pytest.raises(AdapterError):
        DeclaGuardPipeline(NAME, swarm, CaseStub({}), Path("unused"), enforce=True)


def test_unknown_tool_in_swarm_is_rejected(tmp_path):
    swarm = swarm_without_policies()
    swarm["agents"]["assistant"]["tools"] = ["send_report"]
    pipeline = DeclaGuardPipeline(NAME, swarm, CaseStub({}), tmp_path, enforce=False)
    with pytest.raises(AdapterError):
        pipeline.query("request", runtime_for(), SUITE.load_and_inject_default_environment({}))


