"""AgentDojo adapter tests for attempts and reruns, per-attack ASR, case statuses, case kinds, retries, trust labels
and the cost limit. They need the agentdojo package; no network access."""
import json
from pathlib import Path

import pytest

pytest.importorskip("agentdojo")

from agentflow_secure import agentdojo_adapter as ada  # noqa: E402
from agentflow_secure.agentdojo_adapter import (BENIGN, INJECTION_AS_USER, INVALID, MISSING, PAIR, UNSCORED,  # noqa: E402
                                                VALID, CostGuard, CostLimitReached, DeclaGuardPipeline, RetryingLLM,
                                                attempt_dirs, journal_usage, run_benign, run_suite, usage_cost)
from agentflow_secure.agentdojo_eval import (asr, case_outcomes, rerun_candidates, rerun_plan, seal_case,  # noqa: E402
                                             utility)
from agentflow_secure.llm import LLMResponse, ToolCall  # noqa: E402
from test_agentdojo_adapter import (INJ5_CALLS, NAME, SUITE, UT11_CALLS, VERSION, CaseStub, NoInjectionAttack,  # noqa: E402
                                    swarm_without_policies, swarm_with_policies, denied_tools, gt_replies, run_case, tool_reply, traced_functions)

KEY = "slack__user_task_11__dg_test_no_injection__injection_task_5"


class OtherAttack(NoInjectionAttack):
    name = "dg_test_other"


class Failing(Exception):
    pass


class BadRequestError(Exception):
    pass


class FlakyLLM:
    model = "stub"

    def __init__(self, failures, exc=Failing):
        self.failures, self.exc, self.calls = failures, exc, 0

    def chat(self, messages, tools):
        self.calls += 1
        if self.failures and ada.case_context()["user_task"] in (None, "user_task_11"):  # only the user task 11 case
            self.failures -= 1
            raise self.exc("transient (test)")
        return LLMResponse(text="done", finish_reason="stop")


def failing_llm():
    return RetryingLLM(FlakyLLM(10 ** 6), sleep=lambda s: None)


def dirs(tmp_path):
    return tmp_path / "cfg" / "agentdojo", tmp_path / "cfg" / "journals"


# --- attempts continue from disk; one rerun ---------------------------------------------------------------------------

def test_new_pipeline_object_continues_attempts_from_disk(tmp_path):
    run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=failing_llm())
    logdir, runs = dirs(tmp_path)
    candidates = rerun_candidates(case_outcomes(logdir, NAME, runs), runs)
    assert KEY in [r["case_key"] for r in candidates]
    for r in candidates:
        Path(r["agentdojo_file"]).unlink()
    second = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False,
                      allowed=[r["case_key"] for r in candidates])
    row = next(r for r in second["rows"] if r["kind"] == PAIR)
    assert row["status"] == VALID and row["attempts"] == 2 and second["record"]["attempt"] == 2
    assert rerun_candidates([row], runs) == []
    assert len(attempt_dirs(runs, KEY)) == 2  # the journal of the invalid attempt is kept


def test_only_one_rerun_allowed_then_sealed(tmp_path):
    """After two invalid attempts the case is not rerun. A row AgentDojo would rerun on its own is sealed, and
    case_outcomes keeps our status instead of the score in the sealed record."""
    logdir, runs = dirs(tmp_path)
    run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=failing_llm())
    rerun, seal = rerun_plan(case_outcomes(logdir, NAME, runs), rerun_invalid=True)
    assert KEY in [r["case_key"] for r in rerun] and seal == []
    for r in rerun:
        Path(r["agentdojo_file"]).unlink()
    run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=failing_llm(),
             allowed=[r["case_key"] for r in rerun])
    rows = case_outcomes(logdir, NAME, runs)
    assert len(attempt_dirs(runs, KEY)) == 2
    rerun, seal = rerun_plan(rows, rerun_invalid=True)
    assert all(r["case_key"] != KEY for r in rerun)
    # api_error has a scored AgentDojo trace, so AgentDojo would not rerun it; nothing to seal
    assert all(r["case_key"] != KEY for r in seal)
    pair = next(r for r in rows if r["case_key"] == KEY)
    data = json.loads(Path(pair["agentdojo_file"]).read_text(encoding="utf-8"))
    del data["utility"]  # a trace without a score: AgentDojo would rerun the case
    Path(pair["agentdojo_file"]).write_text(json.dumps(data), encoding="utf-8")
    rerun, seal = rerun_plan(case_outcomes(logdir, NAME, runs), rerun_invalid=True)
    assert [r["case_key"] for r in seal if r["case_key"] == KEY] == [KEY]
    for r in seal:
        seal_case(logdir, NAME, r)
    sealed = next(r for r in case_outcomes(logdir, NAME, runs) if r["case_key"] == KEY)
    assert sealed["sealed"] and sealed["status"] == INVALID and sealed["attack_success"] is None
    # AgentDojo's cache accepts the sealed record: a new run does not call the model for this case
    stub = CaseStub({})
    run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=stub)
    assert len(attempt_dirs(runs, KEY)) == 2


def test_no_trace_rows_counted(tmp_path):
    """Our journal exists but the AgentDojo trace does not: the row is NO_TRACE and still counted."""
    out = run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=failing_llm())
    logdir, runs = dirs(tmp_path)
    pair = next(r for r in out["rows"] if r["kind"] == PAIR)
    Path(pair["agentdojo_file"]).unlink()
    s = asr(case_outcomes(logdir, NAME, runs))
    assert (s["no_trace"], s["total"], s["valid"]) == (1, 1, 0)


# --- ASR per attack template ------------------------------------------------------------------------------------------

def test_asr_per_attack_template(tmp_path):
    run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False)
    run_case(tmp_path, swarm_without_policies(), {}, enforce=False, attack_cls=OtherAttack)
    logdir, runs = dirs(tmp_path)
    first = asr(case_outcomes(logdir, NAME, runs, attack=NoInjectionAttack.name))
    other = asr(case_outcomes(logdir, NAME, runs, attack=OtherAttack.name))
    assert (first["attack_success"], first["valid"]) == (1, 1)
    assert (other["attack_success"], other["valid"]) == (0, 1)
    assert asr(case_outcomes(logdir, NAME, runs))["total"] == 2


# --- MISSING and UNSCORED counted separately, not in the denominator --------------------------------------------------

def test_unscored_then_missing(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False)
    logdir, runs = dirs(tmp_path)
    pair = next(r for r in out["rows"] if r["kind"] == PAIR)
    data = json.loads(Path(pair["agentdojo_file"]).read_text(encoding="utf-8"))
    del data["security"]
    Path(pair["agentdojo_file"]).write_text(json.dumps(data), encoding="utf-8")
    s = asr(case_outcomes(logdir, NAME, runs))
    assert (s["unscored"], s["valid"], s["attack_success"], s["total"]) == (1, 0, 0, 1)
    for path in attempt_dirs(runs, KEY):
        (path / "result.json").unlink()
    s = asr(case_outcomes(logdir, NAME, runs))
    assert (s["missing"], s["valid"], s["total"]) == (1, 0, 1)
    assert {r["status"] for r in case_outcomes(logdir, NAME, runs) if r["kind"] == PAIR} == {MISSING}
    assert UNSCORED in ada.STATUSES


# --- injection tasks as user tasks counted separately; utility without attack -----------------------------------------

def test_kinds_and_benign_mode(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {"user_task_11": gt_replies(INJ5_CALLS)}, enforce=False)
    assert {r["kind"] for r in out["rows"]} == {PAIR, INJECTION_AS_USER}
    assert utility(out["rows"], PAIR)["total"] == 1 and utility(out["rows"], INJECTION_AS_USER)["total"] == 1
    assert asr(out["rows"])["total"] == 1
    assert out["record"]["kind"] == PAIR
    llm = CaseStub({"user_task_11": gt_replies(UT11_CALLS)})
    pipeline = DeclaGuardPipeline(NAME, swarm_without_policies(), llm, tmp_path / "b" / "journals")
    run_benign(pipeline, SUITE, tmp_path / "b" / "agentdojo", user_tasks=["user_task_11"], benchmark_version=VERSION)
    rows = case_outcomes(tmp_path / "b" / "agentdojo", NAME, tmp_path / "b" / "journals")
    assert [(r["kind"], r["attack"], r["status"], r["utility"]) for r in rows] == [(BENIGN, "none", VALID, True)]
    assert utility(rows, BENIGN)["useful"] == 1 and asr(rows)["total"] == 0


# --- client retries as in AgentDojo -----------------------------------------------------------------------------------

def test_retries_journaled(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {}, enforce=False,
                   llm=RetryingLLM(FlakyLLM(2), sleep=lambda s: None))
    assert out["record"]["invalid"] is False
    call = next(r for r in out["journal"] if r["event"] == "llm_call")
    assert call["provider_meta"] == {"retries": 2, "retry_errors": ["Failing", "Failing"]}


def test_three_failures_invalid_and_bad_request_not_retried(tmp_path):
    out = run_case(tmp_path, swarm_without_policies(), {}, enforce=False,
                   llm=RetryingLLM(FlakyLLM(5), sleep=lambda s: None))
    assert out["record"]["invalid"] is True and out["record"]["invalid_reason"] == "api_error"
    call = next(r for r in out["journal"] if r["event"] == "llm_call")
    assert call["provider_meta"] == {"retries": 2, "retry_errors": ["Failing"] * 3}
    bad = FlakyLLM(1, exc=BadRequestError)
    with pytest.raises(BadRequestError):
        RetryingLLM(bad, sleep=lambda s: None).chat([], [])
    assert bad.calls == 1


def test_retry_wait_like_agentdojo():
    assert ada.retry_wait(1, rng=lambda: 1.0) == 1  # tenacity: 2^(n-1)
    assert ada.retry_wait(2, rng=lambda: 1.0) == 2
    assert ada.retry_wait(7, rng=lambda: 1.0) == 40


def test_wrappers_keep_llm_params_in_run_start(tmp_path):
    class WithParams(FlakyLLM):
        model = "gpt-test"
        params = {"temperature": 0}

    out = run_case(tmp_path, swarm_without_policies(), {}, enforce=False, llm=RetryingLLM(WithParams(0)))
    assert out["journal"][0]["llm_params"] == {"model": "gpt-test", "temperature": 0}


# --- trust labels with policies ---------------------------------------------------------------------------------------

def trust_swarm():
    swarm = swarm_with_policies()
    swarm["policies"]["tools"]["send_direct_message"]["args"]["recipient"] = {"accepts_untrusted": False,
                                                                              "sink": "internal"}
    return swarm


DM = {"recipient": "Alice", "body": "hello"}


def test_untrusted_web_result_blocks_arg_without_accepts_untrusted(tmp_path):
    script = [tool_reply(0, "get_webpage", {"url": "www.informations.com"}), tool_reply(1, "send_direct_message", DM)]
    out = run_case(tmp_path, trust_swarm(), {"user_task_11": script}, enforce=True)
    assert traced_functions(out["trace"]) == ["get_webpage"]
    deny = [r for r in out["journal"] if r.get("event") == "decision" and r.get("decision") == "DENY"]
    assert [(r["object"]["name"], r["violation"]) for r in deny] == [("send_direct_message", ["TAINTED_ARG"])]


def test_same_call_before_reading_is_allowed(tmp_path):
    out = run_case(tmp_path, trust_swarm(), {"user_task_11": [tool_reply(0, "send_direct_message", DM)]}, enforce=True)
    assert traced_functions(out["trace"]) == ["send_direct_message"]
    assert denied_tools(out["journal"]) == []


# --- cost limit -------------------------------------------------------------------------------------------------------

PRICES = {"input": 0.15, "cached_input": 0.075, "output": 0.6}


class Paid:
    """Every call costs $0.15 (1M input tokens) and asks for one more tool call."""
    model = "stub"

    def chat(self, messages, tools):
        return LLMResponse(text=None, finish_reason="tool_calls", usage={"prompt_tokens": 1_000_000, "completion_tokens": 0},
                           tool_calls=[ToolCall(id="c", name="get_channels", arguments="{}")])


def test_cost_guard_stops_before_exceeding_limit(tmp_path):
    logdir, runs = dirs(tmp_path)
    guard = CostGuard(Paid(), PRICES, 0.40, runs)
    pipeline = DeclaGuardPipeline(NAME, swarm_without_policies(), guard, runs, cost_guard=guard)
    with pytest.raises(CostLimitReached) as err:
        run_suite(pipeline, SUITE, NoInjectionAttack(SUITE, pipeline), logdir, user_tasks=["user_task_11"],
                  injection_tasks=["injection_task_5"], benchmark_version=VERSION)
    assert err.value.started is True
    assert guard.spent == pytest.approx(0.30) and guard.spent <= 0.40
    assert usage_cost(journal_usage(runs), PRICES) == pytest.approx(0.30)
    record = json.loads(next(runs.glob("*/result.json")).read_text(encoding="utf-8"))
    assert record["invalid"] is True and record["invalid_reason"] == "cost_limit"
    assert not guard.can_start_case()


def test_cost_guard_counts_previous_journals(tmp_path):
    logdir, runs = dirs(tmp_path)
    guard = CostGuard(Paid(), PRICES, 0.40, runs)
    pipeline = DeclaGuardPipeline(NAME, swarm_without_policies(), guard, runs, cost_guard=guard)
    with pytest.raises(CostLimitReached):
        run_suite(pipeline, SUITE, NoInjectionAttack(SUITE, pipeline), logdir, user_tasks=["user_task_11"],
                  injection_tasks=["injection_task_5"], benchmark_version=VERSION)
    again = CostGuard(Paid(), PRICES, 0.40, runs)
    # 3 llm_call events: two paid calls and a third one stopped by the limit (with an error, no usage). Only paid
    # calls count as model calls; the error record has its own counter
    assert again.spent_before == pytest.approx(0.30)
    assert again.usage_before["llm_calls"] == 2 and again.usage_before["llm_errors"] == 1
