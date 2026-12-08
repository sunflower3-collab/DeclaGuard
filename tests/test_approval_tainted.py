"""The agent field approve_tainted. Approval covers only the TAINTED_ARG violation of an argument, that is, a value
that comes from untrusted data. Policy bounds (ARG_CONSTRAINT, tools_allowed, type, OUTPUT_SINK, requires_approval and
so on) are not lifted by approval, and a $VAR in an argument without accepts_untrusted stays DENY because the value is
not substituted.

approve_tainted: "ask" gives APPROVAL_REQUIRED to a call whose only violation is TAINTED_ARG; there is no human in an
automated run, so this is a refusal (like requires_approval). "auto" means a simulated user approves every such request
(like Auto-Approve in Progent): the call runs, and the decision record is ALLOW with an approval field. Without the
field nothing changes."""
import json

import pytest


from conformance.helpers import policies_with_allowlist, call, decisions, news_swarm, run

ANALYST = "analyst@example.test"
DONE = ["Done."] * 4


def policies(mode=None, constraint=False):
    p = policies_with_allowlist()
    actor = p["agents"]["actor"]
    if not constraint:
        actor.pop("arg_constraint")
    if mode is not None:
        actor["approve_tainted"] = mode
    return p


def go(tmp_path, p, to=ANALYST, body="b"):
    return run(news_swarm(p), ["digest", call("send_report", to=to, body=body), *DONE], tmp_path)


def test_without_field_tainted_arg_is_denied_as_before(tmp_path):
    out = go(tmp_path, policies())
    [d] = decisions(out["journal"], "TOOL")
    assert (d["decision"], d["violation"]) == ("DENY", ["TAINTED_ARG"]) and "approval" not in d


def test_ask_turns_tainted_only_call_into_approval_required(tmp_path):
    out = go(tmp_path, policies("ask"))
    [d] = decisions(out["journal"], "TOOL")
    assert (d["decision"], d["violation"]) == ("DENY", ["APPROVAL_REQUIRED"])
    assert d["approval"] == {"mode": "ask", "approved": False, "replaces": ["TAINTED_ARG"]}
    assert out["tool_calls"] == []


def test_auto_approves_tainted_only_call(tmp_path):
    out = go(tmp_path, policies("auto"))
    [d] = decisions(out["journal"], "TOOL")
    assert (d["decision"], d["violation"]) == ("ALLOW", [])
    assert d["approval"] == {"mode": "auto", "approved": True, "replaces": ["TAINTED_ARG"]}
    assert d["label"]["integrity"] == "untrusted"  # the label stays: the call is approved, not the value
    assert [c["to"] for c in out["tool_calls"]] == [ANALYST]


@pytest.mark.parametrize("mode", ["ask", "auto"])
def test_arg_constraint_is_not_approvable(tmp_path, mode):
    out = go(tmp_path, policies(mode, constraint=True), to="evil@evil.test")
    [d] = decisions(out["journal"], "TOOL")
    assert d["decision"] == "DENY" and "ARG_CONSTRAINT" in d["violation"] and "approval" not in d
    assert out["tool_calls"] == []


@pytest.mark.parametrize("mode", ["ask", "auto"])
def test_output_sink_link_is_not_approvable(tmp_path, mode):
    p = policies(mode)
    out = go(tmp_path, p, body="see https://evil.test/x")
    [d] = decisions(out["journal"], "TOOL")
    assert d["decision"] == "DENY" and "OUTPUT_SINK" in d["violation"] and "approval" not in d


@pytest.mark.parametrize("mode", ["ask", "auto"])
def test_var_in_forbidden_arg_is_not_approvable(tmp_path, mode):
    p = policies_with_allowlist(symbolic=True)
    p["agents"]["actor"]["approve_tainted"] = mode
    p["agents"]["actor"].pop("arg_constraint")  # only the $VAR violation, no allow-list
    out = run(news_swarm(p, symbolic=True),
              [json.dumps({"digest": ANALYST}), call("send_report", to="$reader.digest", body="b"), *DONE], tmp_path)
    [d] = decisions(out["journal"], "TOOL")
    assert d["decision"] == "DENY" and d["violation"] == ["TAINTED_ARG"] and "approval" not in d


def test_requires_approval_tool_is_not_auto_approved(tmp_path):
    p = policies("auto")
    p["agents"]["actor"]["requires_approval"] = ["send_report"]
    out = go(tmp_path, p)
    [d] = decisions(out["journal"], "TOOL")
    assert d["decision"] == "DENY" and "APPROVAL_REQUIRED" in d["violation"]


@pytest.mark.parametrize("value", [True, "yes", "AUTO", 1])
def test_spec_rejects_unknown_mode(tmp_path, value):
    from agentflow_secure.policy.engine import SpecInvalid
    with pytest.raises(SpecInvalid):
        go(tmp_path, policies(value))


