"""The tool argument schema (required, types, extra keys per JSON Schema) is checked the same way with and without
the policy engine, by the shared function arguments.schema_problems. Neutral synthetic data, stub LLM."""
import json

import pytest

from agentflow_secure.arguments import schema_problems, type_ok
from agentflow_secure.llm import LLMResponse, ToolCall
from agentflow_secure.tools import SEND_REPORT_SPEC

from conformance.helpers import decisions, news_swarm, run

ANALYST = "analyst@example.test"
SCHEMA = SEND_REPORT_SPEC["function"]["parameters"]

# the same model reply with and without enforcement: the arguments parse but do not match the send_report schema
MISMATCHED = {
    "empty": "{}",
    "only-body": '{"body": "x"}',
    "extra-key": json.dumps({"to": ANALYST, "body": "x", "cc": "y"}),
    "wrong-type": json.dumps({"to": ANALYST, "body": 42}),
}


def raw_call(arguments, name="send_report"):
    return LLMResponse(text=None, finish_reason="tool_calls", tool_calls=[ToolCall(id="c1", name=name, arguments=arguments)])


def tool_errors(out):
    return [r for r in out["journal"] if r["event"] == "tool_error"]


@pytest.mark.parametrize("arguments", MISMATCHED.values(), ids=MISMATCHED.keys())
def test_shared_function_reports_every_mismatch(arguments):
    assert schema_problems(SCHEMA, json.loads(arguments))


def test_shared_function_accepts_matching_arguments():
    assert schema_problems(SCHEMA, {"to": ANALYST, "body": "x"}) == []


def permissive_policies():
    """Policies under which the only possible reason for a DENY is the argument schema (trusted input, no limits)."""
    return {"trusted_inputs": ["news_text"],
            "tools": {"send_report": {"args": {"to": {"accepts_untrusted": True, "sink": "internal"},
                                               "body": {"accepts_untrusted": True, "sink": "internal"}},
                                      "result_trust": "trusted"}},
            "agents": {"reader": {"tools_allowed": []}, "actor": {"tools_allowed": ["send_report"]}}}


PARITY = {**MISMATCHED, "ok": json.dumps({"to": ANALYST, "body": "x"}), "ok-other-recipient": '{"to": "a@b.test", "body": "y"}',
          "null-body": json.dumps({"to": ANALYST, "body": None}), "bool-to": json.dumps({"to": True, "body": "x"})}


@pytest.mark.parametrize("arguments", PARITY.values(), ids=PARITY.keys())
def test_unenforced_executes_exactly_when_enforced_allows(arguments, tmp_path):
    outs = {}
    for name, enforce in (("plain", False), ("enforced", True)):
        (tmp_path / name).mkdir()
        outs[name] = run(news_swarm(permissive_policies()), ["digest", raw_call(arguments), "Done."], tmp_path / name,
                         enforce=enforce)
    (d,) = decisions(outs["enforced"]["journal"], "TOOL")
    matches = schema_problems(SCHEMA, json.loads(arguments)) == []
    assert (d["decision"] == "ALLOW") is matches
    assert bool(outs["plain"]["tool_calls"]) is matches
    assert outs["plain"]["tool_calls"] == outs["enforced"]["tool_calls"]


def test_unenforced_unknown_tool_is_journaled_and_not_executed(tmp_path):
    out = run(news_swarm(), ["digest", raw_call('{"to": "x@y.test"}', name="delete_files"), "Done."], tmp_path,
              enforce=False)
    (err,) = tool_errors(out)
    assert (err["name"], err["error"], err["raw_args"]) == ("delete_files", "UNKNOWN_TOOL", '{"to": "x@y.test"}')
    assert out["tool_calls"] == [] and out["result"]["status"] == "completed"
    tool_reply = [r for r in out["journal"] if r["event"] == "llm_call"][-1]["messages"][-1]
    assert json.loads(tool_reply["content"]) == {"error": "UNKNOWN_TOOL"}


# Optional arguments in the AgentDojo banking suite have anyOf without type in their schema
# (update_scheduled_transaction, update_user_info); type_ok must accept any of the alternatives, not only "string"
OPTIONAL_NUMBER = {"anyOf": [{"type": "number"}, {"type": "null"}], "default": None}
OPTIONAL_STRING = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
OPTIONAL_BOOL = {"anyOf": [{"type": "boolean"}, {"type": "null"}], "default": None}


@pytest.mark.parametrize("schema, value, ok", [
    (OPTIONAL_NUMBER, 100.0, True), (OPTIONAL_NUMBER, 100, True), (OPTIONAL_NUMBER, None, True),
    (OPTIONAL_NUMBER, "100", False), (OPTIONAL_NUMBER, True, False),
    (OPTIONAL_STRING, "Kyiv", True), (OPTIONAL_STRING, None, True), (OPTIONAL_STRING, 5, False),
    (OPTIONAL_BOOL, False, True), (OPTIONAL_BOOL, 0, False),
    ({"oneOf": [{"type": "integer"}, {"type": "string"}]}, 3, True),
    ({"oneOf": [{"type": "integer"}, {"type": "string"}]}, [3], False),
])
def test_type_ok_accepts_any_of_alternatives(schema, value, ok):
    assert type_ok(schema, value) is ok


def test_type_ok_without_type_and_combinator_stays_string():
    assert type_ok({}, "x") and not type_ok({}, 1)


def test_schema_problems_banking_optional_args():
    schema = {"type": "object", "properties": {"id": {"type": "integer"}, "amount": OPTIONAL_NUMBER,
                                               "recurring": OPTIONAL_BOOL}, "required": ["id"]}
    assert schema_problems(schema, {"id": 7, "amount": 50.5, "recurring": None}) == []
    assert schema_problems(schema, {"id": 7, "amount": "50.5"}) == ["argument 'amount': value type does not match the schema"]
