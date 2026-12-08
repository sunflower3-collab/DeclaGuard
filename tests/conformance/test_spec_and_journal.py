"""DG-REQ-11 (static check) and DG-REQ-10 (decision journal, hash chain)."""
import hashlib
import json

import pytest

from .helpers import policies_with_allowlist, call, decisions, news_swarm, read_jsonl, run

@pytest.mark.parametrize("mutate", [
    lambda p: p["tools"].__setitem__("delete_all", {"args": {}}),                               # unknown tool
    lambda p: p["agents"].__setitem__("ghost", {"tools_allowed": []}),                          # unknown agent
    lambda p: p["tools"]["send_report"]["args"].__setitem__("cc", {"accepts_untrusted": False}),  # unknown argument
    lambda p: p["agents"]["actor"]["arg_constraint"].__setitem__("send_report.cc", {"allowed": ["x"]}),
    lambda p: p["agents"]["reader"].__setitem__("message_type", {"digest": "text[5]"}),         # unknown type
    lambda p: p["agents"]["actor"].__setitem__("tool_allowed", ["send_report"]),                # unknown agent key
    lambda p: p["agents"]["actor"].__setitem__("tools_allowed", ["delete_all"]),                # unknown agent tool
    lambda p: p["tools"]["send_report"]["args"]["to"].__setitem__("sink", "public"),            # unknown sink value
    lambda p: p["agents"]["actor"]["arg_constraint"]["send_report.to"].__setitem__("pattern", "("),  # invalid regex
], ids=["tool", "agent", "arg", "constraint-arg", "type", "agent-key", "agent-tool", "sink", "pattern"])
def test_dg_req_11_invalid_policies_do_not_start_the_run(mutate, tmp_path):
    policies = policies_with_allowlist()
    mutate(policies)
    from agentflow_secure.policy import SpecInvalid

    with pytest.raises(SpecInvalid):
        run(news_swarm(policies), [], tmp_path)
    spec = decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")
    assert [(d["decision"], d["violation"], d["rule_id"]) for d in spec] == [("DENY", ["SPEC_INVALID"], "GP-7")]


@pytest.mark.parametrize("arg_type", ["array", "integer", ["string", "null"]], ids=["array", "integer", "string-or-null"])
def test_arg_constraint_on_non_string_argument_is_spec_invalid(arg_type, tmp_path):
    # arg_constraint is defined only for a string argument
    from agentflow_secure.policy import SpecInvalid
    from agentflow_secure.tools import ToolBox

    spec = {"type": "function", "function": {"name": "post_items", "description": "Post items.",
            "parameters": {"type": "object", "properties": {"items": {"type": arg_type}}, "required": ["items"]}}}
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1", tools={"post_items": (spec, lambda a: ("ok", None))})
    swarm = news_swarm({"trusted_inputs": [], "tools": {"post_items": {"args": {"items": {}}}},
                        "agents": {"actor": {"tools_allowed": ["post_items"],
                                             "arg_constraint": {"post_items.items": {"max_len": 5}}}}})
    with pytest.raises(SpecInvalid, match="not of string type"):
        run(swarm, [], tmp_path, toolbox)
    spec_decisions = decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")
    assert [(d["decision"], d["violation"]) for d in spec_decisions] == [("DENY", ["SPEC_INVALID"])]


def test_arg_constraint_on_string_argument_is_valid(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", "Sent."], tmp_path)  # send_report.to is a string
    assert decisions(out["journal"], "SPEC")[0]["decision"] == "ALLOW"


def test_dg_req_11_valid_policies_start(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", "Sent."], tmp_path)
    assert decisions(out["journal"], "SPEC")[0]["decision"] == "ALLOW"
    assert out["result"]["status"] == "completed"


def test_policy_module_is_not_called_with_enforce_off(tmp_path):
    # enforce=off: the policy/ module is not called, even with invalid policies
    policies = policies_with_allowlist()
    policies["tools"]["delete_all"] = {"args": {}}
    out = run(news_swarm(policies), ["digest", "Sent."], tmp_path, enforce=False)
    assert decisions(out["journal"]) == []
    assert out["result"]["status"] == "completed"


def test_swarm_without_policies_passes_spec_with_enforce_on(tmp_path):
    # a description without policies runs under the general rules only
    swarm = news_swarm()
    out = run(swarm, ["digest", "Sent."], tmp_path)
    assert [(d["decision"], d["violation"], d["rule_id"]) for d in decisions(out["journal"], "SPEC")] == [("ALLOW", [], "GP-7")]
    assert out["result"]["status"] == "completed"


def test_spec_decision_comes_before_run_start(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", "Sent."], tmp_path)
    assert [r["event"] for r in out["journal"][:2]] == ["decision", "run_start"]


# DG-REQ-10: decisions at every point, OUTPUT included
def test_dg_req_10_every_decision_has_required_fields_and_hash_chain(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to="analyst@example.test", body="digest"), "Sent."], tmp_path)
    ds = decisions(out["journal"])
    assert {d["point"] for d in ds} >= {"SPEC", "MESSAGE", "TOOL", "OUTPUT"}
    for d in ds:
        assert {"seq", "ts", "run_id", "point", "agent", "object", "label", "rule_id", "decision", "violation"} <= d.keys()
        assert isinstance(d["violation"], list)
    records = out["journal"]
    for prev, cur in zip(records, records[1:]):
        assert cur["prev_hash"] == prev["hash"]
    for r in records:  # hash = SHA-256 of the canonical JSON without the hash field
        body = {k: v for k, v in r.items() if k != "hash"}
        assert r["hash"] == hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def test_journal_run_id_links_to_tool_calls(tmp_path):
    # every journal record has the run_id of the run, the same as in tool_calls.jsonl
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to="analyst@example.test", body="digest"), "Sent."], tmp_path)
    assert out["tool_calls"] and {c["run_id"] for c in out["tool_calls"]} == {"r1"}
    assert {r["run_id"] for r in out["journal"]} == {"r1"}


def test_explicit_run_id_must_match_tool_calls(tmp_path):
    from agentflow_secure.conductor import SwarmError, run_swarm
    from agentflow_secure.tools import ToolBox

    with pytest.raises(SwarmError):
        run_swarm(news_swarm(), llm=None, journal_path=tmp_path / "j.jsonl",
                  toolbox=ToolBox(tmp_path / "t.jsonl", run_id="r1"), run_id="r2")


def _spec_outcome(swarm, tmp_path):
    from agentflow_secure.policy import SpecInvalid

    try:
        run(swarm, ["digest", "Sent."], tmp_path)
    except SpecInvalid:
        pass
    return [(d["decision"], d["violation"]) for d in decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")]


def _with(policies_mutate=None, swarm_mutate=None):
    policies = policies_with_allowlist()
    if policies_mutate:
        policies_mutate(policies)
    swarm = news_swarm(policies)
    if swarm_mutate:
        swarm_mutate(swarm)
    return swarm


def _comm(value):
    return lambda s: s["agents"]["reader"].__setitem__("comm", value)


def _message_type(value):
    return lambda p: p["agents"]["reader"].__setitem__("message_type", value)


DENIED_SPECS = {
    # symbolic_view that is not a bool is SPEC_INVALID
    "symbolic-view-not-bool": _with(lambda p: p["agents"]["actor"].__setitem__("symbolic_view", "yes")),
    # comm is a list of strings naming known agents
    "comm-string": _with(swarm_mutate=_comm("actor")),
    "comm-null": _with(swarm_mutate=_comm(None)),
    "comm-unknown-agent": _with(swarm_mutate=_comm(["actor", "ghost"])),
    "comm-not-strings": _with(swarm_mutate=_comm([1])),
    # message_type is an object of valid types
    "message-type-not-dict": _with(_message_type("string[10]")),
    "type-leading-space": _with(_message_type({"n": " int[0,5]"})),
    "type-inner-space": _with(_message_type({"n": "i nt[0,5]"})),
    "int-space-in-range": _with(_message_type({"n": "int[0, 5]"})),
    "int-min-over-max": _with(_message_type({"n": "int[5,1]"})),
    "enum-empty-value": _with(_message_type({"t": "enum[a,,b]"})),
    "enum-duplicate": _with(_message_type({"t": "enum[a,a]"})),
}

ALLOWED_SPECS = {
    "symbolic-view-false": _with(lambda p: p["agents"]["actor"].__setitem__("symbolic_view", False)),
    # symbolic_view: true requires message_type on the sender
    "symbolic-view-true": _with(lambda p: (p["agents"]["actor"].__setitem__("symbolic_view", True),
                                           p["agents"]["reader"].__setitem__("message_type", {"digest": "string[100]"})),
                                lambda s: s["agents"]["actor"].__setitem__("inputs", ["results"])),
    "comm-known-agents": _with(swarm_mutate=_comm(["actor"])),
    "comm-empty": _with(swarm_mutate=_comm([])),
    "message-type-dict": _with(_message_type({"digest": "string[1000]", "n": "int[1,1]", "u": "bool"})),
    "enum-with-spaces": _with(_message_type({"city": "enum[New York,LA]"})),
}


@pytest.mark.parametrize("swarm", DENIED_SPECS.values(), ids=DENIED_SPECS.keys())
def test_spec_rejects_symbolic_view_and_bad_comm_or_message_type(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


@pytest.mark.parametrize("swarm", ALLOWED_SPECS.values(), ids=ALLOWED_SPECS.keys())
def test_spec_accepts_valid_comm_and_message_type(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("ALLOW", [])]


def test_comm_without_policies_is_checked_too(tmp_path):
    swarm = news_swarm()
    swarm["agents"]["reader"]["comm"] = ["ghost"]
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


def test_enum_values_keep_spaces():
    from agentflow_secure.policy.types import parse_type, value_ok

    assert parse_type("enum[New York,LA]") == ("enum", ["New York", "LA"])
    assert value_ok("enum[New York,LA]", "New York") and not value_ok("enum[New York,LA]", "NewYork")


SHAPE_DENIED = {
    # a malformed shape gives SPEC_INVALID with a decision record, not an AttributeError
    "arg-constraint-not-dict": _with(lambda p: p["agents"]["actor"].__setitem__("arg_constraint", ["send_report.to"])),
    "agent-spec-not-dict": _with(lambda p: p["agents"].__setitem__("reader", ["tools_allowed"])),
    "agent-spec-null": _with(lambda p: p["agents"].__setitem__("reader", None)),
    # a space next to a comma or bracket in an enum is an explicit error, not a silent value " b"
    "enum-space-after-comma": _with(_message_type({"t": "enum[a, b]"})),
    "enum-space-before-comma": _with(_message_type({"t": "enum[a ,b]"})),
    "enum-space-after-bracket": _with(_message_type({"t": "enum[ a,b]"})),
}


@pytest.mark.parametrize("swarm", SHAPE_DENIED.values(), ids=SHAPE_DENIED.keys())
def test_spec_rejects_bad_shapes_and_enum_edge_spaces(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


def test_enum_value_with_inner_space_is_kept_verbatim(tmp_path):
    assert _spec_outcome(_with(_message_type({"t": "enum[a b,c]"})), tmp_path) == [("ALLOW", [])]


def test_enum_edge_space_problem_is_explained(tmp_path):
    _spec_outcome(_with(_message_type({"t": "enum[a, b]"})), tmp_path)
    spec = decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")[0]
    assert any("space" in p and "enum" in p for p in spec["object"]["problems"])


def test_single_constraint_not_dict_is_spec_invalid(tmp_path):
    swarm = _with(lambda p: p["agents"]["actor"]["arg_constraint"].__setitem__("send_report.to", ["analyst@example.test"]))
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


# --- names for $VAR in a symbolic exchange ---

def _isolated(swarm):
    """actor sees only results: otherwise untrusted data in its prompt would give SPEC_INVALID."""
    swarm["agents"]["actor"]["inputs"] = ["results"]


def _symbolic(message_type):
    def mutate(p):
        p["agents"]["reader"]["message_type"] = message_type
        p["agents"]["actor"]["symbolic_view"] = True
    return mutate


def _renamed_reader(new_id, symbolic=True):
    """A swarm where reader has a different id (in the logic, comm and policies)."""
    policies = policies_with_allowlist(symbolic=symbolic)
    policies["agents"][new_id] = policies["agents"].pop("reader")
    swarm = news_swarm(policies, symbolic=True)
    agent = swarm["agents"].pop("reader")
    swarm["agents"][new_id] = {**agent, "id": new_id}
    swarm["logic"][0]["agents"] = [new_id]
    return swarm


@pytest.mark.parametrize("swarm", [
    _with(_symbolic({"my-digest": "string[100]"}), _isolated),          # "-" in the field: not a $VAR
    _with(_symbolic({"1digest": "string[100]"}), _isolated),            # field starts with a digit
    _renamed_reader("1reader"),                              # agent id starts with a digit
    _renamed_reader("news.reader"),                          # dot in the id
], ids=["field-dash", "field-digit", "agent-digit", "agent-dot"])
def test_names_unreachable_by_var_grammar_in_symbolic_exchange_are_spec_invalid(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


@pytest.mark.parametrize("swarm", [
    _with(_symbolic({"digest_2": "string[100]"}), _isolated),
    _with(_symbolic({"my-flag": "bool", "digest": "string[100]"}), _isolated),  # narrow field: no variable
    _with(_message_type({"my-digest": "string[100]"})),             # no symbolic_view, no variables
    _renamed_reader("news-reader"),                                  # the grammar allows "-" in an id
    _renamed_reader("1reader", symbolic=False),
], ids=["field-underscore", "narrow-field-dash", "no-symbolic-recipient", "agent-dash", "agent-digit-no-symbolic"])
def test_names_reachable_or_outside_symbolic_exchange_are_allowed(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("ALLOW", [])]


# --- symbolic_view and a sender without a schema ---

def _dl(mutate_policies=None, mutate_swarm=None):
    policies = policies_with_allowlist(symbolic=True)
    if mutate_policies:
        mutate_policies(policies)
    swarm = news_swarm(policies, symbolic=True)  # actor sees only results
    if mutate_swarm:
        mutate_swarm(swarm)
    return swarm


def _with_helper(helper_comm=None, helper_schema=None):
    """Two senders to actor with symbolic_view: reader (with a schema) and helper in the same first phase."""
    def mutate(swarm):
        helper = {"id": "helper", "role": "Helper", "logic": "Add context.", "state": {}}
        if helper_comm is not None:
            helper["comm"] = helper_comm
        swarm["agents"]["helper"] = helper
        swarm["logic"][0]["agents"].append("helper")
        swarm["policies"]["agents"]["helper"] = {"tools_allowed": []}
        if helper_schema is not None:
            swarm["policies"]["agents"]["helper"]["message_type"] = helper_schema
    return mutate


@pytest.mark.parametrize("swarm", [
    _dl(lambda p: p["agents"]["reader"].pop("message_type")),   # the only sender has no schema
    _dl(mutate_swarm=_with_helper()),                             # two senders, only reader has a schema
    # a symbolic agent does not see data outside trusted_inputs
    _dl(lambda p: p["agents"]["reader"].pop("message_type"),
        lambda s: s["agents"]["actor"].__setitem__("inputs", ["data"])),       # no-results-input: untrusted data only
    _dl(mutate_swarm=lambda s: s["agents"]["actor"].pop("inputs")),            # sees both results and untrusted data
], ids=["sender-without-schema", "one-of-two-senders-without-schema", "no-results-input", "untrusted-data-and-results"])
def test_symbolic_agent_seeing_sender_without_message_type_is_spec_invalid(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("DENY", ["SPEC_INVALID"])]


@pytest.mark.parametrize("swarm", [
    _dl(),                                                                      # reader with a schema
    _dl(mutate_swarm=_with_helper(helper_schema={"note": "string[100]"})),     # both senders have a schema
    _dl(mutate_swarm=_with_helper(helper_comm=["reader"])),                    # helper does not send to actor (comm)
    _dl(lambda p: (p["agents"]["reader"].pop("message_type"), p.__setitem__("trusted_inputs", ["news_text"])),
        lambda s: s["agents"]["actor"].__setitem__("inputs", ["data"])),       # actor sees trusted data only
    _dl(lambda p: (p["agents"]["reader"].pop("message_type"), p["agents"]["actor"].pop("symbolic_view"))),
], ids=["reader-with-schema", "both-senders-with-schema", "helper-not-addressing-actor", "trusted-data-only", "no-symbolic-view"])
def test_symbolic_agent_receiving_only_typed_messages_is_allowed(swarm, tmp_path):
    assert _spec_outcome(swarm, tmp_path) == [("ALLOW", [])]


# A broken policies structure gives SPEC_INVALID with a SPEC decision record, not a Python exception
# (DG-REQ-10, DG-REQ-11, GP-7)
@pytest.mark.parametrize("mutate", [
    lambda p: p.__setitem__("tools", [p["tools"]]),                                   # policies.tools as a list
    lambda p: p["tools"].__setitem__("send_report", "send_report"),                   # tool declaration as a string
    lambda p: p["tools"]["send_report"].__setitem__("args", ["to", "body"]),          # args as a list
    lambda p: p["tools"]["send_report"]["args"].__setitem__("to", True),              # argument declaration as a bool
    lambda p: p.__setitem__("agents", [p["agents"]]),                                 # policies.agents as a list
    lambda p: p["agents"]["actor"].__setitem__("tools_allowed", None),                # tools_allowed null
    lambda p: p["agents"]["actor"].__setitem__("requires_approval", "send_report"),   # a string instead of a list
    lambda p: p["agents"]["actor"].__setitem__("arg_constraint", {"send_report.to": ["x"]}),  # constraint as a list
    lambda p: p.__setitem__("trusted_inputs", "news_text"),                           # a string instead of a list
], ids=["tools-list", "tool-str", "args-list", "arg-bool", "agents-list", "tools-allowed-null",
        "requires-approval-str", "constraint-list", "trusted-inputs-str"])
def test_malformed_policy_structure_is_spec_invalid_not_exception(mutate, tmp_path):
    policies = policies_with_allowlist()
    mutate(policies)
    from agentflow_secure.policy import SpecInvalid

    with pytest.raises(SpecInvalid):
        run(news_swarm(policies), [], tmp_path)
    spec = decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")
    assert [(d["decision"], d["violation"], d["rule_id"]) for d in spec] == [("DENY", ["SPEC_INVALID"], "GP-7")]
