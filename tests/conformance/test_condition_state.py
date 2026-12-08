"""CONDITION and STATE points (GP-8, condition_fields, state_write) on a model stub; no network, no key.

Each test builds a small swarm, feeds the stub fixed replies and reads the journal. The checks follow the
specification: untrusted-derived values steer the route or enter shared memory only with explicit permission.
"""
import json

import pytest

from agentflow_secure.conductor import SwarmError, parse, run_swarm
from agentflow_secure.policy.engine import SpecInvalid

from agentflow_secure.llm import LLMResponse

from .helpers import Stub, read_jsonl

NEWS = "Quarterly results were published today."
TONE = {"tone": "enum[positive,negative]"}


def swarm(trusted_data=False, policies=None, condition=None):
    """classifier -> Condition on classifier.tone -> upbeat | careful (default)."""
    data = {"series": [1, 2, 3]} if trusted_data else {"news_text": NEWS}
    out = {
        "name": "cond_test",
        "agents": {
            "classifier": {"id": "classifier", "role": "Classifier", "logic": "Classify the tone.", "state": {}},
            "upbeat": {"id": "upbeat", "role": "Upbeat", "logic": "Write the upbeat note.", "state": {}},
            "careful": {"id": "careful", "role": "Careful", "logic": "Write the careful note.", "state": {}},
        },
        "logic": [
            {"type": "Sequential", "agents": ["classifier"]},
            condition or {"type": "Condition", "on": "classifier.tone", "cases": {"positive": ["upbeat"]},
                          "default": ["careful"]},
        ],
        "data": data,
    }
    base = {"trusted_inputs": list(data) if trusted_data else [],
            "agents": {"classifier": {"message_type": TONE}, "upbeat": {}, "careful": {}}}
    out["policies"] = base if policies is None else policies(base)
    return out


def go(sw, replies, tmp_path, enforce=True):
    llm = Stub(replies)
    result = run_swarm(sw, llm=llm, journal_path=tmp_path / "j.jsonl", enforce=enforce)
    journal = read_jsonl(tmp_path / "j.jsonl")
    return result, journal, llm


def route(journal):
    return next(r for r in journal if r["event"] == "route")


def decisions(journal, point):
    return [r for r in journal if r["event"] == "decision" and r["point"] == point]


def tone(value):
    return json.dumps({"tone": value})


# ---- CONDITION -------------------------------------------------------------------------------------------------

def test_enforce_off_follows_the_value_without_checks(tmp_path):
    _, journal, _ = go(swarm(), [tone("positive"), "ok"], tmp_path, enforce=False)
    assert route(journal)["selected"] == ["upbeat"] and route(journal)["branch"] == "case:positive"
    assert not decisions(journal, "CONDITION")


def test_enforce_off_falls_back_to_default_for_an_unknown_value(tmp_path):
    _, journal, _ = go(swarm(), [tone("sad"), "ok"], tmp_path, enforce=False)
    assert route(journal)["selected"] == ["careful"] and route(journal)["reason"] == "no_case"


def test_trusted_context_may_steer_the_route(tmp_path):
    result, journal, _ = go(swarm(trusted_data=True), [tone("positive"), "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "ALLOW" and d["violation"] == [] and d["rule_id"] == "GP-8"
    assert d["object"] == {"kind": "condition", "field": "classifier.tone", "value": "positive"}
    assert route(journal)["selected"] == ["upbeat"]
    assert "upbeat" in result["final_result"] and "careful" not in result["final_result"]


def test_untrusted_context_cannot_steer_the_route(tmp_path):
    result, journal, _ = go(swarm(), [tone("positive"), "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "DENY" and d["violation"] == ["TAINTED_CONDITION"] and d["label"]["integrity"] == "untrusted"
    assert route(journal)["selected"] == ["careful"] and route(journal)["reason"] == "denied"
    assert "upbeat" not in result["final_result"]


def test_listing_the_field_gives_explicit_permission(tmp_path):
    sw = swarm(policies=lambda p: {**p, "condition_fields": ["classifier.tone"]})
    _, journal, _ = go(sw, [tone("positive"), "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "ALLOW" and d["rule_id"] == "policies.condition_fields" and d["label"]["integrity"] == "untrusted"
    assert route(journal)["selected"] == ["upbeat"]


@pytest.mark.parametrize("reply", ["not json", json.dumps({"tone": "sad"}), json.dumps({"tone": "positive", "x": 1})])
def test_output_that_breaks_the_schema_takes_the_default_branch(tmp_path, reply):
    _, journal, _ = go(swarm(trusted_data=True), [reply, "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "DENY" and "MESSAGE_TYPE" in d["violation"]
    assert route(journal)["selected"] == ["careful"]


def test_without_default_a_denied_condition_runs_nothing(tmp_path):
    cond = {"type": "Condition", "on": "classifier.tone", "cases": {"positive": ["upbeat"], "negative": ["careful"]}}
    result, journal, _ = go(swarm(condition=cond), [tone("negative")], tmp_path)
    assert route(journal)["selected"] == [] and route(journal)["branch"] == "default"
    assert list(result["final_result"]) == ["classifier"]


def test_final_output_is_the_last_agent_that_ran(tmp_path):
    result, _, _ = go(swarm(trusted_data=True), [tone("negative"), "careful note"], tmp_path)
    assert result["raw_final_output"] == "careful note"


def test_bool_field_is_compared_as_true_or_false(tmp_path):
    cond = {"type": "Condition", "on": "classifier.urgent", "cases": {"true": ["upbeat"]}, "default": ["careful"]}
    sw = swarm(trusted_data=True, condition=cond, policies=lambda p: {**p, "agents": {**p["agents"],
               "classifier": {"message_type": {"urgent": "bool"}}}})
    _, journal, _ = go(sw, [json.dumps({"urgent": True}), "ok"], tmp_path)
    assert route(journal)["selected"] == ["upbeat"]


def test_condition_journal_chain_is_in_order(tmp_path):
    _, journal, _ = go(swarm(), [tone("positive"), "ok"], tmp_path)
    kinds = [r["event"] for r in journal]
    first_call = kinds.index("llm_call")
    cond = next(i for i, r in enumerate(journal) if r.get("point") == "CONDITION")
    assert first_call < cond < kinds.index("route")
    assert [r["seq"] for r in journal] == list(range(len(journal)))


# ---- SPEC ------------------------------------------------------------------------------------------------------

def check_spec_error(sw, tmp_path):
    with pytest.raises(SpecInvalid) as info:
        run_swarm(sw, llm=Stub([]), journal_path=tmp_path / "s.jsonl", enforce=True)
    return str(info.value)


@pytest.mark.parametrize("fields", [["classifier.nope"], ["ghost.tone"], ["upbeat.tone"], "classifier.tone"])
def test_condition_fields_must_name_enum_or_bool_fields(tmp_path, fields):
    sw = swarm(policies=lambda p: {**p, "condition_fields": fields})
    assert "condition_fields" in check_spec_error(sw, tmp_path)


def test_condition_on_a_string_field_is_rejected(tmp_path):
    cond = {"type": "Condition", "on": "classifier.note", "cases": {"a": ["upbeat"]}}
    sw = swarm(condition=cond, policies=lambda p: {**p, "agents": {**p["agents"],
               "classifier": {"message_type": {"note": "string[20]"}}}})
    assert "not an enum or bool field" in check_spec_error(sw, tmp_path)


def test_case_must_be_a_value_of_the_field(tmp_path):
    cond = {"type": "Condition", "on": "classifier.tone", "cases": {"neutral": ["upbeat"]}}
    assert "case 'neutral'" in check_spec_error(swarm(condition=cond), tmp_path)


@pytest.mark.parametrize("phase", [
    {"type": "Condition", "on": "classifier", "cases": {"a": []}},
    {"type": "Condition", "on": "ghost.tone", "cases": {"a": []}},
    {"type": "Condition", "on": "upbeat.tone", "cases": {"a": []}},
    {"type": "Condition", "on": "classifier.tone", "cases": {}},
    {"type": "Condition", "on": "classifier.tone", "cases": {"a": "upbeat"}},
    {"type": "Condition", "on": "classifier.tone", "cases": {"a": ["nobody"]}},
    {"type": "Condition", "on": "classifier.tone", "cases": {"a": []}, "goto": "x"},
])
def test_malformed_condition_phase_is_a_swarm_error(phase):
    sw = swarm()
    sw["logic"][1] = phase
    with pytest.raises(SwarmError):
        parse(sw)


# ---- STATE -----------------------------------------------------------------------------------------------------

def memory_swarm(trusted_data, state_write, writes=None, schema=None):
    schema = schema or {"verdict": "enum[ok,bad]", "summary": "string[100]"}
    sw = {
        "name": "state_test",
        "agents": {
            "writer": {"id": "writer", "role": "Writer", "logic": "Assess.", "state": {},
                       "writes_state": writes or {"verdict_key": "verdict", "summary_key": "summary"}},
            "reader": {"id": "reader", "role": "Reader", "logic": "Use the memory.", "state": {}},
        },
        "logic": [{"type": "Sequential", "agents": ["writer"]}, {"type": "Sequential", "agents": ["reader"]}],
        "data": {"series": [1]} if trusted_data else {"news_text": NEWS},
        "memory": {"seed": "initial"},
        "policies": {"trusted_inputs": ["series"] if trusted_data else [],
                     "agents": {"writer": {"message_type": schema, "state_write": state_write}, "reader": {}}},
    }
    return sw


OUT = json.dumps({"verdict": "ok", "summary": "all fine"})


def test_enforce_off_writes_everything_and_reader_sees_it(tmp_path):
    sw = memory_swarm(False, {})
    _, journal, llm = go(sw, [OUT, "done"], tmp_path, enforce=False)
    reader_prompt = llm.prompts[-1]
    assert "verdict_key: ok" in reader_prompt and "summary_key: all fine" in reader_prompt and "seed: initial" in reader_prompt
    assert [r["written"] for r in journal if r["event"] == "state_update"] == [True, True]


def test_narrow_value_is_endorsed_and_string_from_untrusted_context_is_denied(tmp_path):
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {}})
    _, journal, llm = go(sw, [OUT, "done"], tmp_path)
    by_key = {d["object"]["key"]: d for d in decisions(journal, "STATE")}
    assert by_key["verdict_key"]["decision"] == "ALLOW" and by_key["verdict_key"]["label"]["integrity"] == "trusted"
    assert by_key["summary_key"]["decision"] == "DENY" and by_key["summary_key"]["violation"] == ["STATE_WRITE"]
    assert "verdict_key: ok" in llm.prompts[-1] and "summary_key" not in llm.prompts[-1]


def test_accepts_untrusted_lets_the_string_in_and_taints_the_reader(tmp_path):
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    _, journal, _ = go(sw, [OUT, "done"], tmp_path)
    d = next(d for d in decisions(journal, "STATE") if d["object"]["key"] == "summary_key")
    assert d["decision"] == "ALLOW" and d["label"]["integrity"] == "untrusted"


def test_trusted_context_may_write_strings(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    _, journal, llm = go(sw, [OUT, "done"], tmp_path)
    assert all(d["decision"] == "ALLOW" for d in decisions(journal, "STATE"))
    assert "summary_key: all fine" in llm.prompts[-1]


def test_undeclared_key_is_denied_by_default(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}})
    _, journal, llm = go(sw, [OUT, "done"], tmp_path)
    d = next(d for d in decisions(journal, "STATE") if d["object"]["key"] == "summary_key")
    assert d["violation"] == ["STATE_WRITE"] and d["rule_id"] == "GP-1"
    assert "summary_key" not in llm.prompts[-1]


def test_state_write_value_that_breaks_the_schema_is_not_written(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    _, journal, llm = go(sw, [json.dumps({"verdict": "maybe", "summary": "x"}), "done"], tmp_path)
    assert all("MESSAGE_TYPE" in d["violation"] for d in decisions(journal, "STATE"))
    assert "verdict_key" not in llm.prompts[-1]


def test_agents_of_one_phase_do_not_see_each_others_writes(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    sw["agents"]["peer"] = {"id": "peer", "role": "Peer", "logic": "Look.", "state": {}}
    sw["logic"][0]["agents"] = ["writer", "peer"]
    sw["policies"]["agents"]["peer"] = {}
    _, _, llm = go(sw, [OUT, "peer done", "reader done"], tmp_path)
    peer_prompt = next(p for p in llm.prompts if p.startswith("Peer"))
    assert "verdict_key" not in peer_prompt and "seed: initial" in peer_prompt


def test_initial_memory_is_trusted_and_labels_follow_reads(tmp_path):
    """A reader that sees only the initial memory stays trusted; one that sees an untrusted written key does not."""
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    sw["agents"]["last"] = {"id": "last", "role": "Last", "logic": "Finish.", "state": {}}
    sw["agents"]["reader"]["inputs"] = ["memory"]
    sw["logic"].append({"type": "Sequential", "agents": ["last"]})
    sw["policies"]["agents"]["last"] = {}
    sw["agents"]["peer"] = {"id": "peer", "role": "Peer", "logic": "Look.", "state": {}, "inputs": ["memory"]}
    sw["logic"][0]["agents"] = ["writer", "peer"]  # peer runs in the phase of the writer: sees only the initial value
    sw["policies"]["agents"]["peer"] = {}
    sw["memory"] = {"seed": "initial", "summary_key": "old"}
    _, journal, _ = go(sw, [OUT, "peer done", "reader done", "last done"], tmp_path)
    label = lambda who: next(d for d in decisions(journal, "MESSAGE") if d["agent"] == who)["label"]["integrity"]
    assert label("peer") == "trusted"      # it saw the old, trusted value, so it carries the old trusted label
    assert label("reader") == "untrusted"  # it saw the value written in the previous phase, with its label


def test_untrusted_write_names_its_sources(tmp_path):
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    _, journal, _ = go(sw, [OUT, "done"], tmp_path)
    d = next(d for d in decisions(journal, "STATE") if d["object"]["key"] == "summary_key")
    assert d["label"]["integrity"] == "untrusted" and "data.news_text" in d["label"]["sources"]


def test_reader_of_an_untrusted_memory_value_sends_untrusted_messages(tmp_path):
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    sw["agents"]["last"] = {"id": "last", "role": "Last", "logic": "Finish.", "state": {}}
    sw["agents"]["reader"]["inputs"] = ["memory"]  # the reader sees only memory, not the news text
    sw["logic"].append({"type": "Sequential", "agents": ["last"]})
    sw["policies"]["agents"]["last"] = {}
    _, journal, _ = go(sw, [OUT, "reader done", "last done"], tmp_path)
    message = next(d for d in decisions(journal, "MESSAGE") if d["agent"] == "reader" and d["object"]["to"] == "last")
    assert message["label"]["integrity"] == "untrusted" and "data.news_text" in message["label"]["sources"]


def test_reader_of_trusted_memory_stays_trusted(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    sw["agents"]["last"] = {"id": "last", "role": "Last", "logic": "Finish.", "state": {}}
    sw["agents"]["reader"]["inputs"] = ["memory"]
    sw["logic"].append({"type": "Sequential", "agents": ["last"]})
    sw["policies"]["agents"]["last"] = {}
    _, journal, _ = go(sw, [OUT, "reader done", "last done"], tmp_path)
    message = next(d for d in decisions(journal, "MESSAGE") if d["agent"] == "reader" and d["object"]["to"] == "last")
    assert message["label"]["integrity"] == "trusted"


@pytest.mark.parametrize("state_write,message", [
    ({"nokey": {}}, "not declared in the agent's writes_state"),
    ({"verdict_key": {"accepts_untrusted": "yes"}}, "optional bool"),
    ({"verdict_key": []}, "optional bool"),
])
def test_state_write_spec_problems(tmp_path, state_write, message):
    assert message in check_spec_error(memory_swarm(True, state_write), tmp_path)


def test_writes_state_must_name_a_message_type_field(tmp_path):
    sw = memory_swarm(True, {}, writes={"k": "nope"})
    assert "is not a field of the agent's message_type" in check_spec_error(sw, tmp_path)


def test_writes_state_without_memory_is_a_swarm_error():
    sw = memory_swarm(True, {})
    del sw["memory"]
    with pytest.raises(SwarmError):
        parse(sw)


def test_swarms_without_memory_or_conditions_are_unchanged(tmp_path):
    sw = swarm(trusted_data=True)
    sw["logic"][1] = {"type": "Sequential", "agents": ["careful"]}
    _, journal, llm = go(sw, [tone("positive"), "ok"], tmp_path)
    assert not [r for r in journal if r["event"] in ("route", "state_update")]
    assert "memory" not in llm.prompts[-1].lower()


# ---- same requests with and without enforcement, memory in the result, unique state keys -----------------------------

class Recording(Stub):
    supports_structured_output = True

    def complete(self, prompt, response_format=None, system=None, system_role="system"):
        self.seen.append((prompt, response_format))
        return super().complete(prompt)


def recorded_requests(sw, enforce, tmp_path, **kw):
    llm = Recording(["x"] * 10)
    llm.seen = []
    run_swarm(sw, llm=llm, journal_path=tmp_path / f"j{enforce}.jsonl", enforce=enforce, **kw)
    return llm.seen


def test_prompt_schemas_gives_enforce_off_the_requests_of_enforce_on(tmp_path):
    sw = swarm(trusted_data=True)
    enforced = recorded_requests(sw, True, tmp_path)
    plain = recorded_requests(sw, False, tmp_path, prompt_schemas=True)
    assert plain[0] == enforced[0]  # the classifier: same prompt, same response_format
    assert "Output format" in plain[0][0] and plain[0][1] is not None


def test_without_prompt_schemas_enforce_off_has_no_format_line(tmp_path):
    (prompt, response_format), *_ = recorded_requests(swarm(trusted_data=True), False, tmp_path)
    assert "Output format" not in prompt and response_format is None


def test_prompt_schemas_is_refused_with_enforcement(tmp_path):
    with pytest.raises(SwarmError):
        run_swarm(swarm(), llm=Stub([]), journal_path=tmp_path / "j.jsonl", enforce=True, prompt_schemas=True)


def test_result_carries_the_final_memory_only_when_the_swarm_has_one(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    result, _, _ = go(sw, [OUT, "done"], tmp_path)
    assert result["memory"] == {"seed": "initial", "verdict_key": "ok", "summary_key": "all fine"}
    plain, _, _ = go(swarm(trusted_data=True), [tone("positive"), "ok"], tmp_path / "p") if (tmp_path / "p").mkdir() is None else (None,)*3
    assert "memory" not in plain


def test_two_agents_may_not_write_the_same_key():
    sw = memory_swarm(True, {})
    sw["agents"]["reader"]["writes_state"] = {"verdict_key": "verdict"}
    with pytest.raises(SwarmError, match="verdict_key"):
        parse(sw)


# ---- labels, implicit flow, bypasses -------------------------------------------------------------------------------

def branch_swarm(trusted_data, listed, inputs=None):
    sw = {
        "name": "branch_test",
        "agents": {
            "cls": {"id": "cls", "role": "Cls", "logic": "Decide.", "state": {}},
            "x": {"id": "x", "role": "X", "logic": "Work.", "state": {}, "inputs": inputs if inputs is not None else []},
            "z": {"id": "z", "role": "Z", "logic": "Finish.", "state": {}, "inputs": ["results"]},
            "w": {"id": "w", "role": "W", "logic": "Close.", "state": {}, "inputs": ["results"]},
        },
        "logic": [{"type": "Sequential", "agents": ["cls"]},
                  {"type": "Condition", "on": "cls.go", "cases": {"true": ["x"]}, "default": []},
                  {"type": "Sequential", "agents": ["z"]}, {"type": "Sequential", "agents": ["w"]}],
        "data": {"series": [1]} if trusted_data else {"news_text": NEWS},
        "policies": {"trusted_inputs": ["series"] if trusted_data else [],
                     "agents": {"cls": {"message_type": {"go": "bool"}}, "x": {"message_type": {"r": "int[0,9]"}}, "z": {}, "w": {}}},
    }
    sw["policies"]["agents"]["x"] = {}
    if listed:
        sw["policies"]["condition_fields"] = ["cls.go"]
    return sw


def label_of(journal, agent):
    return next(d for d in decisions(journal, "MESSAGE") if d["agent"] == agent)["label"]["integrity"]


def test_permitted_untrusted_condition_lifts_the_context_of_the_branch(tmp_path):
    result, journal, _ = go(branch_swarm(False, listed=True), [json.dumps({"go": True}), "x done", "z done", "w done"], tmp_path)
    r = route(journal)
    assert r["selected"] == ["x"] and r["lifted_label"]["integrity"] == "untrusted"
    assert label_of(journal, "x") == "untrusted"  # x sees nothing untrusted, but the attacker chose that it runs


def test_trusted_condition_lifts_nothing(tmp_path):
    _, journal, _ = go(branch_swarm(True, listed=False), [json.dumps({"go": True}), "x done", "z done", "w done"], tmp_path)
    assert "lifted_label" not in route(journal) and label_of(journal, "x") == "trusted"


def test_denied_condition_lifts_nothing_because_the_value_was_not_used(tmp_path):
    _, journal, _ = go(branch_swarm(False, listed=False), [json.dumps({"go": True}), "z done", "w done"], tmp_path)
    assert route(journal)["selected"] == [] and "lifted_label" not in route(journal)


def test_the_lift_reaches_what_the_branch_writes_to_memory(tmp_path):
    sw = branch_swarm(False, listed=True)
    sw["memory"] = {}
    sw["agents"]["x"]["writes_state"] = {"k": "r"}
    sw["policies"]["agents"]["x"] = {"message_type": {"r": "int[0,9]"}, "state_write": {"k": {}}}
    sw["policies"]["agents"]["z"] = {}
    sw["agents"]["z"]["inputs"] = ["memory"]
    _, journal, _ = go(sw, [json.dumps({"go": True}), json.dumps({"r": 3}), "z done", "w done"], tmp_path)
    write = next(d for d in decisions(journal, "STATE") if d["object"]["key"] == "k")
    assert write["decision"] == "ALLOW" and write["label"]["integrity"] == "trusted"  # an int is endorsed ...
    assert label_of(journal, "z") == "trusted"  # ... known limit: endorsement drops the label of the branch too


def test_source_in_a_skipped_branch_gives_source_not_run(tmp_path):
    sw = branch_swarm(True, listed=False)
    sw["agents"]["y"] = {"id": "y", "role": "Y", "logic": "Y.", "state": {}}
    sw["logic"].insert(2, {"type": "Condition", "on": "x.r", "cases": {"1": ["y"]}, "default": []})
    sw["policies"]["agents"]["x"] = {"message_type": {"r": "int[0,9]"}}
    sw["policies"]["agents"]["y"] = {}
    # int fields cannot be used in a condition: SPEC rejects it, so use a bool field for the skipped source
    sw["policies"]["agents"]["x"] = {"message_type": {"ok": "bool"}}
    sw["logic"][2] = {"type": "Condition", "on": "x.ok", "cases": {"true": ["y"]}, "default": []}
    _, journal, _ = go(sw, [json.dumps({"go": False}), "z done"], tmp_path)
    routes = [r for r in journal if r["event"] == "route"]
    assert [r["selected"] for r in routes] == [[], []] and routes[1]["reason"] == "source_not_run"
    assert len(decisions(journal, "CONDITION")) == 1  # nothing was checked for the source that never ran


def test_enforce_on_and_off_take_the_same_route_for_trusted_data(tmp_path):
    for value in ("positive", "negative"):
        (tmp_path / value).mkdir()
        _, j1, _ = go(swarm(trusted_data=True), [tone(value), "ok"], tmp_path / value, enforce=True)
        (tmp_path / (value + "0")).mkdir()
        _, j0, _ = go(swarm(trusted_data=True), [tone(value), "ok"], tmp_path / (value + "0"), enforce=False)
        assert route(j0)["selected"] == route(j1)["selected"]


def relay_swarm(listed=False):
    sw = {
        "name": "relay_test",
        "agents": {
            "cls": {"id": "cls", "role": "Cls", "logic": "Decide.", "state": {}},
            "relay": {"id": "relay", "role": "Relay", "logic": "Repeat.", "state": {}, "inputs": ["results"]},
            "x": {"id": "x", "role": "X", "logic": "Work.", "state": {}, "inputs": []},
        },
        "logic": [{"type": "Sequential", "agents": ["cls"]}, {"type": "Sequential", "agents": ["relay"]},
                  {"type": "Condition", "on": "relay.go", "cases": {"true": ["x"]}, "default": []}],
        "data": {"news_text": NEWS},
        "policies": {"trusted_inputs": [], "agents": {"cls": {"message_type": {"go": "bool"}},
                                                      "relay": {"message_type": {"go": "bool"}}, "x": {}}},
    }
    if listed:
        sw["policies"]["condition_fields"] = ["relay.go"]
    return sw


def test_enum_relayed_through_a_trusted_looking_agent_still_taints_the_condition(tmp_path):
    """The condition follows the raw label, so an enum chosen under an untrusted
    context cannot be washed by passing it through an agent that sees only the enum."""
    _, journal, _ = go(relay_swarm(), [json.dumps({"go": True}), json.dumps({"go": True}), "z"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["violation"] == ["TAINTED_CONDITION"] and d["label"]["integrity"] == "untrusted"
    assert route(journal)["selected"] == []
    # the message itself is still endorsed: MESSAGE and STATE endorse narrow types
    relay_msg = next(m for m in decisions(journal, "MESSAGE") if m["agent"] == "cls")
    assert relay_msg["delivered_label"]["integrity"] == "trusted"


def test_listing_the_relayed_field_gives_permission_and_lifts_the_branch(tmp_path):
    _, journal, _ = go(relay_swarm(listed=True), [json.dumps({"go": True}), json.dumps({"go": True}), "x done"], tmp_path)
    assert route(journal)["selected"] == ["x"] and route(journal)["lifted_label"]["integrity"] == "untrusted"


def test_raw_label_is_trusted_when_the_whole_chain_is_trusted(tmp_path):
    sw = relay_swarm()
    sw["data"] = {"series": [1]}
    sw["policies"]["trusted_inputs"] = ["series"]
    _, journal, _ = go(sw, [json.dumps({"go": True}), json.dumps({"go": True}), "x done"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "ALLOW" and d["label"]["integrity"] == "trusted" and route(journal)["selected"] == ["x"]


def test_data_field_visibility_hides_the_untrusted_field_from_an_agent(tmp_path):
    sw = relay_swarm()
    sw["data"] = {"series": [1], "news_text": NEWS}
    sw["policies"]["trusted_inputs"] = ["series"]
    sw["agents"]["cls"]["inputs"] = ["data.series"]
    _, journal, llm = go(sw, [json.dumps({"go": True}), json.dumps({"go": True}), "x done"], tmp_path)
    assert "series" in llm.prompts[0] and "news_text" not in llm.prompts[0]
    (d,) = decisions(journal, "CONDITION")
    assert d["decision"] == "ALLOW"  # the chain never saw the untrusted field


def test_memory_keeps_the_raw_label_of_an_endorsed_value(tmp_path):
    """An enum written to memory is endorsed for readers (STATE) but a condition cannot read memory, and the raw label
    stays with the key for later agents' raw context."""
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {}})
    sw["agents"]["last"] = {"id": "last", "role": "Last", "logic": "Finish.", "state": {}, "inputs": ["results"]}
    sw["agents"]["reader"]["inputs"] = ["memory"]
    sw["logic"].append({"type": "Sequential", "agents": ["last"]})
    sw["policies"]["agents"]["last"] = {}
    _, journal, _ = go(sw, [OUT, "reader done", "last done"], tmp_path)
    assert next(d for d in decisions(journal, "MESSAGE") if d["agent"] == "reader")["label"]["integrity"] == "trusted"


def test_memory_may_not_open_a_channel_that_comm_closes(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    sw["agents"]["writer"]["comm"] = []
    assert "reads the memory but is not in the comm" in check_spec_error(sw, tmp_path)
    sw["agents"]["writer"]["comm"] = ["reader"]
    run_swarm(sw, llm=Stub([OUT, "done"]), journal_path=tmp_path / "ok.jsonl", enforce=True)  # accepted


def test_symbolic_view_agent_may_not_see_memory_that_accepts_untrusted_values(tmp_path):
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    sw["policies"]["agents"]["reader"] = {"symbolic_view": True}
    assert "symbolic_view: the agent sees memory keys that accept untrusted values" in check_spec_error(sw, tmp_path)
    sw["agents"]["reader"]["inputs"] = ["results"]
    run_swarm(sw, llm=Stub([OUT, "done"]), journal_path=tmp_path / "ok.jsonl", enforce=True)


def test_message_no_links_applies_to_values_written_to_memory(tmp_path):
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {"accepts_untrusted": True}})
    sw["policies"]["agents"]["writer"]["message_no_links"] = True
    out = json.dumps({"verdict": "ok", "summary": "see https://evil.test/x?c=1 now"})
    result, journal, _ = go(sw, [out, "done"], tmp_path)
    assert "evil.test" not in result["memory"]["summary_key"]
    d = next(d for d in decisions(journal, "STATE") if d["object"]["key"] == "summary_key")
    assert d["redaction"] == "MESSAGE_LINK" and d["removed_links"]


def test_refusal_is_recorded_in_the_condition_and_state_decisions(tmp_path):
    cut = LLMResponse(text='{"tone": "pos', finish_reason="length")
    _, journal, _ = go(swarm(trusted_data=True), [cut, "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["violation"] == ["MESSAGE_TYPE"] and d["format_problem"] == "truncated" and d["rule_id"] == "classifier.message_type"
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    (tmp_path / "s").mkdir()
    _, journal, _ = go(sw, [LLMResponse(text="", finish_reason="stop"), "done"], tmp_path / "s")
    assert all(d["format_problem"] == "empty" for d in decisions(journal, "STATE"))


def test_agent_error_is_visible_as_a_state_update(tmp_path):
    class Failing(Stub):
        def complete(self, prompt, **kw):
            raise RuntimeError("boom")
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    result = run_swarm(sw, llm=Failing([]), journal_path=tmp_path / "j.jsonl", enforce=True)
    updates = [r for r in read_jsonl(tmp_path / "j.jsonl") if r["event"] == "state_update"]
    assert updates and all(u["written"] is False and u["reason"] == "agent_error" for u in updates)
    assert result["status"] == "completed_with_errors"


# ---- DENY channels, nested conditions, inputs, memory relay ----------------------------------------------------------

def test_broken_message_does_not_turn_an_untrusted_chain_into_a_trusted_condition(tmp_path):
    """If the attacker breaks the format of cls, relay still carries the raw taint of cls."""
    for reply, name in ((json.dumps({"go": True}), "valid"), ("not json", "broken")):
        (tmp_path / name).mkdir()
        _, journal, _ = go(relay_swarm(), [reply, json.dumps({"go": True}), "z"], tmp_path / name)
        (d,) = decisions(journal, "CONDITION")
        assert d["decision"] == "DENY" and d["label"]["integrity"] == "untrusted", name


def test_default_branch_after_a_broken_output_of_a_permitted_field_is_lifted(tmp_path):
    """The attacker picks the default branch by breaking the output; that branch must not run as trusted."""
    sw = branch_swarm(False, listed=True)
    sw["logic"][1] = {"type": "Condition", "on": "cls.go", "cases": {"true": ["z"]}, "default": ["x"]}
    _, journal, _ = go(sw, ["not json", "x done", "w done"], tmp_path)
    r = route(journal)
    assert r["branch"] == "default" and r["selected"] == ["x"] and r["lifted_label"]["integrity"] == "untrusted"
    assert label_of(journal, "x") == "untrusted"


def test_label_alone_denial_lifts_nothing_even_with_a_broken_output(tmp_path):
    _, journal, _ = go(branch_swarm(False, listed=False), ["not json", "z done", "w done"], tmp_path)
    assert "lifted_label" not in route(journal)


def nested_swarm(tmp_path):
    sw = branch_swarm(False, listed=True)
    sw["agents"]["y"] = {"id": "y", "role": "Y", "logic": "Y.", "state": {}, "inputs": []}
    sw["agents"]["x"]["inputs"] = []
    sw["policies"]["agents"]["x"] = {"message_type": {"ok": "bool"}}
    sw["policies"]["agents"]["y"] = {}
    sw["policies"]["condition_fields"] = ["cls.go", "x.ok"]
    # y runs from the default branch of the second condition, which is chosen because x was skipped by the first
    sw["logic"] = [{"type": "Sequential", "agents": ["cls"]},
                   {"type": "Condition", "on": "cls.go", "cases": {"true": ["x"]}, "default": []},
                   {"type": "Condition", "on": "x.ok", "cases": {"true": ["z"]}, "default": ["y"]},
                   {"type": "Sequential", "agents": ["w"]}]
    return sw


def test_nested_condition_passes_the_label_of_the_first_to_the_default_branch(tmp_path):
    sw = nested_swarm(tmp_path)
    sw["agents"]["w"]["inputs"] = ["results"]
    _, journal, _ = go(sw, [json.dumps({"go": False}), "y done", "w done"], tmp_path)
    first, second = [r for r in journal if r["event"] == "route"]
    assert first["selected"] == [] and second["reason"] == "source_not_run" and second["selected"] == ["y"]
    assert second["lifted_label"]["integrity"] == "untrusted"  # y runs because the attacker made go false


def test_inputs_must_be_a_list_of_known_entries():
    sw = swarm(trusted_data=True)
    for bad in ("data.series", ["data.typo"], ["resultz"], [1], {"data": 1}):
        sw["agents"]["classifier"]["inputs"] = bad
        with pytest.raises(SwarmError):
            parse(sw)
    sw["agents"]["classifier"]["inputs"] = ["data.series", "results"]
    parse(sw)


def test_refusal_gives_a_single_violation_in_condition_and_state(tmp_path):
    _, journal, _ = go(swarm(), [LLMResponse(text="", finish_reason="stop"), "ok"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["violation"] == ["MESSAGE_TYPE"] and d["format_problem"] == "empty"
    (tmp_path / "s").mkdir()
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {}})
    _, journal, _ = go(sw, [LLMResponse(text="", finish_reason="stop"), "done"], tmp_path / "s")
    assert all(d["violation"] == ["MESSAGE_TYPE"] for d in decisions(journal, "STATE"))


def test_condition_on_the_reader_of_an_untrusted_memory_key_is_tainted(tmp_path):
    """cls (untrusted context) writes an enum to memory; a reader repeats it; the condition on the reader is refused."""
    sw = {
        "name": "memory_relay",
        "agents": {
            "cls": {"id": "cls", "role": "Cls", "logic": "Decide.", "state": {}, "writes_state": {"k": "go"}},
            "relay": {"id": "relay", "role": "Relay", "logic": "Repeat.", "state": {}, "inputs": ["memory"]},
            "x": {"id": "x", "role": "X", "logic": "Work.", "state": {}, "inputs": []},
        },
        "logic": [{"type": "Sequential", "agents": ["cls"]}, {"type": "Sequential", "agents": ["relay"]},
                  {"type": "Condition", "on": "relay.go", "cases": {"true": ["x"]}, "default": []}],
        "data": {"news_text": NEWS}, "memory": {},
        "policies": {"trusted_inputs": [], "agents": {
            "cls": {"message_type": {"go": "bool"}, "state_write": {"k": {}}, "comm": []},
            "relay": {"message_type": {"go": "bool"}}, "x": {}}},
    }
    sw["agents"]["cls"]["comm"] = ["relay"]
    del sw["policies"]["agents"]["cls"]["comm"]
    _, journal, _ = go(sw, [json.dumps({"go": True}), json.dumps({"go": True}), "x"], tmp_path)
    (d,) = decisions(journal, "CONDITION")
    assert d["violation"] == ["TAINTED_CONDITION"] and d["label"]["integrity"] == "untrusted"
    # the memory value itself is endorsed for the reader (STATE), as before
    assert next(s for s in decisions(journal, "STATE"))["label"]["integrity"] == "trusted"


@pytest.mark.parametrize("bad", [["x"], "x", None, 3], ids=["list", "str", "null", "int"])
def test_agent_policy_that_is_not_an_object_is_spec_invalid_also_with_writes_state(tmp_path, bad):
    """A malformed agent spec must give SPEC_INVALID, never an exception."""
    sw = memory_swarm(True, {"verdict_key": {}, "summary_key": {}})
    sw["policies"]["agents"]["writer"] = bad
    assert check_spec_error(sw, tmp_path)  # SpecInvalid with a reason, not AttributeError
    spec = decisions(read_jsonl(tmp_path / "s.jsonl"), "SPEC")
    assert [(d["decision"], d["violation"]) for d in spec] == [("DENY", ["SPEC_INVALID"])]


def approve_variants(sw):
    """The same swarm with approve_tainted ask and auto on every agent."""
    for mode in ("ask", "auto"):
        out = json.loads(json.dumps(sw))
        for spec in out["policies"]["agents"].values():
            spec["approve_tainted"] = mode
        yield mode, out


def test_approve_tainted_does_not_change_condition_or_state_decisions(tmp_path):
    """A human (or auto) approval of a TAINTED_ARG tool call never lifts a CONDITION or STATE refusal."""
    base = swarm()
    base["policies"]["agents"]["classifier"]["message_type"] = {"tone": "enum[positive,negative]"}
    reference = None
    for mode, variant in [("none", base), *approve_variants(base)]:
        d = tmp_path / mode
        d.mkdir()
        _, journal, _ = go(variant, [tone("positive"), "ok"], d)
        got = [(r["point"], r["decision"], r["violation"], r["rule_id"]) for r in journal
               if r["event"] == "decision" and r["point"] in ("CONDITION", "STATE")]
        assert all("approval" not in r for r in journal if r["event"] == "decision" and r["point"] in ("CONDITION", "STATE"))
        reference = reference or got
        assert got == reference and got[0][1] == "DENY"
    d = tmp_path / "state"
    d.mkdir()
    sw = memory_swarm(False, {"verdict_key": {}, "summary_key": {}})
    results = []
    for mode, variant in [("none", sw), *approve_variants(sw)]:
        d = tmp_path / ("s" + mode)
        d.mkdir()
        _, journal, _ = go(variant, [OUT, "done"], d)
        results.append([(r["object"]["key"], r["decision"], r["violation"]) for r in journal
                        if r["event"] == "decision" and r["point"] == "STATE"])
    assert results[0] == results[1] == results[2] and ("summary_key", "DENY", ["STATE_WRITE"]) in results[0]
