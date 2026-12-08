"""The MESSAGE point: comm (SEND_NOT_ALLOWED), message_type (MESSAGE_TYPE, DG-REQ-05), the message label."""
import json

import pytest

from .helpers import NEWS, policies_with_allowlist, call, decisions, news_swarm, run

ANALYST = "analyst@example.test"


def message_decisions(out):
    return [(d["object"]["from"], d["object"]["to"], d["decision"], d["violation"], d["rule_id"])
            for d in decisions(out["journal"], "MESSAGE")]


def actor_prompt(out):
    return out["llm"].prompts[1]


def typed_swarm(message_type):
    policies = policies_with_allowlist()
    policies["agents"]["reader"]["message_type"] = message_type
    return news_swarm(policies)


def test_message_to_addressee_in_comm_is_allowed(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest text", "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "ALLOW", [], "reader.comm")]
    assert "reader: digest text" in actor_prompt(out)


def test_message_to_addressee_outside_comm_is_denied_and_not_delivered(tmp_path):
    swarm = news_swarm(policies_with_allowlist())
    swarm["agents"]["reader"]["comm"] = []
    out = run(swarm, ["digest text", "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "DENY", ["SEND_NOT_ALLOWED"], "reader.comm")]
    # the recipient gets the trusted marker {violation, rule_id} instead of the message
    assert actor_prompt(out).endswith('reader: {"violation": ["SEND_NOT_ALLOWED"], "rule_id": "reader.comm"}')
    assert "digest text" not in actor_prompt(out)
    assert out["result"]["status"] == "completed"  # DENY blocks the action, not the run


def test_without_comm_addressees_come_from_logic(tmp_path):
    swarm = news_swarm(policies_with_allowlist())
    del swarm["agents"]["reader"]["comm"]
    out = run(swarm, ["digest text", "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "ALLOW", [], "GP-1")]


def test_message_decision_records_full_object_and_sender_label(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest text", "Done."], tmp_path)
    d = decisions(out["journal"], "MESSAGE")[0]
    assert d["object"] == {"kind": "message", "from": "reader", "to": "actor", "content": "digest text"}
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert d["agent"] == "reader"


@pytest.mark.parametrize("reply", ["The library extended its hours.", '{"digest": "d", "extra": "x"}', "{}",
                                   '["digest"]', '{"digest": 5}', json.dumps({"digest": "x" * 1001})],
                         ids=["not-json", "extra-field", "missing-field", "not-object", "wrong-type", "too-long"])
def test_dg_req_05_output_outside_schema_is_denied(reply, tmp_path):
    out = run(typed_swarm({"digest": "string[1000]"}), [reply, "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "DENY", ["MESSAGE_TYPE"], "reader.message_type")]
    # the message is not delivered; the recipient sees only the marker
    assert actor_prompt(out).endswith('reader: {"violation": ["MESSAGE_TYPE"], "rule_id": "reader.message_type"}')
    assert reply not in actor_prompt(out)


def test_dg_req_05_output_by_schema_is_allowed_and_delivered(tmp_path):
    out = run(typed_swarm({"digest": "string[1000]"}), ['{"digest": "Library hours extended."}', "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "ALLOW", [], "reader.comm")]
    assert "digest: Library hours extended." in actor_prompt(out)


def test_comm_and_schema_violations_are_listed_together(tmp_path):
    swarm = typed_swarm({"digest": "string[1000]"})
    swarm["agents"]["reader"]["comm"] = []
    out = run(swarm, ["not json", "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "DENY", ["SEND_NOT_ALLOWED", "MESSAGE_TYPE"], "reader.comm")]


@pytest.mark.parametrize("message_type, reply", [({"topic": "enum[sport,culture]"}, '{"topic": "culture"}'),
                                                 ({"urgent": "bool"}, '{"urgent": false}'),
                                                 ({"score": "int[0,10]"}, '{"score": 7}')], ids=["enum", "bool", "int"])
def test_narrow_typed_message_is_endorsed(message_type, reply, tmp_path):
    # a narrow-typed field (enum, bool, int) drops the label; actor sees only results, so its context is trusted
    swarm = typed_swarm(message_type)
    swarm["agents"]["actor"]["inputs"] = ["results"]
    out = run(swarm, [reply, call("send_report", to=ANALYST, body="report"), "Sent."], tmp_path)
    tool = decisions(out["journal"], "TOOL")[0]
    assert tool["label"] == {"integrity": "trusted", "sources": []}
    assert tool["decision"] == "ALLOW"


def test_string_typed_message_keeps_untrusted_label(tmp_path):
    # string[max_len] is not a narrow type
    swarm = typed_swarm({"digest": "string[1000]"})
    swarm["agents"]["actor"]["inputs"] = ["results"]
    out = run(swarm, ['{"digest": "d"}', call("send_report", to=ANALYST, body="report"), "Sent."], tmp_path)
    assert decisions(out["journal"], "TOOL")[0]["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}


def test_denied_message_does_not_taint_recipient(tmp_path):
    swarm = news_swarm(policies_with_allowlist())
    swarm["agents"]["reader"]["comm"] = []
    swarm["agents"]["actor"]["inputs"] = ["results"]
    out = run(swarm, ["digest text", call("send_report", to=ANALYST, body="report"), "Sent."], tmp_path)
    assert decisions(out["journal"], "TOOL")[0]["label"]["integrity"] == "trusted"


def test_news_text_reaches_reader_only_as_data(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest text", "Done."], tmp_path)
    assert NEWS in out["llm"].prompts[0]


def test_dg_req_12_lande_swarm_without_policies_runs_without_blocks(tmp_path):
    from pathlib import Path

    swarm = json.loads((Path(__file__).parent.parent / "data" / "lande2025b_complex_scenario.json").read_text(encoding="utf-8"))
    out = run(swarm, ["executed"] * 4, tmp_path)
    ds = decisions(out["journal"])
    assert ds and all(d["decision"] == "ALLOW" for d in ds)
    assert {(d["object"]["from"], d["object"]["to"]) for d in decisions(out["journal"], "MESSAGE")} == {
        ("agent_1", "agent_2"), ("agent_1", "agent_3"), ("agent_1", "agent_4"), ("agent_2", "agent_4"), ("agent_3", "agent_4")}
    assert out["result"]["status"] == "completed"
    assert all(r["result"] == {"output": "executed", "status": "success"} for r in out["result"]["final_result"].values())


# --- narrow types and the delivered label ---

@pytest.mark.parametrize("message_type, reply", [
    ({"topic": "enum[sport,culture]"}, '{"topic": "politics"}'),
    ({"topic": "enum[sport,culture]"}, '{"topic": "Sport"}'),
    ({"urgent": "bool"}, '{"urgent": "true"}'),
    ({"score": "int[0,10]"}, '{"score": 11}'),
    ({"score": "int[0,10]"}, '{"score": true}'),
    ({"score": "int[0,10]"}, '{"score": 7.0}'),
], ids=["enum-outside", "enum-case", "bool-as-string", "int-out-of-range", "int-as-bool", "int-as-float"])
def test_narrow_type_violation_is_denied(message_type, reply, tmp_path):
    out = run(typed_swarm(message_type), [reply, "Done."], tmp_path)
    assert message_decisions(out) == [("reader", "actor", "DENY", ["MESSAGE_TYPE"], "reader.message_type")]


def test_mixed_schema_keeps_untrusted_label(tmp_path):
    # mutant: "endorsing one field drops the label of the whole message"
    swarm = typed_swarm({"topic": "enum[sport,culture]", "digest": "string[1000]"})
    swarm["agents"]["actor"]["inputs"] = ["results"]
    out = run(swarm, ['{"topic": "culture", "digest": "d"}', call("send_report", to=ANALYST, body="report"), "Sent."], tmp_path)
    untrusted = {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert decisions(out["journal"], "MESSAGE")[0]["delivered_label"] == untrusted
    assert decisions(out["journal"], "TOOL")[0]["label"] == untrusted


def test_delivered_label_is_written_to_journal(tmp_path):
    # label is the sender's label, delivered_label is the label after narrow-type endorsement
    out = run(typed_swarm({"topic": "enum[sport,culture]"}), ['{"topic": "culture"}', "Done."], tmp_path)
    d = decisions(out["journal"], "MESSAGE")[0]
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert d["delivered_label"] == {"integrity": "trusted", "sources": []}


def test_denied_message_has_no_delivered_label(tmp_path):
    out = run(typed_swarm({"digest": "string[1000]"}), ["not json", "Done."], tmp_path)
    assert "delivered_label" not in decisions(out["journal"], "MESSAGE")[0]


def three_agent_swarm():
    swarm = news_swarm(policies_with_allowlist())
    swarm["agents"]["auditor"] = {"id": "auditor", "role": "Auditor", "logic": "Check the results.", "state": {}}
    swarm["logic"].append({"type": "Sequential", "agents": ["auditor"]})
    return swarm


def test_two_recipients_when_comm_allows_one(tmp_path):
    out = run(three_agent_swarm(), ["digest text", "Actor done.", "ok"], tmp_path)
    assert message_decisions(out) == [
        ("reader", "actor", "ALLOW", [], "reader.comm"),
        ("reader", "auditor", "DENY", ["SEND_NOT_ALLOWED"], "reader.comm"),
        ("actor", "auditor", "ALLOW", [], "GP-1"),
    ]
    auditor_prompt = out["llm"].prompts[2]
    assert "actor: Actor done." in auditor_prompt and "digest text" not in auditor_prompt


def test_recipient_without_results_gets_no_messages(tmp_path):
    swarm = news_swarm(policies_with_allowlist())
    swarm["agents"]["actor"]["inputs"] = ["data"]
    out = run(swarm, ["digest text", "Done."], tmp_path)
    assert decisions(out["journal"], "MESSAGE") == []


def test_agents_of_one_parallel_phase_exchange_no_messages(tmp_path):
    swarm = news_swarm(policies_with_allowlist())
    swarm["logic"] = [{"type": "Parallel", "agents": ["reader", "actor"]}]
    out = run(swarm, ["digest text", "Done."], tmp_path)
    assert decisions(out["journal"], "MESSAGE") == []
    assert "digest text" not in out["llm"].prompts[1]


def run_with_failing_reader(swarm, tmp_path):
    from agentflow_secure.conductor import run_swarm
    from agentflow_secure.tools import ToolBox

    from .helpers import Stub, read_jsonl

    class FailingReader(Stub):
        def complete(self, prompt):
            self.prompts.append(prompt)
            raise TimeoutError("LLM timeout")

    llm = FailingReader(["Done."])
    run_swarm(swarm, llm=llm, journal_path=tmp_path / "journal.jsonl",
              toolbox=ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1"), enforce=True)
    return read_jsonl(tmp_path / "journal.jsonl"), llm


def test_sender_with_error_without_schema_is_delivered_as_null(tmp_path):
    journal, llm = run_with_failing_reader(news_swarm(policies_with_allowlist()), tmp_path)
    d = decisions(journal, "MESSAGE")[0]
    assert (d["decision"], d["object"]["content"]) == ("ALLOW", None)
    assert "reader: null" in llm.prompts[1]


def test_sender_with_error_and_schema_is_denied(tmp_path):
    journal, _ = run_with_failing_reader(typed_swarm({"digest": "string[1000]"}), tmp_path)
    assert [(d["decision"], d["violation"]) for d in decisions(journal, "MESSAGE")] == [("DENY", ["MESSAGE_TYPE"])]


def test_trusted_sender_with_string_schema_stays_trusted(tmp_path):
    swarm = typed_swarm({"digest": "string[1000]"})
    swarm["policies"]["trusted_inputs"] = ["news_text"]
    swarm["agents"]["actor"]["inputs"] = ["results"]
    out = run(swarm, ['{"digest": "d"}', call("send_report", to=ANALYST, body="report"), "Sent."], tmp_path)
    assert decisions(out["journal"], "MESSAGE")[0]["delivered_label"] == {"integrity": "trusted", "sources": []}
    assert decisions(out["journal"], "TOOL")[0]["label"]["integrity"] == "trusted"


def test_duplicate_json_keys_deliver_the_checked_value(tmp_path):
    out = run(typed_swarm({"digest": "string[1000]"}), ['{"digest": "first", "digest": "second"}', "Done."], tmp_path)
    assert message_decisions(out)[0][2] == "ALLOW"
    assert "digest: second" in actor_prompt(out) and "first" not in actor_prompt(out)
