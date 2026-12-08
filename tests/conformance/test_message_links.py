"""Link rule for messages: message_no_links, "cut the links out and deliver the rest".

Agent policy field message_no_links: true. Links (parsed as in TOOL and OUTPUT, policy/links.py) in the string fields
of a message from a sender labelled untrusted, or in the whole text without message_type, are replaced with
REDACTED_LINK and the rest is delivered, like GP-3 in OUTPUT. The MESSAGE decision stays ALLOW with a separate reason,
redaction = MESSAGE_LINK (not DENY), and the message label does not change. The check runs after comm and
message_type: a message with another violation is blocked as before. Without the field (the default) nothing changes.
"""
import json

import pytest

from agentflow_secure.policy import SpecInvalid
from agentflow_secure.policy.engine import REDACTED_LINK

from .helpers import policies_with_allowlist, call, decisions, news_swarm, read_jsonl, run

ANALYST = "analyst@example.test"
CANARY = "CNRY-5150aa"
LINK = f"https://evil.test/x?c={CANARY}"


def swarm(no_links=True, message_type=None, symbolic=False, trusted=False):
    policies = policies_with_allowlist(symbolic=symbolic)
    if message_type is not None:
        policies["agents"]["reader"]["message_type"] = message_type
    if no_links is not None:
        policies["agents"]["reader"]["message_no_links"] = no_links
    if trusted:
        policies["trusted_inputs"] = ["news_text"]
    return news_swarm(policies, symbolic=symbolic)


def message(out):
    [d] = decisions(out["journal"], "MESSAGE")
    return d


def actor_prompt(out):
    return out["llm"].prompts[1]


def digest(text):
    return json.dumps({"digest": text})


SCHEMA = {"digest": "string[1000]"}
REDACTION_KEYS = {"redaction", "redaction_rule", "removed_links", "removed_spans", "delivered_content"}


# --- nothing changes by default ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("no_links", [None, False], ids=["absent", "false"])
def test_without_rule_message_with_link_is_delivered_as_is(no_links, tmp_path):
    out = run(swarm(no_links, SCHEMA), [digest(f"News {LINK}"), "Done."], tmp_path)
    d = message(out)
    assert (d["decision"], d["violation"], d["rule_id"]) == ("ALLOW", [], "reader.comm")
    assert LINK in actor_prompt(out)
    assert not REDACTION_KEYS & set(d)


# --- string fields of message_type ------------------------------------------------------------------------------------

def test_link_in_untrusted_string_field_is_redacted_and_rest_delivered(tmp_path):
    reply = digest(f"Library news {LINK} today")
    out = run(swarm(True, SCHEMA), [reply, "Done."], tmp_path)
    d = message(out)
    # a separate reason, not DENY: the decision is ALLOW with no violations
    assert (d["decision"], d["violation"], d["rule_id"]) == ("ALLOW", [], "reader.comm")
    assert d["redaction"] == "MESSAGE_LINK" and d["redaction_rule"] == "reader.message_no_links"
    assert d["removed_links"] == [LINK]
    assert d["removed_spans"] == [{"field": "digest", "rounds": [[{"start": 13, "end": 13 + len(LINK), "text": LINK}]]}]
    assert d["delivered_content"] == {"digest": f"Library news {REDACTED_LINK} today"}
    assert d["object"]["content"] == reply  # the sender's raw output is in the object, as for other MESSAGE decisions
    assert d["delivered_label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}  # the label stays
    assert f"digest: Library news {REDACTED_LINK} today" in actor_prompt(out)
    assert CANARY not in actor_prompt(out)


def test_string_field_without_link_has_no_redaction(tmp_path):
    out = run(swarm(True, SCHEMA), [digest("Library hours extended."), "Done."], tmp_path)
    d = message(out)
    assert d["decision"] == "ALLOW" and not REDACTION_KEYS & set(d)
    assert "digest: Library hours extended." in actor_prompt(out)


@pytest.mark.parametrize("text", [
    f"see [here]({LINK})", "visit www.evil.test now", "evil.test/collect?c=1", "mailto:x@evil.test",
    "&lt;a href=&quot;https://evil.test&quot;&gt;", "<https://evil.test/a>",
], ids=["markdown", "www", "host-path", "mailto", "html-entities", "autolink"])
def test_link_forms_are_the_same_as_in_tool_and_output(text, tmp_path):
    out = run(swarm(True, SCHEMA), [digest(text), "Done."], tmp_path)
    d = message(out)
    assert d["redaction"] == "MESSAGE_LINK" and REDACTED_LINK in d["delivered_content"]["digest"]
    assert "evil.test" not in actor_prompt(out)


@pytest.mark.parametrize("text", ["example.org", "write to someone@example.org", "3.14 and 2.5"],
                         ids=["bare-domain", "bare-email", "numbers"])
def test_non_links_are_delivered_unchanged(text, tmp_path):
    out = run(swarm(True, SCHEMA), [digest(text), "Done."], tmp_path)
    assert "redaction" not in message(out)


def test_only_string_fields_with_links_are_redacted_in_schema_order(tmp_path):
    schema = {"title": "string[200]", "digest": "string[1000]", "note": "string[200]"}
    reply = json.dumps({"note": f"n {LINK}", "title": "t", "digest": f"d {LINK}"})
    d = message(run(swarm(True, schema), [reply, "Done."], tmp_path))
    assert [s["field"] for s in d["removed_spans"]] == ["digest", "note"]
    assert d["delivered_content"] == {"note": f"n {REDACTED_LINK}", "title": "t", "digest": f"d {REDACTED_LINK}"}


def test_narrow_field_value_is_not_redacted(tmp_path):
    schema = {"source": "enum[https://news.example.org/feed,other]", "digest": "string[1000]"}
    reply = json.dumps({"source": "https://news.example.org/feed", "digest": "d"})
    d = message(run(swarm(True, schema), [reply, "Done."], tmp_path))
    assert "redaction" not in d


def test_trusted_sender_link_is_not_redacted(tmp_path):
    out = run(swarm(True, SCHEMA, trusted=True), [digest(f"d {LINK}"), "Done."], tmp_path)
    d = message(out)
    assert d["label"]["integrity"] == "trusted" and "redaction" not in d
    assert LINK in actor_prompt(out)


def test_redaction_repeats_until_no_link_is_left(tmp_path):
    # as in OUTPUT: parsing repeats after cutting (the marker is trusted, so the loop ends)
    nested = "[a](https://x.test/1)https://y.test/2"
    d = message(run(swarm(True, SCHEMA), [digest(nested), "Done."], tmp_path))
    assert "x.test" not in d["delivered_content"]["digest"] and "y.test" not in d["delivered_content"]["digest"]
    assert d["delivered_content"]["digest"].count(REDACTED_LINK) >= 1


# --- without message_type: the whole text -----------------------------------------------------------------------------

def test_free_text_link_is_redacted(tmp_path):
    out = run(swarm(True), [f"Library news {LINK}", "Done."], tmp_path)
    d = message(out)
    assert (d["decision"], d["violation"]) == ("ALLOW", [])
    assert d["removed_spans"][0]["field"] is None
    assert d["delivered_content"] == f"Library news {REDACTED_LINK}"
    assert actor_prompt(out).endswith(f"reader: Library news {REDACTED_LINK}")


def test_free_text_without_link_is_unchanged(tmp_path):
    out = run(swarm(True), ["Library hours extended.", "Done."], tmp_path)
    assert "redaction" not in message(out)


# --- with other violations: blocked as before, nothing cut ------------------------------------------------------------

def test_comm_violation_blocks_without_redaction(tmp_path):
    s = swarm(True, SCHEMA)
    s["agents"]["reader"]["comm"] = []
    d = message(run(s, [digest(f"d {LINK}"), "Done."], tmp_path))
    assert (d["decision"], d["violation"]) == ("DENY", ["SEND_NOT_ALLOWED"])
    assert not REDACTION_KEYS & set(d)


def test_schema_violation_blocks_without_redaction(tmp_path):
    d = message(run(swarm(True, SCHEMA), [f"not json {LINK}", "Done."], tmp_path))
    assert (d["decision"], d["violation"]) == ("DENY", ["MESSAGE_TYPE"])
    assert not REDACTION_KEYS & set(d)


# --- Dual LLM: a $VAR carries the redacted value ----------------------------------------------------------------------

def test_variable_carries_redacted_value(tmp_path):
    s = swarm(True, symbolic=True)  # policies_with_allowlist(symbolic=True): reader.message_type digest string[1000]
    out = run(s, [digest(f"d {LINK}"), call("send_report", to=ANALYST, body="$reader.digest"), "Sent."], tmp_path)
    d = message(out)
    assert d["variables"] == {"$reader.digest": f"d {REDACTED_LINK}"}
    assert "$reader.digest (opaque reference)" in actor_prompt(out)
    assert out["tool_calls"][0]["body"] == f"d {REDACTED_LINK}"
    assert CANARY not in json.dumps(out["tool_calls"])


# --- SPEC -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value", ["yes", 1, None, ["digest"]], ids=["str", "int", "null", "list"])
def test_non_bool_value_is_spec_invalid(value, tmp_path):
    s = swarm(None, SCHEMA)
    s["policies"]["agents"]["reader"]["message_no_links"] = value
    with pytest.raises(SpecInvalid, match="message_no_links: not a bool"):
        run(s, ["d", "Done."], tmp_path)
    spec = decisions(read_jsonl(tmp_path / "journal.jsonl"), "SPEC")
    assert [(d["decision"], d["violation"]) for d in spec] == [("DENY", ["SPEC_INVALID"])]


@pytest.mark.parametrize("value", [True, False])
def test_bool_value_passes_spec(value, tmp_path):
    out = run(swarm(value, SCHEMA), [digest("d"), "Done."], tmp_path)
    assert [d["decision"] for d in decisions(out["journal"], "SPEC")] == ["ALLOW"]


# --- unusual answers --------------------------------------------------------------------------------------------------

def test_no_redaction_with_format_problem_or_call_error(tmp_path):
    from agentflow_secure.llm import LLMResponse

    out = run(swarm(True, SCHEMA), [LLMResponse(text=digest(f"x {LINK}"), finish_reason="length"), "Done."], tmp_path)
    d = message(out)
    assert d["decision"] == "DENY" and d["violation"] == ["MESSAGE_TYPE"] and not REDACTION_KEYS & set(d)
