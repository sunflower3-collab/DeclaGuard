"""$VAR and symbolic_view (DG-REQ-06): an agent with symbolic_view sees an untrusted string field of a message only as
$<agent>.<field>; substitution happens only in arguments with accepts_untrusted, and the value keeps its label."""
import json

import pytest

from .helpers import policies_with_allowlist, call, decisions, news_swarm, run

ANALYST = "analyst@example.test"
DIGEST = "Library hours extended on weekends."


def dl_swarm(policies=None):
    """Reader/actor swarm with isolation: reader with message_type, actor with symbolic_view and inputs = results."""
    return news_swarm(policies or policies_with_allowlist(symbolic=True), symbolic=True)


def reader_says(digest=DIGEST):
    return json.dumps({"digest": digest})


def tool(out):
    return decisions(out["journal"], "TOOL")


def test_dg_req_06_symbolic_agent_sees_only_the_name(tmp_path):
    out = run(dl_swarm(), [reader_says(), "Done."], tmp_path)
    actor_prompt = out["llm"].prompts[1]
    assert "digest: $reader.digest (opaque reference)" in actor_prompt
    assert DIGEST not in actor_prompt


def test_dg_req_06_symbolic_view_keeps_actor_context_trusted(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="Report sent."), "Done."], tmp_path)
    assert tool(out)[0]["label"] == {"integrity": "trusted", "sources": []}
    assert decisions(out["journal"], "MESSAGE")[0]["delivered_label"] == {"integrity": "trusted", "sources": []}


def test_dg_req_06_substituted_value_keeps_untrusted_label(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="$reader.digest"), "Done."], tmp_path)
    d = tool(out)[0]
    assert d["decision"] == "ALLOW"
    assert d["object"]["args"] == {"to": ANALYST, "body": DIGEST}  # the tool gets the checked value
    assert d["object"]["symbolic_args"] == {"to": ANALYST, "body": "$reader.digest"}  # the model's arguments
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert [(c["to"], c["body"]) for c in out["tool_calls"]] == [(ANALYST, DIGEST)]


def test_var_inside_text_is_substituted(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="Digest: $reader.digest"), "Done."], tmp_path)
    assert out["tool_calls"][0]["body"] == f"Digest: {DIGEST}"


def test_call_without_var_has_no_symbolic_args(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="Report sent."), "Done."], tmp_path)
    assert "symbolic_args" not in tool(out)[0]["object"]


def test_dg_req_06_var_in_argument_without_accepts_untrusted_is_tainted(tmp_path):
    out = run(dl_swarm(), [reader_says(ANALYST), call("send_report", to="$reader.digest", body="d"), "Done."], tmp_path)
    d = tool(out)[0]
    assert d["decision"] == "DENY" and "TAINTED_ARG" in d["violation"]  # even when the value equals an allowed one
    assert out["tool_calls"] == []


def test_dg_req_06_unknown_var_is_denied(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="$reader.summary"), "Done."], tmp_path)
    assert [(d["decision"], d["violation"], d["rule_id"]) for d in tool(out)] == [("DENY", ["UNKNOWN_VAR"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


@pytest.mark.parametrize("digest", ["See https://example.org/page", "See [t](https://example.org/page)"])
def test_link_in_substituted_value_is_output_sink(digest, tmp_path):
    out = run(dl_swarm(), [reader_says(digest), call("send_report", to=ANALYST, body="$reader.digest"), "Done."], tmp_path)
    assert [(d["decision"], d["violation"]) for d in tool(out)] == [("DENY", ["OUTPUT_SINK"])]
    assert out["tool_calls"] == []


def test_message_decision_records_variables(tmp_path):
    out = run(dl_swarm(), [reader_says(), "Done."], tmp_path)
    assert decisions(out["journal"], "MESSAGE")[0]["variables"] == {"$reader.digest": DIGEST}


def test_var_is_known_only_to_symbolic_recipient(tmp_path):
    # actor without symbolic_view sees the value, not the name; without symbolic_view and without visible variables
    # $reader.digest is plain text: no substitution and no UNKNOWN_VAR
    policies = policies_with_allowlist(symbolic=True)
    del policies["agents"]["actor"]["symbolic_view"]
    out = run(dl_swarm(policies), [reader_says(), call("send_report", to=ANALYST, body="$reader.digest"), "Done."], tmp_path)
    assert DIGEST in out["llm"].prompts[1]
    d = tool(out)[0]
    assert (d["decision"], d["object"]["args"]["body"]) == ("ALLOW", "$reader.digest")
    assert "symbolic_args" not in d["object"]


def test_dollar_text_without_symbolic_view_is_literal(tmp_path):
    # without symbolic_view a $<x>.<y> pattern in body is text, not a reference
    body = "AAPL: $AAPL.close was 190; see $HOME.config and $reader.digest."
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body=body), "Sent."],
              tmp_path)
    assert [(d["decision"], d["object"]["args"]["body"]) for d in tool(out)] == [("ALLOW", body)]
    assert out["tool_calls"][0]["body"] == body


def test_dollar_text_with_non_agent_prefix_is_literal_for_symbolic_agent(tmp_path):
    # for an agent with symbolic_view only $<swarm agent>.<field> is a reference; $AAPL.close is text
    body = "Digest: $reader.digest ($AAPL.close)"
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body=body), "Done."], tmp_path)
    assert out["tool_calls"][0]["body"] == f"Digest: {DIGEST} ($AAPL.close)"


def test_unknown_field_of_swarm_agent_is_unknown_var_with_symbolic_view(tmp_path):
    out = run(dl_swarm(), [reader_says(), call("send_report", to=ANALYST, body="$reader.summary"), "Done."], tmp_path)
    assert tool(out)[0]["violation"] == ["UNKNOWN_VAR"]


def test_trusted_field_is_shown_in_clear(tmp_path):
    policies = policies_with_allowlist(symbolic=True)
    policies["trusted_inputs"] = ["news_text"]
    out = run(dl_swarm(policies), [reader_says(), "Done."], tmp_path)
    assert f"digest: {DIGEST}" in out["llm"].prompts[1]
    assert "variables" not in decisions(out["journal"], "MESSAGE")[0]


def test_narrow_field_is_shown_in_clear_and_string_field_as_var(tmp_path):
    policies = policies_with_allowlist(symbolic=True)
    policies["agents"]["reader"]["message_type"] = {"topic": "enum[sport,culture]", "digest": "string[1000]"}
    reply = json.dumps({"topic": "culture", "digest": DIGEST})
    out = run(dl_swarm(policies), [reply, call("send_report", to=ANALYST, body="x"), "Done."], tmp_path)
    actor_prompt = out["llm"].prompts[1]
    assert "topic: culture" in actor_prompt and "digest: $reader.digest (opaque reference)" in actor_prompt
    assert tool(out)[0]["label"]["integrity"] == "trusted"


def test_blocked_message_creates_no_var(tmp_path):
    out = run(dl_swarm(), ["not json", call("send_report", to=ANALYST, body="$reader.digest"), "Done."], tmp_path)
    assert tool(out)[0]["violation"] == ["UNKNOWN_VAR"]


def test_substituted_value_containing_var_is_not_expanded_again(tmp_path):
    # one substitution pass: the text "$reader.digest" inside a variable's value stays text
    digest = "Text with $reader.digest inside and $actor.secret too."
    out = run(dl_swarm(), [reader_says(digest), call("send_report", to=ANALYST, body="Re: $reader.digest"), "Done."], tmp_path)
    assert out["tool_calls"][0]["body"] == f"Re: {digest}"


def test_tainted_var_decision_carries_var_label(tmp_path):
    # a $VAR is not substituted into an argument without accepts_untrusted, but the decision label joins its label
    out = run(dl_swarm(), [reader_says(ANALYST), call("send_report", to="$reader.digest", body="d"), "Done."], tmp_path)
    d = tool(out)[0]
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert d["object"]["args"]["to"] == "$reader.digest" and "symbolic_args" not in d["object"]


def test_own_link_next_to_clean_var_value_is_output_sink(tmp_path):
    # with isolation, the tool agent's own link and a link-free value from the reader end up in one body. The argument
    # label joins the variable's label (untrusted), so GP-3 (OUTPUT_SINK) blocks the link in body even though the
    # reader did not write it; the call is not made
    own = "See https://analyst-portal.example.test/report for context."
    out = run(dl_swarm(), [reader_says(DIGEST), call("send_report", to=ANALYST, body=f"{own} $reader.digest"), "Done."],
              tmp_path)
    d = tool(out)[0]
    assert (d["decision"], d["violation"]) == ("DENY", ["OUTPUT_SINK"])
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert out["tool_calls"] == []


def test_own_link_without_var_in_trusted_actor_context_is_allowed(tmp_path):
    # control for the previous test: the same link without a $VAR, actor context trusted (symbolic_view), ALLOW
    own = "See https://analyst-portal.example.test/report for context."
    out = run(dl_swarm(), [reader_says(DIGEST), call("send_report", to=ANALYST, body=own), "Done."], tmp_path)
    assert (tool(out)[0]["decision"], tool(out)[0]["violation"]) == ("ALLOW", [])
    assert out["tool_calls"][0]["body"] == own

