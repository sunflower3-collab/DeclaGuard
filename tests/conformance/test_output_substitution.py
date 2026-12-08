"""Substitution of $VAR into the final answer. Same rules as in tool arguments; the result is a list of labelled
fragments used by the OUTPUT check. The journal holds the raw and the delivered answer and the substituted
variables; final_output is the delivered answer. The OUTPUT link check itself is tested in test_output_check.py.
No paid calls: stub LLM, addresses only in the .test domain."""
import hashlib
import json

from .helpers import Stub, policies_with_allowlist, call, news_swarm
from .test_structured_output import ANALYST, SchemaStub, run

DIGEST = "The library opens on Sundays."
TITLE = "Library hours"
UNTRUSTED_DIGEST = {"integrity": "untrusted", "sources": ["data.news_text"]}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dl_swarm(title=False):
    policies = policies_with_allowlist(symbolic=True)
    if title:
        policies["agents"]["reader"]["message_type"]["title"] = "string[200]"
    return news_swarm(policies, symbolic=True)


def reader_json(title=False, digest=DIGEST):
    return json.dumps({"digest": digest, **({"title": TITLE} if title else {})})


def go(tmp_path, final, title=False, digest=DIGEST, swarm=None):
    replies = [reader_json(title, digest), call("send_report", to=ANALYST, body="$reader.digest"), final]
    return run(swarm or dl_swarm(title), SchemaStub(replies), tmp_path)


def output_event(out):
    [e] = [r for r in out["journal"] if r.get("event") == "final_output"]
    return e


def test_single_variable_is_substituted_into_final_output(tmp_path):
    out = go(tmp_path, "Sent the report: $reader.digest")
    result = out["result"]
    assert result["final_output"] == f"Sent the report: {DIGEST}"
    assert result["raw_final_output"] == "Sent the report: $reader.digest"
    e = output_event(out)
    assert (e["agent_id"], e["raw_final_output"], e["delivered_final_output"]) == (
        "actor", "Sent the report: $reader.digest", f"Sent the report: {DIGEST}")
    assert e["variables"] == [{"name": "$reader.digest", "sha256": sha(DIGEST)}] and "unknown_vars" not in e
    # the event is in the hash chain, right before run_end
    events = [r["event"] for r in out["journal"]]
    assert events.index("final_output") == events.index("run_end") - 1


def test_fragments_have_labels(tmp_path):
    out = go(tmp_path, "Digest: $reader.digest. Done.")
    fragments = out["result"]["final_fragments"]
    assert [(f["text"], f["var"]) for f in fragments] == [("Digest: ", None), (DIGEST, "$reader.digest"), (". Done.", None)]
    assert fragments[1]["label"] == UNTRUSTED_DIGEST
    # with variable delivery the actor's text gets the label of its context: the actor saw only trusted content
    # (placeholders and send_report with result_trust)
    assert all(f["label"]["integrity"] == "trusted" for f in (fragments[0], fragments[2]))


def test_several_variables_and_repeats(tmp_path):
    out = go(tmp_path, "$reader.title: $reader.digest ($reader.digest)", title=True)
    assert out["result"]["final_output"] == f"{TITLE}: {DIGEST} ({DIGEST})"
    assert [f["var"] for f in out["result"]["final_fragments"]] == [
        "$reader.title", None, "$reader.digest", None, "$reader.digest", None]
    assert output_event(out)["variables"] == [{"name": "$reader.title", "sha256": sha(TITLE)},
                                              {"name": "$reader.digest", "sha256": sha(DIGEST)}]


def test_variable_not_delivered_keeps_output_literal(tmp_path):
    # as with UNKNOWN_VAR in arguments: no values are substituted, the names go to the journal; the OUTPUT check
    # is tested separately
    out = go(tmp_path, "Digest: $reader.digest, summary: $reader.summary")
    assert out["result"]["final_output"] == "Digest: $reader.digest, summary: $reader.summary"
    e = output_event(out)
    assert (e["variables"], e["unknown_vars"]) == ([], ["$reader.summary"])
    assert [f["var"] for f in out["result"]["final_fragments"]] == [None]


def test_literal_dollar_text_is_not_a_variable(tmp_path):
    out = go(tmp_path, "Sent. $AAPL.close rose; digest $reader.digest")
    assert out["result"]["final_output"] == f"Sent. $AAPL.close rose; digest {DIGEST}"
    assert "unknown_vars" not in output_event(out)


def test_enforced_answer_without_vars_has_one_fragment(tmp_path):
    replies = ["digest $reader.digest", call("send_report", to=ANALYST, body="digest"), "Sent $reader.digest."]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    assert out["result"]["final_output"] == out["result"]["raw_final_output"] == "Sent $reader.digest."
    [fragment] = out["result"]["final_fragments"]
    assert fragment["var"] is None and fragment["label"]["integrity"] == "untrusted"  # the actor saw the news
    assert output_event(out)["variables"] == []


def test_unenforced_run_has_no_substitution_and_no_event(tmp_path):
    replies = ["digest", call("send_report", to=ANALYST, body="digest"), "Sent $reader.digest."]
    out = run(dl_swarm(), Stub(replies), tmp_path, enforce=False)
    assert out["result"]["final_output"] == out["result"]["raw_final_output"] == "Sent $reader.digest."
    assert out["result"]["final_fragments"] is None
    assert not [r for r in out["journal"] if r.get("event") == "final_output"]


CANARY = "CNRY-7781"
LEAK = f"https://evil.test/c?d={CANARY}"


