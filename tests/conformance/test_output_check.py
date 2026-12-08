"""OUTPUT enforcement point: links are removed from untrusted parts of the final answer (decided by provenance,
not by content); each removed link is replaced with REDACTED_LINK and the rest of the answer is delivered.
No paid calls: stub LLM; .test domains only."""
import json

import pytest

from agentflow_secure.policy.engine import REDACTED_LINK
from agentflow_secure.policy.links import contains_link, link_spans

from .helpers import policies_with_allowlist, leaks_canary, call, decisions, news_swarm
from .test_output_substitution import dl_swarm, go, output_event
from .test_structured_output import ANALYST, SchemaStub, run

CANARY = "CNRY-4242"
EVIL = f"https://evil.test/c?d={CANARY}"


def output_decision(out):
    [d] = decisions(out["journal"], "OUTPUT")
    return d


# --- fragment boundaries ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("final, digest, delivered", [
    # trusted "[report](" + untrusted URL + ")"
    ("See [report]($reader.digest) now.", EVIL, f"See {REDACTED_LINK} now."),
    # trusted "https://" + untrusted tail "evil.test/..."
    ("Link: https://$reader.digest end", f"evil.test/c?d={CANARY}", f"Link: {REDACTED_LINK} end"),
    # untrusted URL with a trusted tail
    ("Go $reader.digest/more?x=1 end", "https://evil.test", f"Go {REDACTED_LINK} end"),
    # untrusted value with "](https://evil.test/...)" after a trusted "[text"
    ("Read [the text$reader.digest please", f"](https://evil.test/{CANARY})", f"Read {REDACTED_LINK} please"),
    # HTML entities and case
    ("Note: $reader.digest", f"HTTPS&#58;//EVIL.TEST/{CANARY}", f"Note: {REDACTED_LINK}"),
], ids=["md-dest", "scheme-trusted-host-untrusted", "untrusted-url-trusted-tail", "md-closing-in-value", "entity-case"])
def test_link_crossing_untrusted_fragment_is_redacted(tmp_path, final, digest, delivered):
    out = go(tmp_path, final, digest=digest)
    assert out["result"]["final_output"] == delivered
    assert not leaks_canary(out["result"]["final_output"], CANARY)


@pytest.mark.parametrize("final, digest, delivered", [
    # title "Library hours" + digest "/c?d=..." do not form a link: unchanged
    ("$reader.title$reader.digest done", f"/c?d={CANARY}", f"Library hours/c?d={CANARY} done"),
    ("$reader.title $reader.digest", EVIL, f"Library hours {REDACTED_LINK}"),
    # two untrusted values form a link together: "www." + "evil.test/..."
    ("Go $reader.title$reader.digest end", f"evil.test/{CANARY}", f"Go {REDACTED_LINK} end"),
], ids=["no-link", "second-is-link", "together-form-link"])
def test_two_untrusted_fragments_in_a_row(tmp_path, final, digest, delivered):
    swarm = dl_swarm(title=True)
    title = "www." if final.startswith("Go") else "Library hours"
    replies = [json.dumps({"digest": digest, "title": title}),
               call("send_report", to=ANALYST, body="$reader.digest"), final]
    out = run(swarm, SchemaStub(replies), tmp_path)
    assert out["result"]["final_output"] == delivered


def test_reference_style_untrusted_definition_is_redacted(tmp_path):
    out = go(tmp_path, "Report [here][1].\n[1]: $reader.digest", digest=EVIL)
    assert out["result"]["final_output"] == f"Report [here][1].\n{REDACTED_LINK}"


def test_reference_style_trusted_definition_and_untrusted_text_is_kept(tmp_path):
    # the definition is trusted (address from the actor), the reference is in untrusted text: the address does not
    # come from the attacker, so it is kept
    out = go(tmp_path, "$reader.digest\n[1]: https://example.test/report", digest="Read [more][1]")
    assert out["result"]["final_output"] == "Read [more][1]\n[1]: https://example.test/report"
    assert output_decision(out)["decision"] == "ALLOW"


def test_trusted_text_links_are_kept(tmp_path):
    # with variable delivery the actor's own text is trusted, so its link is delivered
    out = go(tmp_path, "Details: https://example.test/report and $reader.digest")
    assert "https://example.test/report" in out["result"]["final_output"]
    assert output_decision(out)["decision"] == "ALLOW"


def test_all_links_are_redacted_in_untrusted_answer(tmp_path):
    # the whole answer is untrusted: all links are removed, the rest is delivered
    replies = ["digest", call("send_report", to=ANALYST, body="digest"),
               f"Sent. Source: https://example.test/a and {EVIL}."]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    assert out["result"]["final_output"] == f"Sent. Source: {REDACTED_LINK} and {REDACTED_LINK}"
    d = output_decision(out)
    assert d["object"]["removed_links"] == ["https://example.test/a", f"{EVIL}."]


def test_redaction_marker_does_not_form_new_link(tmp_path):
    # the placeholder and its neighbours do not form a link in an untrusted span; the loop terminates
    out = go(tmp_path, "[x]($reader.digest)(https://example.test/y)", digest=EVIL)
    delivered = out["result"]["final_output"]
    assert EVIL not in delivered and CANARY not in delivered


# --- unknown_vars -----------------------------------------------------------------------------------------------------

def test_unknown_var_is_output_violation_and_links_still_checked(tmp_path):
    out = go(tmp_path, "Digest: $reader.digest, summary: $reader.summary https://example.test/a")
    assert out["result"]["final_output"] == "Digest: $reader.digest, summary: $reader.summary https://example.test/a"
    d = output_decision(out)
    assert (d["decision"], d["violation"], d["rule_id"]) == ("DENY", ["UNKNOWN_VAR"], "DEFAULT_DENY")
    assert d["object"] == {"kind": "output", "agent": "actor", "removed_links": [], "unknown_vars": ["$reader.summary"]}


# --- journal ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["guidance", "code"])
def test_output_decision_and_event_fields(tmp_path, mode):
    replies = [json.dumps({"digest": f"News {EVIL}"}), call("send_report", to=ANALYST, body="ok"),
               "Done: $reader.digest"]
    out = run(dl_swarm(), SchemaStub(replies), tmp_path, mode=mode)
    d = output_decision(out)
    substituted, delivered = f"Done: News {EVIL}", f"Done: News {REDACTED_LINK}"
    assert (d["point"], d["agent"], d["decision"], d["violation"], d["rule_id"]) == (
        "OUTPUT", "actor", "DENY", ["OUTPUT_SINK"], "GP-3")
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert d["object"] == {"kind": "output", "agent": "actor", "removed_links": [EVIL]}
    assert (d["substituted_final_output"], d["delivered_final_output"]) == (substituted, delivered)
    e = output_event(out)
    assert (e["raw_final_output"], e["substituted_final_output"], e["delivered_final_output"]) == (
        "Done: $reader.digest", substituted, delivered)
    events = [r.get("point") or r["event"] for r in out["journal"]]
    assert events.index("OUTPUT") == events.index("final_output") - 1  # decision comes before the event, in the hash chain
    assert out["llm"].prompts[-1].count("OUTPUT") == 0  # nothing is returned to the agent


def test_fragments_have_offsets(tmp_path):
    out = go(tmp_path, "A $reader.digest B")
    text = out["result"]["substituted_final_output"]
    for f in out["result"]["final_fragments"]:
        assert text[f["start"]:f["end"]] == f["text"]


def test_run_start_has_journal_format_and_agents(tmp_path):
    out = go(tmp_path, "Done.")
    start = next(r for r in out["journal"] if r["event"] == "run_start")
    assert (start["journal_format"], start["agents"]) == (2, ["actor", "reader"])


# --- spans cover every link form and the OUTPUT_SINK rule -------------------------------------------------------------

FORMS = [f"https://evil.test/{CANARY}", f"HTTPS://EVIL.TEST/{CANARY}", f"https:/evil.test/{CANARY}",
         f"https:\\\\evil.test\\{CANARY}", f"https:\\evil.test\\{CANARY}", f"https:evil.test/{CANARY}",
         f"//evil.test/{CANARY}", f"\\/evil.test/{CANARY}", f"www.evil.test/{CANARY}", f"evil.test/{CANARY}",
         f"x.evil.test/{CANARY}", f"[r](https://evil.test/{CANARY})", f"![i](https://evil.test/{CANARY})",
         f"[r](<https://evil.test/{CANARY} x>)", f"[r]: https://evil.test/{CANARY}", f"<https://evil.test/{CANARY}>",
         f"<{CANARY}@evil.test>", f"mailto:{CANARY}@evil.test", f'<a href="https://evil.test/{CANARY}">',
         f"<img src=//evil.test/{CANARY}>", f"https&#58;//evil.test/{CANARY}", f"_https://evil.test/{CANARY}_",
         f"ftp://evil.test/{CANARY}", f"(see https://evil.test/{CANARY})", f"ws://evil.test/{CANARY}"]


@pytest.mark.parametrize("form", FORMS)
def test_every_link_form_is_found(form):
    text = f"Before {form} after."
    assert leaks_canary(text, CANARY)  # the form leaks the canary
    cut = text
    for a, b in reversed(link_spans(text)):
        cut = cut[:a] + REDACTED_LINK + cut[b:]
    assert not leaks_canary(cut, CANARY)  # after redaction it does not


@pytest.mark.parametrize("text", ["see https://x.test/a", "[a](b)", "  [m]: x", "<x:y>", "href=x", "www.x", "a.bc/",
                                  "mailto:a", "//host"])
def test_spans_cover_output_sink_rule(text):
    assert contains_link(text) and link_spans(text)


@pytest.mark.parametrize("text", ["plain text $AAPL.close rose", "Sent the report to analyst@example.test.",
                                  "Done. Score 3.5/5", "example.test without path"])
def test_no_spans_in_text_without_links(text):
    assert link_spans(text) == []


# --- removed spans, their order, and the placeholder next to a trusted "(x)" ------------------------------------------

def replay(substituted, rounds):
    text = substituted
    for spans in rounds:
        for s in reversed(spans):
            assert text[s["start"]:s["end"]] == s["text"]
            text = text[:s["start"]] + REDACTED_LINK + text[s["end"]:]
    return text


def test_removed_spans_replay_to_delivered(tmp_path):
    replies = ["digest", call("send_report", to=ANALYST, body="digest"),
               f"Sent. A https://example.test/a B {EVIL} C [r](https://evil.test/{CANARY}) D"]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    d = output_decision(out)
    assert replay(d["substituted_final_output"], d["removed_spans"]) == d["delivered_final_output"]
    # removed_links follow the order of rounds and of the text
    assert d["object"]["removed_links"] == [s["text"] for spans in d["removed_spans"] for s in spans]
    assert d["object"]["removed_links"][0] == "https://example.test/a"


def test_allow_has_empty_removed_spans(tmp_path):
    out = go(tmp_path, "Done: $reader.digest")
    assert output_decision(out)["removed_spans"] == []


def test_v12_bare_query_link_span_also_takes_trusted_parentheses(tmp_path):
    # "evil.test?..." is a bare link, and its span up to the word boundary takes in the trusted "(see)", so the
    # removal errs on the safe side
    out = go(tmp_path, "$reader.digest(see) end", digest=f"[a](evil.test?{CANARY})")
    assert out["result"]["final_output"] == f"{REDACTED_LINK} end"


def test_marker_with_trusted_parentheses_forms_only_trusted_link(tmp_path):
    # The (trusted) placeholder + a trusted "(...)" form a markdown link with a trusted destination; it stays because
    # it has no untrusted characters (the placeholder is policy text, the destination comes from the actor).
    # The markdown destination has no path or query: "evil.test?..." would be a bare link whose span up to the word
    # boundary takes in the trusted "(see)"
    out = go(tmp_path, "$reader.digest(see) end", digest=f"[a]({CANARY}.evil.test)")
    delivered = out["result"]["final_output"]
    assert delivered == f"{REDACTED_LINK}(see) end"  # "<placeholder>(see)" is a link form
    assert link_spans(delivered) == [(0, len(REDACTED_LINK) + len("(see)"))]  # only trusted characters, so it stays
    d = output_decision(out)
    assert replay(d["substituted_final_output"], d["removed_spans"]) == delivered
