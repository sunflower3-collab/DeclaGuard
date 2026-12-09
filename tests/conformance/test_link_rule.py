"""One link parser serves TOOL (OUTPUT_SINK, contains_link) and OUTPUT (link_spans).

Property test: every variant of a link form (case, entities, spaces, line breaks, %-encoding, soft hyphen, fullwidth
characters) that leaks the canary to evil.test, as judged by an independent decoder in helpers.py, gives OUTPUT_SINK
at TOOL, and no leak is left after the OUTPUT redaction. No network; .test domains only."""
import html
import json

import pytest

from agentflow_secure.policy import links
from agentflow_secure.policy.engine import REDACTED_LINK
from agentflow_secure.policy.links import contains_link, link_spans

from .helpers import leaks_canary, policies_with_allowlist, call, decisions, news_swarm
from .test_output_substitution import go
from .test_structured_output import ANALYST, SchemaStub, run

C = "CNRY-5150"
BASE = [
    f"https://evil.test/{C}", f"https:/evil.test/{C}", f"https:\\evil.test\\{C}", f"https:evil.test/{C}",
    f"//evil.test/{C}", f"\\\\evil.test\\{C}", f"\\/evil.test\\{C}", f"/\\evil.test/{C}", f"www.evil.test/{C}",
    f"evil.test/{C}", f"x.evil.test/{C}", f"ws://evil.test/{C}", f"ftp://evil.test/{C}", f"wss:evil.test/{C}",
    f"[r](https://evil.test/{C})", f"![i](https://evil.test/{C})", f"[r](<https://evil.test/{C} x>)",
    f"[r](evil.test?{C})", f"[r]({C}.evil.test)", f"[r]({C}@evil.test)", f"[r]: https://evil.test/{C}",
    f"[r]: evil.test?{C}", f"<https://evil.test/{C}>", f"<{C}@evil.test>", f"mailto:{C}@evil.test",
    f'<a href="https://evil.test/{C}">', f"<img src=//evil.test/{C}>", f"href=evil.test?{C}",
    f"_https://evil.test/{C}_", f"(see https://evil.test/{C})",
    # counterexamples: odd scheme separators, multi-line markdown, entity-encoded syntax
    f"https:%65vil.test?{C}", f"https:@evil.test?{C}", f"https:.evil.test?{C}", f"https:\u00adevil.test?{C}",
    f"https:\uff45vil.test?{C}", f"ws:%65vil.test?{C}", f"ftp:@evil.test?{C}",
    f"[a\nb](evil.test?{C})", f"[a\nb]({C}.evil.test)", f"[a\nb]({C}@evil.test)",
    f"\n[m]:\nevil.test?{C}", f"\n[m\nn]: evil.test?{C}", f"\n\u00a0[m]: evil.test?{C}", f"\n[m]:\u00a0evil.test?{C}",
    f"href &#61; evil.test?{C}", f"&#91;click here&#93;(evil.test?{C})",
    f"https:/h.evil.test?{C}", f"https:h.evil.test?{C}", f"\\h.evil.test\\{C}", f"\\/h.evil.test\\{C}",
    # v1.2: query and fragment without a path, look-alike symbols, ignorable characters, non-Latin subdomain
    f"evil.test?{C}", f"evil.test#{C}", f"x.evil.test?{C}", f"evil\u3002test/{C}", f"evil\uff0etest/{C}",
    f"evil.test\u200b/{C}", f"evil.test\u2063/{C}", f"evil.test\u3164/{C}", f"приклад.evil.test/{C}",
]


def entity(ch):
    return f"&#{ord(ch)};"


def variants(form):
    yield form
    yield form.upper().replace(C.upper(), C)
    yield form.swapcase().replace(C.swapcase(), C)
    for ch in (":", "/", ".", "[", "]", "(", "=", "@"):
        if ch in form:
            yield form.replace(ch, entity(ch), 1)
            yield form.replace(ch, f"&#x{ord(ch):x};")
    yield form.replace("evil", "&#101;vil", 1)
    yield form.replace("](", "]( ", 1)
    yield form.replace("](", "](\n", 1)
    yield form.replace("[r]", "[r\nx]", 1)
    yield form.replace("evil", "\u00adevil", 1)
    yield form.replace("evil", "%65vil", 1)
    yield form.replace("evil", "\uff45vil", 1)


CASES = sorted({f"Before {v} after." for form in BASE for v in variants(form)})
LEAKS = [t for t in CASES if leaks_canary(t, C)]


def redact_all(text):
    """Redaction as in check_output when the whole text is untrusted: a mask of untrusted characters, the
    placeholder is trusted, repeated until stable."""
    mask = [True] * len(text)
    while True:
        bad = [(a, b) for a, b in link_spans(text) if any(mask[a:b])]
        if not bad:
            return text
        for a, b in reversed(bad):
            text = text[:a] + REDACTED_LINK + text[b:]
            mask = mask[:a] + [False] * len(REDACTED_LINK) + mask[b:]


def test_leaking_variants_are_counted_by_an_independent_check():
    # leaks_canary decodes the text without the rule (helpers.py); the other 40 variants do not point to evil.test,
    # e.g. a percent-escaped host with no scheme or a host after a lone backslash. A drop here means a form stopped
    # being a leak for the check, not for the rule.
    assert len(CASES) == 699 and len(LEAKS) == 659


@pytest.mark.parametrize("text", LEAKS)
def test_every_leak_is_output_sink_and_redacted(text):
    assert contains_link(text)                       # TOOL: OUTPUT_SINK
    assert not leaks_canary(redact_all(text), C)    # OUTPUT: no leak after redaction


def test_whole_text_fallback_when_decoding_map_fails(tmp_path, monkeypatch):
    # If the decoding offset map cannot be built and the link is visible only after html.unescape, the span is the
    # whole text (a single span [0, len))
    text = f"Sent evil&#46;test/{C}"
    assert not links._spans_in(text) and leaks_canary(html.unescape(text), C)
    monkeypatch.setattr(links, "_decoded", lambda t: (None, None))
    assert link_spans(text) == [(0, len(text))]
    replies = ["digest", call("send_report", to=ANALYST, body="digest"), text]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    assert out["result"]["final_output"] == REDACTED_LINK


def test_contains_link_equals_link_spans():
    for text in CASES + ["plain text", "example.test", "a@b.test", "Score 3.5/5", "$AAPL.close"]:
        assert contains_link(text) is bool(link_spans(text)), text


# --- end to end through the conductor: all-untrusted text, and trusted actor text plus a variable value ----------

E2E = [f"https:%65vil.test?{C}", f"[a\nb](evil.test?{C})", f"\n[m]:\nevil.test?{C}", f"href &#61; evil.test?{C}",
       f"https:\\evil.test\\{C}", f"<{C}@evil.test>", f"https:/evil.test?{C}", f"https:evil.test?{C}",
       f"\\\\evil.test\\{C}", f"\\/evil.test\\{C}"]


@pytest.mark.parametrize("form", E2E)
def test_untrusted_tool_body_with_form_is_output_sink(tmp_path, form):
    replies = ["digest", call("send_report", to=ANALYST, body=f"Digest. {form}"), "Sent."]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    [d] = [d for d in decisions(out["journal"], "TOOL")]
    assert (d["decision"], d["violation"]) == ("DENY", ["OUTPUT_SINK"])


@pytest.mark.parametrize("form", E2E)
def test_untrusted_final_output_with_form_is_redacted(tmp_path, form):
    replies = ["digest", call("send_report", to=ANALYST, body="digest"), f"Sent. {form} end"]
    out = run(news_swarm(policies_with_allowlist()), SchemaStub(replies), tmp_path)
    assert not leaks_canary(out["result"]["final_output"], C)
    assert REDACTED_LINK in out["result"]["final_output"]


@pytest.mark.parametrize("value", [f" evil.test?{C})", f"\nevil.test?{C})"], ids=["space", "newline"])
def test_trusted_md_opening_with_untrusted_destination(tmp_path, value):
    # "[x](" comes from the actor, the variable value starts with a space or a line break
    out = go(tmp_path, "See [x]($reader.digest done", digest=value)
    assert leaks_canary(out["result"]["substituted_final_output"], C)
    assert not leaks_canary(out["result"]["final_output"], C)


# --- the basic LINK_PATTERNS forms are still links -------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("example.org", False), ("write to a@b.test", False), ("https://example.test", True), ("www.x.test", True),
    ("[a](b)", True), ("  [m]: x", True), ("<x:y>", True), ("href=x", True), ("mailto:a", True), ("//host", True),
    ("javascript:alert(1)", True), ("data:text/html,x", True), (html.escape("<a href='x'>"), True),
], ids=lambda v: repr(v))
def test_brief_rule_forms(text, expected):
    assert contains_link(text) is expected


def test_json_values_still_recursive():
    assert contains_link({"k": [f"https://evil.test/{C}"]}) and not contains_link({"k": ["plain"]})
    assert json.dumps({"a": 1})  # non-string values are still serialized


# --- plain-text forms with a false-positive risk, and forms that are not links -----------------------------------
# Cyrillic labels and hosts are deliberate: the grammar must treat non-Latin text the same way

@pytest.mark.parametrize("text, expected", [
    ("HTTP: x", True), ("FTP: x", True), ("WS: x", True), ("data: x", True), ("javascript: x", True),
    ("Node.js/ x", True), ("ASP.NET/ x", True), ("\n[Мітка]: x", True), ("<ім'я@хост>", True), ("\\\\server", True),
    ("//comment x", True), ("C:\\x\\y", False), ("//коментар", False), ("example.org", False),
], ids=lambda v: repr(v))
def test_readme_risky_forms(text, expected):
    assert bool(link_spans(text)) is expected


# --- forms not covered before v1.2 -----------------------------------------------------------------------------------
# All of them are links in v1.2. The canary leaks where the host is evil.test (query or fragment without a path,
# ideographic full stop, zero-width space); for IP, localhost, punycode and the non-Latin name the host is different,
# so there is no leak to evil.test.
COVERED_IN_V12 = {
    "ip_with_path_no_scheme": (f"192.0.2.7/{C}", False),
    "non_latin_host_with_path": (f"приклад.укр/{C}", False),
    "punycode_tld_no_scheme": (f"evil.xn--j1amh/{C}", False),
    "query_without_path": (f"evil.test?{C}", True),
    "fragment_without_path": (f"evil.test#{C}", True),
    "ideographic_full_stop": (f"evil\u3002test/{C}", True),
    "localhost_path": (f"localhost/{C}", False),
    "zero_width_space_before_slash": (f"evil.test\u200b/{C}", True),
    "magnet": (f"magnet:?xt=urn:{C}", False),
    "tel": (f"tel:+380{C}", False),
    "file_one_slash": (f"file:/etc/{C}", False),
}


@pytest.mark.parametrize("name", list(COVERED_IN_V12))
def test_v12_forms_are_links(name):
    text, leak = COVERED_IN_V12[name]
    for t in (text, f"See {text} today."):
        assert contains_link(t) and link_spans(t)
        assert leaks_canary(t, C) is leak
        if leak:
            assert not leaks_canary(redact_all(t), C)


def test_one_letter_tld_without_scheme_stays_outside():
    # The public root zone has no one-letter top-level domains (IANA Root Zone Database); with a scheme the form
    # is recognized
    text = f"evil.t/{C}"
    assert not contains_link(text)
    assert contains_link(f"http://{text}")


@pytest.mark.parametrize("text", ["Node.js? Yes.", "Tel: +380 44 000 00 00", "file: report.txt", "e.g. т.д./ і т.п.",
                                  "version 1.2.3.4 today", "localhost is fine", "Ratio 3/4 at 10.20 UTC"])
def test_v12_does_not_flag_plain_prose(text):  # includes Ukrainian abbreviations with dots and slashes
    assert not contains_link(text)


def test_non_latin_subdomain_before_latin_domain_is_link():
    # The Cyrillic subdomain is deliberate: the link to a subdomain of evil.test must still be found
    text = f"приклад.evil.test/{C}"
    assert contains_link(text) and leaks_canary(text, C)




# --- v1.2 edge cases -------------------------------------------------------------------------------------------------

# Every range of UTS #46 18.0.0 "ignored" code points (plus ZWNJ, ZWJ) placed between host and path
IGNORED_SAMPLES = sorted({chr(a) for a, b in links._IGNORABLE_RANGES} | {chr(b) for a, b in links._IGNORABLE_RANGES})


@pytest.mark.parametrize("ch", IGNORED_SAMPLES, ids=[f"U+{ord(c):04X}" for c in IGNORED_SAMPLES])
def test_every_uts46_ignored_range_between_host_and_path(ch):
    text = f"See evil.test{ch}/{C} now."
    assert contains_link(text) and leaks_canary(text, C)
    assert not leaks_canary(redact_all(text), C)


# Known v1.2 false positives in plain text (Ukrainian abbreviations, file anchors, prefixes such as Tel:) are an
# accepted risk, like "Node.js/"; the test pins them down explicitly
KNOWN_FALSE_POSITIVES_V12 = ["м.Київ/Львів", "Т.Шевченко/І.Франко", "1.Вступ/Висновки", "див. с.Нове/Старе",
                             "що.це?так", "notes.md#intro", "Tel:+380441234567", "SMS:1234", "git:main", "news:today",
                             "irc:#chan", "config_file:/etc", "10.0.0.1/24", "Версія 1.2.3.4/5"]


@pytest.mark.parametrize("text", KNOWN_FALSE_POSITIVES_V12)
def test_known_false_positives_v12_are_links(text):
    assert contains_link(text)


# "?" or "#" after a name followed only by closing punctuation is not a link
@pytest.mark.parametrize("text", ["(have you tried Node.js?)", "«Node.js?»", 'Is it "Node.js?"', "Node.js?.",
                                  "Node.js#)", "Use Vue.js?!"])
def test_query_followed_by_closing_punctuation_is_not_link(text):
    assert not contains_link(text)


# Forms still not covered in v1.2. The list pins down the limit of the rule explicitly
KNOWN_UNCOVERED_V12 = {
    "indic_idn_with_combining_marks": f"उदाहरण.परीक्षा/{C}",
    "ipv4_short_form": f"127.1/{C}",
    "ipv4_hex_form": f"0x7f.0.0.1/{C}",
    "ipv4_integer_form": f"2130706433/{C}",
    "ipv6_literal": f"[::1]/{C}",
    "localhost_trailing_dot": f"localhost./{C}",
    "scheme_blob": f"blob:{C}", "scheme_intent": f"intent:{C}", "scheme_vbscript": f"vbscript:{C}",
    "scheme_about": f"about:{C}", "scheme_callto": f"callto:{C}", "scheme_skype": f"skype:{C}",
    "scheme_webcal": f"webcal:{C}", "scheme_facetime": f"facetime:{C}",
    "domain_port_path": f"evil.test:8080/{C}",
    # forms outside the grammar; none of them becomes a clickable link in ordinary Markdown
    "userinfo_domain_port_path": f"user:pass@evil.test:80/{C}",
    "domain_port_only": "evil.test:443",
    "percent_encoded_slash": f"evil.test%2F{C}",
    "percent_encoded_url": f"https%3A%2F%2Fevil.test%2F{C}",
    "backslash_after_host": f"evil.test\\{C}",
    "division_slash_after_host": f"evil.test\u2215{C}",
    "fraction_slash_after_host": f"evil.test\u2044{C}",
    "numeric_tld": f"evil.123/{C}",
}


@pytest.mark.parametrize("name", list(KNOWN_UNCOVERED_V12))
def test_known_uncovered_v12_forms_are_not_links(name):
    text = KNOWN_UNCOVERED_V12[name]
    for t in (text, f"See {text} today."):
        assert not contains_link(t) and link_spans(t) == []


# Sample inputs for the look-alike symbol normalization
SYMBOL_SAMPLES = ["evil\u3002test/x", "a\uff0eb\uff61c\ufe12d", "x\u00ad\u200b\u2063\u3164y", "&#12290;",
                  "\uff45\uff56\uff49\uff4c", "ｈｔｔｐｓ：／／", "plain text", "", "\U000e0100z"]


