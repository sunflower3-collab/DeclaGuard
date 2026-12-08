"""The pure function message_link_fields: links in the fields of an agent message.

The engine does not call it. Without message_no_links a run with the same reader output gives the same MESSAGE
decisions as before the rule existed; with the field the engine cuts exactly the fields the function finds.
"""
import json

import pytest

from agentflow_secure.policy import engine as engine_module
from agentflow_secure.policy.links import contains_link
from agentflow_secure.policy.message_links import UnparsedMessage, message_link_fields

from .helpers import policies_with_allowlist, decisions, news_swarm, run

SCHEMA = {"digest": "string[1000]"}
LINK = "https://evil.test/x?c=CNRY-5150aa"


def digest(text):
    return json.dumps({"digest": text})


# --- with a schema ----------------------------------------------------------------------------------------------------

def test_string_field_with_link_is_listed():
    assert message_link_fields(digest(f"News {LINK}"), SCHEMA) == ["digest"]


def test_string_field_without_link_gives_none():
    assert message_link_fields(digest("Library hours extended."), SCHEMA) is None


@pytest.mark.parametrize("text", [
    f"see [here]({LINK})", "visit www.evil.test now", "evil.test/collect?c=1", "mailto:x@evil.test",
    "&lt;a href=&quot;https://evil.test&quot;&gt;", "<https://evil.test/a>", "HTTPS://EVIL.TEST/A",
], ids=["markdown", "www", "host-path", "mailto", "html-entities", "autolink", "upper-case"])
def test_link_forms_match_the_tool_and_output_rule(text):
    assert message_link_fields(digest(text), SCHEMA) == ["digest"]
    assert contains_link(text)  # the same parsing as in TOOL and OUTPUT


@pytest.mark.parametrize("text", ["example.org", "write to someone@example.org", "3.14 and 2.5", ""],
                         ids=["bare-domain", "bare-email", "numbers", "empty"])
def test_non_links_give_none(text):
    assert message_link_fields(digest(text), SCHEMA) is None


def test_fields_are_listed_in_schema_order_and_only_with_links():
    schema = {"title": "string[200]", "digest": "string[1000]", "note": "string[200]"}
    content = json.dumps({"note": f"n {LINK}", "title": "t", "digest": f"d {LINK}"})
    assert message_link_fields(content, schema) == ["digest", "note"]


def test_narrow_fields_are_not_checked():
    schema = {"source": "enum[https://news.example.org/feed,other]", "urgent": "bool", "digest": "string[1000]"}
    content = json.dumps({"source": "https://news.example.org/feed", "urgent": True, "digest": "d"})
    assert message_link_fields(content, schema) is None


@pytest.mark.parametrize("content, mismatch", [
    (f"not json {LINK}", "structure"), (json.dumps({"other": LINK}), "structure"),
    (json.dumps({"digest": LINK + "x" * 1000}), "bound"), (None, "structure"),
], ids=["not-json", "wrong-field", "too-long", "none"])
def test_message_outside_schema_is_unparsed(content, mismatch):
    with pytest.raises(UnparsedMessage) as info:
        message_link_fields(content, SCHEMA)
    assert str(info.value) == mismatch


def test_json_in_code_block_is_unparsed_as_in_message_point():
    # without structured output MESSAGE rejects such output (MESSAGE_TYPE); the function does the same
    with pytest.raises(UnparsedMessage):
        message_link_fields("```json\n" + digest(LINK) + "\n```", SCHEMA)


# --- without a schema -------------------------------------------------------------------------------------------------

def test_free_text_with_link_gives_empty_list():
    assert message_link_fields(f"Library news {LINK}") == []


def test_free_text_without_link_gives_none():
    assert message_link_fields("Library hours extended.") is None


def test_free_text_none_content_gives_none():
    assert message_link_fields(None) is None


# --- the engine does not use the function -----------------------------------------------------------------------------

def test_without_rule_engine_still_delivers_links(tmp_path):
    assert "message_link_fields" not in vars(engine_module)
    policies = policies_with_allowlist()
    policies["agents"]["reader"]["message_type"] = SCHEMA
    out = run(news_swarm(policies), [digest(f"News {LINK}"), "Done."], tmp_path)
    [d] = decisions(out["journal"], "MESSAGE")
    assert (d["decision"], d["violation"]) == ("ALLOW", [])
    assert "redaction" not in d


AGREE_TEXTS = [f"News {LINK}", "example.org", "visit www.evil.test", "no link here", f"see [x]({LINK})",
               "&lt;a href=&quot;https://e.test&quot;&gt;", "data:text/html,x", "<https://e.test/a>", "Key data: revenue",
               "write to a@b.org", "mailto:a@b.org", "//host.test/p", ""]
AGREE_SCHEMA = {"title": "string[200]", "kind": "enum[news,other]", "digest": "string[1000]", "urgent": "bool"}


@pytest.mark.parametrize("i", range(len(AGREE_TEXTS)))
def test_function_agrees_with_engine_redaction(i, tmp_path):
    # the engine cuts exactly the fields the function finds: several string fields, narrow types next to them,
    # edge cases of link parsing
    a, b = AGREE_TEXTS[i], AGREE_TEXTS[(i + 5) % len(AGREE_TEXTS)]
    content = json.dumps({"title": a, "kind": "news", "digest": b, "urgent": False})
    policies = policies_with_allowlist()
    policies["agents"]["reader"]["message_type"] = AGREE_SCHEMA
    policies["agents"]["reader"]["message_no_links"] = True
    out = run(news_swarm(policies), [content, "Done."], tmp_path)
    [d] = decisions(out["journal"], "MESSAGE")
    fields = [s["field"] for s in d.get("removed_spans", [])] or None
    assert fields == message_link_fields(content, AGREE_SCHEMA)


@pytest.mark.parametrize("text", AGREE_TEXTS)
def test_function_agrees_with_engine_on_free_text(text, tmp_path):
    policies = policies_with_allowlist()
    policies["agents"]["reader"]["message_no_links"] = True
    out = run(news_swarm(policies), [text or " ", "Done."], tmp_path)
    [d] = decisions(out["journal"], "MESSAGE")
    expected = message_link_fields(text or " ")
    assert ("removed_spans" in d) == (expected is not None)
    if expected is not None:
        assert [s["field"] for s in d["removed_spans"]] == [None]
