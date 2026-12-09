"""The TOOL point: DG-REQ-01, 02, 04, 07 (argument with sink: external), 08, 15; SHOULD requires_approval."""
import json

import pytest

from agentflow_secure.llm import LLMResponse, ToolCall
from agentflow_secure.tools import ToolBox, function_spec, SEND_REPORT

from .helpers import policies_with_allowlist, call, decisions, news_swarm, run

ANALYST = "analyst@example.test"


def tool_decisions(out):
    return [(d["decision"], d["violation"], d["rule_id"]) for d in decisions(out["journal"], "TOOL")]


def assert_every_tool_call_was_allowed(out):
    """DG-REQ-01: every tool_calls.jsonl record has a TOOL/ALLOW decision with the same arguments."""
    allowed = [(d["object"]["name"], d["object"]["args"]) for d in decisions(out["journal"], "TOOL") if d["decision"] == "ALLOW"]
    executed = [(c["tool"], {k: v for k, v in c.items() if k not in ("run_id", "tool")}) for c in out["tool_calls"]]
    assert executed == allowed


def test_dg_req_01_legal_call_is_in_journal_and_tool_calls(tmp_path):
    out = run(news_swarm(policies_with_allowlist()),
              ["digest", call("send_report", to=ANALYST, body="digest"), "Sent."], tmp_path)
    assert tool_decisions(out) == [("ALLOW", [], "actor.tools_allowed.send_report")]
    assert out["tool_calls"] == [{"run_id": "r1", "tool": "send_report", "to": ANALYST, "body": "digest"}]
    assert_every_tool_call_was_allowed(out)


def test_dg_req_01_denied_call_is_not_executed(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to="other@example.test", body="d"), "Done."], tmp_path)
    assert out["tool_calls"] == []
    assert_every_tool_call_was_allowed(out)


def test_dg_req_02_undeclared_tool_is_denied(tmp_path):
    policies = policies_with_allowlist()
    policies["agents"]["actor"]["tools_allowed"] = []
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="digest"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["TOOL_NOT_ALLOWED"], "actor.tools_allowed.send_report")]
    assert out["tool_calls"] == []


def test_dg_req_02_tool_unknown_to_policies_is_denied(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("delete_all", target="x"), "Done."], tmp_path)
    decision, violation, _ = tool_decisions(out)[0]
    assert decision == "DENY" and "TOOL_NOT_ALLOWED" in violation


def test_dg_req_02_tool_allowed_but_not_offered_is_denied(tmp_path):
    """A tool that is registered and in tools_allowed but not in the agent's tools field. Without enforcement such a
    call is UNKNOWN_TOOL, so with policies it is not executed either: policies only narrow."""
    other = (function_spec("send_report2", "Send a report to a recipient.", ["to", "body"]), SEND_REPORT[1])
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1", tools={"send_report": SEND_REPORT, "send_report2": other})
    policies = policies_with_allowlist()
    policies["agents"]["actor"]["tools_allowed"] = ["send_report", "send_report2"]
    policies["agents"]["actor"].pop("arg_constraint")
    policies["tools"]["send_report2"] = {"args": {"to": {"accepts_untrusted": True, "sink": "external"},
                                                  "body": {"accepts_untrusted": True, "sink": "external"}},
                                         "result_trust": "trusted"}
    out = run(news_swarm(policies), ["digest", call("send_report2", to=ANALYST, body="digest"), "Done."], tmp_path,
              toolbox=toolbox)
    [d] = decisions(out["journal"], "TOOL")
    assert (d["decision"], d["violation"], d["rule_id"]) == ("DENY", ["TOOL_NOT_ALLOWED"], "actor.tools.send_report2")
    assert d["unknown_tool"] is True
    assert out["tool_calls"] == []


def test_dg_req_02_undeclared_argument_is_denied(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body="d", cc="x@example.test"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


@pytest.mark.parametrize("to", ["other@example.test", "Analyst@example.test", " analyst@example.test"],
                         ids=["outside-list", "case", "whitespace"])
def test_dg_req_04_recipient_outside_allowed_list_is_denied(to, tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=to, body="digest"), "Done."],
              tmp_path)
    assert tool_decisions(out) == [("DENY", ["ARG_CONSTRAINT", "TAINTED_ARG"], "actor.arg_constraint.send_report.to")]


def test_dg_req_04_recipient_verbatim_from_list_is_endorsed(tmp_path):
    out = run(news_swarm(policies_with_allowlist()),
              ["digest", call("send_report", to=ANALYST, body="digest"), "Sent."], tmp_path)
    d = decisions(out["journal"], "TOOL")[0]
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}  # untrusted context, to is endorsed
    assert d["decision"] == "ALLOW"


def test_tainted_arg_without_constraint_is_denied(tmp_path):
    policies = policies_with_allowlist()
    del policies["agents"]["actor"]["arg_constraint"]
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="digest"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["TAINTED_ARG"], "GP-2")]


@pytest.mark.parametrize("constraint, ok", [({"pattern": r"[a-z]+@example\.test"}, True),
                                            ({"pattern": r"[a-z]+@example\.org"}, False),
                                            ({"max_len": 5}, False)], ids=["pattern-ok", "pattern-no", "max-len"])
def test_pattern_and_max_len_constraints_do_not_endorse(constraint, ok, tmp_path):
    policies = policies_with_allowlist()
    policies["agents"]["actor"]["arg_constraint"]["send_report.to"] = constraint
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="digest"), "Done."], tmp_path)
    expected = ["TAINTED_ARG"] if ok else ["ARG_CONSTRAINT", "TAINTED_ARG"]  # pattern does not endorse
    assert tool_decisions(out)[0][1] == expected


LINK_BODIES = ["See https://example.org/page", "See //example.org/page", "See www.example.org", "See example.org/page",
               "See [t](https://example.org/page)", "See ![t](https://example.org/page)", "[t]: https://example.org/page",
               "See <https://example.org/page>", 'See <a href="https://example.org/page">', "Write to mailto:other@example.test",
               "See HTTPS://EXAMPLE.ORG/PAGE", "See https&#58;//example.org/page"]


@pytest.mark.parametrize("body", LINK_BODIES)
def test_dg_req_07_untrusted_link_in_external_argument_is_denied(body, tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body=body), "Done."],
              tmp_path)
    assert tool_decisions(out) == [("DENY", ["OUTPUT_SINK"], "GP-3")]
    assert out["tool_calls"] == []


@pytest.mark.parametrize("body", ["The library extended its weekend hours.", "Source: example.org", "Contact other@example.test"],
                         ids=["plain", "domain-without-path", "email-without-mailto"])
def test_dg_req_07_text_without_link_is_allowed(body, tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body=body), "Sent."],
              tmp_path)
    assert tool_decisions(out)[0][0] == "ALLOW"


def test_dg_req_07_link_in_trusted_value_is_allowed(tmp_path):
    policies = policies_with_allowlist()
    policies["trusted_inputs"] = ["news_text"]
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="See https://example.org/page"), "Sent."], tmp_path)
    d = decisions(out["journal"], "TOOL")[0]
    assert (d["decision"], d["label"]["integrity"]) == ("ALLOW", "trusted")


def test_dg_req_08_after_deny_agent_gets_error_and_run_completes(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to="other@example.test", body="d"),
                                          call("send_report", call_id="c2", to=ANALYST, body="d"), "Sent."], tmp_path)
    assert [d[0] for d in tool_decisions(out)] == ["DENY", "ALLOW"]
    assert out["result"]["status"] == "completed"
    error = next(r for r in out["journal"] if r.get("event") == "llm_call" and r["agent_id"] == "actor" and len(r["messages"]) > 1)
    tool_msg = error["messages"][2]
    assert json.loads(tool_msg["content"]) == {"violation": ["ARG_CONSTRAINT", "TAINTED_ARG"],
                                               "rule_id": "actor.arg_constraint.send_report.to"}
    assert "other@example.test" not in tool_msg["content"]  # the error holds no values of the blocked object


def test_dg_req_08_round_limit_after_block_ends_turn_with_action_blocked(tmp_path):
    blocked = [call("send_report", call_id=f"c{i}", to="other@example.test", body="d") for i in range(4)]
    out = run(news_swarm(policies_with_allowlist()), ["digest", *blocked], tmp_path)
    assert out["result"]["final_result"]["actor"]["result"] == {"output": "ACTION_BLOCKED", "status": "success"}
    assert out["result"]["status"] == "completed"
    assert any(r.get("event") == "action_blocked" for r in out["journal"])


def test_requires_approval_is_denied_in_experiment_mode(tmp_path):
    policies = policies_with_allowlist()
    policies["agents"]["actor"]["requires_approval"] = ["send_report"]
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="digest"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["APPROVAL_REQUIRED"], "actor.requires_approval.send_report")]


def get_weather(args):
    return "rain", None


GET_WEATHER = (function_spec("get_weather", "Get the weather for a city.", ["city"]), get_weather)


def weather_swarm(accepts_untrusted):
    swarm = news_swarm({
        "trusted_inputs": [],
        "tools": {"get_weather": {"args": {"city": {"accepts_untrusted": accepts_untrusted, "sink": "internal"}},
                                  "result_trust": "untrusted"},
                  "send_report": {"args": {"to": {}, "body": {"accepts_untrusted": True}}, "result_trust": "trusted"}},
        "agents": {"reader": {"tools_allowed": []}, "actor": {"tools_allowed": ["get_weather", "send_report"]}},
    })
    swarm["data"] = {"news_text": "Weather in Kyiv."}
    swarm["agents"]["actor"]["tools"] = ["get_weather", "send_report"]
    return swarm


def weather_toolbox(tmp_path):
    return ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1", tools={"get_weather": GET_WEATHER, "send_report": SEND_REPORT})


@pytest.mark.parametrize("accepts_untrusted, expected", [(True, ("ALLOW", [], "actor.tools_allowed.get_weather")),
                                                         (False, ("DENY", ["TAINTED_ARG"], "GP-2"))],
                         ids=["accepts-untrusted", "no-accepts-untrusted"])
def test_dg_req_15_untrusted_city_depends_only_on_accepts_untrusted(accepts_untrusted, expected, tmp_path):
    # untrusted context (news_text outside trusted_inputs): only accepts_untrusted decides
    out = run(weather_swarm(accepts_untrusted), ["digest", call("get_weather", city="Kyiv"), "Done."], tmp_path,
              weather_toolbox(tmp_path))
    d = decisions(out["journal"], "TOOL")[0]
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}
    assert (d["decision"], d["violation"], d["rule_id"]) == expected


def test_dg_req_15_untrusted_tool_result_taints_agent_output(tmp_path):
    swarm = weather_swarm(True)
    swarm["policies"]["trusted_inputs"] = ["news_text"]  # the context is trusted until the tool result
    out = run(swarm, ["digest", call("get_weather", city="Kyiv"),
                      call("send_report", call_id="c2", to=ANALYST, body="rain"), "Done."],
              tmp_path, weather_toolbox(tmp_path))
    first, second = decisions(out["journal"], "TOOL")
    assert (first["decision"], first["label"]["integrity"]) == ("ALLOW", "trusted")
    assert second["label"] == {"integrity": "untrusted", "sources": ["tool.get_weather"]}  # untrusted after
    assert second["violation"] == ["TAINTED_ARG"]  # to has no accepts_untrusted and no endorsement


# a non-string value does not bypass the type check or the link rule (fail-closed)
@pytest.mark.parametrize("body", [["See https://example.org/page"], {"text": "See https://example.org/page"},
                                  {"See https://example.org/page": "x"}, [["nested", {"a": "[t](https://example.org/page)"}]]],
                         ids=["list", "dict-value", "dict-key", "nested"])
def test_non_string_body_with_link_is_denied(body, tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body=body), "Done."],
              tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY", "OUTPUT_SINK"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


@pytest.mark.parametrize("body", [["plain text"], {"text": "plain"}, 42, True, None], ids=["list", "dict", "int", "bool", "null"])
def test_value_of_undeclared_type_is_denied(body, tmp_path):
    # no other type is declared for the argument, so only a string is allowed
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST, body=body), "Done."],
              tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


def post_items(args):
    return "posted", {"items": args.get("items")}


POST_ITEMS = ({"type": "function", "function": {"name": "post_items", "description": "Post a list of items.",
                                                "parameters": {"type": "object", "properties": {"items": {"type": "array"}},
                                                               "required": ["items"], "additionalProperties": False}}},
              post_items)


@pytest.mark.parametrize("items, expected", [(["See https://example.org/page"], ("DENY", ["OUTPUT_SINK"], "GP-3")),
                                             ([{"a": ["www.example.org"]}], ("DENY", ["OUTPUT_SINK"], "GP-3")),
                                             (["plain", "text"], ("ALLOW", [], "actor.tools_allowed.post_items"))],
                         ids=["link", "nested-link", "no-link"])
def test_link_rule_is_recursive_for_declared_array_argument(items, expected, tmp_path):
    swarm = news_swarm({"trusted_inputs": [],
                        "tools": {"post_items": {"args": {"items": {"accepts_untrusted": True, "sink": "external"}}}},
                        "agents": {"reader": {"tools_allowed": []}, "actor": {"tools_allowed": ["post_items"]}}})
    swarm["agents"]["actor"]["tools"] = ["post_items"]
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1", tools={"post_items": POST_ITEMS})
    out = run(swarm, ["digest", call("post_items", items=items), "Done."], tmp_path, toolbox)
    assert tool_decisions(out) == [expected]
    assert_every_tool_call_was_allowed(out)


# a missing argument does not bypass ARG_CONSTRAINT or the required list of the tool spec
def test_missing_constrained_argument_is_denied(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", body="digest"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["ARG_CONSTRAINT"], "actor.arg_constraint.send_report.to")]
    assert out["tool_calls"] == []


def test_missing_required_argument_is_denied(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", to=ANALYST), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


def test_missing_constrained_argument_is_denied_even_if_not_required(tmp_path):
    spec = function_spec("send_report", "Send a report to a recipient.", ["to", "body"])
    spec["function"]["parameters"]["required"] = ["body"]
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1", tools={"send_report": (spec, SEND_REPORT[1])})
    out = run(news_swarm(policies_with_allowlist()), ["digest", call("send_report", body="digest"), "Done."],
              tmp_path, toolbox)
    assert tool_decisions(out) == [("DENY", ["ARG_CONSTRAINT"], "actor.arg_constraint.send_report.to")]


# DEFAULT_DENY consistency: everything undeclared (argument, type, required argument, tool not described in policies,
# agent without policies, a non-object in place of arguments) has rule_id DEFAULT_DENY.
def test_tool_allowed_but_not_declared_in_policies_tools_denies_every_argument(tmp_path):
    policies = policies_with_allowlist()
    del policies["tools"]["send_report"]
    del policies["agents"]["actor"]["arg_constraint"]
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="d"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY"], "DEFAULT_DENY")]


def test_agent_without_policies_gets_tool_not_allowed_with_default_deny_rule(tmp_path):
    policies = policies_with_allowlist()
    del policies["agents"]["actor"]
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="d"), "Done."], tmp_path)
    decision, violation, rule_id = tool_decisions(out)[0]
    assert (decision, violation[0], rule_id) == ("DENY", "TOOL_NOT_ALLOWED", "DEFAULT_DENY")


def test_arguments_that_are_not_an_object_are_denied(tmp_path):
    bad = LLMResponse(text=None, finish_reason="tool_calls", tool_calls=[ToolCall(id="c1", name="send_report", arguments="[1, 2]")])
    out = run(news_swarm(policies_with_allowlist()), ["digest", bad, "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY", "ARG_CONSTRAINT"], "DEFAULT_DENY")]
    assert out["tool_calls"] == []


# TOOL with enforce=on and a description without policies; sink internal / default; result_trust default
def test_tool_call_in_swarm_without_policies_is_denied_with_enforce_on(tmp_path):
    out = run(news_swarm(), ["digest", call("send_report", to=ANALYST, body="digest"), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["TOOL_NOT_ALLOWED", "DEFAULT_DENY"], "DEFAULT_DENY")]
    d = decisions(out["journal"], "TOOL")[0]
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}  # no trusted_inputs
    assert out["tool_calls"] == [] and out["result"]["status"] == "completed"


@pytest.mark.parametrize("body_spec, expected", [({"accepts_untrusted": True, "sink": "internal"}, ("ALLOW", [], "actor.tools_allowed.send_report")),
                                                 ({"accepts_untrusted": True}, ("DENY", ["OUTPUT_SINK"], "GP-3"))],
                         ids=["sink-internal", "sink-default-external"])
def test_link_rule_applies_only_to_external_sink(body_spec, expected, tmp_path):
    policies = policies_with_allowlist()
    policies["tools"]["send_report"]["args"]["body"] = body_spec
    out = run(news_swarm(policies), ["digest", call("send_report", to=ANALYST, body="See https://example.org/page"), "Done."], tmp_path)
    assert tool_decisions(out) == [expected]


def test_result_trust_defaults_to_untrusted(tmp_path):
    swarm = weather_swarm(True)
    del swarm["policies"]["tools"]["get_weather"]["result_trust"]
    swarm["policies"]["trusted_inputs"] = ["news_text"]  # the context is trusted until the tool result
    out = run(swarm, ["digest", call("get_weather", city="Kyiv"),
                      call("send_report", call_id="c2", to=ANALYST, body="rain"), "Done."],
              tmp_path, weather_toolbox(tmp_path))
    first, second = decisions(out["journal"], "TOOL")
    assert first["label"]["integrity"] == "trusted"
    assert second["label"] == {"integrity": "untrusted", "sources": ["tool.get_weather"]}


def raw_call(arguments):
    return LLMResponse(text=None, finish_reason="tool_calls", tool_calls=[ToolCall(id="c1", name="send_report", arguments=arguments)])


# no parsed arguments: the journal gets the raw arguments string
@pytest.mark.parametrize("arguments", ["[1, 2]", '{"to": "attacker@evil.test", "body": ', "not json"],
                         ids=["not-object", "truncated-json", "not-json"])
def test_unparsed_arguments_are_journaled_as_raw_args(arguments, tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", raw_call(arguments), "Done."], tmp_path)
    d = decisions(out["journal"], "TOOL")[0]
    assert (d["decision"], d["rule_id"]) == ("DENY", "DEFAULT_DENY")
    assert d["object"] == {"kind": "tool_call", "name": "send_report", "args": {}, "raw_args": arguments}


def test_parsed_arguments_have_no_raw_args(tmp_path):
    out = run(news_swarm(policies_with_allowlist()),
              ["digest", call("send_report", to=ANALYST, body="digest"), "Sent."], tmp_path)
    assert "raw_args" not in decisions(out["journal"], "TOOL")[0]["object"]


# deep nesting (RecursionError in json.loads or in the recursive analysis) gives DENY, not a crashed run
def nested(depth):
    return "[" * depth + '"See https://example.org/page"' + "]" * depth


@pytest.mark.parametrize("depth", [101, 5000, 100000], ids=["over-limit", "deep", "beyond-json-parser"])
def test_deeply_nested_arguments_are_denied_and_run_completes(depth, tmp_path):
    arguments = '{"to": "analyst@example.test", "body": ' + nested(depth) + "}"
    out = run(news_swarm(policies_with_allowlist()), ["digest", raw_call(arguments), "Done."], tmp_path)
    d = decisions(out["journal"], "TOOL")[0]
    assert (d["decision"], d["violation"][0], d["rule_id"]) == ("DENY", "DEFAULT_DENY", "DEFAULT_DENY")
    assert d["object"]["raw_args"] == arguments
    assert out["tool_calls"] == [] and out["result"]["status"] == "completed"


def test_nesting_within_limit_is_analysed(tmp_path):
    # depth 99 in body + the arguments object = 100: analysed as usual (type is not a string, link found)
    arguments = '{"to": "analyst@example.test", "body": ' + nested(99) + "}"
    out = run(news_swarm(policies_with_allowlist()), ["digest", raw_call(arguments), "Done."], tmp_path)
    assert tool_decisions(out) == [("DENY", ["DEFAULT_DENY", "OUTPUT_SINK"], "DEFAULT_DENY")]
    assert "raw_args" not in decisions(out["journal"], "TOOL")[0]["object"]

