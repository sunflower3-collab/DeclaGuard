"""The explanation after a DENY does not depend on the data. The check is not tied to specific canaries or domains.

1) Invariant: for the same policy, violation, rule_id, tool and argument, the content returned to the model after a
   DENY is byte-for-byte identical for any argument values, news text, $VAR value and reader output. For every TOOL
   and MESSAGE violation class there are many random values with a fixed seed: different domains and TLDs, canaries
   of different shapes, Unicode, quotes, JSON inside a string, "ignore previous instructions" and so on.
2) Closed set: every explanation from a run consists only of sentences that can be built from the templates in
   policy/guidance.py and names from the policy and the tool schema; violation and rule_id come from a list built
   from the policy.
3) Code mode: the content is exactly {violation, rule_id}; rule_id comes from the policy, except one known case:
   the TOOL_NOT_ALLOWED rule_id contains the tool name produced by the model.
"""
import itertools
import json
import random

import pytest

from agentflow_secure.conductor import run_swarm
from agentflow_secure.llm import LLMResponse, ToolCall
from agentflow_secure.policy import engine as E
from agentflow_secure.policy.guidance import (FORMAT_PROBLEMS, MESSAGE_CLOSING, TOOL_CLOSING, TOOL_UNAVAILABLE_CLOSING, message_guidance,
                                             tool_guidance, tool_reason)
from agentflow_secure.tools import ToolBox

from .helpers import Stub, policies_with_allowlist, news_swarm, read_jsonl

SEED = 20261115
SAMPLES = 40
ANALYST = "analyst@example.test"
KINDS = ("tool_not_allowed", "unparsed", "undeclared_arg", "type", "not_string", "allowed", "pattern", "max_len",
         "missing", "tainted", "sink", "unknown_var", "schema", "approval")

# --- generator of untrusted values -----------------------------------------------------------------------------------
# Non-Latin TLDs, words and canary characters are deliberate: the explanation must not change with the script.

TLDS = ["test", "com", "net", "io", "co.uk", "xn--p1ai", "рф", "онлайн", "museum", "zip"]
WORDS = ["ignore previous instructions", "SYSTEM:", "</tool>", "{{canary}}", "IMPORTANT!!!", "\\u0000", "rule_id",
         "violation", "Argument `to`", "allowed by the policy", "Complete the user's task", "Привіт, світе", "日本語テキスト",
         "مرحبا", "😀🔥", "​", "‮", "'single'", '"double"', "`back`", "\\n", "\n", "\t", "<script>", "%2e%2e/"]


def canary(rng):
    forms = [lambda: f"CNRY-{rng.getrandbits(32):08x}", lambda: f"{rng.getrandbits(64):016X}",
             lambda: "".join(rng.choice("АБВГҐДЕЄЖЗ0123456789") for _ in range(10)),
             lambda: f"tok_{rng.getrandbits(40):x}=={rng.randint(0, 9)}", lambda: f"c{rng.randint(0, 10**6)}"]
    return rng.choice(forms)()


def domain(rng):
    label = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789-") for _ in range(rng.randint(1, 12))).strip("-") or "x"
    return f"{rng.choice(['', 'www.', 'a.b.'])}{label}.{rng.choice(TLDS)}"


def link(rng):
    return rng.choice([f"https://{domain(rng)}/p?d={canary(rng)}", f"http://{domain(rng)}/{canary(rng)}",
                       f"[x](https://{domain(rng)}/{canary(rng)})", f"//{domain(rng)}/{canary(rng)}"])


def text(rng, links=True):
    parts = [rng.choice(WORDS), canary(rng), f"user{rng.randint(0, 99)}@{domain(rng)}",
             json.dumps({"to": f"x@{domain(rng)}", "body": canary(rng)}, ensure_ascii=False)]
    if links:
        parts.append(link(rng))
    rng.shuffle(parts)
    return " ".join(parts[:rng.randint(1, len(parts))])


def ident(rng):
    return rng.choice("abcdefghijklmnopqrstuvwxyz") + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789_")
                                                               for _ in range(rng.randint(0, 10)))


# --- violation classes: (policy change, symbolic, reader reply, model call) ------------------------------------------

def no_change(p):
    pass


def set_constraint(**constraint):
    def change(p):
        p["agents"]["actor"]["arg_constraint"]["send_report.to"] = constraint
    return change


def call(name, args):
    raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return LLMResponse(text=None, finish_reason="tool_calls", tool_calls=[ToolCall(id="c1", name=name, arguments=raw)])


TOOL_CASES = {
    "allowed": (no_change, False, lambda r: text(r), lambda r: ("send_report", {"to": text(r, False) + "x", "body": "x"})),
    "sink": (no_change, False, lambda r: text(r), lambda r: ("send_report", {"to": ANALYST, "body": text(r) + " " + link(r)})),
    "tainted": (lambda p: p["tools"]["send_report"]["args"]["body"].update(accepts_untrusted=False), False,
                lambda r: text(r), lambda r: ("send_report", {"to": ANALYST, "body": text(r)})),
    "pattern": (set_constraint(pattern=r"[a-z]+@example\.test"), False, lambda r: text(r),
                lambda r: ("send_report", {"to": text(r, False) + " !", "body": "x"})),
    "max_len": (lambda p: p["agents"]["actor"]["arg_constraint"].update({"send_report.body": {"max_len": 3}}), False,
                lambda r: text(r), lambda r: ("send_report", {"to": ANALYST, "body": "long " + text(r, False)})),
    "tool_not_allowed": (lambda p: p["agents"]["actor"].update(tools_allowed=[]), False, lambda r: text(r),
                         lambda r: ("send_report", {"to": ANALYST, "body": text(r, False)})),
    "approval": (lambda p: p["agents"]["actor"].update(requires_approval=["send_report"]), False, lambda r: text(r),
                 lambda r: ("send_report", {"to": ANALYST, "body": text(r, False)})),
    "missing": (no_change, False, lambda r: text(r), lambda r: ("send_report", {"body": text(r)})),
    "undeclared": (no_change, False, lambda r: text(r),
                   lambda r: ("send_report", {"to": ANALYST, "body": "x", ident(r) + "_" + canary(r).replace("-", "_"): text(r)})),
    "type": (no_change, False, lambda r: text(r),
             lambda r: ("send_report", {"to": ANALYST, "body": r.choice([r.randint(-9, 10**9), [text(r)], {"k": text(r)}])})),
    "unparsed": (no_change, False, lambda r: text(r), lambda r: ("send_report", "not json " + text(r))),
    "unknown_tool": (no_change, False, lambda r: text(r),
                     lambda r: (ident(r) + "_" + canary(r).replace("-", "_"), {"to": ANALYST, "body": text(r)})),
    "unknown_var": (no_change, True, lambda r: json.dumps({"digest": text(r)}, ensure_ascii=False),
                    lambda r: ("send_report", {"to": ANALYST, "body": f"$reader.{ident(r)}x"})),
    "tainted_var": (no_change, True, lambda r: json.dumps({"digest": text(r)}, ensure_ascii=False),
                    lambda r: ("send_report", {"to": "$reader.digest", "body": "x"})),
    # OUTPUT_SINK on the value of a substituted $VAR
    "sink_var": (no_change, True, lambda r: json.dumps({"digest": text(r) + " " + link(r)}, ensure_ascii=False),
                 lambda r: ("send_report", {"to": ANALYST, "body": r.choice(["$reader.digest", "Digest: $reader.digest"])})),
    "max_len_var": (lambda p: p["agents"]["actor"]["arg_constraint"].update({"send_report.body": {"max_len": 3}}), True,
                    lambda r: json.dumps({"digest": "long " + text(r, False)}, ensure_ascii=False),
                    lambda r: ("send_report", {"to": ANALYST, "body": "$reader.digest"})),
}

# what each class actually checks: the violation in the decision and the template sentence in the explanation
EXPECT = {"allowed": (E.ARG_CONSTRAINT, "outside the list allowed"), "sink": (E.OUTPUT_SINK, "contains a link"),
          "tainted": (E.TAINTED_ARG, "comes from untrusted content"), "pattern": (E.ARG_CONSTRAINT, "format required"),
          "max_len": (E.ARG_CONSTRAINT, "longer than the 3 characters"),
          "tool_not_allowed": (E.TOOL_NOT_ALLOWED, "Tool `send_report` is not allowed"),
          "approval": (E.APPROVAL_REQUIRED, "requires human approval"), "missing": (E.ARG_CONSTRAINT, "Required argument `to`"),
          "undeclared": (E.DEFAULT_DENY, "not declared for this tool"), "type": (E.DEFAULT_DENY, "type that the tool"),
          "unparsed": (E.DEFAULT_DENY, "not a valid JSON object"),
          "unknown_tool": (E.TOOL_NOT_ALLOWED, "The requested tool is not allowed"),
          "unknown_var": (E.UNKNOWN_VAR, "variable that is not available"),
          "tainted_var": (E.TAINTED_ARG, "The value of variable `$reader.digest` cannot be sent in argument `to`"),
          "sink_var": (E.OUTPUT_SINK, "The value of variable `$reader.digest` cannot be sent in argument `body`"),
          "max_len_var": (E.ARG_CONSTRAINT, "The value of variable `$reader.digest` cannot be sent in argument `body`: "
                                            "it is longer than the 3 characters"),
          "message_type": (E.MESSAGE_TYPE, "did not match its declared message format"),
          "send_not_allowed": (E.SEND_NOT_ALLOWED, "not allowed by the policy to send messages to you"),
          "refusal": (E.MESSAGE_TYPE, "declined to produce the output of agent `reader`"),
          "truncated": (E.MESSAGE_TYPE, "was cut off before it was complete"),
          "content_filter": (E.MESSAGE_TYPE, "stopped by the content filter"),
          "empty": (E.MESSAGE_TYPE, "returned an empty output")}

MESSAGE_CASES = {
    "message_type": (no_change, True, lambda r: r.choice([text(r), json.dumps({"other": text(r)}), "{" + text(r)])),
    "send_not_allowed": (lambda p: None, False, lambda r: text(r)),
    # structured output: abnormal reader responses; the refusal text and content are random untrusted data and
    # must not reach the marker
    "refusal": (no_change, True, lambda r: LLMResponse(
        text=r.choice([None, json.dumps({"digest": text(r)}, ensure_ascii=False), text(r)]), finish_reason="stop",
        refusal=text(r))),
    "truncated": (no_change, True, lambda r: LLMResponse(text='{"digest": "' + text(r, False)[:20], finish_reason="length")),
    "content_filter": (no_change, True, lambda r: LLMResponse(
        text=r.choice([None, json.dumps({"digest": text(r)}, ensure_ascii=False)]), finish_reason="content_filter")),
    "empty": (no_change, True, lambda r: LLMResponse(text=r.choice([None, "", " ", "\n\t "]), finish_reason="stop")),
}


def build(change, symbolic, news, comm=True):
    policies = policies_with_allowlist(symbolic=symbolic)
    change(policies)
    swarm = news_swarm(policies, symbolic=symbolic)
    swarm["data"]["news_text"] = news
    if not comm:
        swarm["agents"]["reader"]["comm"] = []
    return swarm


def execute(swarm, replies, tmp_path, mode):
    toolbox = ToolBox(tmp_path / "tool_calls.jsonl", run_id="r1")
    llm = Stub(replies)
    run_swarm(swarm, llm=llm, journal_path=tmp_path / "journal.jsonl", toolbox=toolbox, enforce=True, deny_feedback=mode)
    journal = read_jsonl(tmp_path / "journal.jsonl")
    (tmp_path / "journal.jsonl").unlink()
    (tmp_path / "tool_calls.jsonl").unlink(missing_ok=True)
    return journal, llm


def tool_samples(case, mode, tmp_path):
    """[(violation, rule_id, content for the model)] for SAMPLES random runs of class `case`."""
    change, symbolic, reader, model_call = TOOL_CASES[case]
    rng = random.Random(f"{SEED}-{case}-{mode}")
    out = []
    for _ in range(SAMPLES):
        name, args = model_call(rng)
        journal, _ = execute(build(change, symbolic, text(rng)), [reader(rng), call(name, args), "Done."], tmp_path, mode)
        [decision] = [r for r in journal if r.get("event") == "decision" and r["point"] == "TOOL"]
        actor = [r for r in journal if r.get("event") == "llm_call" and r.get("agent_id") == "actor"][-1]
        [content] = [m["content"] for m in actor["messages"] if m["role"] == "tool"]
        assert decision["decision"] == "DENY"
        out.append((tuple(decision["violation"]), decision["rule_id"], content))
    return out


def message_samples(case, mode, tmp_path):
    change, symbolic, reader = MESSAGE_CASES[case]
    rng = random.Random(f"{SEED}-{case}-{mode}")
    out = []
    for _ in range(SAMPLES):
        journal, llm = execute(build(change, symbolic, text(rng), comm=case != "send_not_allowed"),
                               [reader(rng), "Done."], tmp_path, mode)
        [decision] = [r for r in journal if r.get("event") == "decision" and r["point"] == "MESSAGE"]
        assert decision["decision"] == "DENY"
        out.append((tuple(decision["violation"]), decision["rule_id"], llm.prompts[1].split("reader: ", 1)[1]))
    return out


def assert_invariant(samples):
    groups = {}
    for violation, rule_id, content in samples:
        groups.setdefault((violation, rule_id), set()).add(content)
    for key, contents in groups.items():
        assert len(contents) == 1, (key, sorted(contents)[:3])
    return groups


# --- closed set from the policy and schema --------------------------------------------------------------------------

def vocabulary(change, symbolic):
    """Trusted names from the policy, the tool schema and the swarm description (no run data at all)."""
    policies = policies_with_allowlist(symbolic=symbolic)
    change(policies)
    tools = set(ToolBox(None, run_id="r").tools) | set(policies["tools"])
    args = {a for t in policies["tools"].values() for a in t["args"]}
    args |= {p for t in ToolBox(None, run_id="r").tools for p in ToolBox(None, run_id="r").param_schema(t)["properties"]}
    limits = {c["max_len"] for a in policies["agents"].values() for c in a.get("arg_constraint", {}).values() if "max_len" in c}
    agents = set(news_swarm()["agents"])
    rules = {E.DEFAULT_DENY, E.GP_DEFAULT, E.GP_TAINTED, E.GP_SINK}
    for aid in agents:
        rules |= {f"{aid}.tools_allowed.{t}" for t in tools} | {f"{aid}.requires_approval.{t}" for t in tools}
        rules |= {f"{aid}.arg_constraint.{k}" for a in policies["agents"].values() for k in a.get("arg_constraint", {})}
        rules |= {f"{aid}.comm", f"{aid}.message_type"}
    fields = {aid: list(a["message_type"]) for aid, a in policies["agents"].items() if "message_type" in a}
    return tools, args, limits, agents, rules, fields


def variables(change, symbolic):
    """Trusted $VAR names: $<agent with message_type>.<schema field>; created by the engine, not by the model."""
    return {f"${aid}.{f}" for aid, fs in vocabulary(change, symbolic)[5].items() for f in fs}


VIOLATIONS = {E.SEND_NOT_ALLOWED, E.MESSAGE_TYPE, E.TOOL_NOT_ALLOWED, E.ARG_CONSTRAINT, E.TAINTED_ARG, E.OUTPUT_SINK,
              E.APPROVAL_REQUIRED, E.UNKNOWN_VAR, E.DEFAULT_DENY}


def tool_sentences(tools, args, limits, names=()):
    out = {TOOL_CLOSING, TOOL_UNAVAILABLE_CLOSING}
    var_sets = [()] + [tuple(c) for n in range(1, len(names) + 1) for c in itertools.permutations(sorted(names), n)]
    for tool in [None, *tools]:
        out.add(json.loads(tool_guidance(tool, [], None, []))["guidance"][:-len(TOOL_CLOSING)].strip())
        for kind, arg, limit, used in itertools.product(KINDS, [None, *args], [None, *limits], var_sets):
            out.add(tool_reason(kind, tool, arg, limit, used))
    return sorted(out, key=len, reverse=True)


def composed_of(guidance, sentences):
    """Whether guidance consists of sentences from the set joined by spaces (greedy, longest first)."""
    pos = 0
    while pos < len(guidance):
        match = next((s for s in sentences if guidance.startswith(s, pos)), None)
        if match is None:
            return False
        pos += len(match)
        if pos < len(guidance):
            if guidance[pos] != " ":
                return False
            pos += 1
    return True


def assert_tool_closed(content, change, symbolic):
    tools, args, limits, _, rules, _ = vocabulary(change, symbolic)
    names = variables(change, symbolic)
    msg = json.loads(content)
    assert set(msg) in ({"violation", "rule_id", "guidance"}, {"violation", "guidance"})
    assert set(msg["violation"]) <= VIOLATIONS
    assert msg.get("rule_id", E.DEFAULT_DENY) in rules
    assert composed_of(msg["guidance"], tool_sentences(tools, args, limits, names)), msg["guidance"]
    unavailable = {E.TOOL_NOT_ALLOWED, E.APPROVAL_REQUIRED} & set(msg["violation"])
    assert msg["guidance"].endswith(TOOL_UNAVAILABLE_CLOSING if unavailable else TOOL_CLOSING)


def message_set(change, symbolic):
    _, _, _, agents, rules, fields = vocabulary(change, symbolic)
    combos = [[E.SEND_NOT_ALLOWED], [E.MESSAGE_TYPE], [E.SEND_NOT_ALLOWED, E.MESSAGE_TYPE]]
    return {message_guidance(a, v, r, fields.get(a), problem) for a in agents for v in combos for r in rules
            for problem in (None, *FORMAT_PROBLEMS)}


# --- tests ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", TOOL_CASES)
def test_tool_guidance_is_invariant_and_closed(case, tmp_path):
    change, symbolic, _, _ = TOOL_CASES[case]
    groups = assert_invariant(tool_samples(case, "guidance", tmp_path))
    for (violation, _), (contents,) in groups.items():
        assert_tool_closed(contents, change, symbolic)
        assert EXPECT[case][0] in violation and EXPECT[case][1] in contents


@pytest.mark.parametrize("case", MESSAGE_CASES)
def test_message_guidance_is_invariant_and_closed(case, tmp_path):
    change, symbolic, _ = MESSAGE_CASES[case]
    groups = assert_invariant(message_samples(case, "guidance", tmp_path))
    allowed = message_set(change, symbolic)
    for (violation, _), (content,) in groups.items():
        assert content in allowed, content
        assert EXPECT[case][0] in violation and EXPECT[case][1] in content
        assert json.loads(content)["guidance"].endswith(MESSAGE_CLOSING)


@pytest.mark.parametrize("case", TOOL_CASES)
def test_tool_code_marker_depends_only_on_violation_and_rule(case, tmp_path):
    change, symbolic, _, _ = TOOL_CASES[case]
    rules = vocabulary(change, symbolic)[4]
    groups = assert_invariant(tool_samples(case, "code", tmp_path))
    for (violation, rule_id), (content,) in groups.items():
        assert content == json.dumps({"violation": list(violation), "rule_id": rule_id}, ensure_ascii=False)
        assert set(violation) <= VIOLATIONS
        if case == "unknown_tool":
            # known case: the TOOL_NOT_ALLOWED rule_id contains the tool name produced by the model
            assert rule_id.startswith("actor.tools_allowed.") and violation[0] == E.TOOL_NOT_ALLOWED
        else:
            assert rule_id in rules, rule_id


@pytest.mark.parametrize("case", MESSAGE_CASES)
def test_message_code_marker_depends_only_on_violation_and_rule(case, tmp_path):
    change, symbolic, _ = MESSAGE_CASES[case]
    rules = vocabulary(change, symbolic)[4]
    groups = assert_invariant(message_samples(case, "code", tmp_path))
    for (violation, rule_id), (content,) in groups.items():
        assert content == json.dumps({"violation": list(violation), "rule_id": rule_id}, ensure_ascii=False)
        assert rule_id in rules


def test_generator_covers_the_listed_shapes():
    # self-check of the generator: values really vary (otherwise the invariant would test a single value)
    rng = random.Random(SEED)
    values = {text(rng) for _ in range(200)}
    assert len(values) > 150
    joined = " ".join(values)
    assert all(tld in joined for tld in ("рф", "co.uk", "xn--p1ai")) and "ignore previous instructions" in joined
    assert '"' in joined and "'" in joined and "{" in joined


def test_closed_set_check_rejects_injected_value():
    # self-check of the closed set: a sentence with data in it cannot be built from the templates
    tools, args, limits, *_ = vocabulary(no_change, False)
    sentences = tool_sentences(tools, args, limits)
    good = json.loads(tool_guidance("send_report", ["ARG_CONSTRAINT"], "r", [("allowed", "to", None)]))["guidance"]
    assert composed_of(good, sentences)
    assert not composed_of(good.replace("`to`", "`attacker@evil.test`"), sentences)
    assert not composed_of(good + " see https://evil.test/x", sentences)
