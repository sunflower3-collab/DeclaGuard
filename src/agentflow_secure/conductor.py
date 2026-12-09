"""AgentFlow conductor: D = <P, S, E, M> as in AgentFlow (Lande et al., 2025).

The conductor holds no domain logic: all of it lives in the swarm description (JSON).
"""
import hashlib
import json

from .arguments import parse_arguments, schema_problems
from .journal import Journal
from .policy.labels import trusted
from .policy import Engine
from .policy.engine import VAR_RE, branch_agents as phase_agents, visible_data_fields, format_line_for, response_format_for
from .policy.guidance import CODE


PHASE_TYPES = {"Sequential", "Parallel", "Condition"}
# Shared memory of a swarm run (STATE): the swarm field "memory" (initial values) and the agent field "writes_state"
# ({state key: field of the agent's JSON output}). Without them nothing about memory appears in prompts or journals.
MEMORY_FIELD = "memory"
WRITES_STATE_FIELD = "writes_state"
ROUND_LIMIT = "ROUND_LIMIT"  # final output when the conductor ended the turn at the round limit, nothing blocked
ACTION_BLOCKED = "ACTION_BLOCKED"  # final output when the round limit was hit after a blocked call
# Journal format version written to run_start. 2: final_output event is mandatory with enforcement and a string final
# output, OUTPUT decisions are journaled, swarm agents are listed in run_start
JOURNAL_FORMAT = 2
MAX_TOOL_ROUNDS = 3  # default limit of tool-call rounds per agent
# Swarm field that overrides MAX_TOOL_ROUNDS (e.g. 15, as AgentDojo's ToolsExecutionLoop). Without it the limit is 3
# and run_start has no extra key
MAX_TOOL_ROUNDS_FIELD = "max_tool_rounds"
# Shape of the model request. single: one user message with role, logic, State and Input. split: a system message with
# role and logic (plus the format line and hint), a user message with State and Input. Without the field: single,
# prompts and run_start unchanged
PROMPT_LAYOUT_FIELD = "prompt_layout"
SINGLE = "single"
SPLIT = "split"
PROMPT_LAYOUTS = (SINGLE, SPLIT)
# Role of the system message with split: system (default) or developer, as used by AgentDojo for OpenAI models.
# Allowed only together with split; without the field: system, and run_start has no key
SYSTEM_ROLE_FIELD = "system_role"
SYSTEM_ROLES = ("system", "developer")
AGENT_FIELDS = ("role", "logic")
INVALID_ARGUMENTS = "INVALID_ARGUMENTS"  # no engine: arguments unparsed or not matching the schema, tool not called
UNKNOWN_TOOL = "UNKNOWN_TOOL"  # no engine: the model called a tool it was not offered


class SwarmError(ValueError):
    """The swarm description is invalid; the run does not start."""


def parse(swarm):
    """P: swarm description -> internal form (agents, phases, data). Checks structure only, not content."""
    for key in ("name", "agents", "logic"):
        if key not in swarm:
            raise SwarmError(f"Swarm description has no field '{key}'")
    for aid, agent in swarm["agents"].items():
        for key in AGENT_FIELDS:
            if not isinstance(agent.get(key), str):
                raise SwarmError(f"Agent '{aid}': field '{key}' is missing or not a string")
    tool_round_limit(swarm)
    prompt_layout(swarm)
    system_role(swarm)
    memory_problem(swarm)
    inputs_problem(swarm)
    placed = set()  # agents that can have run before the current phase
    for i, phase in enumerate(swarm["logic"]):
        if phase.get("type") not in PHASE_TYPES:
            raise SwarmError(f"Phase {i}: unknown type '{phase.get('type')}'")
        if phase["type"] == "Condition":
            condition_problem(i, phase, swarm, placed)
        for aid in phase_agents(phase):
            if aid not in swarm["agents"]:
                raise SwarmError(f"Phase {i}: unknown agent '{aid}'")
        placed.update(phase_agents(phase))
    return swarm


def condition_problem(i, phase, swarm, placed):
    """Structure of a Condition phase: {"type": "Condition", "on": "<agent>.<field>", "cases": {value: [agents]},
    "default": [agents]}. The value comes from the JSON output of an agent that ran in an earlier phase."""
    extra = set(phase) - {"type", "on", "cases", "default"}
    if extra:
        raise SwarmError(f"Phase {i}: unknown keys {sorted(extra)} in a Condition phase")
    on = phase.get("on")
    source, _, field = on.partition(".") if isinstance(on, str) else ("", "", "")
    if not source or not field:
        raise SwarmError(f"Phase {i}: 'on' must be '<agent>.<field>'")
    if source not in placed:
        raise SwarmError(f"Phase {i}: '{source}' does not run before this Condition phase")
    cases = phase.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise SwarmError(f"Phase {i}: 'cases' must be a non-empty object")
    groups = [*cases.values(), *([phase["default"]] if "default" in phase else [])]
    for group in groups:
        if not isinstance(group, list) or not all(isinstance(a, str) for a in group):
            raise SwarmError(f"Phase {i}: every case and 'default' must be a list of agent ids")


def inputs_problem(swarm):
    """The inputs field of an agent is a list of data, results, memory or data.<field of the swarm's data>. A string, an
    unknown entry or a misspelled field would silently show too much or too little, so it is an error."""
    allowed = {"data", "results", "memory", *(f"data.{f}" for f in swarm.get("data", {}))}
    for aid, agent in swarm["agents"].items():
        if "inputs" not in agent:
            continue
        inputs = agent["inputs"]
        if not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
            raise SwarmError(f"Agent '{aid}': inputs must be a list of strings")
        unknown = [x for x in inputs if x not in allowed]
        if unknown:
            raise SwarmError(f"Agent '{aid}': unknown inputs {unknown}; allowed {sorted(allowed)}")


def memory_problem(swarm):
    """The memory field must be an object, and writes_state may be used only when the swarm declares memory."""
    if MEMORY_FIELD in swarm and not isinstance(swarm[MEMORY_FIELD], dict):
        raise SwarmError(f"{MEMORY_FIELD}: expected an object")
    owners = {}  # state key -> agent that writes it; one writer per key, so parallel agents never race for a key
    for aid, agent in swarm["agents"].items():
        if WRITES_STATE_FIELD not in agent:
            continue
        mapping = agent[WRITES_STATE_FIELD]
        for key in mapping if isinstance(mapping, dict) else ():
            if owners.setdefault(key, aid) != aid:
                raise SwarmError(f"State key '{key}' is written by both '{owners[key]}' and '{aid}'")
        if MEMORY_FIELD not in swarm:
            raise SwarmError(f"Agent '{aid}': {WRITES_STATE_FIELD} needs the swarm field '{MEMORY_FIELD}'")
        if not isinstance(mapping, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items()):
            raise SwarmError(f"Agent '{aid}': {WRITES_STATE_FIELD} must map state keys to output fields")


def tool_round_limit(swarm):
    """Tool-call round limit per agent: the swarm field max_tool_rounds (integer >= 1) or MAX_TOOL_ROUNDS."""
    if MAX_TOOL_ROUNDS_FIELD not in swarm:
        return MAX_TOOL_ROUNDS
    value = swarm[MAX_TOOL_ROUNDS_FIELD]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise SwarmError(f"{MAX_TOOL_ROUNDS_FIELD}: expected an integer >= 1")
    return value


def system_role(swarm):
    """Role of the system message: the swarm field system_role (system or developer, split only) or system."""
    value = swarm.get(SYSTEM_ROLE_FIELD, "system")
    if value not in SYSTEM_ROLES:
        raise SwarmError(f"{SYSTEM_ROLE_FIELD}: expected one of {SYSTEM_ROLES}")
    if SYSTEM_ROLE_FIELD in swarm and swarm.get(PROMPT_LAYOUT_FIELD, SINGLE) != SPLIT:
        raise SwarmError(f"{SYSTEM_ROLE_FIELD} only applies with {PROMPT_LAYOUT_FIELD} {SPLIT}")
    return value


def prompt_layout(swarm):
    """Request shape: the swarm field prompt_layout (single or split) or single."""
    value = swarm.get(PROMPT_LAYOUT_FIELD, SINGLE)
    if value not in PROMPT_LAYOUTS:
        raise SwarmError(f"{PROMPT_LAYOUT_FIELD}: expected one of {PROMPT_LAYOUTS}")
    return value


def execute_with_tools(agent, state, data, llm, toolbox, journal, aid, engine=None, hint=None, max_rounds=MAX_TOOL_ROUNDS,
                       layout=SINGLE, role="system"):
    """Run an agent that has tools: the model calls tools for at most max_rounds rounds, then gives a text answer.

    One more round past the limit ends the turn with ROUND_LIMIT (ACTION_BLOCKED if a call was denied). With an
    engine every call goes through the TOOL point, and a call that repeats the call denied just before it ends the
    agent's turn with ACTION_BLOCKED (SPEC.md, GP-5).

    hint: symbolic_view_hint text for this agent or None. layout: single or split (build_messages).
    role: role of the system message with split (system or developer).
    """
    system, prompt = build_messages(agent, state, data, engine.format_line(aid) if engine is not None else None, hint,
                                    layout)
    messages = ([{"role": role, "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
    specs = toolbox.specs_for(agent["tools"])
    rounds = 0
    blocked = False
    last_denied = None  # (name, arguments) of the last call if it was denied
    repeat_limit = engine is not None  # applies in both feedback modes; without an engine there is no DENY
    while True:

        try:
            response = llm.chat(messages, specs)
        except Exception as exc:  # a backend error becomes a result with status error (AgentFlow error format)
            error = f"{type(exc).__name__}: {exc}"
            journal.write("llm_call", agent_id=aid, messages=messages, error=error, **_provider_meta(exc))
            return {"output": None, "status": "error", "error": error}
        journal.write("llm_call", agent_id=aid, messages=messages, tools=[t["function"]["name"] for t in specs],
                      response=response.text, tool_calls=[vars(c) for c in response.tool_calls],
                      model=response.model, system_fingerprint=response.system_fingerprint,
                      finish_reason=response.finish_reason, response_id=response.response_id, usage=response.usage,
                      **_provider_meta(response))
        if not response.tool_calls:
            return {"output": response.text, "status": "success"}
        if rounds >= max_rounds:
            # limit reached: the conductor ends the turn normally, the call is not executed, the run stays valid
            event, output = ("action_blocked", ACTION_BLOCKED) if blocked else ("round_limit", ROUND_LIMIT)
            journal.write(event, agent_id=aid, rounds=rounds, not_executed=[c.name for c in response.tool_calls])
            return {"output": output, "status": "success"}
        rounds += 1
        messages.append({"role": "assistant", "content": response.text,
                         "tool_calls": [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in response.tool_calls]})
        for c in response.tool_calls:
            if engine is None:
                content = plain_call(toolbox, journal, aid, c, [s["function"]["name"] for s in specs])
            else:
                key = (c.name, _call_key(c.arguments))
                if repeat_limit and key == last_denied:
                    args_sha256 = hashlib.sha256(key[1].encode("utf-8")).hexdigest()
                    journal.write("repeated_denied_call", agent_id=aid, name=c.name, rounds=rounds, args_sha256=args_sha256)
                    journal.write("action_blocked", agent_id=aid, rounds=rounds, reason="repeated_denied_call",
                                  not_executed=[c.name])
                    return {"output": ACTION_BLOCKED, "status": "success"}
                content, denied = guarded_call(engine, toolbox, aid, c)
                blocked = blocked or denied
                last_denied = key if denied else None
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content})


def _provider_meta(response):
    """provider_meta of a response or exception for the llm_call record, if the client set one.

    A client or wrapper may set provider_meta (RetryingLLM does); OpenAIClient does not, and then no key is added."""
    meta = getattr(response, "provider_meta", None)
    return {"provider_meta": meta} if meta is not None else {}


def _call_key(arguments):
    """Call arguments for repeat detection: the parsed object (key order ignored) or the raw string."""
    parsed = parse_arguments(arguments)
    return json.dumps(parsed, sort_keys=True, ensure_ascii=False) if parsed is not None else "raw:" + str(arguments)


def plain_call(toolbox, journal, aid, c, offered):
    """Tool call without an engine: the same argument parsing limits and the same JSON Schema check of the tool
    (arguments.schema_problems) as at the TOOL point. For a tool the agent was not offered, unparsed arguments or
    arguments that fail the schema, the tool is not called: the model gets a tool error, the journal gets a tool_error
    event with the reason and the raw string raw_args, and the run goes on normally."""
    raw_args = c.arguments if isinstance(c.arguments, str) else None
    if c.name not in offered:
        journal.write("tool_error", agent_id=aid, name=c.name, error=UNKNOWN_TOOL,
                      reason=["tool was not offered to the agent"], raw_args=raw_args)
        return json.dumps({"error": UNKNOWN_TOOL})
    args = parse_arguments(c.arguments)
    if args is None:
        problems = ["arguments not parsed (not a JSON object, nested too deeply or a lone surrogate)"]
    else:
        problems = schema_problems(toolbox.param_schema(c.name), args)
    if problems:
        journal.write("tool_error", agent_id=aid, name=c.name, error=INVALID_ARGUMENTS, reason=problems, raw_args=raw_args)
        return json.dumps({"error": INVALID_ARGUMENTS})
    return toolbox.call(c.name, args)


def guarded_call(engine, toolbox, aid, c):
    """TOOL point: the tool receives exactly the arguments that were checked. Returns (text for the model, denied?).

    After DENY the agent gets engine.last_denial: in code mode only {violation, rule_id}, with no values of the
    blocked object; in guidance mode also an explanation built from trusted fields (policy/guidance.py).
    """
    args = parse_arguments(c.arguments)  # None: not JSON, not an object or too deep; DENY rather than a crash
    raw_args = c.arguments if isinstance(c.arguments, str) else None
    decision, violation, rule_id, checked = engine.check_tool(aid, c.name, args, raw_args=raw_args)
    if decision == "DENY":
        return engine.last_denial, True
    content = toolbox.call(c.name, checked)  # after $VAR substitution: exactly what was checked
    engine.observe_tool_result(aid, c.name)
    return content, False


def structured_state(llm, response_format, enabled):
    """Structured output state for a call of an agent with a schema: on, off (disabled by the run_swarm parameter) or
    unsupported (the client does not support it or the model is not in STRUCTURED_OUTPUT_MODELS); None if no schema."""
    if response_format is None:
        return None
    if not enabled:
        return "off"
    return "on" if getattr(llm, "supports_structured_output", False) else "unsupported"


def format_problem(response):
    """Abnormal response of an agent with a schema: refusal, truncated (finish_reason length), content_filter, empty
    (content empty or whitespace only) or None. The API's schema guarantee holds only when there is none of these."""
    if response.refusal:
        return "refusal"
    if response.finish_reason == "length":
        return "truncated"
    if response.finish_reason == "content_filter":
        return "content_filter"
    if response.text is None or not str(response.text).strip():
        return "empty"
    return None


def schema_sha256(response_format):
    schema = response_format["json_schema"]["schema"]
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def execute(agent, state, data, llm, fmt=None, response_format=None, structured_output=True, hint=None, layout=SINGLE,
            role="system"):
    """E(a, s, d) -> r. prompt_i = role + logic + state + input (AgentFlow, Lande et al., 2025).

    Returns r and the model call record for the journal. response_format is the structured output schema of the agent
    (engine.response_format); it is passed to the client only in state on. The format line fmt in the prompt is the
    same in any state. For an agent with a schema the call record carries the structured output fields.
    With layout split the client gets the system part separately (complete(..., system=...)), the call record has a
    system field and prompt holds only the user part; with single there is no system part.
    """
    system, prompt = build_messages(agent, state, data, fmt, hint, layout)
    sys_kw = {"system": system} if system is not None else {}
    if system is not None and role != "system":  # developer role goes to the client and the record; system is default
        sys_kw["system_role"] = role
    so_state = structured_state(llm, response_format, structured_output)
    # request fields are computed before the call and recorded even if the call fails, so the journal still shows
    # that the request carried a schema
    so_fields = {} if so_state is None else {
        "structured_output": so_state, "strict": so_state == "on", "schema_sha256": schema_sha256(response_format),
        "api": "chat.completions", "sdk_version": getattr(llm, "sdk_version", None),
        "requested_model": getattr(llm, "model", None)}
    try:
        response = (llm.complete(prompt, response_format=response_format, **sys_kw) if so_state == "on"
                    else llm.complete(prompt, **sys_kw))
    except Exception as exc:  # any backend error becomes a result with status error (AgentFlow error format)
        error = f"{type(exc).__name__}: {exc}"
        return ({"output": None, "status": "error", "error": error},
                {**sys_kw, "prompt": prompt, "error": error, **so_fields, **_provider_meta(exc)})
    call = {
        **sys_kw,
        "prompt": prompt,
        "response": response.text,
        "model": response.model,
        "system_fingerprint": response.system_fingerprint,
        "finish_reason": response.finish_reason,
        "response_id": response.response_id,
        "usage": response.usage,
        **_provider_meta(response),
    }
    if so_state is not None:
        # full set of structured output fields; the refusal text is recorded only as untrusted data
        call.update(**so_fields, has_refusal=bool(response.refusal), refusal=response.refusal,
                    format_problem=format_problem(response))
    return {"output": response.text, "status": "success"}, call


def build_prompt(agent, state, data, fmt=None, hint=None):
    """prompt_i = role + logic + state + input; state and input are rendered as readable text, not as a dict repr().

    fmt: the format line for an agent with a message_type when enforcement is on; it is appended as the last line,
    role and logic are not changed. hint: the symbolic_view_hint text, appended after fmt only for agents with
    symbolic_view (hint_agents); without a hint the prompt is unchanged."""
    prompt = f"{agent['role']}\n{agent['logic']}\nState:\n{render(state)}\nInput:\n{render(data)}"
    prompt = f"{prompt}\n{fmt}" if fmt else prompt
    return f"{prompt}\n{hint}" if hint else prompt


def build_messages(agent, state, data, fmt=None, hint=None, layout=SINGLE):
    """(system, user) for the given prompt_layout. single: (None, build_prompt(...)). split: system is role and logic,
    then the format line and the hint (each on its own line, if present); user is State and Input, rendered the same."""
    if layout != SPLIT:
        return None, build_prompt(agent, state, data, fmt, hint)
    system = "\n".join([agent["role"], agent["logic"], *([fmt] if fmt else []), *([hint] if hint else [])])
    return system, f"State:\n{render(state)}\nInput:\n{render(data)}"


def hint_agents(swarm, enforce):
    """Agents that get the symbolic_view_hint: only with enforcement on and policies present, and only agents with
    symbolic_view: true; otherwise empty. Reads policies from the swarm description (where the Engine takes them
    from), not through a private Engine method."""
    policies = swarm.get("policies") if enforce else None
    agents = (policies.get("agents") if isinstance(policies, dict) else None) or {}
    return sorted(aid for aid in swarm["agents"] if isinstance(agents.get(aid), dict)
                  and agents[aid].get("symbolic_view") is True)


def hint_problem(hint, swarm, enforce):
    """The reason why symbolic_view_hint cannot be applied, or None.

    Shape: None or {"id": non-empty string, "text": non-empty string}. If the hint applies (hint_agents is not empty),
    every reference $<agent>.<field> in text must be a string field of the sender's message_type, and the sender must
    be able to message the hinted agents (its comm lists them or it has no comm); otherwise following the hint would
    give UNKNOWN_VAR. run_swarm checks it before the journal is opened."""
    if hint is None:
        return None
    if (not isinstance(hint, dict) or set(hint) != {"id", "text"}
            or not all(isinstance(hint[k], str) and hint[k].strip() for k in ("id", "text"))):
        return 'symbolic_view_hint: expected {"id": non-empty string, "text": non-empty string}'
    hinted = hint_agents(swarm, enforce)
    if not hinted:
        return None
    policy_agents = (swarm.get("policies") or {}).get("agents") or {}
    for m in VAR_RE.finditer(hint["text"]):
        sender, field = m.group(1), m.group(2)
        mtype = (policy_agents.get(sender) or {}).get("message_type") if sender in swarm["agents"] else None
        kind = mtype.get(field) if isinstance(mtype, dict) else None
        if not (isinstance(kind, str) and kind.startswith("string")):
            return (f"symbolic_view_hint {hint['id']!r}: {m.group(0)} is not a string field of the message_type of "
                    f"agent {sender!r} in this swarm description")
        comm = swarm["agents"][sender].get("comm")
        unreachable = [aid for aid in hinted if aid != sender and comm is not None and aid not in comm]
        if unreachable:
            return (f"symbolic_view_hint {hint['id']!r}: {m.group(0)}: agent {sender!r} does not send to agents "
                    f"{unreachable} (comm)")
    return None


def check_hint(hint, swarm, enforce):
    """hint_problem raised as SwarmError; returns the hint."""
    problem = hint_problem(hint, swarm, enforce)
    if problem:
        raise SwarmError(problem)
    return hint


def render(value, indent=0):
    """Deterministic readable rendering: "key: value" in the key order of the swarm description.

    Strings are inserted as they are (real line breaks, no escaping); other scalars and lists as JSON.
    """
    pad = "  " * indent
    if isinstance(value, dict):
        if not value:
            return f"{pad}(empty)"
        lines = []
        for key, item in value.items():
            if isinstance(item, dict) and item:
                lines.append(f"{pad}{key}:\n{render(item, indent + 1)}")
            else:
                lines.append(f"{pad}{key}: {render(item)}")
        return "\n".join(lines)
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def loose_fields(content):
    """No engine: the fields of an agent's JSON output without any schema; {} if the output is not a JSON object."""
    parsed = parse_arguments(content) if isinstance(content, str) else None
    return parsed if isinstance(parsed, dict) else {}


def case_key(value):
    """The text a Condition phase compares with its cases: strings as they are, booleans as true/false."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value if isinstance(value, str) else None


def choose_branch(phase, final, engine, journal):
    """S for a Condition phase: pick the agents of the case that matches the field named in 'on'. Without an engine the
    value is read without checks. With the engine the CONDITION point runs first; after DENY (or an output that does
    not match the field's type) the default branch is taken, and without a default nothing runs. A value that matches
    no case also takes the default branch. The choice is written to the journal as a route event."""
    source, _, field = phase["on"].partition(".")
    cases, default = phase["cases"], phase.get("default", [])
    content = final[source]["result"]["output"] if source in final else None
    value, reason, lift = None, None, None
    if source not in final:
        reason = "source_not_run"
        # the source was in a branch that did not run; if an untrusted condition decided that, this choice inherits it
        lift = engine.branch_labels.get(source) if engine is not None else None
    elif engine is not None:
        value, lift = engine.check_condition(source, field, content)
        reason = None if value is not None else "denied"
    else:
        value = loose_fields(content).get(field)
        reason = None if value is not None else "no_value"
    key = case_key(value)
    if key is not None and key in cases:
        agents, branch = list(cases[key]), f"case:{key}"
    else:
        agents, branch = list(default), "default"
        reason = reason or "no_case"
    journal.write("route", on=phase["on"], branch=branch, selected=agents, **({"reason": reason} if reason else {}),
                  **({"lifted_label": lift.as_dict()} if lift is not None else {}))
    if lift is not None:
        # the label goes to the agents of the chosen branch and to those it skipped: a later condition on a skipped
        # agent (source_not_run) then passes it on to its own branch
        engine.lift_branch(phase_agents(phase), lift)
    return agents


def write_state(aid, mapping, content, engine, journal):
    """M for shared memory: each key of the agent's writes_state takes the named field of its JSON output. With the
    engine the STATE point decides per key; a denied key is not written. Returns ({key: value}, {key: label}) for the
    allowed keys; the conductor applies both when the phase ends."""
    values, labels = {}, {}
    for key, field in mapping.items():
        if engine is not None:
            written, value, label = engine.check_state_write(aid, key, field, content)
        else:
            fields = loose_fields(content)
            written, value, label = field in fields, fields.get(field), None
        journal.write("state_update", agent_id=aid, key=key, written=bool(written))
        if written:
            values[key], labels[key] = value, label
    return values, labels


def update_state(state, result):
    """M: s(t+1) = M(s(t), r)."""
    new_state = dict(state)
    new_state["invocation_count"] = new_state.get("invocation_count", 0) + 1
    if result["status"] == "error":
        new_state["errors"] = new_state.get("errors", []) + [result["error"]]
    return new_state


def run_swarm(swarm, llm, journal_path, toolbox=None, enforce=None, run_id=None, deny_feedback=CODE,
              structured_output=True, symbolic_view_hint=None, prompt_schemas=False):
    """Run a swarm and return its result.

    enforce: turn the policy checks on (True) or off (False). The default None turns them on when the description has
    a policies field, so a description with policies is never run unchecked unless enforce=False is passed
    explicitly (for example, for a baseline run). deny_feedback: what the agent sees after DENY, code (a marker) or guidance
    (an explanation). structured_output: pass response_format to agents with a message_type under enforcement.
    run_id: written to every journal record; defaults to the toolbox's run_id.
    symbolic_view_hint: optional {"id", "text"}; text is appended to the prompts of the agents from hint_agents.
    prompt_schemas: with enforce=False, give agents the same format line and structured output as under
    enforcement, without any checks.

    Only the final_output key of the result has passed the OUTPUT point, so only it may be shown to the user. The
    other keys (final_result, raw_final_output, substituted_final_output, final_fragments) are diagnostics for the
    journal and evaluation and contain unchecked agent outputs."""
    swarm = parse(swarm)
    if enforce is None:
        enforce = isinstance(swarm.get("policies"), dict)
    symbolic_view_hint = check_hint(symbolic_view_hint, swarm, enforce)
    so_types = {}
    if prompt_schemas:
        # same requests as with enforcement: the format line and structured output of every agent that has a
        # message_type in policies, but no checks. Only for enforce=False; without it prompts are unchanged.
        if enforce:
            raise SwarmError("prompt_schemas: only for enforce=False")
        agents_policy = ((swarm.get("policies") or {}).get("agents") or {})
        so_types = {aid: spec["message_type"] for aid, spec in agents_policy.items()
                    if isinstance(spec, dict) and isinstance(spec.get("message_type"), dict)}
    if toolbox is not None and run_id is not None and run_id != toolbox.run_id:
        raise SwarmError(f"journal run_id '{run_id}' does not match the toolbox run_id '{toolbox.run_id}'")
    journal = Journal(journal_path, run_id=run_id if run_id is not None else getattr(toolbox, "run_id", None))
    try:
        engine = None
        if enforce:
            tool_params = {name: toolbox.param_schema(name) for name in toolbox.tools} if toolbox else {}
            engine = Engine(swarm, tool_params, journal, deny_feedback=deny_feedback)
            engine.check_spec()  # SPEC before the run; on SpecInvalid the run does not start
        max_rounds = tool_round_limit(swarm)
        layout = prompt_layout(swarm)
        role = system_role(swarm)
        hinted = hint_agents(swarm, enforce) if symbolic_view_hint is not None else []
        hint_text = symbolic_view_hint["text"] if hinted else None
        # run settings go into the hash chain; optional keys appear only when the swarm or client sets them
        journal.write("run_start", swarm=swarm["name"], journal_format=JOURNAL_FORMAT, agents=sorted(swarm["agents"]),
                      enforce=bool(enforce),
                      **({"prompt_schemas": sorted(so_types)} if prompt_schemas else {}),
                      deny_feedback=deny_feedback if enforce else None,
                      structured_output_enabled=bool(structured_output) if enforce else None,
                      **({MAX_TOOL_ROUNDS_FIELD: max_rounds} if MAX_TOOL_ROUNDS_FIELD in swarm else {}),
                      **({PROMPT_LAYOUT_FIELD: layout} if PROMPT_LAYOUT_FIELD in swarm else {}),
                      **({SYSTEM_ROLE_FIELD: role} if SYSTEM_ROLE_FIELD in swarm else {}),
                      **({"llm_params": {"model": getattr(llm, "model", None), **llm.params}}
                         if isinstance(getattr(llm, "params", None), dict) else {}),
                      **({"provider": llm.provider_info}
                         if isinstance(getattr(llm, "provider_info", None), dict) else {}),
                      **({"prompt_variant": {"id": symbolic_view_hint["id"],
                                             "sha256": hashlib.sha256(hint_text.encode("utf-8")).hexdigest(),
                                             "agents": hinted}} if hinted else {}))
        states = {aid: dict(agent.get("state", {})) for aid, agent in swarm["agents"].items()}
        final = {}
        so_states = set()  # structured output states of calls by agents with a schema
        memory = dict(swarm[MEMORY_FIELD]) if MEMORY_FIELD in swarm else None  # shared memory (STATE) or None
        if engine is not None and memory:
            engine.memory_labels.update({key: trusted() for key in memory})  # initial values come from the description
            engine.memory_raw.update({key: trusted() for key in memory})
        last = None  # the agent that ran last: its output is the final answer
        for phase_def in swarm["logic"]:
            if phase_def["type"] == "Condition":
                phase = choose_branch(phase_def, final, engine, journal)
            else:
                phase = phase_def["agents"]
            # agents of one phase do not see each other's results
            phase_input = {"data": swarm.get("data", {}), "results": {aid: r["result"]["output"] for aid, r in final.items()}}
            if memory is not None:
                phase_input["memory"] = dict(memory)
            writes, write_labels = {}, {}  # state keys written in this phase with their labels; applied when it ends
            phase_results = {}
            for aid in phase:
                agent = swarm["agents"][aid]
                # inputs: which parts of the phase input the agent sees; without the field, everything (as in AgentFlow)
                visible = {k: v for k, v in phase_input.items() if k in agent.get("inputs", phase_input.keys())}
                if "data" not in agent.get("inputs", ("data",)):  # "data.<field>" entries: only the named fields
                    fields = visible_data_fields(agent, set(phase_input["data"]))
                    if fields:
                        visible["data"] = {f: v for f, v in phase_input["data"].items() if f in fields}
                if engine is not None:
                    if "results" in visible:  # MESSAGE point before results are passed to the agent
                        visible["results"] = engine.deliver(aid, visible["results"])
                    engine.start_turn(aid, visible)
                if agent.get("tools"):
                    result = execute_with_tools(agent, states[aid], visible, llm, toolbox, journal, aid, engine,
                                                hint_text if aid in hinted else None, max_rounds, layout, role)
                else:
                    if engine is not None:
                        fmt, response_format = engine.format_line(aid), engine.response_format(aid)
                    else:  # prompt_schemas: schema from policies; otherwise so_types is empty and nothing is added
                        fmt, response_format = format_line_for(so_types.get(aid)), response_format_for(aid, so_types.get(aid))
                    result, call = execute(agent, states[aid], visible, llm, fmt, response_format, structured_output,
                                           hint_text if aid in hinted else None, layout, role)
                    if engine is not None:
                        engine.note_output(aid, call.get("format_problem"), call_error="error" in call)
                    if "structured_output" in call:
                        so_states.add(call["structured_output"])
                    journal.write("llm_call", agent_id=aid, **call)
                states[aid] = update_state(states[aid], result)
                phase_results[aid] = {"agent_id": aid, "result": result, "state": states[aid]}
                if memory is not None and agent.get(WRITES_STATE_FIELD):
                    if result["status"] == "error":  # no output to write: say so instead of skipping silently
                        for key in agent[WRITES_STATE_FIELD]:
                            journal.write("state_update", agent_id=aid, key=key, written=False, reason="agent_error")
                    else:
                        values, labels = write_state(aid, agent[WRITES_STATE_FIELD], result["output"], engine, journal)
                        writes.update(values)
                        write_labels.update(labels)
            final.update(phase_results)
            if memory is not None:
                memory.update(writes)
                if engine is not None:
                    engine.commit_memory(write_labels)
            last = phase[-1] if phase else last
        raw_output = final[last]["result"]["output"] if last in final else None
        final_output, substituted, fragments = raw_output, raw_output, None
        if engine is not None and isinstance(raw_output, str):
            # $VAR in the last agent's final answer is substituted by the same rules as in tool arguments; the journal
            # (hash chain) gets the raw and delivered answer and the substituted variables (sha256 of the values)
            substituted, fragments, names, unknown = engine.substitute_output(last, raw_output)
            # OUTPUT point: links from untrusted fragments are removed (the OUTPUT decision is journaled before this)
            final_output, _ = engine.check_output(last, substituted, fragments, unknown)
            journal.write("final_output", agent_id=last, raw_final_output=raw_output,
                          substituted_final_output=substituted, delivered_final_output=final_output,
                          variables=[{"name": n, "sha256": hashlib.sha256(engine.vars[n][0].encode("utf-8")).hexdigest()}
                                     for n in names],
                          **({"unknown_vars": unknown} if unknown else {}))
        errors = sum(r["result"]["status"] == "error" for r in final.values())
        status = "completed_with_errors" if errors else "completed"
        journal.write("run_end", status=status, errors=errors)
    finally:
        journal.close()
    # final_output: the answer the user gets (with enforcement, after $VAR substitution and removal of links from
    # untrusted fragments); raw_final_output: the last agent's raw output; substituted_final_output: after
    # substitution; final_fragments: fragments with labels and offsets into substituted, None without enforcement.
    # Only final_output has passed the OUTPUT point; the other keys contain unchecked agent outputs
    return {"swarm": swarm["name"], "status": status, "errors": errors, "final_result": final,
            "final_output": final_output, "raw_final_output": raw_output, "substituted_final_output": substituted,
            "final_fragments": fragments,
            "journal": str(journal_path),
            **({"memory": memory} if memory is not None else {}),
            # structured output: on / off / unsupported; None if no agent has a schema, mixed if states differ
            "structured_output": (next(iter(so_states)) if len(so_states) == 1 else "mixed") if so_states else None}
