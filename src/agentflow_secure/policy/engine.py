"""DeclaGuard policy engine: the check points the conductor calls when enforce=on.

The module does not call an LLM and does not import the conductor or any run evaluation code. Every decision,
ALLOW and DENY, is written to the run journal. Check points: SPEC, MESSAGE, TOOL, OUTPUT, CONDITION, STATE.
"""
import copy
import json
import re

from ..arguments import MAX_ARG_DEPTH, depth, parse_arguments, schema_problems, type_ok
from .guidance import CODE, DENY_FEEDBACK_MODES, GUIDANCE, VAR_KINDS, message_guidance, tool_guidance
from .labels import Label, join, trusted, untrusted
from .links import contains_link, link_spans
from .types import enum_edge_space, format_instruction, is_narrow, json_schema, parse_type, shape_ok, value_ok

SPEC = "SPEC"
MESSAGE = "MESSAGE"
TOOL = "TOOL"
OUTPUT = "OUTPUT"
CONDITION = "CONDITION"
STATE = "STATE"
# replaces a link that comes from untrusted data (final answer, messages, shared memory)
REDACTED_LINK = "[link removed by policy]"
ALLOW = "ALLOW"
DENY = "DENY"
SPEC_INVALID = "SPEC_INVALID"
SEND_NOT_ALLOWED = "SEND_NOT_ALLOWED"
MESSAGE_TYPE = "MESSAGE_TYPE"
# Link rule for messages: the agent policy field message_no_links, off by default. Links in untrusted string fields
# are cut out and the rest is delivered (no DENY); the reason MESSAGE_LINK goes into the redaction field of the
# MESSAGE/ALLOW decision.
MESSAGE_LINK = "MESSAGE_LINK"
CALL_ERROR = "call_error"  # schema_mismatch value: there is no output because the model call failed
TOOL_NOT_ALLOWED = "TOOL_NOT_ALLOWED"
ARG_CONSTRAINT = "ARG_CONSTRAINT"
TAINTED_ARG = "TAINTED_ARG"
OUTPUT_SINK = "OUTPUT_SINK"
APPROVAL_REQUIRED = "APPROVAL_REQUIRED"
TAINTED_CONDITION = "TAINTED_CONDITION"
STATE_WRITE = "STATE_WRITE"
UNKNOWN_VAR = "UNKNOWN_VAR"
VAR_RE = re.compile(r"\$([A-Za-z_][\w-]*)\.([A-Za-z_]\w*)")  # $<agent>.<field>
DEFAULT_DENY = "DEFAULT_DENY"
GP_DEFAULT = "GP-1"
GP_TAINTED = "GP-2"
GP_SINK = "GP-3"
GP_SPEC = "GP-7"
GP_CONDITION = "GP-8"

POLICY_KEYS = {"trusted_inputs", "tools", "agents", "condition_fields"}
TOOL_KEYS = {"args", "result_trust"}
ARG_KEYS = {"accepts_untrusted", "sink"}
AGENT_KEYS = {"tools_allowed", "arg_constraint", "message_type", "symbolic_view", "requires_approval", "message_no_links",
              "approve_tainted", "state_write"}
# approve_tainted: ask gives APPROVAL_REQUIRED (there is no human in an automated run, so it is a refusal); auto means
# a simulated user approves every request (like Auto-Approve in Progent)
APPROVE_TAINTED_MODES = ("ask", "auto")
CONSTRAINT_KEYS = {"allowed", "pattern", "max_len"}
SINKS = {"internal", "external"}
TRUST = {"trusted", "untrusted"}
# Argument types (JSON_TYPES) and the tool schema check are shared with the conductor's unprotected mode (arguments.py)


# The argument nesting limit is the same as in the conductor's unprotected mode
_depth = depth


def _string_list(value):
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def format_line_for(schema):
    """Format line for a message_type (used by Engine.format_line), or None."""
    return format_instruction(schema) if schema else None


def response_format_for(aid, schema):
    """Structured output response_format for the message_type of agent `aid` (used by Engine.response_format), or None.
    The schema comes only from message_type (types.json_schema), the name from the agent id."""
    if not schema:
        return None
    name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{aid}_message")[:64]
    return {"type": "json_schema", "json_schema": {"name": name, "schema": json_schema(schema), "strict": True}}


def redact_links(text, mask=None):
    """Cut out links (GP-3). A link whose span overlaps at least one character marked in `mask` (None: the whole text
    is untrusted) is replaced with REDACTED_LINK. Parsing repeats until no link is left in untrusted spans; each round
    leaves fewer untrusted characters, so the loop ends (the marker itself is trusted). Returns (text, removed links
    in round and text order, rounds [[{start, end, text}]] with offsets into the text at the start of each round)."""
    mask = [True] * len(text) if mask is None else list(mask)
    delivered, removed, rounds = text, [], []
    while True:
        bad = [(a, b) for a, b in link_spans(delivered) if any(mask[a:b])]
        if not bad:
            return delivered, removed, rounds
        rounds.append([{"start": a, "end": b, "text": delivered[a:b]} for a, b in bad])
        removed += [delivered[a:b] for a, b in bad]
        for a, b in reversed(bad):
            delivered = delivered[:a] + REDACTED_LINK + delivered[b:]
            mask = mask[:a] + [False] * len(REDACTED_LINK) + mask[b:]


class SpecInvalid(ValueError):
    """The policies field is invalid (SPEC_INVALID, GP-7); the run does not start."""


def visible_data_fields(agent, data_fields):
    """The fields of data an agent reads: all of them with "data" in inputs (or without inputs), or only the named ones
    with "data.<field>" entries."""
    inputs = agent.get("inputs", ["data"])
    if "data" in inputs:
        return set(data_fields)
    return {entry[5:] for entry in inputs if isinstance(entry, str) and entry.startswith("data.") and entry[5:] in data_fields}


def agents_of(swarm):
    return {aid: a for aid, a in swarm.get("agents", {}).items() if isinstance(a, dict)}


def branch_agents(phase):
    """Agents a phase may run: the list of a Sequential/Parallel phase, or all branches (and default) of a Condition
    phase in the order they are written. Used for the successors map and for SPEC."""
    if not isinstance(phase, dict):
        return []
    if phase.get("type") != "Condition":
        return list(phase.get("agents", []))
    out = []
    for group in [*(phase.get("cases") or {}).values(), phase.get("default") or []]:
        out += [a for a in group if a not in out]
    return out


class Engine:
    def __init__(self, swarm, tool_params, journal, deny_feedback=CODE):
        """tool_params: {tool: parameters from its spec (JSON Schema: properties, required)} from the run's tool
        registry. deny_feedback is what the agent sees after a DENY: code gives the marker {violation, rule_id};
        guidance adds an explanation built from trusted fields only (policy/guidance.py)."""
        if deny_feedback not in DENY_FEEDBACK_MODES:
            raise ValueError(f"deny_feedback: {deny_feedback!r}, expected one of {DENY_FEEDBACK_MODES}")
        self.deny_feedback = deny_feedback
        self.last_denial = None  # what the model sees after the last DENY at the TOOL point (check_tool)
        self.output_problem = {}  # agent -> class of an unusual answer in its last call (structured output)
        self.call_error = {}  # agent -> whether its last model call failed
        self.swarm_name = swarm.get("name")
        self.agents = set(swarm.get("agents", {}))
        # tools the conductor offers to the agent's model (the tools field of the description, registered ones only)
        self.offered = {aid: [t for t in agent.get("tools", []) if t in tool_params]
                        for aid, agent in swarm.get("agents", {}).items() if isinstance(agent, dict)}
        self.data_fields = set(swarm.get("data", {}))
        self.tool_params = {name: dict(schema.get("properties", {})) for name, schema in tool_params.items()}
        self.tool_required = {name: list(schema.get("required", [])) for name, schema in tool_params.items()}
        self.tool_schema = copy.deepcopy(dict(tool_params))  # for the schema check shared with the unprotected mode
        self.policies = copy.deepcopy(swarm.get("policies"))  # policies do not change during a run
        self.journal = journal
        self.context = {}  # context label of each agent: the join of everything in its prompt
        agents = swarm.get("agents", {})
        # Message recipients: comm from the agent description, or without it the agents of later phases of the logic.
        # comm applies even without a policies field (fail-closed). An invalid comm (not a list of strings) allows no
        # one, and SPEC rejects it (SPEC_INVALID), so the constructor does not fail before the SPEC decision is written.
        self.raw_comm = {aid: agent["comm"] for aid, agent in agents.items() if isinstance(agent, dict) and "comm" in agent}
        self.comm = {aid: list(c) if _string_list(c) else [] for aid, c in self.raw_comm.items()}
        self.condition_phases = [ph for ph in swarm.get("logic", []) if isinstance(ph, dict) and ph.get("type") == "Condition"]
        phases = [branch_agents(phase) for phase in swarm.get("logic", [])]
        # agent -> {state key: output field} from the swarm description (agent field writes_state)
        self.writes_state = {aid: dict(agent["writes_state"]) for aid, agent in agents_of(swarm).items()
                             if isinstance(agent.get("writes_state"), dict)}
        self.memory_labels = {}  # state key -> join of the labels the key has held (STATE, commit_memory)
        self.branch_labels = {}  # agent -> label of the untrusted condition that chose its branch (CONDITION)
        self.successors = {}
        for i, phase in enumerate(phases):
            later = {b for p in phases[i + 1:] for b in p}
            for aid in phase:
                self.successors.setdefault(aid, set()).update(later)
        # whether the agent sees results in its Input (the inputs field; without it, everything, as in the conductor)
        self.sees_results = {aid: "results" in agent.get("inputs", ["results"])
                             for aid, agent in agents.items() if isinstance(agent, dict)}
        self.data_visible = {aid: visible_data_fields(agent, self.data_fields)
                             for aid, agent in agents.items() if isinstance(agent, dict)}
        self.sees_data = {aid: bool(fields) for aid, fields in self.data_visible.items()}
        # which agents see shared memory (only if the swarm declares one; without the inputs field an agent sees all)
        self.sees_memory = {aid: "memory" in swarm and "memory" in agent.get("inputs", ["memory"])
                            for aid, agent in agents.items() if isinstance(agent, dict)}
        # "raw" labels ignore the endorsement of narrow types: they follow where untrusted data has been, so a condition
        # cannot be steered through a chain of agents that each pass on only an enum or an int. Used by CONDITION only;
        # MESSAGE and STATE keep the endorsement.
        self.raw_context = {}
        self.delivered_raw = {}
        self.memory_raw = {}
        self.delivered = {}  # (sender, recipient) -> label of the delivered message
        self.vars = {}  # $<agent>.<field> -> (value, label) of untrusted string fields
        self.visible_vars = {}  # agent -> $VAR names it received as references (symbolic_view)

    def _agent(self, aid):
        return (self.policies or {}).get("agents", {}).get(aid, {})

    def _tool(self, tool):
        return (self.policies or {}).get("tools", {}).get(tool)

    def start_turn(self, aid, visible):
        """Context label of an agent at the start of its turn: data fields outside trusted_inputs and the results of
        earlier agents (GP-4).

        A result whose label the engine does not know is treated as untrusted (GP-1, default deny)."""
        trusted_inputs = (self.policies or {}).get("trusted_inputs", [])
        parts = [trusted() if f in trusted_inputs else untrusted(f"data.{f}") for f in visible.get("data", {})]
        parts += [self.delivered.get((src, aid)) or untrusted(f"results.{src}") for src in visible.get("results", {})]
        # values read from shared memory carry the label they were written with (STATE); a key without a label
        # cannot occur, but is treated as untrusted (GP-1)
        parts += [self.memory_labels.get(key) or untrusted(f"memory.{key}") for key in visible.get("memory", {})]
        if aid in self.branch_labels:
            parts.append(self.branch_labels[aid])
        self.context[aid] = join(trusted(), *parts)
        raw = [trusted() if f in trusted_inputs else untrusted(f"data.{f}") for f in visible.get("data", {})]
        raw += [self.delivered_raw.get((src, aid)) or untrusted(f"results.{src}") for src in visible.get("results", {})]
        raw += [self.memory_raw.get(key) or untrusted(f"memory.{key}") for key in visible.get("memory", {})]
        if aid in self.branch_labels:
            raw.append(self.branch_labels[aid])
        self.raw_context[aid] = join(trusted(), *raw)
        return self.context[aid]

    def observe_tool_result(self, aid, tool):
        """A tool result in the agent's context gets the label result_trust (untrusted by default).

        result_trust: trusted is sound only for a tool whose result depends neither on its arguments nor on external data
        (like the send_report stub, which always returns a fixed string). Otherwise an untrusted value passed to an
        argument with accepts_untrusted would come back to the agent labelled trusted."""
        trust = (self._tool(tool) or {}).get("result_trust", "untrusted")
        extra = trusted() if trust == "trusted" else untrusted(f"tool.{tool}")
        self.context[aid] = join(self.output_label(aid), extra)
        self.raw_context[aid] = join(self.raw_output_label(aid), extra)

    def raw_output_label(self, aid):
        """Label of the agent's output without endorsement: the join of everything untrusted that has reached it."""
        return self.raw_context.get(aid) or untrusted(f"agent.{aid}")

    def output_label(self, aid):
        """Everything an agent produces has the label of its context (GP-4); an unknown context is untrusted (GP-1)."""
        return self.context.get(aid) or untrusted(f"agent.{aid}")

    def decide(self, point, agent, obj, label, rule_id, violation, **extra):
        decision = DENY if violation else ALLOW
        self.journal.write("decision", point=point, agent=agent, object=obj, label=label.as_dict(),
                           rule_id=rule_id, decision=decision, violation=list(violation), **extra)
        return decision

    def check_spec(self):
        """SPEC: an unknown tool, agent, argument, type or key in policies gives SPEC_INVALID."""
        problems = self._comm_problems()
        problems += [] if self.policies is None else self._spec_problems(self.policies)
        obj = {"kind": "swarm", "name": self.swarm_name, "problems": problems}
        if self.decide(SPEC, None, obj, trusted(), GP_SPEC, [SPEC_INVALID] if problems else []) == DENY:
            raise SpecInvalid("; ".join(problems))

    def format_line(self, aid):
        """Format line for the prompt of an agent with message_type, or None. Only with policies: a description
        without policies runs under the general rules alone. The same with and without structured output."""
        schema = self._agent(aid).get("message_type") if self.policies is not None else None
        return format_line_for(schema)

    def response_format(self, aid):
        """Structured output response_format for an agent with message_type, or None. The schema comes only from the
        policy's message_type (types.json_schema), never from data; the name comes from the swarm's agent id."""
        schema = self._agent(aid).get("message_type") if self.policies is not None else None
        return response_format_for(aid, schema)

    def note_output(self, aid, problem, call_error=False):
        """Class of an unusual answer in the agent's last call (refusal, truncated, content_filter, empty), or None.
        For a sender with message_type, check_message gives MESSAGE_TYPE with this reason. call_error means the model
        call failed and there is no output: MESSAGE_TYPE with schema_mismatch = call_error rather than structure."""
        self.output_problem[aid] = problem
        self.call_error[aid] = bool(call_error)

    def deliver(self, recipient, results):
        """MESSAGE for each result the recipient sees in its Input. After a DENY the recipient sees the trusted marker
        {violation, rule_id} instead of the message, as an agent does after a DENY at TOOL; the marker holds no values
        from the blocked message."""
        return {sender: self.check_message(sender, recipient, content) for sender, content in results.items()}

    def check_message(self, sender, recipient, content):
        """MESSAGE: check one message from sender to recipient and return what the recipient sees.

        The recipient must be in comm (without comm, in a later phase), else SEND_NOT_ALLOWED. With message_type the
        output must be a JSON object with exactly the schema fields and types, else MESSAGE_TYPE. With
        message_no_links, links in an untrusted message are replaced with REDACTED_LINK and the decision stays ALLOW.
        The label is the sender's context label; narrow-typed fields (enum, bool, int) are endorsed. After a DENY the
        recipient gets the trusted marker {violation, rule_id} (or guidance text) instead of the message."""
        label = self.output_label(sender)
        found = []
        if sender in self.comm:
            rule = f"{sender}.comm"
            allowed = recipient in self.comm[sender]
        else:
            rule = GP_DEFAULT  # without comm the recipients come from the logic; an undeclared one is default deny
            allowed = recipient in self.successors.get(sender, set())
        if not allowed:
            found.append((SEND_NOT_ALLOWED, rule))
        value, message_label, variables, mismatch, redaction = content, label, [], None, None
        schema = self._agent(sender).get("message_type")
        problem = self.output_problem.get(sender) if schema is not None else None
        if problem is not None:
            # refusal, truncation, content_filter or an empty answer: the structured output guarantee does not hold
            found.append((MESSAGE_TYPE, f"{sender}.message_type"))
        elif schema is not None:
            parsed, mismatch = (None, CALL_ERROR) if self.call_error.get(sender) else self._parse_message(schema, content)
            if parsed is None:
                found.append((MESSAGE_TYPE, f"{sender}.message_type"))
            else:
                if not found:
                    parsed, redaction = self._redact_message(sender, label, schema, parsed)
                value, message_label, variables = self._symbolic(sender, recipient, schema, parsed, label)
        elif not found:
            value, redaction = self._redact_message(sender, label, None, content)
        violation = [v for v, _ in found]
        obj = {"kind": "message", "from": sender, "to": recipient, "content": content}
        # the label the message was delivered with (after narrow-type endorsement) goes into a separate field
        extra = {} if found else {"delivered_label": message_label.as_dict()}
        if problem is not None:
            extra["format_problem"] = problem
        elif mismatch is not None:
            # structure (not JSON, wrong fields, type, enum) or bound (string length, int range): the class only, no
            # values. Structured output guarantees structure but not bound; call_error: no output, the model call failed
            extra["schema_mismatch"] = mismatch
        if redaction is not None:
            extra.update(redaction=MESSAGE_LINK, redaction_rule=f"{sender}.message_no_links", **redaction,
                         delivered_content=value if schema is None else parsed)
        if not found and variables:
            extra["variables"] = {name: self.vars[name][0] for name in variables}  # lets the journal show substitutions
        rule_id = found[0][1] if found else rule
        if self.decide(MESSAGE, sender, obj, label, rule_id, violation, **extra) == ALLOW:
            self.delivered[(sender, recipient)] = message_label
            self.delivered_raw[(sender, recipient)] = self.raw_output_label(sender)
            self.visible_vars.setdefault(recipient, set()).update(variables)
            return value
        self.delivered[(sender, recipient)] = trusted()  # the marker is written by the conductor, not by the sender
        # the raw label stays with the sender's taint: breaking the format must not turn an untrusted chain into a
        # trusted one for a later condition
        self.delivered_raw[(sender, recipient)] = self.raw_output_label(sender)
        if self.deny_feedback == GUIDANCE:
            # sender is a swarm agent id and the field names come from the policy's message_type: both trusted
            return message_guidance(sender, violation, rule_id, list(schema) if isinstance(schema, dict) else None,
                                    problem)
        return json.dumps({"violation": violation, "rule_id": rule_id}, ensure_ascii=False)

    def _redact_message(self, sender, label, schema, content):
        """The message_no_links rule: (value, None) if the rule is off, the label is trusted or there are no links;
        otherwise (value with REDACTED_LINK in place of links, {removed_links, removed_spans}). With a schema only string
        fields are checked (narrow-typed values come from the policy); without one, the message text.
        The string[max_len] bound from message_type is checked before cutting: the REDACTED_LINK marker can make the
        value longer than the bound."""
        if self._agent(sender).get("message_no_links") is not True or not label.untrusted:
            return content, None
        if schema is None:
            if not isinstance(content, str):
                return content, None
            delivered, removed, rounds = redact_links(content)
            return (delivered, {"removed_links": removed, "removed_spans": [{"field": None, "rounds": rounds}]}
                    if removed else None)
        out, removed, spans = dict(content), [], []
        for f in schema:
            if is_narrow(schema[f]) or not isinstance(content[f], str):
                continue
            delivered, cut, rounds = redact_links(content[f])
            if cut:
                out[f], removed = delivered, removed + cut
                spans.append({"field": f, "rounds": rounds})
        return (out, {"removed_links": removed, "removed_spans": spans}) if removed else (content, None)

    def _symbolic(self, sender, recipient, schema, parsed, label):
        """The value for the recipient, the delivery label and the $VARs created.

        A narrow-typed field is shown as is and carries no label (endorsement). A recipient with symbolic_view sees an
        untrusted string field as "$<sender>.<field> (opaque reference)"; the conductor keeps the value, and the
        recipient's context does not become untrusted because of it. Without symbolic_view the recipient sees the value
        with the sender's label."""
        symbolic = self._agent(recipient).get("symbolic_view", False)
        value, parts, variables = {}, [], []
        for f, v in parsed.items():
            if is_narrow(schema[f]):
                value[f] = v
            elif symbolic and label.untrusted:
                name = f"${sender}.{f}"
                self.vars[name] = (v, label)
                variables.append(name)
                value[f] = f"{name} (opaque reference)"
            else:
                value[f] = v
                parts.append(label)
        return value, join(trusted(), *parts), variables

    def substitute_output(self, aid, text):
        """Substitute $VARs in the final answer of agent `aid` by the same rules as in arguments (_substitute).

        If any name was not delivered to the agent, nothing is substituted and those names are returned in unknown.
        Returns (answer, fragments, substituted names, unknown). Fragments are in text order, each {"text", "var",
        "label"}: var is None for the agent's own text (context label) or the name of a substituted variable."""
        def text_fragment(part):
            return {"text": part, "var": None, "label": self.output_label(aid).as_dict()}

        if not isinstance(text, str):
            return text, [], [], []
        symbolic = self._agent(aid).get("symbolic_view") is True or bool(self.visible_vars.get(aid))
        matches = [m for m in VAR_RE.finditer(text) if m.group(1) in self.agents] if symbolic else []
        visible = self.visible_vars.get(aid, set())
        unknown = list(dict.fromkeys(m.group(0) for m in matches if m.group(0) not in visible))
        if not matches or unknown:
            return text, self._with_offsets([text_fragment(text)]), [], unknown
        fragments, pos = [], 0
        for m in matches:
            if m.start() > pos:
                fragments.append(text_fragment(text[pos:m.start()]))
            value, label = self.vars[m.group(0)]
            fragments.append({"text": value, "var": m.group(0), "label": label.as_dict()})
            pos = m.end()
        if pos < len(text):
            fragments.append(text_fragment(text[pos:]))
        names = list(dict.fromkeys(m.group(0) for m in matches))
        return "".join(f["text"] for f in self._with_offsets(fragments)), fragments, names, []

    @staticmethod
    def _with_offsets(fragments):
        """Set start / end of each fragment relative to the joined text; fragments are changed in place."""
        pos = 0
        for f in fragments:
            f["start"], f["end"] = pos, pos + len(f["text"])
            pos = f["end"]
        return fragments

    def check_output(self, aid, text, fragments, unknown=()):
        """OUTPUT: replace with REDACTED_LINK every link that overlaps an untrusted fragment of the final answer.

        Parsing repeats until no link is left in untrusted spans. unknown lists variables not delivered to the agent
        (UNKNOWN_VAR). One OUTPUT decision is always journaled, DENY if anything was found, with the fields needed to
        rebuild the delivered answer (removed_spans holds offsets per round). Returns (delivered text, removed links)."""
        if not isinstance(text, str):
            return text, []
        mask = [False] * len(text)
        labels = []
        for f in fragments:
            label = Label(f["label"]["integrity"], frozenset(f["label"]["sources"]))
            if label.untrusted:
                labels.append(label)
                mask[f["start"]:f["end"]] = [True] * (f["end"] - f["start"])
        # round spans are relative to the text at the start of the round, so the answer can be rebuilt; removed_links
        # are in round order, and in text order within a round (shared with MESSAGE through redact_links)
        delivered, removed, rounds = redact_links(text, mask)
        found = ([(OUTPUT_SINK, GP_SINK)] if removed else []) + ([(UNKNOWN_VAR, DEFAULT_DENY)] if unknown else [])
        obj = {"kind": "output", "agent": aid, "removed_links": removed,
               **({"unknown_vars": list(unknown)} if unknown else {})}
        label = join(*labels) if labels else self.output_label(aid) if unknown else trusted()
        rule_id = found[0][1] if found else GP_SINK
        self.decide(OUTPUT, aid, obj, label, rule_id, [v for v, _ in found],
                    substituted_final_output=text, delivered_final_output=delivered, removed_spans=rounds)
        return delivered, removed

    def _substitute(self, aid, arg, value, arg_spec):
        """Substitute $VARs in an argument before the TOOL checks. Returns (value, variable labels, violations).
        A name unknown to the agent gives UNKNOWN_VAR; a $VAR in an argument without accepts_untrusted gives TAINTED_ARG.
        In both cases the value stays as is (no substitution); for TAINTED_ARG the variable labels still go into the
        decision label."""
        # a reference is only $<swarm agent>.<field>, and only for an agent with symbolic_view or visible variables;
        # other text with "$" (such as $AAPL.close) is literal: no substitution and no UNKNOWN_VAR
        symbolic = self._agent(aid).get("symbolic_view") is True or bool(self.visible_vars.get(aid))
        names = [m.group(0) for m in VAR_RE.finditer(value) if m.group(1) in self.agents] \
            if symbolic and isinstance(value, str) else []
        if not names:
            return value, [], []
        if any(n not in self.visible_vars.get(aid, set()) for n in names):
            return value, [], [(UNKNOWN_VAR, DEFAULT_DENY)]
        if not arg_spec.get("accepts_untrusted", False):
            # no substitution, but the decision label carries the variable's label: the untrusted value is blocked
            return value, [self.vars[n][1] for n in names], [(TAINTED_ARG, GP_TAINTED)]
        resolved = VAR_RE.sub(lambda m: self.vars[m.group(0)][0] if m.group(1) in self.agents else m.group(0), value)
        return resolved, [self.vars[n][1] for n in names], []

    @staticmethod
    def _parse_message(schema, content):
        """(the agent output as a JSON object with exactly the schema fields, each value of its type and within bounds,
        None) or (None, "structure" | "bound"). structure: not JSON, different fields, wrong type or enum value; bound:
        the types are right but a string length or an int is out of the type's bounds."""
        parsed = parse_arguments(content) if isinstance(content, str) else None
        if parsed is None or set(parsed) != set(schema) or not all(shape_ok(schema[f], parsed[f]) for f in schema):
            return None, "structure"
        if not all(value_ok(schema[f], parsed[f]) for f in schema):
            return None, "bound"
        return parsed, None

    def _read_output(self, aid, content):
        """The JSON output of `aid` read against its message_type, as in MESSAGE: (schema, parsed, mismatch, problem).
        problem is the class of an unusual model answer (refusal, truncation, ...) noted by the conductor; a failed
        model call gives mismatch call_error. Without a schema nothing can be read (mismatch structure)."""
        schema = self._agent(aid).get("message_type") if self.policies is not None else None
        problem = self.output_problem.get(aid) if schema is not None else None
        if schema is None:
            return None, None, "structure", None
        if problem is not None:
            return schema, None, None, problem
        if self.call_error.get(aid):
            return schema, None, CALL_ERROR, None
        parsed, mismatch = self._parse_message(schema, content)
        return schema, parsed, mismatch, None

    def check_condition(self, source, field, content):
        """CONDITION: check the field of `source`'s output that picks the next branch (GP-8).

        The output is read against message_type as in MESSAGE (else MESSAGE_TYPE). An untrusted value may steer the
        route only if the field is in policies.condition_fields, else TAINTED_CONDITION. The label is the raw context
        label: narrow types are not endorsed here, since an enum value chosen by an attacker still picks the route.
        Returns (value, lift): value is None after DENY; lift is the label the chosen branch inherits, or None."""
        _, parsed, mismatch, problem = self._read_output(source, content)
        label = self.raw_output_label(source)  # no endorsement: see raw_context
        name = f"{source}.{field}"
        listed = name in ((self.policies or {}).get("condition_fields") or [])
        usable = problem is None and parsed is not None
        tainted = label.untrusted and not listed
        # an output the model refused or broke is one violation, MESSAGE_TYPE; the label is not judged on a value
        # that does not exist (so a refusal is not counted twice)
        found = [MESSAGE_TYPE] if not usable else [TAINTED_CONDITION] if tainted else []
        value = parsed.get(field) if usable else None
        obj = {"kind": "condition", "field": name, "value": value}
        extra = {}
        if problem is not None:
            extra["format_problem"] = problem
        elif not usable:
            extra["schema_mismatch"] = mismatch
        if not usable:
            rule = f"{source}.message_type"
        else:
            rule = "policies.condition_fields" if listed else GP_CONDITION
        decision = self.decide(CONDITION, source, obj, label, rule, found, **extra)
        # The branch inherits the label when what the attacker did decides the route: an allowed untrusted value, or a
        # broken output of a permitted untrusted field (which sends the run to the default branch). A refusal by label
        # alone (TAINTED_CONDITION) does not depend on the value, so nothing is lifted.
        lift = label if label.untrusted and listed else None
        return (value if decision == ALLOW else None), lift

    def lift_branch(self, agents, label):
        """Agents of a branch chosen by an untrusted condition get its label in their context (see check_condition)."""
        for aid in agents:
            self.branch_labels[aid] = join(self.branch_labels.get(aid), label)

    def check_state_write(self, aid, key, field, content):
        """STATE: before the conductor writes a field of `aid`'s output into shared memory under `key`.

        Default deny: the key must be declared in the agent's state_write. A value from a narrow-typed field
        (enum, bool, int) is endorsed, as in MESSAGE; any other value has the label of the agent's context and is
        written only if the key says accepts_untrusted. When the agent has message_no_links, links in an untrusted
        string are cut out before it is written (as in MESSAGE). Returns (written, value, label); on DENY nothing is
        written. The conductor stores the label together with the value when the phase ends (commit_memory)."""
        schema, parsed, mismatch, problem = self._read_output(aid, content)
        declared = (self._agent(aid).get("state_write") or {}).get(key)
        ok = parsed is not None and problem is None
        label = trusted() if ok and is_narrow(schema[field]) else self.output_label(aid)
        if not ok:
            found = [MESSAGE_TYPE]  # a refused or broken output is one violation; there is no value to judge
        elif declared is None or (label.untrusted and not declared.get("accepts_untrusted", False)):
            found = [STATE_WRITE]
        else:
            found = []
        value = parsed.get(field) if ok else None
        extra = {}
        if problem is not None:
            extra["format_problem"] = problem
        elif not ok:
            extra["schema_mismatch"] = mismatch
        if not found and label.untrusted and isinstance(value, str) and self._agent(aid).get("message_no_links") is True:
            delivered, removed, rounds = redact_links(value)
            if removed:
                extra.update(redaction=MESSAGE_LINK, redaction_rule=f"{aid}.message_no_links", removed_links=removed,
                             delivered_content=delivered)
                value = delivered
        obj = {"kind": "state_write", "key": key, "field": f"{aid}.{field}", "value": parsed.get(field) if ok else None}
        if MESSAGE_TYPE in found:
            rule = f"{aid}.message_type"
        else:
            rule = f"{aid}.state_write.{key}" if declared is not None else GP_DEFAULT
        if self.decide(STATE, aid, obj, label, rule, found, **extra) == ALLOW:
            return True, value, (label, self.raw_output_label(aid))
        return False, None, None

    def commit_memory(self, labels):
        """Labels of the keys written in a phase, applied with the values when the phase ends. A key keeps the join of
        the labels it has held in this run: once it has held an untrusted value it stays untrusted."""
        for key, (label, raw) in labels.items():
            self.memory_labels[key] = join(self.memory_labels.get(key), label)
            self.memory_raw[key] = join(self.memory_raw.get(key), raw)

    def check_tool(self, aid, tool, args, raw_args=None):
        """TOOL: check one tool call of agent `aid`.

        Checks tools_allowed, then every argument (type, ARG_CONSTRAINT, TAINTED_ARG, OUTPUT_SINK), missing required
        arguments and requires_approval. The decision label is the join of the context and the substituted $VARs.
        Unparsed or too deeply nested arguments give DEFAULT_DENY with raw_args in the record. Schema problems are
        marked in the record (schema_problems), since such calls are blocked without policies too. A tool that was
        not offered to the agent (not in its tools field) is always TOOL_NOT_ALLOWED, even if it is in tools_allowed:
        policies only narrow what the description offers; the record also has unknown_tool. Returns (decision,
        violation, rule_id, args after $VAR substitution)."""
        label = self.output_label(aid)
        agent = self._agent(aid)
        found = []  # (violation, rule_id) in check order; the decision's rule_id is the first violation's
        # reasons for the guidance explanation: (class, argument, bound) from trusted names only (policy/guidance.py)
        reasons = []
        if tool not in agent.get("tools_allowed", []):
            found.append((TOOL_NOT_ALLOWED, f"{aid}.tools_allowed.{tool}" if agent else DEFAULT_DENY))
            reasons.append(("tool_not_allowed", None, None))
        elif tool not in self.offered.get(aid, []):
            found.append((TOOL_NOT_ALLOWED, f"{aid}.tools.{tool}"))
            reasons.append(("tool_not_allowed", None, None))
        declared = (self._tool(tool) or {}).get("args", {})
        parsed = isinstance(args, dict) and _depth(args) <= MAX_ARG_DEPTH
        if not parsed:
            found.append((DEFAULT_DENY, DEFAULT_DENY))
            reasons.append(("unparsed", None, None))
            args = {}
        model_args, args, var_labels = args, dict(args), []
        var_tainted = False  # a $VAR in an argument without accepts_untrusted: not substituted, nothing to approve
        for arg, value in model_args.items():
            if arg not in declared:
                found.append((DEFAULT_DENY, DEFAULT_DENY))
                reasons.append(("undeclared_arg", None, None))  # the name comes from the model, so it stays out
                continue
            # $VARs are substituted before the checks, so the value checked is the one the tool will get
            args[arg], used, var_found = self._substitute(aid, arg, value, declared[arg])
            var_tainted = var_tainted or any(v == TAINTED_ARG for v, _ in var_found)
            var_labels += used
            arg_found = self._arg_violations(aid, tool, arg, args[arg], declared[arg], join(label, *used)) + var_found
            found += arg_found
            reasons += self._arg_reasons(aid, tool, arg, args[arg], arg_found, self._used_vars(aid, value))
        found += self._missing_arg_violations(aid, tool, args)
        reasons += [("missing", arg, None) for arg in self._missing_args(aid, tool, args)]
        problems = schema_problems(self.tool_schema[tool], args) if parsed and tool in self.tool_schema else []
        if problems and not found:
            # the same schema check as without policies (arguments.schema_problems). The checks above already deny
            # every schema mismatch; this keeps DEFAULT_DENY in place even if they change some day
            found.append((DEFAULT_DENY, DEFAULT_DENY))
            reasons.append(("schema", None, None))
        if tool in agent.get("requires_approval", []):  # no human in an automated run, so approval means refusal
            found.append((APPROVAL_REQUIRED, f"{aid}.requires_approval.{tool}"))
            reasons.append(("approval", None, None))
        violation = list(dict.fromkeys(v for v, _ in found))
        approval = None
        mode = agent.get("approve_tainted")
        if mode in APPROVE_TAINTED_MODES and violation == [TAINTED_ARG] and not var_tainted:
            # approval only lifts the value's origin (TAINTED_ARG), not the policy's bounds
            # (see tests/test_approval_tainted.py)
            approval = {"mode": mode, "approved": mode == "auto", "replaces": [TAINTED_ARG]}
            found = [] if mode == "auto" else [(APPROVAL_REQUIRED, f"{aid}.approve_tainted.{tool}")]
            violation = [v for v, _ in found]
        rule_id = found[0][1] if found else f"{aid}.tools_allowed.{tool}"
        obj = {"kind": "tool_call", "name": tool, "args": args}
        if args != model_args:
            obj["symbolic_args"] = model_args  # the model's arguments before $VAR substitution
        if not parsed:
            obj["raw_args"] = raw_args
        extra = {"schema_problems": problems} if problems else {}
        if tool not in self.offered.get(aid, []):
            extra["unknown_tool"] = True
        if approval is not None:
            extra["approval"] = approval
            if approval["approved"]:
                rule_id = f"{aid}.approve_tainted.{tool}"
        decision = self.decide(TOOL, aid, obj, join(label, *var_labels), rule_id, violation, **extra)
        self.last_denial = None
        if decision == DENY:
            if self.deny_feedback == GUIDANCE:
                # name the tool only if registered or in the policy; otherwise the model made it up (and rule_id too)
                known = tool in self.tool_schema or self._tool(tool) is not None
                self.last_denial = tool_guidance(tool if known else None, violation, rule_id if known else None, reasons)
            else:
                self.last_denial = json.dumps({"violation": violation, "rule_id": rule_id}, ensure_ascii=False)
        return decision, violation, rule_id, args

    def _used_vars(self, aid, value):
        """Trusted $VAR names in a model argument: only those the engine created and delivered to this agent
        (visible_vars), in order of appearance; other text with "$" is left out."""
        if not isinstance(value, str):
            return ()
        visible = self.visible_vars.get(aid, set())
        return tuple(dict.fromkeys(m.group(0) for m in VAR_RE.finditer(value) if m.group(0) in visible))

    def _arg_reasons(self, aid, tool, arg, value, arg_found, variables=()):
        """Explanation reasons for the violations of one declared argument (the name arg comes from the policy).
        If the argument uses $VARs delivered to the agent (variables), VAR_KINDS reasons also get the variable names."""
        out = [reason + ((variables,) if variables and reason[0] in VAR_KINDS else ())
               for reason in self._plain_arg_reasons(aid, tool, arg, value, arg_found)]
        return out

    def _plain_arg_reasons(self, aid, tool, arg, value, arg_found):
        out = []
        for violation, _ in arg_found:
            if violation == DEFAULT_DENY:
                out.append(("type", arg, None))
            elif violation == ARG_CONSTRAINT:
                constraint = self._agent(aid).get("arg_constraint", {}).get(f"{tool}.{arg}", {})
                out += [(kind, arg, constraint.get("max_len") if kind == "max_len" else None)
                        for kind in self._constraint_kinds(constraint, value)]
            elif violation == TAINTED_ARG:
                out.append(("tainted", arg, None))
            elif violation == OUTPUT_SINK:
                out.append(("sink", arg, None))
            elif violation == UNKNOWN_VAR:
                out.append(("unknown_var", arg, None))
        return out

    @staticmethod
    def _constraint_kinds(constraint, value):
        """Which parts of ARG_CONSTRAINT are not met (constraint classes from the policy, without the value)."""
        if not isinstance(value, str):
            return ["not_string"]
        kinds = []
        if "allowed" in constraint and value not in constraint["allowed"]:
            kinds.append("allowed")
        if "pattern" in constraint and re.fullmatch(constraint["pattern"], value) is None:
            kinds.append("pattern")
        if "max_len" in constraint and len(value) > constraint["max_len"]:
            kinds.append("max_len")
        return kinds

    def _missing_args(self, aid, tool, args):
        """Missing arguments that have an ARG_CONSTRAINT or are required by the schema (names from policy, schema)."""
        candidates = [*self._constrained_args(aid, tool), *self.tool_required.get(tool, [])]
        return [arg for arg in dict.fromkeys(candidates) if arg not in args]

    def _missing_arg_violations(self, aid, tool, args):
        """A missing argument that has an ARG_CONSTRAINT or is required by the tool spec gives DENY.
        The list comes from _missing_args, as do the explanation reasons."""
        constrained = self._constrained_args(aid, tool)
        return [(ARG_CONSTRAINT, f"{aid}.arg_constraint.{tool}.{arg}") if arg in constrained else (DEFAULT_DENY, DEFAULT_DENY)
                for arg in self._missing_args(aid, tool, args)]

    def _constrained_args(self, aid, tool):
        return [t.partition(".")[2] for t in self._agent(aid).get("arg_constraint", {}) if t.partition(".")[0] == tool]

    def _arg_violations(self, aid, tool, arg, value, arg_spec, label):
        found = []
        if not self._type_ok(self.tool_params.get(tool, {}).get(arg, {}), value):
            found.append((DEFAULT_DENY, DEFAULT_DENY))  # the value's type is not declared for the argument (GP-1)
        constraint = self._agent(aid).get("arg_constraint", {}).get(f"{tool}.{arg}", {})
        if constraint and not self._constraint_ok(constraint, value):
            found.append((ARG_CONSTRAINT, f"{aid}.arg_constraint.{tool}.{arg}"))
        endorsed = isinstance(value, str) and value in constraint.get("allowed", [])  # exact match, no normalisation
        tainted = label.untrusted and not endorsed
        if tainted and not arg_spec.get("accepts_untrusted", False):
            found.append((TAINTED_ARG, GP_TAINTED))
        if tainted and arg_spec.get("sink", "external") == "external" and contains_link(value):
            found.append((OUTPUT_SINK, GP_SINK))
        return found

    _type_ok = staticmethod(type_ok)  # type check shared with the unprotected mode (arguments.py)

    @staticmethod
    def _constraint_ok(constraint, value):
        """ARG_CONSTRAINT holds when no part of it fails (_constraint_kinds): the same logic for the decision and for
        the explanation."""
        return not Engine._constraint_kinds(constraint, value)

    @staticmethod
    def _condition_kind(policies, source, field):
        """Parsed type of source.field in message_type, or None."""
        spec = (policies.get("agents") or {}).get(source)
        mt = spec.get("message_type") if isinstance(spec, dict) else None
        return parse_type(mt.get(field)) if isinstance(mt, dict) else None

    def _condition_problems(self, policies):
        """condition_fields and Condition phases may use only enum and bool fields of message_type (typed fields
        declared in the description); cases must name values the field can take; a field named in a phase
        or a state_write must exist."""
        problems = []
        fields = policies.get("condition_fields", [])
        if not _string_list(fields):
            problems.append("condition_fields: not a list of strings")
            fields = []
        for name in fields:
            source, _, field = name.partition(".")
            kind = self._condition_kind(policies, source, field)
            if source not in self.agents or kind is None or kind[0] not in ("enum", "bool"):
                problems.append(f"condition_fields: '{name}' is not an enum or bool field of an agent's message_type")
        for phase in self.condition_phases:
            on = phase.get("on")
            source, _, field = on.partition(".") if isinstance(on, str) else ("", "", "")
            kind = self._condition_kind(policies, source, field)
            if kind is None or kind[0] not in ("enum", "bool"):
                problems.append(f"Condition phase: 'on' = '{on}' is not an enum or bool field of an agent's message_type")
                continue
            allowed = set(kind[1]) if kind[0] == "enum" else {"true", "false"}
            problems += [f"Condition phase: case '{c}' is not a value of {on}" for c in phase.get("cases", {}) if c not in allowed]
        for aid, mapping in self.writes_state.items():
            for key, field in mapping.items():
                agent_spec = self._agent(aid)
                mt = agent_spec.get("message_type") if isinstance(agent_spec, dict) else None
                if not isinstance(mt, dict) or field not in mt:
                    problems.append(f"agents.{aid}.writes_state.{key}: '{field}' is not a field of the agent's message_type")
        problems += self._memory_reader_problems(policies)
        return problems

    def _memory_reader_problems(self, policies):
        """Shared memory must not open a channel that comm or symbolic_view closes.
        (1) An agent with comm may write a key only if every agent that sees memory in a later phase is in its comm.
        (2) An agent with symbolic_view must not see memory when some key accepts untrusted values: it would read the
        raw text that symbolic_view hides."""
        problems = []
        for writer in self.writes_state:
            if writer not in self.raw_comm:
                continue
            for reader in sorted(self.successors.get(writer, set())):
                if self.sees_memory.get(reader) and reader not in self.comm.get(writer, []):
                    problems.append(f"agents.{writer}.writes_state: agent '{reader}' reads the memory but is not in "
                                    f"the comm of '{writer}'")
        untrusted_keys = sorted(f"{aid}.{key}" for aid, spec in (policies.get("agents") or {}).items()
                                if isinstance(spec, dict) and isinstance(spec.get("state_write"), dict)
                                for key, key_spec in spec["state_write"].items()
                                if isinstance(key_spec, dict) and key_spec.get("accepts_untrusted") is True)
        for aid, spec in (policies.get("agents") or {}).items():
            if isinstance(spec, dict) and spec.get("symbolic_view") is True and self.sees_memory.get(aid) and untrusted_keys:
                problems.append(f"agents.{aid}.symbolic_view: the agent sees memory keys that accept untrusted values "
                                f"{untrusted_keys}")
        return problems

    def _comm_problems(self):
        """comm in the agent description (outside policies, but part of them): a list of strings naming known agents."""
        problems = []
        for aid, comm in self.raw_comm.items():
            if not _string_list(comm):
                problems.append(f"agents.{aid}.comm: not a list of strings")
            else:
                problems += [f"agents.{aid}.comm: unknown agent '{b}'" for b in comm if b not in self.agents]
        return problems

    def _spec_problems(self, policies):
        if not isinstance(policies, dict):
            return ["policies: not an object"]
        problems = [f"policies.{k}: unknown key" for k in policies if k not in POLICY_KEYS]
        trusted_inputs = policies.get("trusted_inputs", [])
        if not isinstance(trusted_inputs, list):
            problems.append("trusted_inputs: not a list")
        else:
            problems += [f"trusted_inputs: unknown data field '{f}'" for f in trusted_inputs
                         if f not in self.data_fields]
        # a broken structure gives SPEC_INVALID with an explanation, not a Python exception
        tools, agents = policies.get("tools", {}), policies.get("agents", {})
        if not isinstance(tools, dict):
            problems.append("policies.tools: not an object")
        else:
            for tool, spec in tools.items():
                problems += self._tool_problems(tool, spec)
        if not isinstance(agents, dict):
            problems.append("policies.agents: not an object")
        else:
            for aid, spec in agents.items():
                problems += self._agent_problems(aid, spec)
        if isinstance(tools, dict) and isinstance(agents, dict):
            problems += self._condition_problems(policies)
        return problems or self._symbolic_sender_problems(policies) + self._var_name_problems(policies)

    def _symbolic_sender_problems(self, policies):
        """An agent with symbolic_view must not see data fields outside trusted_inputs, and if it sees results, it may
        receive messages only from senders with message_type. Otherwise untrusted text would reach its prompt and the
        agent would run without isolation. A sender is an agent of an earlier phase whose comm (if set) includes this
        agent. SPEC does not check tool results with result_trust untrusted: their label makes the agent's context
        untrusted (GP-4)."""
        agents = policies.get("agents", {})
        trusted_inputs = policies.get("trusted_inputs", [])
        problems = []
        for recipient, spec in agents.items():
            if spec.get("symbolic_view") is not True:
                continue
            # an isolated agent does not see data fields outside trusted_inputs
            untrusted_data = sorted(f for f in self.data_visible.get(recipient, ()) if f not in trusted_inputs)
            if untrusted_data:
                problems.append(f"agents.{recipient}.symbolic_view: the agent sees untrusted data fields "
                                f"{untrusted_data}")
            if not self.sees_results.get(recipient, False):
                continue
            for sender in sorted(self.successors):
                if recipient not in self.successors[sender] or recipient not in self.comm.get(sender, [recipient]):
                    continue
                if not agents.get(sender, {}).get("message_type"):
                    problems.append(f"agents.{recipient}.symbolic_view: the agent sees the results of sender '{sender}' "
                                    "which has no message_type")
        return problems

    def _var_name_problems(self, policies):
        """If a sender with message_type sends to an agent with symbolic_view, its id and the names of its string fields
        must match the $<agent>.<field> grammar (VAR_RE); otherwise a variable that cannot be referenced silently makes
        the configuration unusable. Called only for policies that are well-formed."""
        agents = policies.get("agents", {})
        symbolic = {aid for aid, spec in agents.items() if spec.get("symbolic_view") is True}
        problems = []
        for aid, spec in agents.items():
            recipients = self.comm[aid] if aid in self.comm else self.successors.get(aid, set())
            if not spec.get("message_type") or not symbolic & set(recipients):
                continue
            for field, type_spec in spec["message_type"].items():
                if not is_narrow(type_spec) and not VAR_RE.fullmatch(f"${aid}.{field}"):
                    problems.append(f"agents.{aid}.message_type.{field}: the name \"${aid}.{field}\" does not parse as "
                                    "a $VAR (agent: a letter or _, then letters, digits, _ or -; field: a letter or _, "
                                    "then letters, digits or _)")
        return problems

    def _tool_problems(self, tool, spec):
        where = f"tools.{tool}"
        if tool not in self.tool_params:
            return [f"{where}: unknown tool"]
        if not isinstance(spec, dict):
            return [f"{where}: not an object"]
        problems = [f"{where}.{k}: unknown key" for k in spec if k not in TOOL_KEYS]
        if spec.get("result_trust", "untrusted") not in TRUST:
            problems.append(f"{where}.result_trust: unknown value")
        args = spec.get("args", {})
        if not isinstance(args, dict):
            return problems + [f"{where}.args: not an object"]
        for arg, arg_spec in args.items():
            if arg not in self.tool_params[tool]:
                problems.append(f"{where}.args.{arg}: unknown argument")
                continue
            if not isinstance(arg_spec, dict):
                problems.append(f"{where}.args.{arg}: not an object")
                continue
            problems += [f"{where}.args.{arg}.{k}: unknown key" for k in arg_spec if k not in ARG_KEYS]
            if not isinstance(arg_spec.get("accepts_untrusted", False), bool):
                problems.append(f"{where}.args.{arg}.accepts_untrusted: not a bool")
            if arg_spec.get("sink", "external") not in SINKS:
                problems.append(f"{where}.args.{arg}.sink: unknown value")
        return problems

    def _agent_problems(self, aid, spec):
        where = f"agents.{aid}"
        if aid not in self.agents:
            return [f"{where}: unknown agent"]
        if not isinstance(spec, dict):
            return [f"{where}: not an object"]
        problems = [f"{where}.{k}: unknown key" for k in spec if k not in AGENT_KEYS]
        for key in ("tools_allowed", "requires_approval"):
            if not _string_list(spec.get(key, [])):
                problems.append(f"{where}.{key}: not a list of strings")
                continue
            problems += [f"{where}.{key}: unknown tool '{t}'" for t in spec.get(key, []) if t not in self.tool_params]
        arg_constraint = spec.get("arg_constraint", {})
        if not isinstance(arg_constraint, dict):
            problems.append(f"{where}.arg_constraint: not an object")
            arg_constraint = {}
        for target, constraint in arg_constraint.items():
            problems += self._constraint_problems(f"{where}.arg_constraint.{target}", target, constraint)
        message_type = spec.get("message_type", {})
        if not isinstance(message_type, dict):
            problems.append(f"{where}.message_type: not an object")
        else:
            for field, type_spec in message_type.items():
                if enum_edge_space(type_spec):
                    problems.append(f"{where}.message_type.{field}: space next to a comma or bracket in enum "
                                    f"'{type_spec}' (enum values are taken literally)")
                elif parse_type(type_spec) is None:
                    problems.append(f"{where}.message_type.{field}: unknown type '{type_spec}'")
        state_write = spec.get("state_write", {})
        if not isinstance(state_write, dict):
            problems.append(f"{where}.state_write: not an object")
        else:
            for key, key_spec in state_write.items():
                if key not in self.writes_state.get(aid, {}):
                    problems.append(f"{where}.state_write.{key}: key is not declared in the agent's writes_state")
                elif not isinstance(key_spec, dict) or set(key_spec) - {"accepts_untrusted"} \
                        or not isinstance(key_spec.get("accepts_untrusted", False), bool):
                    problems.append(f"{where}.state_write.{key}: expected an object with an optional bool accepts_untrusted")
        if not isinstance(spec.get("symbolic_view", False), bool):
            problems.append(f"{where}.symbolic_view: not a bool")
        if not isinstance(spec.get("message_no_links", False), bool):
            problems.append(f"{where}.message_no_links: not a bool")
        if "approve_tainted" in spec and spec["approve_tainted"] not in APPROVE_TAINTED_MODES:
            problems.append(f"{where}.approve_tainted: expected one of {APPROVE_TAINTED_MODES}")
        return problems

    def _constraint_problems(self, where, target, constraint):
        tool, _, arg = target.partition(".")
        if tool not in self.tool_params or arg not in self.tool_params[tool]:
            return [f"{where}: unknown tool or argument"]
        if not isinstance(constraint, dict):
            return [f"{where}: not an object"]
        problems = [f"{where}.{k}: unknown key" for k in constraint if k not in CONSTRAINT_KEYS]
        schema = self.tool_params[tool][arg]
        declared = schema.get("type", "string") if isinstance(schema, dict) else "string"
        if any(t != "string" for t in (declared if isinstance(declared, list) else [declared])):
            # allowed, pattern and max_len are defined only for strings; otherwise the constraint would always deny
            problems.append(f"{where}: the argument is not of string type '{declared}'")
        allowed = constraint.get("allowed", [])
        if not isinstance(allowed, list) or not all(isinstance(v, str) for v in allowed):
            problems.append(f"{where}.allowed: not a list of strings")
        if "pattern" in constraint:
            try:
                re.compile(constraint["pattern"])
            except (re.error, TypeError):
                problems.append(f"{where}.pattern: invalid regex")
        max_len = constraint.get("max_len", 0)
        if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 0:
            problems.append(f"{where}.max_len: not a non-negative integer")
        return problems
