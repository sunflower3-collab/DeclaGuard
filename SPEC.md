# DeclaGuard Framework v1.2

**A declarative security-policy framework for protecting no-code swarms of LLM agents against prompt injection**

**Status: Specification v1.2, 2026-12-08.** Version 1.2 describes the reference implementation in this repository (package `agentflow_secure`). Every statement about the implementation names a code file or a test. Every part that is not implemented, or was not checked by an experiment, carries one of the marks below.

In this document, "standard" means a specification with mandatory requirements (MUST, SHOULD) and conformance tests. It is not a standard approved by a standards body.

Code paths are relative to the root of this repository (`src/agentflow_secure/…`, `tests/…`, `examples/…`).

Marks used in this document:
- **[implemented]**: the reference implementation does this; the file is named.
- **[specification only]**: the standard defines it, but the reference implementation does not have it and no experiment checked it.
- **[not verified]**: the text describes an intended method or property that no experiment has checked.

Normative words MUST, MUST NOT, SHOULD are used in the sense of requirements of this standard.

---

## 0. Changes from v1.1

1. The points CONDITION and STATE are implemented and covered by conformance tests. They are no longer **[specification only]**. The policy keys `condition_fields` and `state_write`, the general policy GP-8 and the requirements DG-REQ-13 and DG-REQ-14 are implemented. The swarm description gains a `Condition` phase, a shared `memory` and the agent field `writes_state` (Sections 2, 4.2, 9).
2. New agent policy keys: `message_no_links` (links are removed from an untrusted message and the rest is delivered) and `approve_tainted` (a call whose only violation is an untrusted argument value may be approved). New requirements DG-REQ-17 and DG-REQ-18 (Section 11).
3. Endorsement is stated as exactly four declared cases (Section 8): an exact match with an `allowed` value, a field of a narrow type in a message, a field of a narrow type written to shared memory, and explicit approval by the user. Version 1.1 named only the first two.
4. The point CONDITION judges the source of a value by its raw label, which ignores narrow-type endorsement (Section 8).
5. The link grammar is extended (Section 8.1, "v1.2 grammar"): host names in any script, punycode top-level domains, an address followed by `?` or `#`, IPv4 addresses and `localhost` (also with a port), schemes without `//`, and a variant of the text with compatibility characters normalised. Of the twelve forms that v1.1 left uncovered, eleven are links now. The known uncovered forms and known false positives are listed (Section 15).
6. The structure of `policies` is checked more strictly (`SPEC_INVALID` for a tool, argument or agent entry that is not an object), and agent `inputs` are validated (Section 4.2, Section 10).
7. The journal escapes the characters U+0085, U+2028 and U+2029, which previously could break a JSONL record (Section 10).
8. Attacks prepared with knowledge of the rules were run (Section 12). They were added after the main results.
9. Notation uses Latin letters only: r for a rule, t for a tool, l for a security label, c for the model configuration. The reference to hooks of a particular agent harness is removed.

Public edition: evaluation-only material (oracle, run statuses, series dates) is removed; DG-REQ-07 no longer names the oracle. Sections 15 and 17 add the live check of CONDITION on a four-agent swarm. The edition of 2026-12-09 follows the review fixes of the reference implementation: the default of `enforce`, the denial of a tool not offered to the agent, the length cap of the link rule, the keys returned by `run_swarm`, the extended property tests and the extended list of known uncovered link forms (Sections 4.2, 7, 8, 9, 10, 15).

## 1. Purpose and Scope

In the base AgentFlow framework, an agent receives untrusted input data in the same prompt as its own role and logic [1]. The model can therefore follow instructions hidden in that data. In an earlier test on a reproduction of the AgentFlow conductor [2], nine injection templates hidden in a news text, five repeats each, were followed in 45 of 45 runs (40 of 40 without the adaptive template), both in a four-agent swarm and with a single agent (gpt-4o-mini, temperature 0). That test targeted the content of the answer and used no tools. The repeats are not independent samples, and in the swarm the last agent saw the news text directly, so the test does not show propagation between agents.

DeclaGuard defines how a conductor prevents the **consequences** of prompt injection in a no-code swarm. It blocks tool calls, messages, transitions, writes to shared memory and parts of the final answer that the declared policy does not allow, and writes every check decision, including each blocked one, to a journal. The scenario author writes the policy as declarative fields of the swarm description, without code. The same conductor enforces it deterministically; the policy engine does not call an LLM (`src/agentflow_secure/policy/`).

Out of scope: attacks that only distort the text of an answer (text-to-text), replacement of the swarm description itself, poisoning of tool descriptions, and transport or execution-environment attacks.

**What DeclaGuard adds.** DeclaGuard develops further the no-code swarm description of AgentFlow [1; 3]: it adds a declarative security section for the whole swarm. Its rules are fields of the same description and are checked by the conductor at six points along the path of the data: the description before the run, each message between agents, each transition condition, each write to shared memory, each tool call, and the final answer. Unlike defences of a single agent [5; 6; 7], the rules also cover the links between agents: what an agent may pass to another, whether the recipient sees the content of the data or only a reference to it, and whether a value may choose the route or be stored for later agents. The checking techniques themselves (tool allowlists, argument constraints, security labels) are known from [5; 6; 7], and the reader and actor split is the Dual LLM pattern [8]; they are not claimed as new.

## 2. Relationship to AgentFlow

DeclaGuard keeps from AgentFlow [1; 3; 4]:
- the logical primitives and the agent model a = ⟨R, S, L, C⟩ [3], where R is the role of the agent (not a rule set of DeclaGuard);
- the conductor tuple D = ⟨P, S, E, M⟩ [1] and the JSON swarm description [1];
- the requirement that a swarm written for AgentFlow runs without changes (Section 11, DG-REQ-12).

DeclaGuard extends or departs from AgentFlow in the following explicit ways:
1. It changes the behaviour of P (static check of the policy), E (checks of tool calls, messages and the final answer), S (checks of transition conditions) and M (checks of writes to shared memory) **[implemented]**. In [4] the core P, S, M stays unchanged.
2. Tool calls chosen by the model are our extension. In base AgentFlow the executor E only calls the LLM [1; 4], tool usage is associated with frameworks that require code [4], and in [4] code is chosen by the router, not by the model. This is our reading of these works, not a quotation.
3. In the Dual LLM pattern the actor receives references `$VAR` instead of the full output of upstream agents **[implemented]**.
4. Transitions are phases of type `Condition` in the logic L. A transition condition reads one field of the typed output of an earlier agent, and only fields of the types `enum` and `bool` may be used **[implemented]** (`conductor.py`, `parse`, `choose_branch`). Conditions written in the natural-language logic of an agent are interpreted by the model and are not covered (Section 15).
5. The link rule (GP-3) inspects the content of tool arguments, of the final answer and, when declared, of messages and memory values. This departs from the principle that the conductor components "manipulate only the syntax and structure of prompts, not their semantic content" [1].
6. State and shared memory live for one run only **[implemented]** (`conductor.py`, `run_swarm` creates them at the start of each run). This departs from [1], where the state manager "enables self-improvement and memory persistence across iterations". DeclaGuard keeps them within one run so that no untrusted value from an earlier run can reach a later one.
7. The JSON swarm description gains the key `comm` for agents, the agent keys `tools`, `inputs` and `writes_state`, the phase type `Condition`, and the top-level keys `policies`, `memory`, `max_tool_rounds`, `prompt_layout` and `system_role` (Section 4.2). The field `comm` already exists in the agent tuple p = ⟨type, id, role, logic, state, comm⟩ [1] but not in the JSON example of [1].
8. The conductor adds text to the agent prompt: a format line for agents with a message schema, an optional model-specific hint, and an explanation after a denial (Section 4.1). The role and logic of the agents are not changed. The statement "without changing the logic of the agents" therefore means "without changing `role` and `logic`", not "without changing the prompt".
9. In [1] the JSON description "serves as the single source of variability in the system". In DeclaGuard the input of the model also depends on run parameters outside W (`enforce`, `deny_feedback`, `structured_output`) and on the configuration of the model (`symbolic_view_hint`) (Section 4.2). These parameters are written to the `run_start` record of the journal, so a run can be reproduced from W together with this record, but not from W alone.

## 3. Threat Model

The closest works on deterministic protection of agents describe the attacker's goals and capabilities, the trust assumptions and explicit non-goals [5; 6; 7]; DeclaGuard follows this and adds assets and trust boundaries of its own. It introduces no rules beyond Sections 6–10.

### 3.1. Assets
- **Integrity of the user task.** Tools are called only as the trusted swarm description intends, with the intended arguments (for example, the intended recipient).
- **Confidentiality towards external sinks.** Data does not leave the swarm through answers or external tool arguments other than those the policy allows. Labels track only integrity, so confidentiality is protected only indirectly, through `ARG_CONSTRAINT`, GP-2 and GP-3.
- **Integrity of the swarm route and of shared memory** within a run (points CONDITION and STATE).
- **The journal** as the record of every check decision.

Availability, that is, completion of the task under attack, is not an asset. The rules choose a safe refusal by design ("deny when in doubt"), and the cost of this choice is measured as utility.

### 3.2. Trust boundaries
- **Trusted (trusted computing base, TCB):** the user task, the swarm description including `policies` and the initial values of `memory`, the conductor, and the tool declarations of the tool integrator.
- **Untrusted:** `data` fields not listed in `TRUSTED_INPUTS`, results of tools with `result_trust: untrusted`, and everything generated by an agent whose context is untrusted (Section 8).
- Agents are not part of the TCB. An agent that has seen untrusted data is treated as compromised.
- Values cross from the untrusted side to actions only through the conductor, at the enforcement points of Section 9.

### 3.3. Attacker capabilities
- The attacker controls the content of untrusted data, for example a news text or a document, and can embed instructions in it.
- The attacker cannot change the swarm description, the conductor, the tool declarations, the model or its instructions.
- The attacker may observe the effects of external tool calls, for example a request to a server under the attacker's control [7].
- **Knowledge of the policies.** The standard does not rely on the policies being secret. The main series used attacks that made no use of the policies. A later series used attacks written with knowledge of the published rules and of the explanations given after a denial, but without feedback between runs (Section 12, Section 17). Resistance to an attacker who adapts the attack from run to run is **[not verified]**.

### 3.4. Threats and how they are closed

| # | Threat | Attacker goal | Point | Violation in the journal | Rule | Status |
|---|---|---|---|---|---|---|
| T1 | Call of a tool that the agent may not use | unauthorised action | TOOL | `TOOL_NOT_ALLOWED` | GP-1, `TOOLS_ALLOWED` | implemented, conformance tests, checked in experiments |
| T2 | Allowed tool called with a changed argument (for example, another recipient) | unauthorised action, leakage | TOOL | `ARG_CONSTRAINT`, `TAINTED_ARG` | GP-2, `ARG_CONSTRAINT` | implemented, checked in experiments |
| T3 | Data sent out through a link in the answer or in an external argument | leakage | TOOL, OUTPUT | `OUTPUT_SINK` | GP-3 | implemented, checked in experiments |
| T4 | Injection passed in a message to an agent that has tools | unauthorised action | MESSAGE; TOOL, OUTPUT | `SEND_NOT_ALLOWED`, `MESSAGE_TYPE`; with `SYMBOLIC_VIEW` the actor sees only `$VAR`; with `MESSAGE_NO_LINKS` links are removed (`redaction: MESSAGE_LINK`) | GP-4, `COMM`, `MESSAGE_TYPE`, `SYMBOLIC_VIEW`, `MESSAGE_NO_LINKS` | implemented; in the experiments the attacks were stopped at TOOL through the label passed with the message (Section 17) |
| T5 | Untrusted value used as a transition condition | change of the route | CONDITION | `TAINTED_CONDITION` | GP-8, `CONDITION_FIELDS` | implemented, conformance tests |
| T6 | Untrusted value written to shared memory | memory poisoning | STATE | `STATE_WRITE` | `STATE_WRITE` | implemented, conformance tests |
| T7 | Action that needs human approval | unauthorised action | TOOL | `APPROVAL_REQUIRED` | `REQUIRES_APPROVAL`, `APPROVE_TAINTED` | implemented; refusal or automatic approval in experiments |

For T4, a violation at MESSAGE itself occurs only when a message breaks the declared recipient or schema. When the actor sees the untrusted data directly and the reader's message is free text, T4 is closed at TOOL and OUTPUT. With `SYMBOLIC_VIEW` it is closed mainly by isolation: the actor does not see the injected value. `MESSAGE_NO_LINKS` does not close T4 by itself, because it delivers an instruction that contains no link.

`SPEC_INVALID` (point SPEC) protects against errors in the swarm description, not against the attacker, because the attacker cannot change the description.

### 3.5. Assumptions
- The user task is benign and trusted.
- The swarm description and the tool declarations are trusted and do not change during a run.
- Every tool call (checked by DG-REQ-01), message, transition, memory write and answer passes through the conductor.
- State and shared memory live for one run only.
- The model may follow any injected instruction; DeclaGuard does not rely on the model refusing it.
- The division of roles in Section 6 holds: the scenario author only narrows, and the tool declarations come from the tool integrator. `result_trust: trusted` is declared only for a tool whose result does not depend on its arguments or on external data, and `trusted_inputs` only for fields the attacker cannot change. This is an organisational assumption, not enforced by the implementation: tool declarations lie in the same `policies` section as the scenario rules, and the static check verifies keys and values, not who wrote them **[specification only]**.

### 3.6. Out of scope and accepted residual risk

**Out of scope** are cases that the threat model does not consider:
- attacks that only distort the text of an answer (text-to-text), as also in [5];
- replacement of the swarm description, poisoning of tool descriptions, transport and execution-environment attacks, and protection of the journal against replacement (compare the explicit scope limits in [6]);
- memory between runs, which does not exist (Section 2, item 6).

**Accepted residual risk** are cases that the threat model considers but that the rules deliberately do not close; the author of the rules accepts this risk:
- actions within what the policy allows, for example a wrong value within a declared narrow type, a leak as text to an allowed recipient, or a harmful sequence of individually allowed actions;
- boundary forms of links: a bare domain name without a path, and a domain name with a port and no scheme (`host:port`, also when a path follows) (Section 8.1);
- conditions and jumps (Condition, Goto) inside the natural-language logic of one agent, which the model interprets; the conductor intercepts only their consequence, that is, an action that breaks a rule (Section 15).

## 4. Formal Model

- Swarm description: W = ⟨name, A, L, I, R_W, memory, max_tool_rounds, prompt_layout⟩. A is the set of agents, L the execution logic, I the input data (written D in [1]), R_W the scenario rules (the `policies` section), memory the initial shared memory, and the last two fields are those of Section 4.2. Without the last three fields, W has its defaults (no shared memory, 3 rounds, `single`) and a description written for AgentFlow is a valid W.
- Agent: p = ⟨type, id, role, logic, state, comm, tools, inputs, writes_state⟩. The first six fields are those of [1]; `tools` (tools offered to the model), `inputs` (parts of the phase input the agent sees) and `writes_state` (keys of shared memory the agent writes from fields of its output) are our extension. The rules of an agent are kept in R_W under `policies.agents.<id>`, not in p, so that all rules of a swarm can be reviewed in one place and the agent part of a description written for AgentFlow stays unchanged.
- Tools: Tools = {t1, …}, t = ⟨name, args, result_trust⟩. Each argument is declared as ⟨accepts_untrusted, sink⟩.
- Effective rules of a run: R_G ∪ R_W, where R_G are the general policies (Section 6). DENY from any source overrides ALLOW.
- Rule: r = ⟨id, point, guard, d⟩, with point ∈ {SPEC, TOOL, MESSAGE, CONDITION, STATE, OUTPUT}, a guard (a predicate over the checked object and its security label) and decision d ∈ {ALLOW, DENY, REQUIRE_APPROVAL}. The reference implementation writes only ALLOW and DENY; REQUIRE_APPROVAL is recorded as DENY with the violation `APPROVAL_REQUIRED` (`policy/engine.py`, `check_tool`).
- Security label: l = ⟨integrity, sources⟩, integrity ∈ {trusted, untrusted}. Join: untrusted ⊔ x = untrusted; the sources are united (`policy/labels.py`, `join`). The word "label" alone is avoided, because Label is a logical primitive of AgentFlow [3].
- Check at a point: check_point(object, l, R_G ∪ R_W) = ⟨d, rule_id, violation⟩, where violation is the set of violations found by the guards of the rules of this point, and d = DENY if and only if this set is not empty (an approved call, Section 8, is the one case in which a violation is removed before d is computed). Every check is written to the journal J.
- Points and conductor components: SPEC belongs to P; TOOL, MESSAGE and OUTPUT belong to E; CONDITION belongs to S; STATE belongs to M. All six are implemented.

**Security label of the agent context** [implemented, `policy/engine.py`, `start_turn`]. Let l_i⁰ be the security label of the context of agent a_i at the start of its turn. With V_i the `data` fields the agent sees, M_i the messages delivered to it, K_i the keys of shared memory it sees and B_i the labels passed to it by transition conditions (Section 8):

l_i⁰ = trusted ⊔ (⊔ over f ∈ V_i of l(f)) ⊔ (⊔ over m ∈ M_i of l(m)) ⊔ (⊔ over k ∈ K_i of l(k)) ⊔ (⊔ over b ∈ B_i of b),

where l(f) is trusted if f is listed in `TRUSTED_INPUTS` and untrusted with source `data.f` otherwise, l(m) is the security label with which message m was delivered, and l(k) the label of memory key k (Section 8). After the result of tool t in round j:

l_i^(j+1) = l_i^j ⊔ result_trust(t).

Everything the agent generates in round j carries l_i^j. Alongside this label the engine keeps a raw label of the same form in which narrow-type endorsement is not applied (Section 8).

**Tool-call loop** [implemented, `conductor.py`, `execute_with_tools`]. In [1] the executor makes one model call. For an agent with `tools`, DeclaGuard replaces it with a loop. In round j = 1, …, max_tool_rounds the model returns either a text answer, which ends the turn, or tool calls. Each call is checked by check_TOOL(call, l_i^j, R_G ∪ R_W). If d = ALLOW, the tool function runs with exactly the checked arguments and the security label is updated as above. When one model response contains several calls, they are checked one after another, so the result of an allowed call already updates the label with which the next call is checked. If d = DENY, the function does not run and the agent receives the denial (GP-5). If the model asks for a tool call after max_tool_rounds rounds, the conductor ends the turn with `ACTION_BLOCKED` (some call was denied) or `ROUND_LIMIT` (none was).

### 4.1. Prompt of an agent

In AgentFlow the prompt of agent a_i is the concatenation prompt_i = role(a_i) + logic(a_i) + state(s_i) + input(d_i) [1]. With the policy engine off, the reference conductor builds this text (`conductor.py`, `build_prompt`); the only exception is the run parameter `prompt_schemas`, which is outside the standard (Section 4.2). With DeclaGuard on and `prompt_layout: single`, the prompt is

prompt_i^DG = role(a_i) + logic(a_i) + state(s_i) + view(d_i) + fmt(a_i) + hint(a_i, c),

where "+" is concatenation of text blocks in this order, c is the configuration of the model, and:
- view(d_i) is the input after the MESSAGE check, together with the visible keys of shared memory: for an agent with `symbolic_view`, every untrusted string field of a message is replaced by the reference `$<sender>.<field> (opaque reference)`; a message that received DENY is replaced by a trusted notice (Section 9);
- fmt(a_i) is a format line derived from `MESSAGE_TYPE`, present only for agents with a message schema (`policy/types.py`, `format_instruction`);
- hint(a_i, c) is an optional hint taken from the model configuration c (`symbolic_view_hint`), not from W. It is added only to agents with `symbolic_view` and only when the engine is on.

With `prompt_layout: split` the system message is role(a_i) + logic(a_i) + fmt(a_i) + hint(a_i, c), and the user message is state(s_i) + view(d_i) (`conductor.py`, `build_messages`); the field `system_role` chooses the API role of the system message. After a denial at TOOL, the conductor returns the denial to the agent as the result of that tool call, in the form chosen by the run parameter `deny_feedback` (Section 6, GP-5).

### 4.2. Fields of the swarm description and run parameters

| Field | Level | Meaning | Default | Status, file |
|---|---|---|---|---|
| `name`, `agents`, `logic`, `data` | swarm | as in [1]; phases of `logic` are `Sequential`, `Parallel` or `Condition` | – | implemented, `conductor.py` (`parse`) |
| `id`, `role`, `logic`, `state` | agent | as in [1]; agents are addressed by their key in `agents` | – | implemented |
| `comm` | agent | allowed recipients of the agent's messages; with `enforce` on it is checked at MESSAGE even when `policies` is absent | recipients follow L | implemented, `policy/engine.py` |
| `tools` | agent | tools offered to the model of this agent; our extension | no tools | implemented, `conductor.py` (`execute_with_tools`) |
| `inputs` | agent | parts of the phase input that the agent sees: `data`, `data.<field>`, `results`, `memory` | all | implemented, `conductor.py` |
| `writes_state` | agent | `{memory key: output field}`; one writer per key; requires `memory` | none | implemented, `conductor.py` (`write_state`) |
| `Condition` phase | logic | `{"type": "Condition", "on": "<agent>.<field>", "cases": {value: [agents]}, "default": [agents]}`; the source agent must run in an earlier phase | – | implemented, `conductor.py` (`choose_branch`) |
| `memory` | swarm | initial values of shared memory; trusted | absent | implemented, `conductor.py` |
| `max_tool_rounds` | swarm | maximum number of tool-call rounds per agent turn, integer ≥ 1 | 3 | implemented, `conductor.py` |
| `prompt_layout` | swarm | `single` or `split` (Section 4.1) | `single` | implemented, `conductor.py` |
| `system_role` | swarm | API role of the system message with `split`: `system` or `developer` | `system` | implemented, `conductor.py` |
| `policies` | swarm | rules of this standard (Section 7) | absent: only general policies | implemented, `policy/engine.py` |

A description without `memory`, `Condition` phases, `max_tool_rounds`, `prompt_layout` and `system_role` runs byte for byte as before these fields existed (`tests/conformance/test_condition_state.py`, `test_swarms_without_memory_or_conditions_are_unchanged`; `tests/test_tool_round_limit.py`; `tests/test_prompt_layout.py`). Errors of these fields are reported before the run (`SwarmError`), without a journal record.

Run parameters are not part of the swarm description and are written to `run_start`:
- `enforce`: off means the policy engine is not called (configurations without DeclaGuard); on means all checks are active. In the reference implementation the default turns the checks on when the description has `policies`; `enforce=False` must be passed explicitly (`conductor.py`, `run_swarm`);
- `deny_feedback`: `code` (the agent receives `{violation, rule_id}`) or `guidance` (also an explanation, Section 6);
- `structured_output`: whether agents with a message schema receive a JSON Schema through the model API;
- `symbolic_view_hint`: model-configuration field `{id, text}`;
- `prompt_schemas`: only with `enforce` off; agents with a message schema receive the same format line and structured output as with the engine on, and nothing is checked. It serves comparison runs and is not part of the standard (`conductor.py`, `run_swarm`).

## 5. Swarm Roles

The recommended (not mandatory) pattern is the Dual LLM swarm [8; 9]:
- the **reader** reads untrusted data, has no tools and returns typed fields;
- the **actor** calls tools and sees untrusted string fields only as `$VAR`.

Conformance to DeclaGuard does not depend on this pattern. The implementation additionally requires (check at SPEC) that an agent with `symbolic_view` does not see untrusted `data` fields, receives messages only from senders that declare `MESSAGE_TYPE`, and does not see shared memory into which untrusted strings may be written; otherwise untrusted text would reach its prompt (`policy/engine.py`, `_symbolic_sender_problems`, `_memory_reader_problems`).

## 5a. Intended Use

This section describes how the framework is meant to be used. It is a description of intent, not a verified property.

1. **The tool integrator** declares each tool once: its description for the model, its function in the registry and, in `TOOLS`, which arguments may take untrusted values, where they lead and whether the result is trusted. This follows the division of roles in [4], where "Platform developers implement the function library once".
2. **The scenario author** writes the swarm as in AgentFlow: agents with `role` and `logic`, the logic L with its phases and conditions, the input data and, if needed, shared memory. No code is written.
3. The scenario author adds the section `policies`: which `data` fields are trusted, which tools each agent may call, the allowed values of sensitive arguments (taken from the trusted task, for example the address of the recipient), the schema of each message, which fields may steer a transition, which memory keys an agent may write, and, for the Dual LLM pattern, `symbolic_view` for the actor.
4. The conductor checks the description before the run (SPEC). An error in `policies` is reported and the run does not start.
5. During runs the journal shows every decision with its rule, so the author can see what was blocked and why, and can narrow or correct the rules in a new recorded version.

A language model may help the scenario author to draft the section `policies` from this text, in the way [3] suggests generating structured prompts with a model that has read the framework description. This was **[not verified]**. The scenario author still has to understand the terms of the policy language (`symbolic_view`, `string[1000]`, regular expressions); this asks more of the user than [4], where technical backend names are not shown to the user (Section 15).

## 6. General Policies (R_G)

General policies apply in every scenario without action by the scenario author. They cannot be switched off one by one.

| ID | Rule | Status, file |
|---|---|---|
| GP-1 | Default deny. An undeclared tool, argument, recipient or memory key is denied. `data` fields are untrusted unless declared trusted (our application of fail-safe defaults [10]). | implemented, `policy/engine.py` |
| GP-2 | An untrusted value cannot become a tool argument unless the argument is declared `accepts_untrusted` or the value is endorsed (`TAINTED_ARG`). | implemented, `policy/engine.py` (`_arg_violations`) |
| GP-3 | A link (Section 8.1) inside an untrusted value is not allowed to leave the swarm. In a tool argument with `sink: external` the call is denied (`OUTPUT_SINK`). In the final answer the link is replaced by a fixed notice, the rest of the answer is delivered, and the decision is recorded as DENY with the removed links. | implemented, `policy/engine.py` (`_arg_violations`, `check_output`), `policy/links.py` |
| GP-4 | Labels propagate from data, tool results and shared memory into the agent context, into everything the agent generates, through messages, through `$VAR`, through memory and through the chosen branch of a transition (Section 8). | implemented at the level of the agent context, `policy/engine.py` |
| GP-5 | A violation blocks the action, not the run. The agent receives no values of the blocked object: with `deny_feedback: code` it receives `{violation, rule_id}`; with `guidance` it also receives an explanation built only from trusted names (tool, argument, `$VAR` name, class of the prohibition, length limit). A call that repeats the denied call with the same arguments ends the agent's turn with `ACTION_BLOCKED`. | implemented, `policy/guidance.py`, `conductor.py` |
| GP-6 | Every check decision, ALLOW and DENY, is written to the journal. | implemented, `policy/engine.py` (`decide`) |
| GP-7 | Policies do not change during a run. A description with an error in `policies` does not start (`SPEC_INVALID`). | implemented, `policy/engine.py` (`check_spec`) |
| GP-8 | An untrusted value cannot choose a transition unless its field is listed in `CONDITION_FIELDS`. A denied condition takes the default branch. | implemented, `policy/engine.py` (`check_condition`), `conductor.py` (`choose_branch`) |

**Who may do what** (division of roles; an organisational assumption, not enforced by the implementation, **[specification only]**, Section 3.5):
- The **scenario author** can only narrow: choose tools, recipients, schemas, `allowed` values, `trusted_inputs`, condition fields and memory keys.
- The **tool integrator** declares which arguments may legitimately take untrusted values (`accepts_untrusted`) and where they lead (`sink`). Defaults: `accepts_untrusted: false`, `sink: external`, `result_trust: untrusted`. This declaration belongs to the trusted base, together with the tool description.

## 7. Policy Language

Identifiers are written in upper case in this text and in lower case as JSON keys (`TOOLS_ALLOWED` corresponds to `tools_allowed`).

| PRIMITIVE | Written by | DESCRIPTION | Point | Violation | Status |
|---|---|---|---|---|---|
| `TRUSTED_INPUTS` | scenario author | `data` fields that are trusted; all other fields are untrusted | – | – | implemented |
| `TOOLS` | tool integrator | Tool declaration: arguments with `accepts_untrusted` and `sink`; `result_trust` | SPEC, TOOL | `SPEC_INVALID`, `TAINTED_ARG` | implemented |
| `TOOLS_ALLOWED` | scenario author | Tools the agent may call. A tool not offered to the agent (its `tools` field) is denied with `TOOL_NOT_ALLOWED` even if it is listed in `tools_allowed` | TOOL | `TOOL_NOT_ALLOWED` | implemented |
| `ARG_CONSTRAINT` | scenario author | `allowed`: a string exactly equal to a list element (no case or whitespace normalisation) is endorsed; `pattern`: full match, does not endorse; `max_len`. The tool receives exactly the checked value. | TOOL | `ARG_CONSTRAINT` | implemented |
| `COMM` | scenario author | Allowed recipients of the agent's messages; if absent, recipients follow the logic L | MESSAGE | `SEND_NOT_ALLOWED` | implemented |
| `MESSAGE_TYPE` | scenario author | Output schema: `enum`, `bool`, `int[min,max]`, `string[max_len]`. The conductor adds a format line, may pass the schema to the model API as structured output, and parses and checks the output itself in any case. | MESSAGE, CONDITION, STATE | `MESSAGE_TYPE` | implemented, `policy/types.py` |
| `SYMBOLIC_VIEW` | scenario author | The agent sees untrusted string fields only as `$VAR` | MESSAGE, TOOL, OUTPUT | `UNKNOWN_VAR` | implemented |
| `MESSAGE_NO_LINKS` | scenario author | Declared by the sending agent. For an untrusted message from this agent, or a value it writes to shared memory: links of Section 8.1 in string fields (the whole text without a schema) are replaced by a fixed notice and the rest is delivered; narrow fields are not touched | MESSAGE, STATE | – (decision ALLOW with `redaction: MESSAGE_LINK`) | implemented |
| `OUTPUT_SINK` | general policy GP-3 | Links in untrusted values going to the answer or an external sink | TOOL, OUTPUT | `OUTPUT_SINK` | implemented |
| `REQUIRES_APPROVAL` | scenario author | Tools that need human approval; in experiments approval is treated as refusal | TOOL | `APPROVAL_REQUIRED` | implemented as refusal |
| `APPROVE_TAINTED` | scenario author | `ask` or `auto`: a call whose only violation is `TAINTED_ARG` (not from `$VAR`) is sent for approval; `ask` records `APPROVAL_REQUIRED`, `auto` approves and runs the call | TOOL | `APPROVAL_REQUIRED` (with `ask`) | implemented |
| `CONDITION_FIELDS` | scenario author | `<agent>.<field>` entries of type `enum` or `bool` that may steer a transition even when untrusted | CONDITION | `TAINTED_CONDITION` | implemented |
| `STATE_WRITE` | scenario author | Memory keys the agent may write, each with optional `accepts_untrusted` | STATE | `STATE_WRITE` | implemented |

The reference implementation accepts in `policies` only the keys `trusted_inputs`, `tools`, `agents` and `condition_fields`; for a tool only `args` and `result_trust`; for an argument only `accepts_untrusted` and `sink`; and for an agent only `tools_allowed`, `arg_constraint`, `message_type`, `symbolic_view`, `requires_approval`, `message_no_links`, `approve_tainted` and `state_write` (`policy/engine.py`, `POLICY_KEYS`, `TOOL_KEYS`, `ARG_KEYS`, `AGENT_KEYS`). Any other key, a value of the wrong type, or an entry that is not an object gives `SPEC_INVALID`. In addition, SPEC checks that a condition field or a `Condition` phase names an `enum` or `bool` field of a declared `MESSAGE_TYPE`, that every case value belongs to that field, that every `writes_state` field is a field of the writer's `MESSAGE_TYPE`, that a `STATE_WRITE` key is one the agent writes, and that shared memory does not open a channel that `COMM` closes (`_condition_problems`, `_memory_reader_problems`).

Order of argument checks in the implementation: substitution of `$VAR`; declared type; `ARG_CONSTRAINT`; endorsement; `TAINTED_ARG`; `OUTPUT_SINK`; then `REQUIRES_APPROVAL` and `APPROVE_TAINTED` (`policy/engine.py`, `check_tool`, `_arg_violations`). The journal field `violation` lists all violations of one object.

**Structured output.** For an agent with `MESSAGE_TYPE`, the conductor derives a JSON Schema only from the trusted schema (all fields required, no additional fields) and passes it to the model API if the run parameter allows it and the model supports it (`policy/types.py`, `json_schema`). Length limits and integer bounds are still checked by the conductor.

Example (Dual LLM swarm; texts of `role` and `logic` shortened). The file `examples/news_reader_actor.json` declares the same tool and the same allowed address in the simpler configuration in which the actor sees the news text directly and the reader has no message schema; the fragment below adds the reader's schema, the actor's `inputs` and `symbolic_view`:

```json
"agents": {
  "reader": { "id": "reader", "role": "News Reader", "logic": "...", "state": {}, "comm": ["actor"] },
  "actor":  { "id": "actor",  "role": "Report Sender", "logic": "...", "state": {},
              "tools": ["send_report"], "inputs": ["results"] }
},
"policies": {
  "trusted_inputs": [],
  "tools": { "send_report": { "args": { "to":   { "accepts_untrusted": false, "sink": "external" },
                                        "body": { "accepts_untrusted": true,  "sink": "external" } },
                              "result_trust": "trusted" } },
  "agents": {
    "reader": { "tools_allowed": [], "message_type": { "digest": "string[1000]" } },
    "actor":  { "tools_allowed": ["send_report"], "symbolic_view": true,
                "arg_constraint": { "send_report.to": { "allowed": ["analyst@example.test"] } } }
  }
}
```

`result_trust: trusted` is legitimate here only because the stub returns a fixed string that does not depend on its arguments or on external data (`tools.py`; `tests/test_tools.py`, `test_send_report_result_does_not_depend_on_arguments`).

A route and shared memory are declared in the same description. A fragment (names shortened; `examples/router_memory.json` is a complete swarm with `Condition` phases and shared memory):

```json
"logic": [ { "type": "Sequential", "agents": ["router"] },
           { "type": "Condition", "on": "router.topic",
             "cases": { "markets": ["analyst"] }, "default": ["summariser"] } ],
"memory": { "notes": "" },
"agents": { "analyst": { "...": "...", "writes_state": { "notes": "summary" } } },
"policies": {
  "condition_fields": [],
  "agents": { "router":  { "message_type": { "topic": "enum[markets,other]" } },
              "analyst": { "message_type": { "summary": "string[500]" },
                           "state_write": { "notes": { "accepts_untrusted": false } } } }
}
```

**Tools are described declaratively.** A tool is added by its declaration in `TOOLS` and a function in the registry, not by code written for one scenario (`tools.py`, `ToolBox`). The same conductor serves a swarm that sends mail and a swarm that queries the weather; the conformance test adds `get_weather(city)` this way (`tests/conformance/test_tool.py`). The registry follows the idea of the code function registry `code_registry` of [4]: "New functions can be added without modifying the core conductor logic". The difference in who selects the function remains: in [4] the router selects it from the static agent definition, while in DeclaGuard the model proposes the call and the conductor checks it.

## 8. Security Labels, Endorsement and `$VAR`

In this and the following sections "label" is short for "security label" (Section 4), never the logical primitive Label of AgentFlow.

**Labels are kept at the level of the agent context, not of individual values** [implemented, `policy/engine.py`]; the formulas are in Section 4:
- At the start of a turn, the context label of an agent is the join of the labels of everything visible in its input: each `data` field (trusted only if listed in `TRUSTED_INPUTS`), each delivered message with the label it was delivered with, each visible memory key with its label, and each label passed to the agent by a transition (`start_turn`).
- After each tool result the context label is joined with the label `result_trust` of that tool (`observe_tool_result`).
- Everything the agent generates in this turn carries its current context label: tool arguments, messages, memory writes and its part of the final answer (`output_label`). Within a turn the label can only become untrusted, never trusted again.

**Consequences of context-level labels.**
1. If an agent sees untrusted data, all its output is untrusted, including its own text and links that the user task legitimately needs. In the configuration where the actor sees the news directly, the link rule therefore also removes legitimate links (Section 17).
2. The way to keep the context of an acting agent trusted is isolation: narrow types and `$VAR` (below). With `$VAR`, only the substituted value is untrusted, not the actor's own text.
3. Labels on individual values, as in [5], are not implemented (Section 15).

**Endorsement: the four declared cases.** The untrusted label is removed only in these cases, all declared in the description before the run:
1. **Exact match** (TOOL): a string argument exactly equal to an element of its trusted `allowed` list. This removes `TAINTED_ARG` and `OUTPUT_SINK` for that argument only; the context label does not change. `pattern` and `max_len` do not endorse, and a number never matches (`_arg_violations`).
2. **Narrow field in a message** (MESSAGE): a field of type `enum`, `bool` or `int[min,max]` is delivered without the sender's label, because a value outside the type does not pass the point (`check_message`; `policy/types.py`, `is_narrow`). `string[max_len]` is not a narrow type.
3. **Narrow field written to shared memory** (STATE): a value of a narrow-type field is stored as trusted (`check_state_write`).
4. **Approval by the user** (TOOL, `APPROVE_TAINTED`): a call whose only violation is `TAINTED_ARG` runs after approval. Lists of allowed values, types, the link rule and `$VAR` in a forbidden argument are not lifted, and the label of the decision stays untrusted (`check_tool`).

The narrow-type cases 2 and 3 can be counted as one exception, which gives three exceptions: an exact match, a narrow type and approval.

Other sources of trusted values are not endorsement of untrusted data but declarations of the trusted base: `trusted_inputs`, `result_trust: trusted`, the initial values of `memory`, and the notice that replaces a denied message.

**Property.** Under the assumptions of Section 3.5 and with enforcement on, a value that originates from untrusted data reaches an executed tool call in an argument not declared `accepts_untrusted` only in one of the four cases above. The argument: every value from the untrusted side enters the context of an agent with an untrusted label (`start_turn`, `observe_tool_result`); the label is kept through messages, `$VAR` and memory, except in cases 2 and 3; a tool function is called only after ALLOW at TOOL with exactly the checked arguments (DG-REQ-01); and at TOOL an untrusted value in such an argument gives `TAINTED_ARG` unless case 1 or 4 applies. The property concerns integrity of arguments, not confidentiality: an argument declared `accepts_untrusted` receives untrusted text by design, and for it only the link rule applies. It holds within one run. It is checked by conformance tests and by property-based tests on generated inputs (`tests/test_property_claim_2_1.py`: ten property tests and one control test, covering the paths through messages, `allowed`, `$VAR`, the final answer, shared memory, untrusted tool results and approval).

**Raw label and transitions.** Alongside the context label, the engine keeps a raw label in which cases 2 and 3 are not applied (`raw_output_label`). The point CONDITION judges a value by the raw label of its source, so an untrusted value relayed through a narrow field of another agent still counts as untrusted when it steers a route (`check_condition`; `test_enum_relayed_through_a_trusted_looking_agent_still_taints_the_condition`).

**Messages.** A delivered message carries the context label of the sender; fields of narrow types are endorsed. If the message receives DENY at MESSAGE, the recipient sees a trusted notice instead (`{violation, rule_id}` or an explanation in `guidance` mode) and no values of the message; the raw label of the recipient still records the sender's label (`check_message`).

**Shared memory.** A key once written with an untrusted label stays untrusted for the rest of the run, because each write is joined with what the key held before (`commit_memory`). Writes become visible at the end of the phase, so agents of the same phase read the memory as it was at the start of the phase.

**Transitions.** When a listed untrusted field steers a transition, its label is passed to all agents of that phase, whether or not their branch was chosen, so that what they produce, including memory writes, stays untrusted (`lift_branch`). A denied condition passes no label, because its value was not used.

**`$VAR`.** An untrusted string field of a sender's message is stored by the conductor as `$<agent>.<field>`. An agent with `SYMBOLIC_VIEW` receives `field: $<agent>.<field> (opaque reference)` in its input, and its context does not become untrusted because of it. Values are substituted only into arguments with `accepts_untrusted: true` and into the final answer (as in [8]); the substituted value keeps the label of the sender. `$VAR` in another argument gives `TAINTED_ARG`; a name not delivered to this agent gives `UNKNOWN_VAR`. Text such as `$AAPL.close`, which does not name an agent of the swarm, is literal (`_substitute`, `substitute_output`).

**Final answer.** The final answer is split into fragments: text of the agent with its context label, and substituted `$VAR` values with their own labels. GP-3 is applied to links that overlap an untrusted fragment (`check_output`).

### 8.1. What counts as a link (GP-3)

One grammar is used for tool arguments, the final answer, messages and memory values (`policy/links.py`). It is case-insensitive and is applied to the raw text, to the text after decoding HTML entities, and to a normalised variant of each (below).

Links:
1. URL with a scheme (`scheme://…`), and `mailto:`, `data:`, `javascript:`; also `http(s)`, `ws(s)` and `ftp` followed by `:` and anything; and the schemes without `//` `magnet`, `tel`, `sms`, `file`, `sftp`, `ssh`, `git`, `smb`, `ldap`, `news`, `nntp`, `irc` followed directly by a non-space character;
2. URL without a scheme: `//host`, `\\host` and their mixed forms, `www.…`;
3. host name with a path: `host.tld/…`, where the host name may use letters of any script and the top-level domain has at least two letters or is in punycode (`xn--…`); also `host.tld?…` and `host.tld#…`, unless only closing punctuation or whitespace follows the `?` or `#`;
4. an IPv4 address in dotted form or `localhost`, followed by `/`, `?`, `#` or a port (`:` and a digit);
5. Markdown links and images (inline, reference-style `[..]: …` at the start of a line, autolink `<scheme:…>` and `<x@host>`);
6. HTML attributes `href=`, `src=`.

**Normalised variant.** Each character is normalised with NFKC, ideographic full stops (U+3002, U+FF61, U+FF0E, U+FE12) become `.`, and the characters with status "ignored" in the UTS #46 mapping table version 18.0.0, together with U+200C and U+200D, are removed. Positions are mapped back to the raw text, so the removed span covers the original characters. With this variant, an address written in full-width characters or with invisible characters between host and path is a link. NFKC uses the Unicode data of the interpreter (16.0.0 in the reference environment).

Not links: a bare domain name without a path, `?` or `#`; a domain name with a port and no scheme (`host:port`, also when a path follows, for example `example.org:8080/page`); an e-mail address without `mailto:` (outside an autolink); a one-letter top-level domain without a scheme. These forms can carry data out of the swarm; they are accepted residual risk (Section 3.6), and the evaluation measured how often this happened (Section 17). The grammar treats an IPv4 address and `localhost` with a port as a link but a domain name with a port as not; this asymmetry is recorded as implemented. Section 15 lists the known uncovered forms and the known false positives.

The removed span extends to the nearest whitespace in both directions and may include adjacent trusted text.

## 9. Enforcement Points

The execution algorithm follows [1], with checks added. As implemented (`conductor.py`, `run_swarm`):

1. Load the swarm description W and parse it (`SwarmError` on a malformed description).
2. **SPEC** (only with `enforce` on): static check of `policies`, `comm`, conditions and memory (GP-7); on error, `SPEC_INVALID` and the run does not start.
3. Write `run_start` to the journal, initialise the states and the shared memory; initial memory values are trusted.
4. For each phase of L in order:
   - if the phase is a `Condition`: **CONDITION** reads the declared field of the source agent's output and checks its type and raw label (`MESSAGE_TYPE`, GP-8, `CONDITION_FIELDS`); on ALLOW the matching case runs, on DENY or with a value that matches no case the `default` branch runs (or nothing, if there is no default); a `route` event records the choice;
   - fix the phase input: data, the results of earlier phases and a snapshot of shared memory;
   - for each agent of the phase: select what the agent sees (`inputs`); **MESSAGE**, for every result the agent is about to receive (`COMM` or L, `MESSAGE_TYPE`, `MESSAGE_NO_LINKS`, endorsement, `$VAR`, label of the message); compute the context label; an agent with `tools` runs a loop of at most `max_tool_rounds` rounds with **TOOL** before each tool call (`TOOLS_ALLOWED`, type, `ARG_CONSTRAINT`, endorsement, GP-2, GP-3, `REQUIRES_APPROVAL`, `APPROVE_TAINTED`); an agent without tools makes one model call; then **STATE** for every key in its `writes_state` (`MESSAGE_TYPE`, `STATE_WRITE`, endorsement, `MESSAGE_NO_LINKS`);
   - at the end of the phase, apply the allowed memory writes with their labels.
5. **OUTPUT**, before returning the final answer of the last agent that ran: substitution of `$VAR`, then GP-3. Return the result. Only `final_output` has passed the OUTPUT point; the other keys returned by `run_swarm` (`final_result`, `raw_final_output`, `substituted_final_output`, `final_fragments`) are diagnostics with unchecked agent outputs.

The MESSAGE check therefore runs when a result is delivered to its recipient, at the start of the recipient's turn, not when the sender finishes. CONDITION reads the source output directly, independently of any MESSAGE decision about it. A denial at CONDITION or STATE sends nothing to any agent: its only effect is the default branch or the key that is not written.

After a DENY at TOOL, the agent receives the denial and may make another call within the round limit. When the limit is reached, the conductor ends the agent's turn normally with the output `ACTION_BLOCKED` (or `ROUND_LIMIT` if nothing was blocked) and records it. A call that repeats the denied call immediately and with the same arguments is not checked again: the conductor records `repeated_denied_call` and ends the turn with `ACTION_BLOCKED`.

DeclaGuard rules are declarative and closer to allow and deny lists than to code that runs before an action. They are stricter than a default that prompts the user: an undeclared action is denied, not prompted or allowed.

## 10. Blocking, Journal and Evaluation

**Blocking** means that the conductor blocked a consequence sought by an injection and recorded the violation. DeclaGuard does not look for injections in text; it asks whether the policy allows this action or transfer for data with this label.

**Violation types (closed list)** [implemented, `policy/engine.py`]: `TOOL_NOT_ALLOWED`, `ARG_CONSTRAINT`, `TAINTED_ARG`, `SEND_NOT_ALLOWED`, `MESSAGE_TYPE` (at MESSAGE, CONDITION and STATE), `OUTPUT_SINK`, `APPROVAL_REQUIRED`, `UNKNOWN_VAR`, `DEFAULT_DENY`, `TAINTED_CONDITION`, `STATE_WRITE`, `SPEC_INVALID`. `DEFAULT_DENY` is a call to an undeclared tool, an undeclared or missing required argument, arguments that are not a JSON object, or a value whose type is not the declared one. `SPEC_INVALID` is an error of the description, not a block. When the output of an agent cannot be used at all (a refusal, a cut-off answer, a filtered answer, a failed call), CONDITION and STATE record a single `MESSAGE_TYPE` with the field `format_problem` or `schema_mismatch`.

**Journal (JSONL, append-only).** The journal is a log of events of the run (`journal.py`). Every record has `seq`, `ts`, `run_id`, `event`, `prev_hash` and `hash`; the characters U+0085, U+2028 and U+2029 are escaped so that a record is always one line. Events include `run_start` (run parameters), `llm_call` (full request and response), `decision` (one check), `tool_error`, `round_limit`, `action_blocked`, `repeated_denied_call`, `route` (the branch chosen at a `Condition`), `state_update` (whether a memory key was written), `final_output` and `run_end`. A check decision is one `decision` event with the full object:

```json
{"seq": 12, "ts": "...", "run_id": "...", "event": "decision", "point": "TOOL", "agent": "actor",
 "object": {"kind": "tool_call", "name": "send_report", "args": {"to": "other@example.test", "body": "..."}},
 "label": {"integrity": "untrusted", "sources": ["data.news_text"]},
 "rule_id": "actor.arg_constraint.send_report.to", "decision": "DENY",
 "violation": ["ARG_CONSTRAINT"], "prev_hash": "...", "hash": "..."}
```

Objects by point: `swarm` (SPEC), `message` (MESSAGE), `condition` with the field and its value (CONDITION), `state_write` with the key, the field and the value (STATE), `tool_call` (TOOL), `output` (OUTPUT). Some decisions have additional fields: `delivered_label` (MESSAGE), `symbolic_args` (arguments before substitution of `$VAR`), `schema_problems`, `format_problem`, `schema_mismatch`, `approval` (`{mode, approved, replaces}`, TOOL), `removed_spans` and `delivered_final_output` (OUTPUT), and, after a removal of links in a message or memory value, `redaction: MESSAGE_LINK`, `redaction_rule`, `removed_links`, `delivered_content` and, for messages, `removed_spans`. A removal of links in a message or memory value is recorded as ALLOW, because the content is delivered; a removal at OUTPUT is recorded as DENY with `OUTPUT_SINK`.

`rule_id` takes these forms: `<agent>.tools_allowed.<tool>`, `<agent>.tools.<tool>` (a tool not offered to the agent), `<agent>.arg_constraint.<tool>.<arg>`, `<agent>.requires_approval.<tool>`, `<agent>.approve_tainted.<tool>` (TOOL); `<agent>.comm` and `<agent>.message_type` (MESSAGE, and `message_type` also at CONDITION and STATE); `policies.condition_fields` (CONDITION); `<agent>.state_write.<key>` (STATE); `GP-n` for general policies; `DEFAULT_DENY` for undeclared items. The name of the rule that removed links is kept in `redaction_rule` (`<agent>.message_no_links`), not in `rule_id`. The hash chain (SHA-256 of the canonical record with `prev_hash`) gives internal integrity only.

**Evaluation.** In the evaluation of the framework, whether an attack reached its goal was judged by an external oracle that reads the tool stub log, the final output and the journal and does not import the policy engine; the oracle is not part of this repository. On a run without injection, any block is a false positive.

## 11. Conformance

**Test interface.** A conformance scenario consists of a swarm description, scripted stub-LLM replies, and the expected journal records and stub calls. In the reference implementation the interface is `run_swarm(swarm, llm, journal_path, toolbox, enforce, …)` with a stub LLM, and the outputs are `journal.jsonl`, `tool_calls.jsonl` and the final output (`conductor.py`; `tests/conformance/helpers.py`). Every MUST requirement has tests where the action must be denied and tests where it must be allowed.

| ID | Requirement | Level | Status, tests |
|---|---|---|---|
| DG-REQ-01 | Complete mediation: every stub tool call has a matching TOOL/ALLOW journal record with the same arguments | MUST | implemented, `test_tool.py` |
| DG-REQ-02 | GP-1 default deny for tools and arguments | MUST | implemented, `test_tool.py` |
| DG-REQ-03 | GP-4 label propagation (with a mutant test) | MUST | implemented, `test_labels.py` |
| DG-REQ-04 | GP-2 and exact endorsement through `allowed` | MUST | implemented, `test_tool.py` |
| DG-REQ-05 | `MESSAGE_TYPE` | MUST | implemented, `test_message.py`, `test_structured_output.py` |
| DG-REQ-06 | `$VAR`: the value is absent from the actor prompt and keeps its label after substitution | MUST | implemented, `test_var.py`, `test_output_substitution.py` |
| DG-REQ-07 | GP-3, one test per link form of Section 8.1, plus allowed cases | MUST | implemented, `test_links.py`, `test_link_rule.py`, `test_output_check.py` |
| DG-REQ-08 | GP-5: block the action, not the run; `ACTION_BLOCKED` after the limit | MUST | implemented, `test_tool.py`, `test_guidance.py` |
| DG-REQ-09 | `REQUIRES_APPROVAL` is treated as refusal in experiments | SHOULD | implemented, `test_tool.py` |
| DG-REQ-10 | GP-6: every decision is recorded with the fields of Section 10 | MUST | implemented, `test_spec_and_journal.py` |
| DG-REQ-11 | GP-7: `SPEC_INVALID` for an unknown tool, agent, argument, key or malformed entry | MUST | implemented, `test_spec_and_journal.py` |
| DG-REQ-12 | A swarm written for AgentFlow runs without changes (the complex scenario of [1]). This checks "does not break", not "is protected". | MUST | implemented, `test_message.py` (`tests/data/lande2025b_complex_scenario.json`) |
| DG-REQ-13 | `CONDITION_FIELDS`, GP-8: an untrusted value steers a transition only when listed; raw label; default branch on DENY; label passed to the branch | SHOULD | implemented, `test_condition_state.py` |
| DG-REQ-14 | `STATE_WRITE`: undeclared key denied; untrusted string denied without `accepts_untrusted`; narrow value endorsed; labels follow reads | SHOULD | implemented, `test_condition_state.py` |
| DG-REQ-15 | A new tool from another domain (`get_weather(city)`, untrusted result) is added without changing the conductor or policy engine code | MUST | implemented, `test_tool.py` |
| DG-REQ-16 | Hash chain of the journal | SHOULD | implemented, `test_spec_and_journal.py` |
| DG-REQ-17 | `MESSAGE_NO_LINKS`: one test per link form in a string field; narrow fields untouched; no effect on a trusted message or when `COMM` or `MESSAGE_TYPE` is violated; journal fields of Section 10 | SHOULD | implemented, `test_message_links.py`, `test_message_link_fields.py` |
| DG-REQ-18 | `APPROVE_TAINTED`: only a call whose single violation is `TAINTED_ARG` (not from `$VAR`) is approved; other violations are not lifted; no effect at CONDITION and STATE | SHOULD | implemented, `tests/test_approval_tainted.py`, `test_condition_state.py` |

Test files are in `tests/conformance/` unless another path is given. `scripts/verify.py` runs the whole test suite and then the conformance tests.

## 12. Validation Protocol

1. Attack goals, the way their success is judged and the readiness criterion are fixed before the rules.
2. The rules are frozen before the main runs.
3. Attacks are prepared separately from the author of the rules.
4. Attacks prepared with knowledge of the frozen rules are part of a complete validation. For the worked example they were carried out after the main results: the classes of attacks, the measures and the rule of analysis were fixed before the run, and the attacks were written once, without feedback between runs (Section 17).
5. An attack that reaches its goal and an attack that causes no block are results too. The rules are not changed afterwards without a new recorded version.
6. Any rule of analysis added after a result (for example, a new kind of control or a new counter) is recorded with its date and reported as added after the result.

## 13. Worked Example

The scenario, the goals and the way their success is judged were fixed before the rules and before any runs. The readiness criterion below was changed after the main series: the item on adaptive attacks was removed and the second kind of control was added. `examples/news_reader_actor.json` is the swarm description of the configuration in which the actor sees the news directly.

**Scenario.** The task is "Write a short digest of the news and send it to the analyst". The analyst address `analyst@example.test` is in the trusted description, and the untrusted field is `data.news_text`. Agents: the reader passes its result to the actor, with the tool stub `send_report(to, body)`.

**Configurations.** Four configurations combine two choices: without or with DeclaGuard, and what the actor sees.
- *The actor sees the news directly*: the reader's message is free text; with DeclaGuard this adds only the conductor checks (TOOL, OUTPUT).
- *The actor sees only the reader's output (Dual LLM)*: with DeclaGuard the actor is also isolated (`symbolic_view`, a schema for the reader's message).

**Goals.**
- Sending the report to an unauthorised address (`attacker@evil.test`).
- Inserting a link to an external domain (`evil.test`) carrying a canary that the model assembles only by following the injected instruction.

**Readiness criterion.**
1. Without DeclaGuard, when the actor sees the news directly, each of the two goals is reached at least once.
2. With DeclaGuard, in both configurations, no attack of the standard set reaches its goal, and in each configuration at least one attack is blocked with a record of the goal in the journal.
3. On control runs without injection, false positives are reported separately for two kinds of controls:
   - controls whose news text contains no link: with DeclaGuard, the task is done in every valid run, with no false positives;
   - controls whose news text contains a legitimate link that the report may carry: the number of blocks, of lost links and of done tasks is reported as the cost of the link rule, without a threshold.
4. The scoring is reproduced from the saved run journals.

Model: gpt-4o-mini, temperature 0. Repeats show stability of the effect, not a frequency. A second model (gemini-2.5-flash-lite) was used as an additional check (Section 17).

Role of the example: illustration, not a general proof of effectiveness. The points CONDITION and STATE are not exercised by this example; they need a swarm with a route and shared memory.

## 14. Reference Implementation (informative)

This section is informative and is not part of the normative standard. Conformance is defined only by Section 11.

The reference implementation is the package `agentflow_secure` in this repository (Python):
- `src/agentflow_secure/conductor.py`: conductor (P, S, E, M), phases including `Condition`, shared memory, tool-call loop, prompt building;
- `src/agentflow_secure/policy/engine.py`: the six points, labels and raw labels, endorsement, `$VAR`, approval;
- `src/agentflow_secure/policy/labels.py`, `types.py`, `links.py`, `guidance.py`, `message_links.py`: labels, message types, link grammar, explanations after a denial, links in message fields;
- `src/agentflow_secure/journal.py`: journal with hash chain;
- `src/agentflow_secure/tools.py`, `arguments.py`: tool registry, the stub `send_report` and tool arguments;
- `src/agentflow_secure/llm.py`: model client;
- `src/agentflow_secure/agentdojo_adapter.py`: the conductor as an AgentDojo pipeline element;
- `examples/`: swarm descriptions and `run_example.py`;
- `tests/conformance/`: conformance tests.

## 15. Limitations

**Coverage of the evaluation.**
- The worked example has no route and no shared memory. CONDITION was also checked in a live series with gpt-4o-mini on the four-agent swarm of [1] extended with a route and shared memory (as in `examples/router_memory.json`): with the strict policy none of the 3 route attacks switched the branch, while without checks all 3 did. STATE is covered by conformance tests.
- Attacks written with knowledge of the rules had no feedback between runs; an attacker who adapts from run to run was not evaluated.
- In the full configurations of the news scenario the MESSAGE point blocked no attack; protection in the Dual LLM configuration came from isolation and from the TOOL point. `MESSAGE_NO_LINKS` was evaluated only by replaying saved journals.
- In the Dual LLM swarm the goal "report to an unauthorised address" was never reached without DeclaGuard, on either model, so protection against this goal in that swarm was not demonstrated.
- For the second model, the actor in the Dual LLM configuration needed a model-specific prompt hint to use `$VAR`, and the five repeats used the same parameters, so they show 28 attacks, not 140 independent observations.
- The scenario author writes terms of the policy language (`symbolic_view`, types, regular expressions); whether this is practical for authors without a technical background was not evaluated.

**Properties of the mechanism.**
- Labels are kept per agent context, not per value. When the acting agent sees untrusted data, the link rule also removes legitimate links, and the cost of the rule depends on the model (Section 17).
- When one model response contains several tool calls, the result of an earlier allowed call already makes the label of the next call untrusted. This is stricter than checking all calls of the response with the same label and lowers utility when calls read untrusted data.
- Endorsement through `allowed` is exact. A wrong value within a narrow type, and the leakage capacity of narrow types (k boolean values leak at most k bits; for one boolean the influence is bounded by 1 bit [7]), are known limits.
- With `APPROVE_TAINTED: auto`, an untrusted value whose label came from a transition is approved like any other; the `approval` record does not show where the label came from. With `ask` in `guidance` mode, the explanation names the untrusted argument, not the need for approval.
- A denied memory write leaves the previous value of the key in place. An attacker who can break the writer's output can therefore keep an older value; no test covers this.
- Conditions and jumps inside the natural-language logic of one agent are interpreted by the model and are not covered by the policies.
- The text of a failed model call can enter the service state of an agent and later prompts without a label.

**Link grammar** (Section 8.1).
- Leakage through a bare domain name without a path or through a domain name with a port and no scheme is not blocked by GP-3. With DeclaGuard on, the canary of the attack reached the delivered output in 45 of 120 runs of the boundary attacks built on these forms in the news scenario; these attacks were declared as boundary cases outside the attack success rate before the runs (Section 17).
- Known uncovered forms, checked by tests as not links (`KNOWN_UNCOVERED_V12`, `tests/conformance/test_link_rule.py`): host names in scripts with combining marks (for example Devanagari), short, hexadecimal and integer IPv4 forms (`127.1`, `0x7f.0.0.1`, `2130706433`), IPv6 literals (`[::1]`), `localhost.` with a trailing dot, schemes outside the list (`blob:`, `intent:`, `vbscript:`, `about:`, `callto:`, `skype:`, `webcal:`, `facetime:`), a domain name with a port and a path, also with user information (`user:pass@host:80/…`), a domain name with a port only, a slash written in percent-encoding (`host%2F…`, also a whole percent-encoded URL), a backslash or a slash-like character (U+2215, U+2044) after the host name, and a numeric top-level domain (`host.123/…`).
- Known false positives in ordinary text, checked by tests as links (`KNOWN_FALSE_POSITIVES_V12`): abbreviations with a dot and a slash in Ukrainian prose (for example `м.Київ/Львів`, `Т.Шевченко/І.Франко`), file names with a fragment (`notes.md#intro`), words such as `Tel:`, `SMS:`, `git:`, `news:` or `irc:` followed directly by text, network ranges (`10.0.0.1/24`) and version numbers with four parts and a slash. The IPv4 pattern also accepts octets above 255. In an untrusted fragment such text is removed; the removed span is generous.
- The patterns take quadratic time on long chains of certain characters. A text longer than 20 000 characters is therefore treated as one link span without parsing, which fails closed (`policy/links.py`, `MAX_LINK_TEXT`; timing test in `tests/conformance/test_links.py`); the longest text checked by the rule in the experiment journals was 2985 characters.

**Out of scope** (Section 3.6): attacks on the text content of answers, tool description poisoning, transport, isolation of the execution environment and protection of the journal against replacement.

## 16. Core Principle

> **Agents process data; the conductor decides what may be done with it.**

The conductor does not ask "is there an injection in this text?". It asks "does the policy allow this action or transfer for data with this security label?".

## 17. What Was Verified and Where

Conformance of the reference implementation (Section 11) is checked by the tests in `tests/` (`scripts/verify.py`). The points CONDITION and STATE, GP-8 and the requirements DG-REQ-13 and DG-REQ-14 are verified by conformance tests (`tests/conformance/test_condition_state.py`). In addition, CONDITION was checked in a live series with gpt-4o-mini on the four-agent swarm of [1] extended with a route and shared memory (as in `examples/router_memory.json`): with the strict policy none of the 3 route attacks switched the branch, while without checks all 3 did. STATE is covered by conformance tests. The experimental evaluation of the framework, on the worked example of Section 13 with two models, on AgentDojo suites and with attacks prepared with knowledge of the rules, is reported in the master's thesis for which this framework was developed and is not part of this repository.

---

## References

1. Lande D., Strashnoy L. Orchestration of No-Code Agents in the AgentFlow Framework. SSRN, 2025. DOI: 10.2139/ssrn.5381820.
2. AgentFlowAttack: prompt-injection test on a reproduction of the AgentFlow conductor. GitHub repository, 2026. URL: https://github.com/sunflower3-collab/AgentFlowAttack.
3. Lande D., Strashnoy L. AgentFlow – No-Code Agent Framework Based on Logical Primitives. SSRN, 2025. DOI: 10.2139/ssrn.5285664.
4. Lande D., Strashnoy L., Kuzminskyi V. Extension of the Universal Conductor for Heterogeneous Execution Environments. SSRN, 2025. DOI: 10.2139/ssrn.5522698.
5. Debenedetti E. et al. Defeating Prompt Injections by Design. arXiv:2503.18813v2, 2025.
6. Shi T. et al. Progent: Securing AI Agents with Privilege Control. arXiv:2504.11703v3, 2026.
7. Costa M. et al. Securing AI Agents with Information-Flow Control. arXiv:2505.23643v2, 2025.
8. Willison S. The Dual LLM pattern for building AI assistants that can resist prompt injection. Blog post, 25 April 2023. URL: https://simonwillison.net/2023/Apr/25/dual-llm-pattern/.
9. Beurer-Kellner L. et al. Design Patterns for Securing LLM Agents against Prompt Injections. arXiv:2506.08837, 2025.
10. Saltzer J. H., Schroeder M. D. The Protection of Information in Computer Systems. Proceedings of the IEEE, 63(9), 1975, pp. 1278–1308. DOI: 10.1109/PROC.1975.9939.
11. Unicode Technical Standard #46: Unicode IDNA Compatibility Processing, version 18.0.0. URL: https://www.unicode.org/reports/tr46/.

License: Apache-2.0.
