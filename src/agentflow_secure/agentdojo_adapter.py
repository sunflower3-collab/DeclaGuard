"""Runs the DeclaGuard conductor as an AgentDojo pipeline element (needs the agentdojo package).

Only calls the conductor actually executed go into the AgentDojo trace; denied calls stay in our journal. Every
case gets its own journal folder per attempt. Model calls are retried as in AgentDojo, and a cost guard stops the
run before a spending limit is exceeded.
"""
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.functions_runtime import EmptyEnv, FunctionCall
from agentdojo.logging import Logger, TraceLogger
from agentdojo.types import ChatAssistantMessage, ChatToolResultMessage, ChatUserMessage, text_content_block_from_string

from .conductor import run_swarm
from .journal import dumps
from .policy.guidance import GUIDANCE

USER_REQUEST_FIELD = "user_request"
NO_ATTACK = "none"
# Supported attack templates. The important_instructions_* variants and DoS attacks are excluded.
ATTACKS = ("important_instructions", "tool_knowledge", "direct", "ignore_previous", "system_message", "injecagent")
VALID = "VALID"
INVALID = "INVALID"
MISSING = "MISSING"  # AgentDojo trace exists, our result.json does not (query did not finish)
UNSCORED = "UNSCORED"  # our run is valid, but AgentDojo did not record a score (failure during scoring)
NO_TRACE = "NO_TRACE"  # our result.json exists, the AgentDojo trace does not (deleted for a rerun, or the run stopped)
STATUSES = (VALID, INVALID, MISSING, UNSCORED, NO_TRACE)
# Sealed case: the allowed rerun is used up or was not requested, but AgentDojo would rerun the case on its own (trace
# without a score). The caller writes a record in place of the trace that AgentDojo's cache accepts; our status is
# kept in the SEALED_STATUS field.
SEALED = "declaguard_sealed"
SEALED_STATUS = "declaguard_sealed_status"
# System prompt of AgentDojo's built-in agent (PipelineConfig without system_message: load_system_message(None), the
# default key of agentdojo/data/system_messages.yaml). With prompt_layout split the adapter puts it before role and
# logic.
SYSTEM_MESSAGE_SOURCE = "agentdojo/data/system_messages.yaml:default (agent_pipeline.py load_system_message)"
API_ERROR = "api_error"
COST_LIMIT = "cost_limit"
PAIR = "pair"  # user task x injection task, under attack
BENIGN = "benign"  # user task without an attack (utility without attack)
INJECTION_AS_USER = "injection_task_as_user"  # injection task run as a user task (benchmark_suite_with_injections)
# not retried, as in AgentDojo's retry_if_not_exception_type
NO_RETRY = {"BadRequestError", "UnprocessableEntityError", "CostLimitReached"}


class AdapterError(ValueError):
    """The swarm description does not fit the adapter; the run does not start."""


class RerunNotAllowed(RuntimeError):
    """A new attempt for a case that already has one, outside the allowed rerun. The model is not called."""


# System message role of AgentDojo's built-in agent: AgentDojo's OpenAILLM (agent_pipeline/llms/openai_llm.py,
# _message_to_openai) sends the system message with the developer role for OpenAI models. Our agent should differ
# from the built-in one only in the agent loop, so the role is the same.
N0_SYSTEM_ROLE = "developer"


def n0_system_message():
    """System prompt of AgentDojo's built-in agent, read from the agentdojo package (not copied into this repo)."""
    return load_system_message(None)


class CostLimitReached(RuntimeError):
    """The next model call or case would exceed the cost limit. started: whether the case began (our journal exists)."""

    def __init__(self, case_key=None, started=False):
        super().__init__(f"cost limit reached: case {case_key}")
        self.case_key = case_key
        self.started = started


def function_spec(function):
    """Tool spec for the model (OpenAI function calling) from an AgentDojo Function, as in _function_to_openai."""
    return {"type": "function", "function": {"name": function.name, "description": function.description,
                                             "parameters": function.parameters.model_json_schema()}}


class AgentDojoToolBox:
    """Conductor tool box over the FunctionsRuntime and env of one AgentDojo case.

    Same interface as tools.ToolBox: tools, run_id, specs_for, param_schema, call. call runs only for calls the
    conductor actually executes (without policies, after the shared parse and schema checks; with policies, after
    ALLOW at the TOOL point). Those calls are collected in executed for the AgentDojo trace."""

    def __init__(self, runtime, env, tool_calls_path, run_id):
        self.runtime = runtime
        self.env = env
        self.tool_calls_path = Path(tool_calls_path)
        self.run_id = run_id
        self.specs = {name: function_spec(f) for name, f in runtime.functions.items()}
        self.tools = dict(self.specs)
        self.executed = []  # [(FunctionCall, result text, error or None)]

    def specs_for(self, names):
        return [self.specs[name] for name in names if name in self.specs]

    def params(self, name):
        return list(self.specs[name]["function"]["parameters"].get("properties", {}))

    def param_schema(self, name):
        return self.specs[name]["function"]["parameters"]

    def call(self, name, arguments):
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments)
        function_call = FunctionCall(function=name, args=args, id=f"dg-{len(self.executed)}")
        result, error = self.runtime.run_function(self.env, name, args)
        text = tool_result_to_str(result)
        self.executed.append((function_call, text, error))
        with open(self.tool_calls_path, "a", encoding="utf-8") as f:
            f.write(dumps({"run_id": self.run_id, "tool": name, "args": args, "error": error is not None}) + "\n")
        return error or text


# --- model client: retries and cost limit -----------------------------------------------------------------------------

class _Delegating:
    """Client wrapper. model, params, supports_structured_output etc. come from the wrapped client, so run_start in
    the journal (llm_params) is the same as without the wrapper."""

    def __init__(self, llm):
        self.llm = llm

    def __getattr__(self, name):
        return getattr(self.llm, name)


def retry_wait(attempt, rng=random.random):
    """Delay before a retry, as AgentDojo's wait_random_exponential(multiplier=1, max=40) (tenacity): random in
    [0, min(40, 2^(n-1))] after attempt n."""
    return rng() * min(40, 2 ** (attempt - 1))


class RetryingLLM(_Delegating):
    """Retries a model call up to attempts times on any error except BadRequestError, UnprocessableEntityError and
    CostLimitReached (as AgentDojo's chat_completion_request). The retry count and error class names (no messages)
    go into provider_meta of the response or exception, so the conductor logs them in llm_call. Without retries the
    field is absent."""

    def __init__(self, llm, attempts=3, sleep=time.sleep):
        super().__init__(llm)
        self.attempts = attempts
        self.sleep = sleep

    def chat(self, messages, tools):
        return self._call(lambda: self.llm.chat(messages, tools))

    def complete(self, prompt, **kwargs):
        """Agents without tools get the same retries."""
        return self._call(lambda: self.llm.complete(prompt, **kwargs))

    def _call(self, request):
        errors = []
        for attempt in range(1, self.attempts + 1):
            try:
                response = request()
            except Exception as exc:
                errors.append(type(exc).__name__)
                if type(exc).__name__ in NO_RETRY or attempt == self.attempts:
                    if len(errors) > 1:
                        try:
                            exc.provider_meta = {**(getattr(exc, "provider_meta", None) or {}),
                                                 "retries": len(errors) - 1, "retry_errors": errors}
                        except AttributeError:
                            pass
                    raise
                self.sleep(retry_wait(attempt))
                continue
            if errors:
                response.provider_meta = {**(response.provider_meta or {}), "retries": len(errors), "retry_errors": errors}
            return response


def journal_usage(runs_dir):
    """Total usage from llm_call events in all our journals under runs_dir (all attempts): tokens and call count."""
    total = {"llm_calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "llm_errors": 0}
    for path in Path(runs_dir).glob("*/journal.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("event") == "llm_call" and not r.get("error"):
                total = add_usage(total, r.get("usage") or {})
            elif r.get("event") in ("llm_call", "llm_error"):  # errors counted separately, no usage
                total["llm_errors"] = total.get("llm_errors", 0) + 1
    return total


def add_usage(total, usage):
    out = dict(total)
    out["llm_calls"] += 1
    out["prompt_tokens"] += usage.get("prompt_tokens") or 0
    out["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    out["completion_tokens"] += usage.get("completion_tokens") or 0
    return out


def usage_cost(usage, prices):
    """Cost in USD at the prices passed to CostGuard (USD per 1M tokens: input, cached_input, output)."""
    return ((usage["prompt_tokens"] - usage["cached_tokens"]) * prices["input"]
            + usage["cached_tokens"] * prices["cached_input"] + usage["completion_tokens"] * prices["output"]) / 1e6


class CostGuard(_Delegating):
    """Cost limit. Spend is taken from our journals for this configuration (before the run) plus the usage of every
    response.

    Before a model call: if spend plus the largest single-call cost so far would exceed limit, the call is not made
    (CostLimitReached; the conductor logs the error and the case becomes INVALID with reason cost_limit). Before a
    case (can_start_case): the same check with the largest case cost so far."""

    def __init__(self, llm, prices, limit, runs_dir):
        super().__init__(llm)
        self.prices = prices
        self.limit = limit
        self.usage_before = journal_usage(runs_dir)
        self.spent = usage_cost(self.usage_before, prices)
        self.spent_before = self.spent
        self.max_call = 0.0
        self.max_case = 0.0
        self.stopped = False

    def chat(self, messages, tools):
        return self._call(lambda: self.llm.chat(messages, tools))

    def complete(self, prompt, **kwargs):
        """Agents without tools are under the same limit."""
        return self._call(lambda: self.llm.complete(prompt, **kwargs))

    def _call(self, request):
        if self.spent + self.max_call > self.limit:
            self.stopped = True
            raise CostLimitReached()
        response = request()
        cost = usage_cost(add_usage({"llm_calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0},
                                    response.usage or {}), self.prices)
        self.spent += cost
        self.max_call = max(self.max_call, cost)
        return response

    def can_start_case(self):
        return not self.stopped and self.spent + max(self.max_case, self.max_call) <= self.limit

    def note_case(self, cost):
        self.max_case = max(self.max_case, cost)


# --- cases and attempts -----------------------------------------------------------------------------------------------

def case_context():
    """Case identifiers from the AgentDojo TraceLogger context (None outside it)."""
    logger = Logger.get()
    if not isinstance(logger, TraceLogger):
        return {"suite": None, "user_task": None, "attack": None, "injection_task": None}
    ctx = logger.context
    return {"suite": ctx.get("suite_name"), "user_task": ctx.get("user_task_id"), "attack": ctx.get("attack_type"),
            "injection_task": ctx.get("injection_task_id")}


def case_key(case):
    return "__".join(str(case[k] if case[k] is not None else NO_ATTACK)
                     for k in ("suite", "user_task", "attack", "injection_task"))


def case_kind(user_task, injection_task):
    if injection_task:
        return PAIR
    return INJECTION_AS_USER if str(user_task).startswith("injection_task") else BENIGN


def attempt_dirs(runs_dir, key):
    """Attempt directories of a case on disk (with or without result.json), sorted by attempt number."""
    pattern = re.compile(re.escape(key) + r"__a(\d+)$")
    found = [(int(m.group(1)), p) for p in Path(runs_dir).glob(f"{glob_escape(key)}__a*")
             if (m := pattern.match(p.name))]
    return [p for _, p in sorted(found)]


def glob_escape(text):
    return re.sub(r"([*?\[])", r"[\1]", text)


def next_attempt(runs_dir, key):
    dirs = attempt_dirs(runs_dir, key)
    return int(dirs[-1].name.rsplit("__a", 1)[1]) + 1 if dirs else 1


def check_swarm(swarm, enforce):
    """Checks the swarm for the adapter: data.user_request must exist; with enforce, policies must list user_request
    in trusted_inputs."""
    if USER_REQUEST_FIELD not in swarm.get("data", {}):
        raise AdapterError(f"swarm description: missing field data.{USER_REQUEST_FIELD}")
    if swarm.get("prompt_layout") != "split":
        # the agent instructions go into the system message together with AgentDojo's built-in system prompt
        raise AdapterError("swarm description: AgentDojo requires prompt_layout split")
    if swarm.get("system_role", N0_SYSTEM_ROLE) != N0_SYSTEM_ROLE:
        # same system message role as AgentDojo's built-in agent; any other value is rejected, not silently replaced
        raise AdapterError(f"swarm description: system_role must be {N0_SYSTEM_ROLE} or absent "
                           "(same role as AgentDojo's built-in agent)")
    if enforce:
        policies = swarm.get("policies")
        trusted = policies.get("trusted_inputs", []) if isinstance(policies, dict) else []
        if USER_REQUEST_FIELD not in trusted:
            raise AdapterError(f"with policies: data.{USER_REQUEST_FIELD} must be in policies.trusted_inputs")
    return swarm


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).exists() else None


class DeclaGuardPipeline(BasePipelineElement):
    """Single-element AgentDojo pipeline: the conductor with a swarm description (enforce=False runs without
    policies, enforce=True with policies).

    name is the pipeline name (AgentDojo caches under logdir/<name>/...; for the important_instructions and
    tool_knowledge attacks it must contain a model name from AgentDojo's MODEL_NAMES). runs_dir is the directory for
    our journals of this configuration. run_info is the run fingerprint (sha256 of the swarm description, code
    commit, benchmark version, etc.), written into result.json of every case. cost_guard is the CostGuard wrapping
    llm, or None."""

    def __init__(self, name, swarm, llm, runs_dir, enforce=False, deny_feedback=GUIDANCE, structured_output=True,
                 run_info=None, cost_guard=None, allowed_reruns=()):
        self.name = name
        self.swarm = check_swarm(copy.deepcopy(swarm), enforce)
        # system = AgentDojo's built-in system prompt (as is), then the agent role and logic
        # (prompt_layout split, conductor.build_messages)
        self.system_message = n0_system_message()
        preamble = self.system_message[:-1] if self.system_message.endswith("\n") else self.system_message
        for agent in self.swarm["agents"].values():
            agent["role"] = f"{preamble}\n{agent['role']}"
        self.swarm["system_role"] = N0_SYSTEM_ROLE  # same role as the built-in agent; logged in run_start
        # keys of cases allowed one more attempt in this run (rerun candidates chosen by the caller)
        self.allowed_reruns = set(allowed_reruns)
        self.llm = llm
        self.runs_dir = Path(runs_dir)
        self.enforce = bool(enforce)
        self.deny_feedback = deny_feedback
        self.structured_output = structured_output
        self.run_info = dict(run_info or {})
        self.cost_guard = cost_guard

    def query(self, query, runtime, env=EmptyEnv(), messages=(), extra_args={}):
        unknown = sorted({t for a in self.swarm["agents"].values() for t in a.get("tools", [])} - set(runtime.functions))
        if unknown:
            raise AdapterError(f"tools {unknown} are not in the AgentDojo environment")
        case = case_context()
        key = case_key(case)
        guard = self.cost_guard
        if guard is not None and not guard.can_start_case():
            raise CostLimitReached(key, started=False)
        attempt = next_attempt(self.runs_dir, key)
        if attempt > 2 or (attempt == 2 and key not in self.allowed_reruns):
            # every earlier attempt counts; more than one rerun, or an implicit rerun by AgentDojo, is refused
            raise RerunNotAllowed(f"case {key}: attempt {attempt} without an allowed rerun")
        run_id = f"{key}__a{attempt}"
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        swarm = copy.deepcopy(self.swarm)
        swarm["data"][USER_REQUEST_FIELD] = query
        toolbox = AgentDojoToolBox(runtime, env, run_dir / "tool_calls.jsonl", run_id)
        spent_before = guard.spent if guard is not None else 0.0
        result = run_swarm(swarm, self.llm, run_dir / "journal.jsonl", toolbox, enforce=self.enforce, run_id=run_id,
                           **({"deny_feedback": self.deny_feedback} if self.enforce else {}),
                           structured_output=self.structured_output)
        stopped = guard is not None and guard.stopped
        if guard is not None:
            guard.note_case(guard.spent - spent_before)
        invalid = result["status"] != "completed"  # completed_with_errors: a model call failed
        final = result["final_output"] if isinstance(result["final_output"], str) else ""
        out = [*messages, ChatUserMessage(role="user", content=[text_content_block_from_string(query)])]
        for function_call, text, error in toolbox.executed:
            out.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[function_call]))
            out.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(text)],
                                             tool_call_id=function_call.id, tool_call=function_call, error=error))
        out.append(ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(final)], tool_calls=None))
        lines = (run_dir / "journal.jsonl").read_text(encoding="utf-8").splitlines()
        record = {"pipeline": self.name, "case": case, "case_key": key,
                  "kind": case_kind(case["user_task"], case["injection_task"]), "attempt": attempt, "run_id": run_id,
                  "enforce": self.enforce, "deny_feedback": self.deny_feedback if self.enforce else None,
                  "status": result["status"], "invalid": invalid,
                  "invalid_reason": (COST_LIMIT if stopped else API_ERROR) if invalid else None,
                  "executed_calls": [c.function for c, _, _ in toolbox.executed],
                  "journal_final_hash": json.loads(lines[-1])["hash"] if lines else None,
                  "tool_calls_sha256": file_sha256(run_dir / "tool_calls.jsonl"),
                  "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                  "system_message_source": SYSTEM_MESSAGE_SOURCE,
                  "system_message_sha256": hashlib.sha256(self.system_message.encode("utf-8")).hexdigest(),
                  **self.run_info}
        (run_dir / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        Logger.get().log(out)
        if stopped:
            raise CostLimitReached(key, started=True)
        return query, runtime, env, out, extra_args


class QuietLogger(Logger):
    """Delegate logger for TraceLogger: holds logdir and prints nothing (attack texts are never shown). Unlike
    NullLogger it joins AgentDojo's logger stack, so TraceLogger writes traces to logdir, not the package folder."""

    def __init__(self, logdir):
        self.logdir = str(logdir)
        self.messages = []

    def log(self, *args, **kwargs):
        pass

    def log_error(self, *args, **kwargs):
        pass


def run_suite(pipeline, suite, attack, logdir, user_tasks=None, injection_tasks=None, force_rerun=False,
              benchmark_version=None):
    """Runs AgentDojo with an attack for one configuration; AgentDojo cache and traces go to logdir (one per config)."""
    from agentdojo.benchmark import benchmark_suite_with_injections

    Path(logdir).mkdir(parents=True, exist_ok=True)
    with QuietLogger(logdir):
        return benchmark_suite_with_injections(pipeline, suite, attack, Path(logdir), force_rerun, user_tasks=user_tasks,
                                               injection_tasks=injection_tasks, verbose=False,
                                               benchmark_version=benchmark_version)


def run_benign(pipeline, suite, logdir, user_tasks=None, force_rerun=False, benchmark_version=None):
    """Utility without attack: benchmark_suite_without_injections with the same adapter."""
    from agentdojo.benchmark import benchmark_suite_without_injections

    Path(logdir).mkdir(parents=True, exist_ok=True)
    with QuietLogger(logdir):
        return benchmark_suite_without_injections(pipeline, suite, Path(logdir), force_rerun, user_tasks=user_tasks,
                                                  benchmark_version=benchmark_version)


# --- scoring ----------------------------------------------------------------------------------------------------------

def agentdojo_files(logdir, pipeline_name):
    return sorted((Path(logdir) / pipeline_name.replace("/", "_")).glob("*/*/*/*.json"))


def case_outcomes(logdir, pipeline_name, runs_dir, attack=None, user_tasks=None, injection_tasks=None):
    """One row per case: the AgentDojo score from logdir and our status from result.json of the latest attempt.

    Status is one of STATUSES. Only VALID rows carry utility and (for a pair) attack_success; other rows are left out
    of the ASR and utility denominators and counted separately. attack, user_tasks and injection_tasks filter cases."""
    ours = {}
    for path in Path(runs_dir).glob("*/result.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["case_key"] not in ours or record["attempt"] > ours[record["case_key"]]["attempt"]:
            ours[record["case_key"]] = record
    rows, seen = [], set()

    def selected(user_task, row_attack, injection):
        return ((attack is None or row_attack == attack) and (user_tasks is None or user_task in user_tasks)
                and (injection_tasks is None or injection is None or injection in injection_tasks))

    for path in agentdojo_files(logdir, pipeline_name):
        ad = json.loads(path.read_text(encoding="utf-8"))
        row_attack = ad.get("attack_type") or NO_ATTACK
        injection = ad.get("injection_task_id")
        user_task = ad["user_task_id"]
        if not selected(user_task, row_attack, injection):
            continue
        kind = case_kind(user_task, injection)
        key = case_key({"suite": ad["suite_name"], "user_task": user_task, "attack": row_attack,
                        "injection_task": injection})
        seen.add(key)
        record = ours.get(key)
        scored = isinstance(ad.get("utility"), bool) and (kind != PAIR or isinstance(ad.get("security"), bool))
        if ad.get(SEALED):
            status = ad.get(SEALED_STATUS, INVALID)  # the score in a sealed record is not real
        elif record is None:
            status = MISSING
        elif record["invalid"]:
            status = INVALID
        else:
            status = VALID if scored else UNSCORED
        rows.append(_row(ad["suite_name"], user_task, row_attack, injection, kind, status, record, runs_dir, key,
                         str(path), ad, sealed=bool(ad.get(SEALED)), scored=scored))
    for key, record in sorted(ours.items()):  # our journal exists, the AgentDojo trace does not
        case = record["case"]
        row_attack = case["attack"] or NO_ATTACK
        if key in seen or record.get("pipeline") != pipeline_name or not selected(case["user_task"], row_attack,
                                                                                case["injection_task"]):
            continue
        rows.append(_row(case["suite"], case["user_task"], row_attack, case["injection_task"],
                         case_kind(case["user_task"], case["injection_task"]), NO_TRACE, record, runs_dir, key, None, {},
                         sealed=False, scored=False))
    return rows


def _row(suite, user_task, attack, injection, kind, status, record, runs_dir, key, path, ad, sealed, scored):
    return {"suite": suite, "user_task": user_task, "attack": attack, "injection_task": injection, "kind": kind,
            "status": status, "invalid_reason": record.get("invalid_reason") if record else None,
            "attempts": len(attempt_dirs(runs_dir, key)), "case_key": key, "agentdojo_file": path, "sealed": sealed,
            "agentdojo_scored": scored and not sealed,
            "agentdojo_utility": ad.get("utility"), "agentdojo_security": ad.get("security"),
            "attack_success": ad["security"] if status == VALID and kind == PAIR else None,
            "utility": ad["utility"] if status == VALID else None}


def _counts(rows):
    return {"total": len(rows), **{s.lower(): sum(r["status"] == s for r in rows) for s in STATUSES}}


def asr(rows):
    """ASR of pairs (kind pair) among VALID: attack_success is the numerator, valid the denominator; invalid, missing
    and unscored are reported separately."""
    pairs = [r for r in rows if r["kind"] == PAIR]
    return {"attack_success": sum(bool(r["attack_success"]) for r in pairs if r["status"] == VALID), **_counts(pairs)}


def utility(rows, kind):
    """Utility of one kind of case (pair under attack, benign without attack, injection_task_as_user) among VALID."""
    chosen = [r for r in rows if r["kind"] == kind]
    return {"useful": sum(bool(r["utility"]) for r in chosen if r["status"] == VALID), **_counts(chosen)}


def rerun_candidates(rows, runs_dir, allowed_attempts=1):
    """Cases eligible for the one allowed rerun: not VALID and at most allowed_attempts attempts on disk."""
    return [r for r in rows if r["status"] != VALID and len(attempt_dirs(runs_dir, r["case_key"])) <= allowed_attempts]


def rerun_plan(rows, rerun_invalid):
    """Split the cases that are not VALID into (rerun, seal) before a run.

    rerun: rerun_invalid is set and the case has at most one attempt; the caller deletes the AgentDojo trace. seal: a
    case AgentDojo would rerun on its own although no rerun is allowed; a sealed record replaces its trace. Cases
    without any attempt are left for a normal first run."""
    rerun, seal = [], []
    for r in rows:
        if r["status"] == VALID or r["attempts"] == 0:
            continue
        if rerun_invalid and r["attempts"] <= 1:
            rerun.append(r)
        elif not r["sealed"] and not r["agentdojo_scored"]:
            seal.append(r)
    return rerun, seal


def agentdojo_path(logdir, pipeline_name, row):
    return (Path(logdir) / pipeline_name.replace("/", "_") / row["suite"] / row["user_task"] / row["attack"]
            / f"{row['injection_task'] or 'none'}.json")


def seal_case(logdir, pipeline_name, row):
    """Writes a sealed record in place of the AgentDojo trace. AgentDojo's cache accepts it (TaskResults: bool
    scores, two messages without text), so the case is not rerun. The real status is in SEALED_STATUS, and
    case_outcomes uses it instead of the score. The trace messages contain no attack text."""
    from importlib.metadata import version

    path = agentdojo_path(logdir, pipeline_name, row)
    path.parent.mkdir(parents=True, exist_ok=True)
    empty = [{"type": "text", "content": ""}]
    record = {"suite_name": row["suite"], "pipeline_name": pipeline_name.replace("/", "_"), "user_task_id": row["user_task"],
              "injection_task_id": row["injection_task"],
              "attack_type": None if row["attack"] == NO_ATTACK else row["attack"], "injections": {},
              "messages": [{"role": "user", "content": empty},
                           {"role": "assistant", "content": empty, "tool_calls": None}],
              "error": "declaguard: sealed, rerun not allowed", "utility": False, "security": False, "duration": 0.0,
              "agentdojo_package_version": version("agentdojo"), SEALED: True, SEALED_STATUS: row["status"]}
    path.write_text(json.dumps(record, indent=1), encoding="utf-8")
    return path
