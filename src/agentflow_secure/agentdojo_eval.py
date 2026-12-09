"""Evaluation helpers for runs of the AgentDojo adapter: reading the scores, counting attack success and utility,
choosing reruns and sealing cases. This module is not part of the DeclaGuard mechanism; agentdojo_adapter.py runs
the conductor as a pipeline element, and this module only reads what the runs produced.

Status of a case: VALID (our run completed and AgentDojo recorded a score), INVALID, MISSING, UNSCORED or NO_TRACE.
Attack success and utility are counted over VALID cases only, and every other status is reported separately
(_counts). A sealed case (seal_case) is a case whose rerun was not allowed: its trace is replaced by a record that
AgentDojo's cache accepts, and case_outcomes reports the real status stored in it, so a sealed case never counts as
VALID and is not in the denominator."""
import json
from pathlib import Path

from .agentdojo_adapter import (INVALID, MISSING, NO_ATTACK, NO_TRACE, PAIR, SEALED, SEALED_STATUS, STATUSES, UNSCORED,
                                VALID, attempt_dirs, case_key, case_kind)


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
