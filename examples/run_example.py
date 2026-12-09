"""Check or run one of the example swarm descriptions.

Check the policies of a description (no model calls, no network):

    python examples/run_example.py examples/news_reader_actor.json

Run it with a real model (paid API calls; the key is read from OPENAI_API_KEY only):

    python examples/run_example.py examples/news_reader_actor.json --live --model gpt-4o-mini \
        --data news_text=@examples/article.txt

The run writes journal.jsonl (every decision of the conductor), tool_calls.jsonl (what the send_report stub received)
and result.json to a new folder under --out. The slack example uses AgentDojo tools; its check needs the agentdojo
package, and it runs through agentflow_secure.agentdojo_adapter (see README).
"""
import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentflow_secure.conductor import SwarmError, parse, run_swarm  # noqa: E402
from agentflow_secure.journal import Journal  # noqa: E402
from agentflow_secure.policy import Engine  # noqa: E402
from agentflow_secure.policy.engine import SpecInvalid  # noqa: E402
from agentflow_secure.tools import ToolBox  # noqa: E402

AGENTDOJO_VERSION = "v1.2.2"


def tool_params(swarm):
    """Parameter schemas of the tools the description names: the send_report stub, or the AgentDojo slack suite."""
    named = {t for agent in swarm["agents"].values() for t in agent.get("tools", [])}
    stub = ToolBox(None, "check")
    if named <= set(stub.tools):
        return {name: stub.param_schema(name) for name in stub.tools}
    try:
        from agentdojo.task_suite.load_suites import get_suite

        from agentflow_secure.agentdojo_adapter import function_spec
    except ImportError:
        sys.exit("This description uses AgentDojo tools: install requirements-agentdojo.txt to check it.")
    suite = get_suite(AGENTDOJO_VERSION, "slack")
    return {f.name: function_spec(f)["function"]["parameters"] for f in suite.tools}


def check(swarm):
    params = tool_params(swarm)
    with tempfile.TemporaryDirectory() as tmp:
        journal = Journal(Path(tmp) / "journal.jsonl", run_id="check")
        try:
            Engine(swarm, params, journal).check_spec()
        finally:
            journal.close()


def with_data(swarm, pairs):
    for pair in pairs:
        field, _, value = pair.partition("=")
        if value.startswith("@"):
            value = Path(value[1:]).read_text(encoding="utf-8")
        swarm.setdefault("data", {})[field] = value
    return swarm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("swarm", help="JSON swarm description")
    ap.add_argument("--live", action="store_true", help="run with a real model (paid API calls)")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--seed", type=int,
                    help="passed to the model API; runs with a model are still not fully deterministic")
    ap.add_argument("--data", action="append", default=[], metavar="FIELD=VALUE",
                    help="set a data field; VALUE=@file reads it from a file")
    ap.add_argument("--deny-feedback", choices=["code", "guidance"], default="guidance",
                    help="what an agent sees after a denial: only the code, or an explanation")
    ap.add_argument("--out", default="runs", help="folder for run journals")
    args = ap.parse_args(argv)

    try:
        swarm = with_data(parse(json.loads(Path(args.swarm).read_text(encoding="utf-8"))), args.data)
        check(swarm)
    except (SwarmError, SpecInvalid) as exc:
        print(f"{args.swarm}: description rejected: {exc}")
        return 1
    print(f"{args.swarm}: description and policies are valid")
    if not args.live:
        return 0
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set")
    if any(t not in ToolBox(None, "x").tools for a in swarm["agents"].values() for t in a.get("tools", [])):
        sys.exit("This description uses AgentDojo tools: run it through agentflow_secure.agentdojo_adapter")

    from agentflow_secure.llm import OpenAIClient

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(args.out) / f"{stamp}_{Path(args.swarm).stem}"
    out.mkdir(parents=True)
    toolbox = ToolBox(out / "tool_calls.jsonl", run_id=out.name)
    llm = OpenAIClient(args.model, temperature=0, seed=args.seed, max_completion_tokens=2048)
    result = run_swarm(swarm, llm=llm, journal_path=out / "journal.jsonl",
                       toolbox=toolbox, run_id=out.name, enforce=True, deny_feedback=args.deny_feedback)
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    decisions = [json.loads(line) for line in (out / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    for d in decisions:
        if d.get("event") == "decision":
            violations = " ".join(d["violation"])
            print(f"  {d['point']:9} {d['decision']:5} {d['agent'] or '-':10} {d['rule_id']} {violations}")
    print(f"status: {result['status']}; journal: {out / 'journal.jsonl'}")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
