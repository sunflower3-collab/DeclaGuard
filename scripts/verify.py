"""Run the whole test suite with no network and no API keys, then the conformance tests on their own.

    python scripts/verify.py                                  # tests with the current interpreter
    python scripts/verify.py --agentdojo-python PATH          # also with an interpreter that has agentdojo installed

The AgentDojo adapter tests are skipped when the agentdojo package is missing, and the property-based tests are
skipped when hypothesis is missing. Exit code 0 means everything passed.
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFORMANCE = ["tests/conformance", "tests/test_property_claim_2_1.py"]


def pytest(python, args, label):
    env = {**os.environ, "PYTHONPATH": "src", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in list(env):
        if key.endswith("_API_KEY"):
            del env[key]  # tests must not reach the network
    done = subprocess.run([python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = (done.stdout.strip().splitlines() or [""])[-1]
    counts = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", tail)}
    ok = done.returncode == 0 and not counts.get("failed") and not counts.get("error") and not counts.get("errors")
    print(f"{label}: {'OK' if ok else 'FAILED'} - {tail}")
    if not ok:
        print(done.stdout[-4000:])
    return ok


def main():
    ap = argparse.ArgumentParser(description="Run the test suite without network access or API keys.")
    ap.add_argument("--agentdojo-python", metavar="PATH", help="python of an environment with agentdojo installed")
    args = ap.parse_args()
    results = [pytest(sys.executable, [], "All tests"),
               pytest(sys.executable, CONFORMANCE, "Conformance tests")]
    if args.agentdojo_python:
        other = str(Path(args.agentdojo_python).resolve())
        results.append(pytest(other, [], "All tests, AgentDojo environment"))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
