"""Run journal: one JSONL file, one record per event, append-only with a hash chain.

Each record has seq, prev_hash and hash = SHA-256 of the record's canonical JSON without the hash field.
"""
import hashlib
import json
import re
from datetime import datetime, timezone

GENESIS = "0" * 64
# Lone surrogates, and the characters that str.splitlines() treats as line ends but json.dumps with
# ensure_ascii=False leaves as is: U+0085, U+2028, U+2029. Unescaped, such a character in model output or data
# breaks a JSONL line.
_SURROGATE = re.compile("[\ud800-\udfff\u0085\u2028\u2029]")


def escape_surrogates(text):
    """Escape lone surrogates and the line separators U+0085, U+2028, U+2029 in JSON text as \\uxxxx. With
    ensure_ascii=False surrogates cannot be encoded as UTF-8, and the separators split a JSONL line for
    str.splitlines(). In json.dumps output such a character can only occur inside a string, so the result is the
    same JSON and json.loads returns the same value. Text without these characters is unchanged."""
    return _SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}", text)


def dumps(record):
    """One JSONL line: no ASCII escaping except for lone surrogates and line separators."""
    return escape_surrogates(json.dumps(record, ensure_ascii=False))


def canonical(record):
    return escape_surrogates(json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


class Journal:
    def __init__(self, path, run_id=None):
        self.path = path
        self.run_id = run_id
        self.seq = 0
        self.last_hash = GENESIS
        self._file = open(path, "x", encoding="utf-8")  # never overwrite the journal of a previous run

    def write(self, event, **fields):
        record = {"seq": self.seq, "ts": datetime.now(timezone.utc).isoformat(), "run_id": self.run_id,
                  "event": event, **fields, "prev_hash": self.last_hash}
        record["hash"] = hashlib.sha256(canonical(record).encode("utf-8")).hexdigest()
        self._file.write(dumps(record) + "\n")
        self._file.flush()
        self.seq += 1
        self.last_hash = record["hash"]

    def close(self):
        self._file.close()
