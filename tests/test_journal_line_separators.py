"""U+0085, U+2028, U+2029 in model output or data: str.splitlines() treats them as line ends, so journal.dumps and
canonical escape them; the record stays on one line and json.loads returns the same string."""
import json

import pytest

from agentflow_secure.journal import canonical, dumps

SEPARATORS = ["\x85", " ", " "]


@pytest.mark.parametrize("ch", SEPARATORS)
def test_dumps_is_one_line_and_round_trips(ch):
    record = {"text": f"a{ch}b"}
    line = dumps(record)
    assert len(line.splitlines()) == 1 and ch not in line and ch not in canonical(record)
    assert json.loads(line) == record


