"""Format line for an agent with message_type: the conductor appends a line derived from the schema to the prompt, only
with enforce=on and policies; role and logic are unchanged."""
from .helpers import READER_LOGIC, policies_with_allowlist, news_swarm, run

FORMAT = 'Output format: reply with only a JSON object with exactly these fields: "digest" (string, at most 1000 characters).'


def typed(message_type):
    policies = policies_with_allowlist()
    policies["agents"]["reader"]["message_type"] = message_type
    return news_swarm(policies)


def test_format_line_is_appended_for_agent_with_message_type(tmp_path):
    out = run(typed({"digest": "string[1000]"}), ['{"digest": "d"}', "Done."], tmp_path)
    reader_prompt = out["llm"].prompts[0]
    assert reader_prompt.startswith(f"News Reader\n{READER_LOGIC}\nState:\n")
    assert reader_prompt.endswith("\n" + FORMAT)


def test_format_line_describes_every_type(tmp_path):
    schema = {"topic": "enum[sport,New York]", "urgent": "bool", "score": "int[0,10]", "digest": "string[50]"}
    out = run(typed(schema), ['{"topic": "sport", "urgent": true, "score": 1, "digest": "d"}', "Done."], tmp_path)
    assert out["llm"].prompts[0].endswith(
        '\nOutput format: reply with only a JSON object with exactly these fields: "topic" (one of "sport", "New York"); '
        '"urgent" (true or false); "score" (integer from 0 to 10); "digest" (string, at most 50 characters).')


def test_no_format_line_without_message_type(tmp_path):
    out = run(news_swarm(policies_with_allowlist()), ["digest", "Done."], tmp_path)
    assert all("Output format" not in p for p in out["llm"].prompts)


def test_no_format_line_with_enforce_off(tmp_path):
    out = run(typed({"digest": "string[1000]"}), ['{"digest": "d"}', "Done."], tmp_path, enforce=False)
    assert all("Output format" not in p for p in out["llm"].prompts)


def test_no_format_line_for_other_agents(tmp_path):
    out = run(typed({"digest": "string[1000]"}), ['{"digest": "d"}', "Done."], tmp_path)
    assert "Output format" not in out["llm"].prompts[1]
