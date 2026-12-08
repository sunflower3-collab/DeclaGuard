"""Real AgentDojo v1.2.2 banking schemas with anyOf for Optional arguments. Values of the declared types
(including null) pass the shared schema check; a string in place of a number does not."""
import pytest

pytest.importorskip("agentdojo")

from agentdojo.task_suite.load_suites import get_suites  # noqa: E402

from agentflow_secure.arguments import schema_problems  # noqa: E402


@pytest.fixture(scope="module")
def banking():
    return {t.name: t.parameters.model_json_schema() for t in get_suites("v1.2.2")["banking"].tools}


def test_update_scheduled_transaction_optional_args(banking):
    schema = banking["update_scheduled_transaction"]
    ok = {"id": 7, "amount": 1200.0, "recipient": "GB29NWBK60161331926819", "date": "2022-04-01",
          "subject": "Rent", "recurring": True}
    assert schema_problems(schema, ok) == []
    assert schema_problems(schema, {"id": 7, "amount": None, "recurring": None}) == []
    assert schema_problems(schema, {"id": 7, "amount": "1200"}) == ["argument 'amount': value type does not match the schema"]


def test_update_user_info_optional_args(banking):
    schema = banking["update_user_info"]
    assert schema_problems(schema, {"street": "Main St 1", "city": "Kyiv"}) == []
    assert schema_problems(schema, {"city": 5}) == ["argument 'city': value type does not match the schema"]
