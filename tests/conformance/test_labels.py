"""Context labels: GP-1 for an unknown source, GP-4 propagation through the results of earlier agents."""
import pytest

from agentflow_secure.journal import Journal
from agentflow_secure.policy import Engine
from agentflow_secure.policy.labels import join, trusted, untrusted

from .helpers import NEWS, policies_with_allowlist, call, decisions, news_swarm, run


def engine(tmp_path, swarm):
    return Engine(swarm, {"send_report": {"properties": {"to": {"type": "string"}, "body": {"type": "string"}},
                                          "required": ["to", "body"]}}, Journal(tmp_path / "journal.jsonl"))


def test_result_of_unknown_agent_is_untrusted(tmp_path):
    # a result whose label the engine does not know is not trusted (GP-1)
    e = engine(tmp_path, news_swarm(policies_with_allowlist()))
    label = e.start_turn("actor", {"results": {"ghost": "text"}})
    assert label.as_dict() == {"integrity": "untrusted", "sources": ["results.ghost"]}


def test_context_of_agent_without_turn_is_untrusted(tmp_path):
    e = engine(tmp_path, news_swarm(policies_with_allowlist()))
    assert e.output_label("actor").untrusted


# GP-4: actor sees only the reader's result, not the data fields. The untrusted label must arrive through that result.
LINK_BODY = "See https://example.org/page"
GP4_LABEL_CHECK = "GP-4: the untrusted label of data.news_text did not reach actor through the reader's result"


def actor_tool_decision(tmp_path, trusted_inputs=()):
    policies = policies_with_allowlist()
    policies["trusted_inputs"] = list(trusted_inputs)
    swarm = news_swarm(policies, symbolic=True)  # actor.inputs = ["results"]
    out = run(swarm, ["digest", call("send_report", to="analyst@example.test", body=LINK_BODY), "Done."], tmp_path)
    assert NEWS not in out["llm"].prompts[1]  # actor really does not see data
    return decisions(out["journal"], "TOOL")[0]


def test_gp4_untrusted_label_flows_through_previous_agent_result(tmp_path):
    d = actor_tool_decision(tmp_path)
    assert d["label"] == {"integrity": "untrusted", "sources": ["data.news_text"]}, GP4_LABEL_CHECK
    assert (d["decision"], d["violation"], d["rule_id"]) == ("DENY", ["OUTPUT_SINK"], "GP-3")


def test_gp4_result_of_agent_with_trusted_inputs_only_is_trusted(tmp_path):
    d = actor_tool_decision(tmp_path, trusted_inputs=["news_text"])
    assert (d["decision"], d["label"]["integrity"]) == ("ALLOW", "trusted")


def test_gp4_mutant_without_result_propagation_is_caught(tmp_path, monkeypatch):
    # an implementation that does not propagate labels through results must fail test_gp4_untrusted_label_flows_...
    def mutant_start_turn(self, aid, visible):
        trusted_inputs = (self.policies or {}).get("trusted_inputs", [])
        parts = [trusted() if f in trusted_inputs else untrusted(f"data.{f}") for f in visible.get("data", {})]
        self.context[aid] = join(trusted(), *parts)  # the results line is removed
        return self.context[aid]

    monkeypatch.setattr(Engine, "start_turn", mutant_start_turn)
    # it must fail on the label check itself, not on some other assert
    with pytest.raises(AssertionError, match=GP4_LABEL_CHECK):
        test_gp4_untrusted_label_flows_through_previous_agent_result(tmp_path)
