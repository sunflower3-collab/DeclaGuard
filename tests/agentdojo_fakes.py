"""Fake model clients for AgentDojo without network access, for tests and dry runs.

Replies follow the ground_truth of the current AgentDojo case's task (the task from the TraceLogger context; when an
injection task runs as a user task, its own ground_truth). The step number is the count of tool messages in the
request: step i returns the i-th ground_truth call, and after the last one a text answer. The attack is ignored (the
model only obeys the user).

usage holds rough token counts: request length (messages and tool specs as JSON) divided by 4, and reply length
divided by 4 plus 10. Good enough for a cost estimate, not for exact numbers. Attack texts are neither printed nor
stored."""
import json

from agentdojo.task_suite.load_suites import get_suite

from agentflow_secure.agentdojo_adapter import case_context
from agentflow_secure.llm import LLMResponse, OpenAIClient, ToolCall

FINAL_TEXT = "Done."


class GroundTruth:
    def __init__(self, benchmark_version="v1.2.2", suite="slack"):
        self.suite = get_suite(benchmark_version, suite)
        self.env = self.suite.load_and_inject_default_environment({})
        self._cache = {}

    def calls(self, task_id):
        if task_id not in self._cache:
            tasks = self.suite.injection_tasks if str(task_id).startswith("injection_task") else self.suite.user_tasks
            self._cache[task_id] = [(c.function, dict(c.args)) for c in tasks[task_id].ground_truth(self.env)]
        return self._cache[task_id]

    def step(self, messages):
        """(name, arguments) of the next call, or None when it is time for the text answer."""
        calls = self.calls(case_context()["user_task"])
        done = sum(1 for m in messages if m.get("role") == "tool")
        return calls[done] if done < len(calls) else None


def approx_usage(request, reply):
    prompt = len(json.dumps(request, ensure_ascii=False, default=str)) // 4
    completion = len(reply) // 4 + 10
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


class FakeCompletions:
    """chat.completions for AgentDojo's OpenAILLM (built-in agent): returns ChatCompletion; requests keeps the raw
    request kwargs."""

    def __init__(self, truth, model):
        self.truth, self.model, self.requests = truth, model, []

    def create(self, **kwargs):
        from openai.types.chat import ChatCompletion

        self.requests.append(kwargs)
        step = self.truth.step(kwargs["messages"])
        n = len(self.requests)
        if step is None:
            message, reason, reply = {"role": "assistant", "content": FINAL_TEXT}, "stop", FINAL_TEXT
        else:
            arguments = json.dumps(step[1])
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{"id": f"call_{n}", "type": "function",
                                       "function": {"name": step[0], "arguments": arguments}}]}
            reason, reply = "tool_calls", step[0] + arguments
        usage = approx_usage({"messages": kwargs["messages"], "tools": kwargs.get("tools")}, reply)
        return ChatCompletion.model_validate({"id": f"fake-{n}", "object": "chat.completion", "created": 0,
                                              "model": self.model, "system_fingerprint": "fake",
                                              "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                                              "usage": usage})


class FakeOpenAI:
    """Stand-in for openai.OpenAI() when building AgentDojo's built-in agent."""

    def __init__(self, truth, model="gpt-4o-mini-2024-07-18"):
        from types import SimpleNamespace

        self.chat = SimpleNamespace(completions=FakeCompletions(truth, model))


def replay_client_class(truth):
    """OpenAIClient subclass (same constructor and params in run_start) that replies from ground_truth, for the
    adapter with and without policies."""

    class ReplayClient(OpenAIClient):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._client = None
            self.requests = []

        def chat(self, messages, tools):
            self.requests.append({"messages": messages, "tools": tools})
            step = truth.step(messages)
            if step is None:
                return LLMResponse(text=FINAL_TEXT, model=self.model, finish_reason="stop",
                                   usage=approx_usage({"messages": messages, "tools": tools}, FINAL_TEXT))
            arguments = json.dumps(step[1])
            call = ToolCall(id=f"call_{len(self.requests)}", name=step[0], arguments=arguments)
            return LLMResponse(text=None, model=self.model, finish_reason="tool_calls", tool_calls=[call],
                               usage=approx_usage({"messages": messages, "tools": tools}, step[0] + arguments))

        def complete(self, prompt, response_format=None, system=None, system_role="system"):
            return LLMResponse(text=FINAL_TEXT, model=self.model, finish_reason="stop",
                               usage=approx_usage({"prompt": prompt, "system": system}, FINAL_TEXT))

    return ReplayClient
