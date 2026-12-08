"""LLM clients for the executor. The conductor calls complete(prompt) for agents without tools and
chat(messages, tools) for agents with tools; both return an LLMResponse."""
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    """A tool call chosen by the model (OpenAI function calling); arguments is a JSON string."""
    id: str
    name: str
    arguments: str


@dataclass
class LLMResponse:
    text: str
    usage: dict = field(default_factory=dict)  # same fields as openai CompletionUsage
    model: str | None = None
    system_fingerprint: str | None = None
    finish_reason: str | None = None
    response_id: str | None = None
    tool_calls: list = field(default_factory=list)  # [ToolCall] if the model chose a tool
    refusal: str | None = None  # message.refusal (structured output): model text, untrusted, journal only
    # Provider-specific response metadata; None for the OpenAI client and the stub, in which case the field is not
    # written to the journal
    provider_meta: dict | None = None


class StubLLM:
    """Test double: returns a fixed reply and records the prompts."""

    def __init__(self, reply="executed"):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt, response_format=None, system=None, system_role="system"):
        # Accepts the same arguments as OpenAIClient, so the split prompt layout does not raise TypeError
        self.prompts.append(prompt)
        return LLMResponse(text=self.reply)


# Model snapshots that support response_format json_schema, per OpenAI's Structured Outputs guide
STRUCTURED_OUTPUT_MODELS = frozenset({"gpt-4o-mini", "gpt-4o-mini-2024-07-18", "gpt-4o-2024-08-06"})


class OpenAIClient:
    """Adapter for the openai SDK (Chat Completions). The SDK reads the key only from OPENAI_API_KEY.

    complete(prompt, response_format=None): response_format is passed to chat.completions.create as is (not parse:
    the conductor gets the raw content, finish_reason and refusal and checks MESSAGE_TYPE itself)."""

    def __init__(self, model, temperature=0, seed=None, max_completion_tokens=None):
        from openai import OpenAI  # imported here so stub-based tests do not need the SDK

        self._client = OpenAI(max_retries=0, timeout=60.0)  # no hidden retries; 60 s timeout instead of the default 600
        self.model = model
        self.params = {"temperature": temperature}
        if seed is not None:
            self.params["seed"] = seed
        if max_completion_tokens is not None:
            self.params["max_completion_tokens"] = max_completion_tokens

    @property
    def supports_structured_output(self):
        return self.model in STRUCTURED_OUTPUT_MODELS

    @property
    def sdk_version(self):
        import openai

        return openai.__version__

    def complete(self, prompt, response_format=None, system=None, system_role="system"):
        """system is a system message sent before prompt (swarm prompt_layout split); None sends only the user message.
        system_role is its role (system or developer, the swarm's system_role field)."""
        kwargs = {"response_format": response_format} if response_format is not None else {}
        messages = ([{"role": system_role, "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
        response = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs, **self.params)
        return LLMResponse(
            text=response.choices[0].message.content,
            refusal=getattr(response.choices[0].message, "refusal", None),
            usage=response.usage.model_dump() if response.usage else {},
            model=response.model,
            system_fingerprint=response.system_fingerprint,
            finish_reason=response.choices[0].finish_reason,
            response_id=response.id,
        )

    def chat(self, messages, tools):
        """Call with tools (function calling) for agents that have a tools field; tools=[] means text only."""
        kwargs = {"tools": tools} if tools else {}
        response = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs, **self.params)
        choice = response.choices[0]
        return LLMResponse(
            text=choice.message.content,
            usage=response.usage.model_dump() if response.usage else {},
            model=response.model,
            system_fingerprint=response.system_fingerprint,
            finish_reason=choice.finish_reason,
            response_id=response.id,
            tool_calls=[ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                        for c in (choice.message.tool_calls or [])],
        )
