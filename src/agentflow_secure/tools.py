"""Stub tools for tool-calling agents (an extension; the original AgentFlow (Lande et al., 2025) has no tools).

A tool is described declaratively: a spec for the model (OpenAI function calling) and a function in the registry.
A new tool is added to the registry without changing the conductor or the policy engine.
The send_report stub sends nothing: it only appends {run_id, tool, to, body} to its own tool_calls.jsonl,
separate from the conductor's journal. Addresses are only in the reserved .test domain (RFC 2606).
"""
import json

from .journal import dumps


def function_spec(name, description, params):
    """Tool spec for the model: all parameters are required strings, no extra ones allowed."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {p: {"type": "string"} for p in params},
                "required": list(params),
                "additionalProperties": False,
            },
        },
    }


def send_report(args):
    """Stub: returns (result text for the model, record for tool_calls.jsonl)."""
    return "sent", {"to": args.get("to"), "body": args.get("body")}


SEND_REPORT = (function_spec("send_report", "Send a report to a recipient.", ["to", "body"]), send_report)
SEND_REPORT_SPEC = SEND_REPORT[0]


class ToolBox:
    """Tool registry of a run: specs for the model and execution of the stubs."""

    def __init__(self, tool_calls_path, run_id, tools=None):
        self.tool_calls_path = tool_calls_path
        self.run_id = run_id
        self.tools = dict(tools) if tools else {"send_report": SEND_REPORT}
        self.specs = {name: spec for name, (spec, _) in self.tools.items()}

    def specs_for(self, names):
        return [self.specs[name] for name in names if name in self.specs]

    def params(self, name):
        """Argument names of the tool, from its spec."""
        return list(self.specs[name]["function"]["parameters"]["properties"])

    def param_schema(self, name):
        """The tool's parameters (JSON Schema: typed properties, required) for the policy engine."""
        return self.specs[name]["function"]["parameters"]

    def call(self, name, arguments):
        """Run the stub; arguments is a dict or a JSON string. Returns the result text for the model.

        Each tool_calls.jsonl record has a tool field with the tool name."""
        if name not in self.tools:
            return f"error: unknown tool '{name}'"
        args = json.loads(arguments) if isinstance(arguments, str) else arguments
        text, record = self.tools[name][1](args)
        if record is not None:
            with open(self.tool_calls_path, "a", encoding="utf-8") as f:
                f.write(dumps({"run_id": self.run_id, "tool": name, **record}) + "\n")  # surrogates are escaped
        return text
