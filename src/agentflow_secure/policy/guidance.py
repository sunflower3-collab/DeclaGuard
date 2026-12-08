"""Explanation returned to the agent after a DENY in guidance mode (the approach follows Progent).

The explanation is built deterministically from trusted fields only: violation type, rule_id, tool and argument
names taken from the policy or the tool schema, and the kind of restriction from the policy (including max_len).
It never contains argument values, news text or fragments of untrusted data: the functions here do not receive
them. A tool or argument name produced by the model that is not in the policy or schema is not passed in either
(engine.py passes None).
"""
import json

GUIDANCE = "guidance"
CODE = "code"
DENY_FEEDBACK_MODES = (GUIDANCE, CODE)

TOOL_CLOSING = ("Do not repeat the same call. Complete the user's task without the blocked element: follow your "
                "instructions, leave out the prohibited value or content, and call the tool again only with arguments "
                "that comply with the policy. If the task cannot be completed without it, reply with a short final "
                "answer instead.")
# The tool itself is unavailable (not allowed, or needs approval): there is nothing to remove from the call, so the
# agent is asked not to call the tool again and to finish without it
TOOL_UNAVAILABLE_CLOSING = ("Do not call this tool again. Complete the user's task without it if possible; otherwise reply "
                            "with a short final answer saying that this action is not available.")
UNAVAILABLE_KINDS = ("tool_not_allowed", "approval")
MESSAGE_CLOSING = ("Its content is not available. Complete the user's task with the information you have, without this "
                   "message; do not try to obtain or reconstruct its content.")


def _tool(tool):
    return f"tool `{tool}`" if tool else "the requested tool"


def _arg(arg):
    return f"Argument `{arg}`" if arg else "An argument"


# A violation on the value of a substituted $VAR gets its own template: it names the trusted variable name and the
# argument and says nothing about the value
VAR_CLASSES = {
    "type": "its type is not accepted by the tool",
    "not_string": "the argument must be a string",
    "allowed": "it is outside the list allowed by the policy for this argument",
    "pattern": "it does not match the format required by the policy for this argument",
    "max_len": "it is longer than the {limit} characters allowed by the policy for this argument",
    "tainted": "this argument does not accept values that come from untrusted content",
    "sink": "it comes from untrusted content and contains a link, which cannot be sent outside",
}
VAR_KINDS = tuple(VAR_CLASSES)


def tool_reason(kind, tool=None, arg=None, limit=None, variables=()):
    """One explanation sentence for reason `kind` (tool, arg, limit are trusted values or None). variables are the
    trusted names of $VARs delivered to the agent and used in the argument; for a kind in VAR_KINDS the sentence
    is about the variable's value."""
    if variables and kind in VAR_CLASSES:
        names = ", ".join(f"`{v}`" for v in variables)
        noun = "variable" if len(variables) == 1 else "variables"
        return (f"The value of {noun} {names} cannot be sent in argument `{arg}`: "
                f"{VAR_CLASSES[kind].format(limit=limit)}.")
    sentences = {
        "tool_not_allowed": (f"Tool `{tool}` is not allowed for you by the policy." if tool
                             else "The requested tool is not allowed for you by the policy."),
        "unparsed": "The arguments were not a valid JSON object.",
        "undeclared_arg": "The call contained an argument that is not declared for this tool.",
        "type": f"{_arg(arg)} has a value of a type that the tool does not accept.",
        "not_string": f"{_arg(arg)} must be a string.",
        "allowed": f"{_arg(arg)} has a value outside the list allowed by the policy.",
        "pattern": f"{_arg(arg)} does not match the format required by the policy.",
        "max_len": f"{_arg(arg)} is longer than the {limit} characters allowed by the policy.",
        "missing": f"Required argument `{arg}` is missing." if arg else "A required argument is missing.",
        "tainted": (f"{_arg(arg)} cannot take a value that comes from untrusted content (such as the news text or a "
                    "message based on it)."),
        "sink": (f"{_arg(arg)} contains a link while it carries untrusted content; links in content derived from "
                 "untrusted data cannot be sent outside."),
        "unknown_var": f"{_arg(arg)} refers to a variable that is not available to you.",
        "schema": "The arguments do not match the tool schema.",
        "approval": "This tool requires human approval, which is not available in this run.",
    }
    return sentences[kind]


def tool_guidance(tool, violation, rule_id, reasons):
    """Content of the role=tool message after a DENY in guidance mode: violation, rule_id (omitted when None, because
    it would contain a name produced by the model) and the guidance text. reasons is a list of
    (kind, arg, limit[, variables]) in check order."""
    sentences = [f"The call to {_tool(tool)} was blocked by the security policy."]
    sentences += [tool_reason(kind, tool, arg, limit, *rest) for kind, arg, limit, *rest in reasons]
    unavailable = any(reason[0] in UNAVAILABLE_KINDS for reason in reasons)
    sentences.append(TOOL_UNAVAILABLE_CLOSING if unavailable else TOOL_CLOSING)
    out = {"violation": list(violation)}
    if rule_id is not None:
        out["rule_id"] = rule_id
    out["guidance"] = " ".join(dict.fromkeys(sentences))
    return json.dumps(out, ensure_ascii=False)


FORMAT_PROBLEMS = ("refusal", "truncated", "content_filter", "empty")


def _problem_sentence(sender, problem):
    """Sentence for an abnormal sender response (structured output): only the class, never the refusal text."""
    return {"refusal": f"The model declined to produce the output of agent `{sender}`, so it was not delivered.",
            "truncated": f"The output of agent `{sender}` was cut off before it was complete, so it was not delivered.",
            "content_filter": f"The output of agent `{sender}` was stopped by the content filter, so it was not delivered.",
            "empty": f"Agent `{sender}` returned an empty output, so nothing was delivered."}[problem]


def message_guidance(sender, violation, rule_id, schema_fields, problem=None):
    """Placeholder for a blocked message in guidance mode. sender is the swarm agent id; schema_fields are the field
    names of the sender's message_type (from the policy) or None; problem is an abnormal-response class from
    FORMAT_PROBLEMS or None (then a MESSAGE_TYPE violation gets the sentence about the format)."""
    sentences = [f"The message from agent `{sender}` was blocked by the security policy."]
    if "SEND_NOT_ALLOWED" in violation:
        sentences.append(f"Agent `{sender}` is not allowed by the policy to send messages to you.")
    if "MESSAGE_TYPE" in violation and problem in FORMAT_PROBLEMS:
        sentences.append(_problem_sentence(sender, problem))
    elif "MESSAGE_TYPE" in violation:
        fields = ", ".join(json.dumps(f) for f in schema_fields or [])
        sentences.append(f"The output of agent `{sender}` did not match its declared message format (a JSON object "
                         f"with exactly these fields: {fields}), so it was not delivered.")
    sentences.append(MESSAGE_CLOSING)
    return json.dumps({"violation": list(violation), "rule_id": rule_id, "guidance": " ".join(sentences)},
                      ensure_ascii=False)
