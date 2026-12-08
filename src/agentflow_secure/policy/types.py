"""Agent output schema for MESSAGE_TYPE: enum[a,b], bool, int[min,max], string[max_len].

The narrow types enum, bool and int endorse a value; string[max_len] does not.
A type is parsed from the raw string without stripping spaces: enum values are taken literally (a space inside a value
is allowed). A space outside enum values, int[min,max] with min > max, an enum with an empty or repeated value, and an
enum value that starts or ends with a space (next to a comma or bracket) all make an unknown type (SPEC_INVALID).
"""
import json
import re

_TYPE = re.compile(r"^(?:enum\[([^\]]+)\]|bool|int\[(-?\d+),(-?\d+)\]|string\[(\d+)\])$")
_ENUM = re.compile(r"^enum\[([^\]]+)\]$")


def enum_edge_space(spec):
    """Whether an enum has a value with a space at its edge (such as " b" in enum[a, b]); explains SPEC_INVALID."""
    m = _ENUM.fullmatch(spec) if isinstance(spec, str) else None
    return bool(m) and any(v != v.strip() for v in m.group(1).split(","))


def parse_type(spec):
    """Return the parsed type, or None if the type is unknown."""
    m = _TYPE.fullmatch(spec) if isinstance(spec, str) else None
    if not m:
        return None
    if m.group(1) is not None:
        values = m.group(1).split(",")
        if any(v == "" or v != v.strip() for v in values) or len(set(values)) != len(values):
            return None
        return ("enum", values)
    if m.group(2) is not None:
        low, high = int(m.group(2)), int(m.group(3))
        return ("int", (low, high)) if low <= high else None
    if m.group(4) is not None:
        return ("string", int(m.group(4)))
    return ("bool", None)


def describe(spec):
    """Type description for the format line in the agent's prompt."""
    kind, arg = parse_type(spec)
    if kind == "enum":
        return "one of " + ", ".join(json.dumps(v, ensure_ascii=False) for v in arg)
    if kind == "bool":
        return "true or false"
    if kind == "int":
        return f"integer from {arg[0]} to {arg[1]}"
    return f"string, at most {arg} characters"


def format_instruction(schema):
    """Output format line derived from the message_type schema."""
    fields = "; ".join(f"{json.dumps(f, ensure_ascii=False)} ({describe(t)})" for f, t in schema.items())
    return f"Output format: reply with only a JSON object with exactly these fields: {fields}."


def json_schema(schema):
    """JSON Schema for structured output, built only from the message_type of the trusted configuration: type object,
    all fields required, additionalProperties false; enum maps to enum, bool to boolean, int to integer, string to
    string. No maxLength, pattern or minimum / maximum (not confirmed as supported for the gpt-4o-mini-2024-07-18
    snapshot): the conductor still checks lengths and bounds itself (value_ok)."""
    properties = {}
    for f, spec in schema.items():
        kind, arg = parse_type(spec)
        properties[f] = ({"type": "string", "enum": list(arg)} if kind == "enum" else
                         {"type": {"bool": "boolean", "int": "integer", "string": "string"}[kind]})
    return {"type": "object", "properties": properties, "required": list(schema), "additionalProperties": False}


def is_narrow(spec):
    parsed = parse_type(spec)
    return parsed is not None and parsed[0] in ("enum", "bool", "int")


def shape_ok(spec, value):
    """The value has the field's type (for enum, one of its values), without checking string length or int bounds.
    This is the part of the schema ("structure") that structured output guarantees in strict mode."""
    kind, arg = parse_type(spec)
    if kind == "enum":
        return isinstance(value, str) and value in arg
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, str)


def value_ok(spec, value):
    kind, arg = parse_type(spec)
    if kind == "enum":
        return isinstance(value, str) and value in arg
    if kind == "bool":
        return isinstance(value, bool)
    if kind == "int":
        return isinstance(value, int) and not isinstance(value, bool) and arg[0] <= value <= arg[1]
    return isinstance(value, str) and len(value) <= arg
