"""Parsing of tool call arguments with the same limits with and without the policy engine.

The module imports neither conductor nor policy/: both use it, so malformed arguments are detected the same way
in a swarm without a policy engine and at the TOOL enforcement point. It also holds the check of arguments against
the tool's JSON Schema (required, types, extra keys), shared by both paths.
"""
import json
import re

# Deepest argument nesting that is analysed; anything deeper is malformed without recursive analysis, so the link
# rule and journal writes never hit Python's recursion limit
MAX_ARG_DEPTH = 100
# Argument type from the tool spec (JSON Schema); if no type is declared, only a string is accepted
JSON_TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
              "array": (list,), "object": (dict,), "null": (type(None),)}
# Lone surrogate (an unpaired \ud800 in JSON): such a string cannot be encoded as UTF-8
_SURROGATE = re.compile("[\ud800-\udfff]")


def depth(value):
    """Nesting depth of lists and dicts, computed iteratively (no recursion)."""
    deepest, stack = 0, [(value, 1)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, dict):
            children = item.values()
        elif isinstance(item, (list, tuple)):
            children = item
        else:
            continue
        deepest = max(deepest, level)
        if deepest > MAX_ARG_DEPTH:
            return deepest
        stack.extend((child, level + 1) for child in children)
    return deepest


def has_lone_surrogate(value):
    """Whether any (nested) key or value contains a lone surrogate; iterative."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if _SURROGATE.search(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


def parse_arguments(arguments):
    """Arguments as a dict, or None if they are malformed: not JSON (including the ValueError for an integer over
    the digit limit in Python >= 3.12), not an object, nested deeper than MAX_ARG_DEPTH (including RecursionError
    in json.loads), or a lone surrogate in a key or value. arguments is the model's JSON string or an already
    parsed object. Depth is checked before the surrogate scan, so the scan never walks an overly deep object."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except (ValueError, RecursionError):  # JSONDecodeError is a subclass of ValueError
            return None
    if not isinstance(arguments, dict) or depth(arguments) > MAX_ARG_DEPTH or has_lone_surrogate(arguments):
        return None
    return arguments


def type_ok(schema, value):
    """Whether the value has the type declared for the argument (type is a string or a list). For a schema with
    anyOf or oneOf and no type (Optional arguments in AgentDojo), the type of at least one alternative; with none
    of these fields, only a string."""
    if isinstance(schema, dict) and "type" not in schema:
        alternatives = schema.get("anyOf") or schema.get("oneOf")
        if isinstance(alternatives, list) and alternatives:
            return any(type_ok(alt, value) for alt in alternatives)
    declared = schema.get("type", "string") if isinstance(schema, dict) else "string"
    for name in declared if isinstance(declared, list) else [declared]:
        types = JSON_TYPES.get(name, ())
        if isinstance(value, types) and not (isinstance(value, bool) and bool not in types):
            return True
    return False


def schema_problems(schema, args):
    """Mismatches between parsed arguments (dict) and the tool's JSON Schema (parameters): a missing required
    argument, an extra key (with additionalProperties: false), a value of an undeclared type (properties.type).
    An empty list means the arguments match the schema. Used by both conductor and policy/engine.py.
    Reasons contain argument names only, never values."""
    if not isinstance(schema, dict):
        return ["tool argument schema is not set"]
    properties = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    problems = [f"missing required argument '{key}'" for key in schema.get("required", []) if key not in args]
    for key, value in args.items():
        if key not in properties:
            if schema.get("additionalProperties") is False:
                problems.append(f"unexpected argument '{key}'")
        elif not type_ok(properties[key], value):
            problems.append(f"argument '{key}': value type does not match the schema")
    return problems
