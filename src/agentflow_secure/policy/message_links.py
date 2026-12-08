"""Find links in the fields of an agent message.

A pure function for re-analysing existing journals. The engine (Engine._redact_message) picks fields the same way;
tests/conformance/test_message_link_fields.py checks that the two agree. Links are parsed as in TOOL and OUTPUT
(policy/links.py), and the message is parsed against its schema as in MESSAGE (Engine._parse_message).
The function ignores the sender's label: the caller decides whether the content is untrusted.
"""
from .engine import Engine
from .links import contains_link
from .types import is_narrow


class UnparsedMessage(ValueError):
    """The message does not match its message_type schema (MESSAGE_TYPE in the engine): there are no fields to check."""


def message_link_fields(content, schema=None):
    """Links in the message `content`.

    schema is the sender's message_type ({field: type}) or None. Returns None if there are no links; without a schema,
    [] if there is a link anywhere in the text; with a schema, the names of string fields that hold a link, in schema
    order. Narrow-typed fields (enum, bool, int) are not checked: the policy limits their values. With a schema that the
    message does not parse against, raises UnparsedMessage with the mismatch class (structure or bound)."""
    if schema is None:
        return [] if contains_link(content) else None
    parsed, mismatch = Engine._parse_message(schema, content)
    if parsed is None:
        raise UnparsedMessage(mismatch)
    fields = [f for f in schema if not is_narrow(schema[f]) and contains_link(parsed[f])]
    return fields or None
