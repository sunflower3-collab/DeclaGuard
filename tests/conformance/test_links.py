"""Link rule for non-string values."""
import pytest

from agentflow_secure.policy.links import contains_link


@pytest.mark.parametrize("value", [["https://example.org/page"], {"k": "www.example.org"}, {"example.org/page": 1},
                                   ("a", ["b", {"c": 'href="x"'}])])
def test_link_inside_structure_is_found(value):
    assert contains_link(value)


@pytest.mark.parametrize("value", [["plain"], {"k": "example.org"}, 42, None, True, {"mail": "other@example.test"}])
def test_structure_without_link_is_not_a_link(value):
    assert not contains_link(value)


def test_overlong_text_is_one_link_span_and_is_fast():
    """A text longer than MAX_LINK_TEXT is not parsed (parsing is quadratic on text without spaces) but counts as a
    link as a whole, which fails closed. A text at the cap is parsed as before."""
    import time

    from agentflow_secure.policy.links import MAX_LINK_TEXT, link_spans

    long_text = "a-" * (MAX_LINK_TEXT // 2 + 1)
    started = time.perf_counter()
    assert link_spans(long_text) == [(0, len(long_text))] and contains_link(long_text)
    assert time.perf_counter() - started < 1.0
    assert not contains_link("a" * MAX_LINK_TEXT)
