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
