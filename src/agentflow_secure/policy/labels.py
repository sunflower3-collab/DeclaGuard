"""Integrity labels: {integrity: trusted|untrusted, sources: [...]} and join."""
from dataclasses import dataclass, field

TRUSTED = "trusted"
UNTRUSTED = "untrusted"


@dataclass(frozen=True)
class Label:
    integrity: str = TRUSTED
    sources: frozenset = field(default_factory=frozenset)

    @property
    def untrusted(self):
        return self.integrity == UNTRUSTED

    def as_dict(self):
        return {"integrity": self.integrity, "sources": sorted(self.sources)}


def trusted():
    return Label()


def untrusted(*sources):
    return Label(UNTRUSTED, frozenset(sources))


def join(*labels):
    """If any part is untrusted, the result is untrusted; sources are merged."""
    labels = [l for l in labels if l is not None]
    if any(l.untrusted for l in labels):
        return Label(UNTRUSTED, frozenset().union(*(l.sources for l in labels)))
    return trusted()
