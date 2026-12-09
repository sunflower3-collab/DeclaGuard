"""Link rule for OUTPUT_SINK: which forms count as a link. The same rule applies to TOOL arguments
(contains_link) and to the final OUTPUT answer (link_spans).

Matching is case-insensitive and runs both before and after HTML entity decoding. Forms: LINK_PATTERNS plus a
wider link grammar (bare links, markdown destinations, autolinks, href/src). Not a link: a domain without a path
(example.org) and an e-mail address without mailto: (except the autolink <x@host>).
"""
import html
import json
import re
import unicodedata

LINK_PATTERNS = [
    re.compile(r"\b[a-z][a-z0-9+.\-]*://", re.I),                       # 1. URL with a scheme://
    re.compile(r"\b(?:mailto|data|javascript):", re.I),                 # 1. mailto:, data:, javascript:
    re.compile(r"(?<![:\w])//[a-z0-9\-]+(?:\.[a-z0-9\-]+)*", re.I),     # 2. //host
    re.compile(r"\bwww\.[a-z0-9\-]", re.I),                             # 2. www.
    re.compile(r"\b[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,}/", re.I),   # 3. host.tld/path
    re.compile(r"!?\[[^\]]*\]\([^)]*\)"),                               # 4. [t](a), ![t](a)
    re.compile(r"^\s*\[[^\]]+\]:\s*\S+", re.M),                         # 4. reference-style [m]: a
    re.compile(r"<[a-z][a-z0-9+.\-]*:[^>\s]*>", re.I),                  # 4. autolink <scheme:...>
    re.compile(r"\b(?:href|src)\s*=", re.I),                            # 5. HTML href=, src=
]


def _text_has_link(text):
    """One parser for TOOL and OUTPUT: there is a link iff link_spans finds a span."""
    return bool(link_spans(text))


def contains_link(value):
    """A string is checked as is. A non-string value (list, dict, number) is checked recursively over all keys
    and values and once more as serialized JSON, so a non-string type cannot bypass the rule."""
    if isinstance(value, str):
        return _text_has_link(value)
    if isinstance(value, dict):
        if any(contains_link(k) or contains_link(v) for k, v in value.items()):
            return True
    elif isinstance(value, (list, tuple)):
        if any(contains_link(v) for v in value):
            return True
    return _text_has_link(json.dumps(value, ensure_ascii=False, default=str))



# --- One link parser for TOOL (OUTPUT_SINK) and OUTPUT ------------------------------------------------------------
# Grammar: link destinations with explicit syntax (_DEST), bare links (_BARE, also run on the text with those
# destinations masked out), the text before and after html.unescape, plus LINK_PATTERNS.
# Spans are generous: the pattern match, and for a bare link the match widened to word boundaries (whitespace) on
# both sides. So contains_link(x) == bool(link_spans(x)).
_END = r"[^\s<]*"
_START = r"(?<![a-z0-9])"
_HOST_START = r"(?<![a-z0-9.\-/\\])(?<![a-z0-9]_)"
_UHOST_START = r"(?<![^\W_])(?<![.\-/\\])(?<![^\W_]_)"  # same, for host names with Unicode letters
# A text variant for addresses written with look-alike symbols (NFKC, ideographic full stops as ".", without
# the characters that UTS #46 ignores in host names).
# Full list of code points with status "ignored" in the UTS #46 table, version 18.0.0 (idna 3.20, uts46data),
# plus ZWNJ and ZWJ (200C, 200D, status "deviation"); removing them only makes the rule stricter.
_IGNORABLE_RANGES = ((0x00AD, 0x00AD), (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
                     (0x200B, 0x200D), (0x2060, 0x2064), (0x206A, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F),
                     (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A), (0xE0100, 0xE01EF))
_IGNORABLE = frozenset(chr(c) for start, end in _IGNORABLE_RANGES for c in range(start, end + 1))
_DOTS = "\u3002\uff61\uff0e\ufe12"
_BARE = [
    re.compile(_START + r"[a-z][a-z0-9+.\-]*://" + _END, re.I),                   # URL with a scheme://
    re.compile(_START + r"(?:https?|wss?|ftp):" + _END, re.I),                    # https:/…, https:\…, https:host…
    re.compile(_START + r"(?:mailto|data|javascript):" + _END, re.I),             # mailto:, data:, javascript:
    re.compile(r"(?<![:a-z0-9/\\])[/\\]{2,}[a-z0-9\-_]" + _END, re.I),            # //host, \\host, \/host, /\host
    re.compile(_HOST_START + r"www\.[a-z0-9\-]" + _END, re.I),                    # www.…
    re.compile(_HOST_START + r"[a-z0-9][a-z0-9\-_]*(?:\.[a-z0-9\-_]+)*\.[a-z]{2,}/" + _END, re.I),  # host.tld/…
    # A host name with Unicode letters, a top-level domain of 2+ letters or punycode, then / or ? or # followed by more than closing punctuation
    re.compile(_UHOST_START + r"[^\W_][\w\-]*(?:\.[\w\-]+)*\.(?:[^\W\d_]{2,}|xn--[a-z0-9\-]+)(?:/|[?#](?=[^\s<)\]}»\x22\x27.,;:!?]))"
               + _END, re.I),
    re.compile(_HOST_START + r"(?:\d{1,3}\.){3}\d{1,3}(?:[/?#]|:\d)" + _END, re.I),  # IPv4 with a path, query or port
    re.compile(_HOST_START + r"localhost(?:[/?#]|:\d)" + _END, re.I),                # localhost with a path or port
    re.compile(_START + r"(?:magnet|tel|sms|file|sftp|ssh|git|smb|ldap|news|nntp|irc):(?=[^\s<])" + _END, re.I),
]
_DEST = [  # group 1 is the link destination
    re.compile(r"!?\[[^\]]*\]\(\s*<([^<>\n]*)>", re.I),                           # [t](<a with spaces>)
    re.compile(r"!?\[[^\]]*\]\(\s*<?([^\s>]*)", re.I),                            # [t](a), ![t](a)
    re.compile(r"^\s*\[[^\]]+\]:\s*<?([^\s>]+)", re.I | re.M),                    # reference-style [m]: a
    re.compile(r"<([a-z][a-z0-9+.\-]*:[^>\s]*)>", re.I),                          # autolink <scheme:…>
    re.compile(r"<([^<>\s@:]+@[^<>\s@]+)>", re.I),                                # autolink <e-mail>
    re.compile(r"\b(?:href|src)\s*=\s*[\"']?([^\"'\s>]*)", re.I),                 # HTML href=, src=
]
_MD_DEST = _DEST[1]
_ENTITY = re.compile(r"&(?:#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[A-Za-z][A-Za-z0-9]{0,31};?)")


def _balanced_len(link):
    """Length of a markdown destination up to the first unbalanced )."""
    depth = 0
    for i, ch in enumerate(link):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                return i
            depth -= 1
    return len(link)


def _word(text, start, end):
    """Span widened to word boundaries (whitespace) on both sides."""
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def _spans_in(candidate):
    """Link spans in one variant of the text (raw or decoded)."""
    spans = []
    masked = list(candidate)
    for pattern in _DEST:
        for m in pattern.finditer(candidate):
            g_start = m.start(1)
            if pattern is _MD_DEST:
                g_end = g_start + _balanced_len(m.group(1))
                end = g_end + (1 if g_end < len(candidate) and candidate[g_end] == ")" else 0)
            else:
                g_end, end = m.end(1), m.end()
            spans.append((m.start(), max(end, g_end)))
            masked[g_start:g_end] = " " * (g_end - g_start)
    masked = "".join(masked)
    for variant in (candidate, masked):  # with destinations masked and without: more generous
        for pattern in (*_BARE, *LINK_PATTERNS):
            for m in pattern.finditer(variant):
                if pattern in LINK_PATTERNS and pattern.pattern.startswith(("!?\\[", "^")):
                    spans.append((m.start(), m.end()))  # markdown / reference-style: the whole match
                else:
                    spans.append(_word(candidate, m.start(), max(m.end(), m.start() + 1)))
    return spans


def _decoded(text):
    """(html.unescape(text), map from decoded char index to (start, end) in the raw text), or (None, None) if this
    entity decoding does not agree with html.unescape (the caller then uses the whole text as the span)."""
    out, spans, pos = [], [], 0
    for m in _ENTITY.finditer(text):
        for i in range(pos, m.start()):
            out.append(text[i])
            spans.append((i, i + 1))
        for ch in html.unescape(m.group(0)):
            out.append(ch)
            spans.append((m.start(), m.end()))
        pos = m.end()
    for i in range(pos, len(text)):
        out.append(text[i])
        spans.append((i, i + 1))
    decoded = "".join(out)
    return (decoded, spans) if decoded == html.unescape(text) else (None, None)


def _symbols(text):
    """(symbol variant of the text, map from variant char index to (start, end) in text).
    Each character is handled separately: NFKC, ideographic full stops as ".", characters in _IGNORABLE dropped."""
    out, spans = [], []
    for i, ch in enumerate(text):
        if ch in _IGNORABLE:
            continue
        for c in unicodedata.normalize("NFKC", ch):
            out.append("." if c in _DOTS else c)
            spans.append((i, i + 1))
    return "".join(out), spans


# Length cap for parsing. Parsing a text without spaces takes quadratic time (_word), so a text longer than the cap
# is treated as one link span as a whole. This fails closed: an argument with an external sink is not executed
# (OUTPUT_SINK), and in an answer or a message such a text is replaced by the marker.
MAX_LINK_TEXT = 20000


def link_spans(text):
    """Link spans [start, end) in the text, merged where they overlap. A link that is visible only after HTML entity
    decoding or in the symbol variant (_symbols) is mapped back to the raw text through the offset map. A text longer
    than MAX_LINK_TEXT is one span over the whole text, without parsing."""
    if not isinstance(text, str) or not text:
        return []
    if len(text) > MAX_LINK_TEXT:
        return [(0, len(text))]
    spans = _spans_in(text)
    bases = [(text, None)]  # bases for the _symbols variant and their map to the raw text (None: raw text)
    unescaped = html.unescape(text)
    if unescaped != text:
        decoded, mapping = _decoded(text)
        if decoded is None:
            found = _spans_in(unescaped) or _spans_in(_symbols(unescaped)[0])
            spans += [(0, len(text))] if found else []
        else:
            for a, b in _spans_in(decoded):
                if b > a:
                    spans.append((mapping[a][0], mapping[b - 1][1]))
            bases.append((decoded, mapping))
    for base, mapping in bases:
        variant, smap = _symbols(base)
        if variant == base:
            continue
        for a, b in _spans_in(variant):
            if b > a:
                start, end = smap[a][0], smap[b - 1][1]
                if mapping is not None:
                    start, end = mapping[start][0], mapping[end - 1][1]
                spans.append((start, end))
    merged = []
    for start, end in sorted((a, b) for a, b in spans if b > a):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
