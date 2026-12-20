"""Rule-based requirement extraction. Every value carries the sentence it came from.

Conservative by design: if nothing in the text supports a field it is simply absent
(unknown), never defaulted. LLM-based extraction can later be added behind the same
ExtractedField shape with method="llm".
"""
import re
from dataclasses import dataclass
from decimal import Decimal

SKILLS: dict[str, tuple[str, ...]] = {
    "python": ("python",), "fastapi": ("fastapi",), "django": ("django",),
    "sql": ("sql",), "postgresql": ("postgresql", "postgres"), "docker": ("docker",),
    "kubernetes": ("kubernetes", "k8s"), "react": ("react", "react.js", "reactjs"),
    "typescript": ("typescript",), "javascript": ("javascript",), "next.js": ("next.js", "nextjs"),
    "pytorch": ("pytorch",), "tensorflow": ("tensorflow",), "llm": ("llm", "llms", "large language model"),
    "rag": ("rag", "retrieval-augmented"), "nlp": ("nlp", "natural language processing"),
    "machine learning": ("machine learning", "ml"), "pandas": ("pandas",),
    "kotlin": ("kotlin",), "swift": ("swift",), "flutter": ("flutter",), "java": ("java",),
    "go": ("golang",), "aws": ("aws",), "git": ("git",), "redis": ("redis",),
    "tool calling": ("tool calling", "function calling"), "vector database": ("vector database", "pgvector"),
}
PREF_HEADER = re.compile(r"nice to have|preferred|bonus|good to have|a plus", re.I)
REQ_HEADER = re.compile(r"requirements?|qualifications?|what you.ll need|must have|you have", re.I)
OTHER_HEADER = re.compile(r"responsibilit|about|what you.ll do|benefits|perks|stipend|compensation", re.I)
COUNTRIES = {"united states": "US", "usa": "US", "u.s.": "US", "india": "IN",
             "united kingdom": "GB", "germany": "DE", "canada": "CA"}
CURRENCY = {"₹": "INR", "inr": "INR", "rs": "INR", "$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR"}


@dataclass(frozen=True)
class ExtractedField:
    value: object
    evidence: str
    confidence: float
    method: str = "rule"
    verified: bool = False


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def grad_years(text: str) -> ExtractedField | None:
    for s in _sentences(text):
        if not re.search(r"graduat|batch|class of|pass(?:ing)?[- ]out", s, re.I):
            continue
        years = [int(y) for y in re.findall(r"\b(20\d\d)\b", s)]
        if not years:
            continue
        if re.search(r"\b20\d\d\s*(?:to|-|–|through)\s*20\d\d\b", s, re.I) and len(years) == 2:
            lo, hi = sorted(years)
            years = list(range(lo, hi + 1))
        return ExtractedField(sorted(set(years)), s, 0.9)
    return None


def remote_policy(text: str) -> ExtractedField | None:
    t = text.lower()
    hits: dict[str, str] = {}
    for s in _sentences(text):
        sl = s.lower()
        if re.search(r"remote", sl) and re.search(r"exception|rare|case[- ]by[- ]case", sl):
            hits.setdefault("remote_exceptional", s)
        elif "hybrid" in sl:
            hits.setdefault("hybrid", s)
        elif re.search(r"on-?site|in[- ]office|work from (the )?office", sl):
            hits.setdefault("onsite", s)
        elif re.search(r"fully remote|100% remote|remote[- ]first|work from anywhere|\bremote\b", sl):
            hits.setdefault("remote", s)
    if not hits:
        return None
    if len(hits) > 1:  # contradictory statements: keep evidence for all, low confidence
        pol = "remote_exceptional" if "remote_exceptional" in hits else next(iter(hits))
        return ExtractedField(pol, " || ".join(hits.values()), 0.4)
    ((pol, ev),) = hits.items()
    return ExtractedField(pol, ev, 0.85) if t else None


def min_experience(text: str) -> ExtractedField | None:
    for s in _sentences(text):
        m = re.search(r"(\d+)\s*\+?\s*(?:or more\s*)?years?(?: of)?\s+(?:\w+\s+){0,2}experience", s, re.I)
        if m:
            return ExtractedField(float(m.group(1)), s, 0.85)
        if re.search(r"no (prior |previous )?(work )?experience (is )?(required|needed)", s, re.I):
            return ExtractedField(0.0, s, 0.85)
    return None


def eligible_countries(text: str) -> ExtractedField | None:
    for s in _sentences(text):
        if not re.search(r"\bonly\b|must (be|reside|live)|authori[sz]ed to work|restricted to|limited to", s, re.I):
            continue
        found = sorted({cc for name, cc in COUNTRIES.items()
                        if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", s, re.I)})
        if found:
            return ExtractedField(found, s, 0.8)
    return None


def duration_months(text: str) -> ExtractedField | None:
    for s in _sentences(text):
        m = re.search(r"(\d+)[- ]month", s, re.I)
        if m:
            return ExtractedField(int(m.group(1)), s, 0.85)
    return None


def degrees(text: str) -> ExtractedField | None:
    for s in _sentences(text):
        if re.search(r"pursuing|enrolled|currently|degree", s, re.I):
            found = [d for d, pat in (("B.E./B.Tech", r"b\.?e\b|b\.?tech"), ("M.Tech", r"m\.?tech"),
                                      ("Computer Science", r"computer science|cse")) if re.search(pat, s, re.I)]
            if found and re.search(r"required|must|only", s, re.I):
                return ExtractedField(found, s, 0.6)
    return None


def fixed_compensation(text: str) -> ExtractedField | None:
    """Only a fixed figure counts. 'up to', 'upto', 'performance' ranges are not guaranteed pay."""
    pat = re.compile(r"(₹|\$|€|inr|usd|eur|rs\.?)\s?([\d,]+(?:\.\d+)?)\s*(?:/|per|a)\s*(month|year|hour|week)", re.I)
    for s in _sentences(text):
        m = pat.search(s)
        if not m:
            continue
        before = s[: m.start()].lower()
        if re.search(r"up\s?to|upto|maximum|max\b|range|between|performance|incentive|commission", before[-40:]):
            continue
        if re.search(r"-|–|to\s+[₹$€]", s[m.end(): m.end() + 12]):
            continue
        amt = Decimal(m.group(2).replace(",", ""))
        return ExtractedField({"amount": amt, "currency": CURRENCY[m.group(1).lower().rstrip(".")],
                               "period": m.group(3).lower()}, s, 0.8)
    return None


def employment_type(text: str, title: str) -> ExtractedField | None:
    if re.search(r"intern", title, re.I):
        return ExtractedField("internship", title, 0.95)
    if re.search(r"full[- ]time", text, re.I):
        return ExtractedField("full_time", re.search(r".*full[- ]time.*", text, re.I).group(0), 0.7)
    return None


def _header_mode(line: str) -> tuple[bool, str | None, str]:
    """Return (is_header, mode, remainder). A header is a short line, optionally 'Header: rest'."""
    head, sep, rest = line.partition(":")
    if sep and len(head) < 40:
        label, remainder = head, rest.strip()
    elif len(line) < 40 and not line.endswith("."):
        label, remainder = line, ""
    else:
        return False, None, line
    if PREF_HEADER.search(label):
        return True, "preferred", remainder
    if REQ_HEADER.search(label):
        return True, "required", remainder
    if OTHER_HEADER.search(label):
        return True, None, remainder
    return False, None, line


def skills(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return (required, preferred) as skill -> evidence line. Only skills inside an explicit
    requirements / preferred section count; skills merely mentioned elsewhere are ignored here."""
    required: dict[str, str] = {}
    preferred: dict[str, str] = {}
    mode: str | None = None
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        is_header, new_mode, rest = _header_mode(line)
        if is_header:
            mode = new_mode
            line = rest
            if not line:
                continue
        if mode is None:
            continue
        low = line.lower()
        for canon, aliases in SKILLS.items():
            if any(re.search(rf"(?<![\w.+#]){re.escape(a)}(?![\w+#])", low) for a in aliases):
                target = required if mode == "required" else preferred
                target.setdefault(canon, raw.strip())
    for k in required:  # a skill listed as required is not also "preferred"
        preferred.pop(k, None)
    return required, preferred
