"""Text, company, location and URL normalisation. Original text is always kept elsewhere."""
import hashlib
import html
import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TAG = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)
_BLOCK = re.compile(r"</?(p|div|br|li|ul|ol|h[1-6]|tr)[^>]*>", re.I)
_LEGAL = re.compile(r"\b(inc|ltd|llc|llp|corp|corporation|limited|pvt|private|co|gmbh)\b\.?", re.I)
_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "gh_src"}

LOCATIONS = {
    "bengaluru": ("Bengaluru", "IN"), "bangalore": ("Bengaluru", "IN"),
    "hyderabad": ("Hyderabad", "IN"), "pune": ("Pune", "IN"), "chennai": ("Chennai", "IN"),
    "mumbai": ("Mumbai", "IN"), "delhi": ("Delhi", "IN"), "gurugram": ("Gurugram", "IN"),
    "san francisco": ("San Francisco", "US"), "new york": ("New York", "US"),
    "seattle": ("Seattle", "US"), "london": ("London", "GB"), "berlin": ("Berlin", "DE"),
    "toronto": ("Toronto", "CA"),
}
COUNTRY_WORDS = {"india": "IN", "united states": "US", "usa": "US", "us": "US",
                 "united kingdom": "GB", "uk": "GB", "germany": "DE", "canada": "CA"}


def clean_text(raw: str) -> str:
    """HTML -> text, NFKC, collapse whitespace but keep paragraph/line breaks."""
    s = _BLOCK.sub("\n", raw)
    s = _TAG.sub(" ", s)
    s = unicodedata.normalize("NFKC", html.unescape(s))
    s = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r" ?\n ?", "\n", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


def normalize_company(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).lower()
    s = _LEGAL.sub(" ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def normalize_location(raw: str | None) -> tuple[str | None, str | None]:
    """Return (display location, ISO country). Unknown parts stay None, never guessed."""
    if not raw or not raw.strip():
        return None, None
    low = raw.lower()
    for key, (city, cc) in LOCATIONS.items():
        if re.search(rf"\b{key}\b", low):
            return city, cc
    for word, cc in COUNTRY_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            return raw.strip(), cc
    return raw.strip(), None


def canonical_url(url: str | None) -> str | None:
    if not url or not url.strip():
        return None
    p = urlsplit(url.strip())
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    q = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if k not in _TRACKING))
    return urlunsplit((p.scheme, p.netloc.lower().removeprefix("www."),
                       p.path.rstrip("/"), q, ""))


def content_hash(company: str, title: str, location: str | None, description: str) -> str:
    body = re.sub(r"\s+", " ", description.lower()).strip()
    key = "|".join([normalize_company(company), title.lower().strip(),
                    (location or "").lower().strip(), body])
    return hashlib.sha256(key.encode()).hexdigest()
