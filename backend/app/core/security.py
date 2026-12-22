"""Password hashing (argon2id via argon2-cffi) and opaque session tokens."""
import hashlib
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

_ph = PasswordHasher()   # library defaults (argon2id)
# A fixed valid hash used to equalise timing when the email does not exist.
_DUMMY = _ph.hash("not-a-real-password-" + secrets.token_hex(8))


def hash_password(pw: str) -> str:
    return _ph.hash(pw)


def verify_password(stored: str | None, pw: str) -> bool:
    try:
        return _ph.verify(stored or _DUMMY, pw) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(stored: str) -> bool:
    return _ph.check_needs_rehash(stored)


def new_token() -> tuple[str, str]:
    """(raw token for the client, sha256 hex to store)."""
    raw = secrets.token_urlsafe(32)
    return raw, token_hash(raw)


def token_hash(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()
