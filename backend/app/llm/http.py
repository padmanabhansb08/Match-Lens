"""Shared HTTP helpers: URL safety and mapping HTTP/transport failures to typed errors."""
import ipaddress
from urllib.parse import urlsplit

import httpx

from app.llm.errors import (
    ProviderAuthError,
    ProviderBadRequest,
    ProviderBadResponse,
    ProviderRateLimited,
    ProviderTimeout,
    ProviderUnavailable,
)

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def validate_base_url(url: str, allow_http_local: bool = True) -> str:
    """Configured base URLs: https required except for loopback (local model servers); no embedded
    credentials; no link-local / cloud-metadata addresses."""
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError("base URL must be http(s) with a host")
    if p.username or p.password:
        raise ValueError("base URL must not contain credentials")
    host = p.hostname.lower()
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ValueError("link-local / metadata addresses are not allowed")
    except ValueError as e:
        if "not allowed" in str(e):
            raise
    if p.scheme == "http" and not (allow_http_local and host in LOCAL_HOSTS):
        raise ValueError("plain http is only allowed for localhost")
    return url.rstrip("/")


def retry_after_seconds(resp: httpx.Response) -> float | None:
    v = resp.headers.get("retry-after")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def check_status(resp: httpx.Response) -> None:
    s = resp.status_code
    if s < 400:
        return
    if s == 429:
        raise ProviderRateLimited(retry_after=retry_after_seconds(resp))
    if s in (401, 403):
        raise ProviderAuthError(f"provider rejected credentials (HTTP {s})")
    if s in (408, 409, 425) or s >= 500:
        raise ProviderUnavailable(f"provider error (HTTP {s})")
    raise ProviderBadRequest(f"provider rejected the request (HTTP {s})")


def post_json(client: httpx.Client, url: str, headers: dict[str, str], payload: dict, timeout_s: float) -> dict:
    try:
        resp = client.post(url, headers=headers, json=payload, timeout=timeout_s)
    except httpx.TimeoutException as e:
        raise ProviderTimeout(f"timed out after {timeout_s}s") from e
    except httpx.TransportError as e:
        raise ProviderUnavailable(f"cannot reach provider ({type(e).__name__})") from e
    check_status(resp)
    try:
        data = resp.json()
    except ValueError as e:
        raise ProviderBadResponse("response was not JSON") from e
    if not isinstance(data, dict):
        raise ProviderBadResponse("response envelope was not an object")
    return data
