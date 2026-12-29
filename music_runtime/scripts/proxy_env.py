"""Proxy routing shared by the service and the standalone asset downloader."""

from __future__ import annotations

import ipaddress
import os
import urllib.request
from urllib.parse import urlsplit


def download_environment() -> dict[str, str]:
    """Keep operator proxies and exceptions without changing the parent environment."""
    env = dict(os.environ)
    for key in ("NODE_OPTIONS", "NODE_PATH"):
        env.pop(key, None)
    # Adding NO_PROXY alone masks urllib's Windows system proxy lookup.
    keys = {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
    if not any(value for key, value in env.items() if key.lower() in keys):
        return env
    # uv and npm do not consistently resolve ALL_PROXY themselves.
    fallback = env.get("all_proxy") or env.get("ALL_PROXY")
    if fallback:
        for key in ("HTTP_PROXY", "HTTPS_PROXY"):
            if not (env.get(key.lower()) or env.get(key)):
                env[key] = fallback
    entries = dict.fromkeys(
        item.strip() for key in ("no_proxy", "NO_PROXY")
        for item in env.get(key, "").split(",") if item.strip()
    )
    for host in ("localhost", "127.0.0.1", "::1", "[::1]"):
        entries[host] = None
    env["NO_PROXY"] = "*" if "*" in entries else ",".join(entries)
    if os.name != "nt":
        env["no_proxy"] = env["NO_PROXY"]
    return env


def _loopback(host: str) -> bool:
    if host.rstrip(".").lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _proxies() -> dict[str, str]:
    proxies = urllib.request.getproxies()
    # urllib does not apply ALL_PROXY to http(s) on its own.
    if proxies.get("all"):
        for scheme in ("http", "https"):
            proxies.setdefault(scheme, proxies["all"])
    return proxies


def proxy_for_url(url: str) -> str | None:
    """Resolve a proxy for aiohttp without enabling ambient netrc credentials."""
    parts = urlsplit(url)
    if _loopback(parts.hostname or "") or urllib.request.proxy_bypass(parts.netloc):
        return None
    return _proxies().get(parts.scheme)


class DownloadProxyHandler(urllib.request.ProxyHandler):
    def __init__(self):
        super().__init__(_proxies())

    def proxy_open(self, req, proxy, type_):
        if _loopback(urlsplit(req.full_url).hostname or ""):
            return None
        return super().proxy_open(req, proxy, type_)
