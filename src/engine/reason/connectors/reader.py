"""Read the body of a chosen news article, so the review sees more than a headline.

Opt-in (`sources.news.read_articles`). Only the few articles kept after triage are read,
once each. Only public web addresses are fetched (no local or private network hosts, also
after redirects), pages are size-capped, and only paragraph text is kept. Google News
links are wrappers that need a script to resolve, so they are not read; a provider that
returns publisher links (Brave, GDELT) gives the reader something to work with.

Reading a publisher's page is subject to that publisher's terms; company deployments
should use a licensed news source.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from html import unescape
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from engine.reason.connectors.http import USER_AGENT
from engine.reason.schemas import Article

MAX_BYTES = 2 * 1024 * 1024
MAX_CHARS = 1500
MIN_PARAGRAPH = 60
SKIP_HOSTS = {"news.google.com"}

PageReader = Callable[[str, float], str | None]


def _public(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return False
    if parts.hostname.lower() in SKIP_HOSTS:
        return False
    try:
        infos = socket.getaddrinfo(parts.hostname, parts.port or None, proto=socket.IPPROTO_TCP)
    except (socket.gaierror, UnicodeError):
        return False
    try:
        return bool(infos) and all(ipaddress.ip_address(info[4][0]).is_global for info in infos)
    except ValueError:
        return False


class _SafeRedirect(HTTPRedirectHandler):
    max_redirections = 3

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _public(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_page(url: str, timeout: float) -> str | None:
    """The page's HTML, or None when it cannot or should not be read."""
    if not _public(url):
        return None
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
    try:
        with build_opener(_SafeRedirect()).open(request, timeout=timeout) as response:
            if "html" not in (response.headers.get("Content-Type") or "html"):
                return None
            body = response.read(MAX_BYTES + 1)
    except (HTTPError, URLError, TimeoutError, OSError, ValueError):
        return None
    if len(body) > MAX_BYTES:
        body = body[:MAX_BYTES]
    return body.decode("utf-8", errors="replace")


def extract_text(html: str) -> str:
    """Paragraph text of an article page (no menus, scripts or footers), capped."""
    body = re.sub(
        r"<(script|style|noscript|header|footer|nav|aside|form|figure)\b.*?</\1>",
        " ",
        html,
        flags=re.S | re.I,
    )
    paragraphs = []
    for raw in re.findall(r"<p\b[^>]*>(.*?)</p>", body, flags=re.S | re.I):
        text = " ".join(unescape(re.sub(r"<[^>]+>", " ", raw)).split())
        if len(text) >= MIN_PARAGRAPH:
            paragraphs.append(text)
    text = " ".join(paragraphs)
    if not text:
        meta = re.search(
            r'<meta[^>]+(?:property|name)=["\'](?:og:)?description["\'][^>]*content=["\']([^"\']+)',
            html,
            flags=re.I,
        )
        text = " ".join(unescape(meta.group(1)).split()) if meta else ""
    return text[:MAX_CHARS]


def read_articles(
    by_driver: dict[str, list[Article]],
    reader: PageReader,
    limit: int,
    timeout: float,
) -> tuple[dict[str, list[Article]], int]:
    """Try up to `limit` pages (in driver order). Returns (articles, pages read)."""
    done = tried = 0
    out: dict[str, list[Article]] = {}
    for driver_id, articles in by_driver.items():
        kept = []
        for article in articles:
            if tried < limit and not article.text and not article.url.startswith("file:"):
                tried += 1
                html = reader(article.url, timeout)
                text = extract_text(html) if html else ""
                if text:
                    article = article.model_copy(update={"text": text})
                    done += 1
            kept.append(article)
        out[driver_id] = kept
    return out, done


__all__ = ["extract_text", "read_articles", "read_page"]
