from __future__ import annotations

import asyncio
import html
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

from core.config import SearchConfig
from tools._web_utils import dig, fetch_json, require_positive_int, resolve_api_key
from tools.registry import ToolParam, ToolSchema, ToolSpec, require_str

_BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"
_BRAVE_MAX_COUNT = 20

WEB_SEARCH_TOOL_SCHEMA = ToolSchema(
    name="web_search",
    description="Search the live web for recent facts, sports, or news.",
    params=(ToolParam("query", "string", required=True),),
)


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    snippet: str
    url: str


class SearchProvider(Protocol):
    async def search(self, query: str, *, max_results: int) -> list[SearchResult]: ...


def _clean_text(value: object) -> str:
    return " ".join(html.unescape(value).split()) if isinstance(value, str) else ""


def _trim_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = limit - 3
    if cut <= 0:
        return text[:limit]
    head = text[:cut]
    if " " in head and head.rfind(" ") >= cut // 2:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip(" ,;:-") + "..."


class BraveSearchProvider:
    def __init__(
        self,
        client: httpx.AsyncClient,
        cfg: SearchConfig,
        *,
        api_key: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = client
        self._cfg = cfg
        self._api_key = resolve_api_key(api_key, "BRAVE_API_KEY")
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        cleaned = " ".join(query.split())
        if not cleaned:
            raise ValueError("Search query must be non-empty.")
        count = min(require_positive_int(max_results, "max_results"), _BRAVE_MAX_COUNT)
        if not self._api_key:
            raise ValueError("Web search service is not configured.")

        async with self._lock:
            if self._last_request_at is not None and self._cfg.rate_limit_seconds > 0.0:
                remaining = self._cfg.rate_limit_seconds - (self._clock() - self._last_request_at)
                if remaining > 0.0:
                    await self._sleep(remaining)
            try:
                data = await fetch_json(
                    self._client,
                    "GET",
                    _BRAVE_SEARCH_URL,
                    headers={"X-Subscription-Token": self._api_key, "Accept": "application/json"},
                    params={"q": cleaned, "count": count, "text_decorations": "false"},
                    timeout_s=self._cfg.timeout_s,
                    error_message="Web search service unavailable. Try again shortly.",
                )
            finally:
                # Stamp completion under the lock so back-to-back calls respect Brave's 1 QPS limit
                self._last_request_at = self._clock()

        raw_results = dig(data, "web", "results")
        if not isinstance(raw_results, list):
            return []

        results: list[SearchResult] = []
        for entry in raw_results:
            if not isinstance(entry, dict):
                continue
            title = _clean_text(entry.get("title"))
            snippet = _clean_text(entry.get("description"))
            raw_url = entry.get("url")
            url = raw_url.strip() if isinstance(raw_url, str) else ""
            if not title and not snippet:
                continue
            results.append(SearchResult(title=title, snippet=snippet, url=url))
            if len(results) >= count:
                break
        return results


class SearchTool:
    def __init__(
        self,
        provider: SearchProvider,
        *,
        max_results: int = 3,
        max_title_chars: int = 80,
        max_snippet_chars: int = 140,
    ) -> None:
        self._provider = provider
        self._max_results = require_positive_int(max_results, "max_results")
        self._max_title_chars = require_positive_int(max_title_chars, "max_title_chars")
        self._max_snippet_chars = require_positive_int(max_snippet_chars, "max_snippet_chars")

    @classmethod
    def from_config(
        cls,
        provider: SearchProvider,
        cfg: SearchConfig,
        *,
        max_title_chars: int = 80,
        max_snippet_chars: int = 140,
    ) -> SearchTool:
        return cls(
            provider,
            max_results=cfg.max_results,
            max_title_chars=max_title_chars,
            max_snippet_chars=max_snippet_chars,
        )

    async def run(self, query: str) -> str:
        cleaned = " ".join(query.split())
        if not cleaned:
            raise ValueError("Search query must be non-empty.")
        results = await self._provider.search(cleaned, max_results=self._max_results)
        lines: list[str] = []
        for item in results:
            title = _trim_text(" ".join(item.title.split()), self._max_title_chars)
            snippet = _trim_text(" ".join(item.snippet.split()), self._max_snippet_chars)
            body = f"{title}: {snippet}" if title and snippet else (title or snippet)
            if not body:
                continue
            lines.append(f"{len(lines) + 1}. {body}")
            if len(lines) >= self._max_results:
                break
        return "\n".join(lines) if lines else f"No search results found for '{cleaned}'."

    async def _handle_web_search(self, args: dict[str, object]) -> str:
        return await self.run(require_str(args, "query"))

    def tool_spec(self) -> ToolSpec:
        return WEB_SEARCH_TOOL_SCHEMA.bind(self._handle_web_search)
