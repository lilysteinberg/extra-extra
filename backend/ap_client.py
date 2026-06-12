"""
ap_client.py — GNews API client (replaces the former AP Media API client).

Encapsulates all GNews API communication. Reads GNEWS_API_KEY from the
environment (via python-dotenv) and injects it as the ``token`` query
parameter on every request.

GNews API docs: https://gnews.io/docs/v4

Constants:
    GNEWS_BASE_URL       — Base URL for the GNews API.
    CATEGORY_KEYWORD_MAP — Maps the five preference categories to GNews
                           topic/q values used when filtering the feed.

Classes:
    APClient — Renamed to GNewsClient internally but kept as APClient for
               drop-in compatibility with the rest of the pipeline.
               Provides get_top_feed() and get_category_feed().

Data shape returned by feed methods:
    ArticleObject dict — see _normalize_item() for field details.
"""

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load environment variables from .env (no-op if already loaded or missing).
# Build the path relative to this file so it works regardless of cwd.
# ---------------------------------------------------------------------------
import pathlib as _pathlib
from dotenv import load_dotenv as _load_dotenv
_load_dotenv(_pathlib.Path(__file__).parent.parent / ".env")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GNEWS_BASE_URL: str = "https://gnews.io/api/v4"

# GNews top-headlines endpoint path.
_TOP_HEADLINES_PATH: str = "/top-headlines"

# GNews search endpoint path (used for category-filtered queries).
_SEARCH_PATH: str = "/search"

# Maps the five user-facing preference category names to GNews topic slugs.
# GNews supports: breaking-news, world, nation, business, technology,
# entertainment, sports, science, health.
CATEGORY_KEYWORD_MAP: dict[str, str] = {
    "Sports": "sports",
    "Art": "entertainment",
    "Technology": "technology",
    "Health": "health",
    "Travel": "nation",  # closest available GNews topic; used as a fallback
}


# ---------------------------------------------------------------------------
# Shared exception — kept as APIError for pipeline compatibility.
# ---------------------------------------------------------------------------

class APIError(Exception):
    """Raised when a GNews or NYT API call returns an HTTP error status.

    Attributes:
        source      — "GNews" or "NYT"
        status_code — HTTP status code returned by the API
        message     — Human-readable description of the error
    """

    def __init__(self, source: str, status_code: int, message: str = "") -> None:
        self.source = source
        self.status_code = status_code
        self.message = message or f"{source} API returned HTTP {status_code}"
        super().__init__(self.message)


# ---------------------------------------------------------------------------
# Retry policy constants (same as nyt_client.py)
# ---------------------------------------------------------------------------

_MAX_RETRIES: int = 3
_BACKOFF_BASE: float = 1.0        # seconds
_BACKOFF_MULTIPLIER: float = 2.0  # exponential
_BACKOFF_MAX: float = 16.0        # seconds cap


# ---------------------------------------------------------------------------
# APClient (wraps GNews — kept as APClient for pipeline compatibility)
# ---------------------------------------------------------------------------

class APClient:
    """Client for the GNews API.

    Reads GNEWS_API_KEY from the environment and injects it as the ``token``
    query parameter on every outgoing request.

    Methods:
        get_top_feed()              — Fetch the general-interest GNews top headlines.
        get_category_feed(category) — Fetch headlines filtered by a preference
                                      category topic.

    Both methods return a list of ArticleObject dicts normalized from the raw
    GNews article objects.

    Retry policy (same as nyt_client.py):
        - HTTP 4xx (except 429): raise APIError immediately, no retry.
        - HTTP 429 or 5xx: retry up to _MAX_RETRIES times with exponential
          backoff (base=1s, multiplier=2, cap=16s) before raising APIError.
    """

    def __init__(self) -> None:
        api_key = os.environ.get("GNEWS_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GNEWS_API_KEY is not set. "
                "Add it to your .env file or export it as an environment variable."
            )

        self._api_key = api_key
        self._session = requests.Session()
        self.base_url = GNEWS_BASE_URL
        self.category_keyword_map = CATEGORY_KEYWORD_MAP

    # -----------------------------------------------------------------------
    # Public feed methods
    # -----------------------------------------------------------------------

    def get_top_feed(self) -> list[dict]:
        """Fetch the general-interest GNews top headlines.

        Calls GET /top-headlines with lang=en and max=10.

        Returns:
            A list of ArticleObject dicts with source="GNews".

        Raises:
            APIError: If the GNews API returns an HTTP 4xx or 5xx status after
                      exhausting retries (or immediately for non-429 4xx).
        """
        url = self.base_url + _TOP_HEADLINES_PATH
        params = {"lang": "en", "max": 10, "token": self._api_key}
        response = self._request_with_retry(url, params=params)
        return self._parse_response(response.json(), category=None)

    def get_search_feed(self, query: str) -> list[dict]:
        """Search GNews for articles matching a free-form query string.

        Calls GET /search with q=query, lang=en, max=10.

        Args:
            query: Natural-language search string (e.g. "AI startups United States").

        Returns:
            A list of ArticleObject dicts with source="GNews".
        """
        if not query or not query.strip():
            return []
        url = self.base_url + _SEARCH_PATH
        params = {"q": query.strip()[:200], "lang": "en", "max": 10, "token": self._api_key}
        try:
            response = self._request_with_retry(url, params=params)
            return self._parse_response(response.json(), category=None)
        except APIError:
            return []

    def get_category_feed(self, category: str) -> list[dict]:
        """Fetch GNews headlines filtered by a preference category topic.

        Looks up *category* in CATEGORY_KEYWORD_MAP to obtain the GNews topic
        slug, then calls GET /top-headlines?topic={topic}.

        Args:
            category: One of the five preference category names
                      ("Sports", "Art", "Technology", "Health", "Travel").

        Returns:
            A list of ArticleObject dicts with source="GNews" and
            category set to the supplied *category* string.

        Raises:
            ValueError: If *category* is not in CATEGORY_KEYWORD_MAP.
            APIError:   If the GNews API returns an HTTP 4xx or 5xx status after
                        exhausting retries (or immediately for non-429 4xx).
        """
        topic = self.category_keyword_map.get(category)
        if topic is None:
            raise ValueError(
                f"Unknown category {category!r}. "
                f"Valid categories: {list(self.category_keyword_map)}"
            )

        url = self.base_url + _TOP_HEADLINES_PATH
        params = {"topic": topic, "lang": "en", "max": 10, "token": self._api_key}
        response = self._request_with_retry(url, params=params)
        return self._parse_response(response.json(), category=category)

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _request_with_retry(
        self,
        url: str,
        params: dict | None = None,
    ) -> requests.Response:
        """Perform a GET request with exponential backoff retry.

        Retry policy:
            - HTTP 4xx (except 429): raise APIError immediately.
            - HTTP 429 or 5xx: retry up to _MAX_RETRIES times with delays of
              1s, 2s, 4s, … capped at _BACKOFF_MAX seconds.
            - After exhausting retries, raise APIError with the last status.

        Args:
            url:    The full URL to GET.
            params: Query parameters dict (must include the token key).

        Returns:
            The successful ``requests.Response`` object.

        Raises:
            APIError: On unrecoverable HTTP error.
        """
        delay = _BACKOFF_BASE
        last_response: requests.Response | None = None

        for attempt in range(_MAX_RETRIES + 1):
            response = self._session.get(url, params=params)

            if response.status_code < 400:
                return response

            # 4xx that is NOT 429: fail immediately, no retry.
            if 400 <= response.status_code < 500 and response.status_code != 429:
                raise APIError(
                    source="GNews",
                    status_code=response.status_code,
                    message=f"GNews API returned HTTP {response.status_code} for {response.url}",
                )

            # 429 or 5xx: record and maybe retry.
            last_response = response
            if attempt < _MAX_RETRIES:
                time.sleep(delay)
                delay = min(delay * _BACKOFF_MULTIPLIER, _BACKOFF_MAX)

        # Exhausted all retries.
        raise APIError(
            source="GNews",
            status_code=last_response.status_code,  # type: ignore[union-attr]
            message=(
                f"GNews API returned HTTP {last_response.status_code} "  # type: ignore[union-attr]
                f"for {last_response.url} after {_MAX_RETRIES} retries"  # type: ignore[union-attr]
            ),
        )

    def _parse_response(
        self, data: dict[str, Any], category: str | None
    ) -> list[dict]:
        """Extract and normalize articles from a raw GNews API response.

        GNews returns articles under the top-level ``"articles"`` key.

        Args:
            data:     Parsed JSON response body from the GNews endpoint.
            category: The preference category name to embed in each
                      ArticleObject, or None for the general top feed.

        Returns:
            A list of normalized ArticleObject dicts.
        """
        articles: list[Any] = data.get("articles") or []
        return [self._normalize_item(item, category) for item in articles]

    def _normalize_item(
        self, item: dict[str, Any], category: str | None
    ) -> dict:
        """Normalize a single GNews article object to an ArticleObject dict.

        GNews article fields used:
            title       → headline
            description → abstract
            url         → source_url
            image       → image_url (may be None)
            publishedAt → published_date (ISO-8601 string)
            source.name → used as author fallback (GNews has no byline field)

        ArticleObject output fields:
            headline, abstract, author, published_date,
            source_url, image_url, source="GNews", category

        Args:
            item:     A single GNews article dict.
            category: The preference category name, or None.

        Returns:
            A normalized ArticleObject dict.
        """
        headline: str = item.get("title") or ""
        abstract: str = item.get("description") or ""
        source_url: str = item.get("url") or ""
        image_url: str | None = item.get("image") or None
        published_date: str = item.get("publishedAt") or ""

        # GNews has no author field; use the source name as a stand-in.
        source_info = item.get("source") or {}
        author: str | None = source_info.get("name") or None

        return {
            "headline": headline,
            "abstract": abstract,
            "author": author,
            "published_date": published_date,
            "source_url": source_url,
            "image_url": image_url,
            "source": "GNews",
            "category": category,
        }
