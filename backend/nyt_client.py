"""
NYT API client for the Extra! Extra! news dashboard.

Provides the APIError exception class, the NYTClient base class, and the
category-to-section mapping used by the Preference_Agent.

Endpoint methods (get_top_stories, get_most_popular, get_section_stories)
are implemented in task 4.2.
"""

import os
import time
from typing import Any

import requests
import pathlib as _pathlib
from dotenv import load_dotenv, find_dotenv

# Build the path relative to this file so it works regardless of cwd.
load_dotenv(_pathlib.Path(__file__).parent.parent / ".env")

# Base URL for all NYT API requests
NYT_BASE_URL = "https://api.nytimes.com"

# Maps user-facing preference category names to NYT section slugs.
# Used by the Preference_Agent to build filtered section queries.
CATEGORY_SECTION_MAP: dict[str, str] = {
    "Sports": "sports",
    "Art": "arts",
    "Technology": "technology",
    "Health": "health",
    "Travel": "travel",
}


class APIError(Exception):
    """
    Raised when the NYT or AP API returns an HTTP error response.

    Attributes:
        source      -- which API failed: "NYT" or "GNews"
        status_code -- the HTTP status code returned by the API
        message     -- human-readable description of the error
    """

    def __init__(self, source: str, status_code: int, message: str) -> None:
        if source not in ("NYT", "GNews"):
            raise ValueError(f"source must be 'NYT' or 'GNews', got {source!r}")
        self.source = source
        self.status_code = status_code
        self.message = message
        super().__init__(f"[{source}] HTTP {status_code}: {message}")


class NYTClient:
    """
    Base client for the New York Times API.

    Reads NYT_API_KEY from the environment (via python-dotenv) and injects
    it as the `api-key` query parameter on every outbound request.

    Endpoint methods are implemented in task 4.2.
    """

    def __init__(self) -> None:
        api_key = os.environ.get("NYT_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "NYT_API_KEY is not set. "
                "Add it to your .env file or export it as an environment variable."
            )
        self._api_key = api_key
        self._base_url = NYT_BASE_URL

    def _build_params(self, extra: dict | None = None) -> dict:
        """
        Return a query-parameter dict that always includes the API key.

        Args:
            extra: Optional additional query parameters to merge in.

        Returns:
            A dict suitable for passing as the `params` argument to requests.get().
        """
        params = {"api-key": self._api_key}
        if extra:
            params.update(extra)
        return params

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_image(multimedia: list[dict]) -> str | None:
        """Return the URL of the largest available image from a multimedia list.

        The NYT Top Stories API returns a ``multimedia`` array where each item
        has a ``format`` string and a ``url``.  We prefer the largest format
        (``Super Jumbo`` > ``jumbo`` > ``Large Thumbnail`` > anything else).
        Falls back to the first item's URL when no known format is found, and
        returns ``None`` when the list is empty.

        Args:
            multimedia: List of multimedia dicts from the NYT API response.

        Returns:
            A URL string, or ``None`` if no image is available.
        """
        if not multimedia:
            return None

        # Ordered preference: largest first
        format_priority = ["Super Jumbo", "jumbo", "Large Thumbnail", "mediumThreeByTwo440"]
        by_format: dict[str, str] = {
            item["format"]: item["url"]
            for item in multimedia
            if "format" in item and "url" in item
        }
        for fmt in format_priority:
            if fmt in by_format:
                return by_format[fmt]

        # Fall back to the first item with a URL
        for item in multimedia:
            if "url" in item:
                return item["url"]
        return None

    @staticmethod
    def _normalize_top_stories_item(item: dict) -> dict:
        """Normalize a single item from the Top Stories API into an ArticleObject.

        Args:
            item: A raw result dict from the NYT Top Stories ``results`` array.

        Returns:
            An ArticleObject dict with ``source="NYT"``.
        """
        multimedia: list[dict] = item.get("multimedia") or []
        image_url = NYTClient._pick_image(multimedia)

        # Author: byline field is "By First Last" — strip the "By " prefix.
        raw_byline: str = item.get("byline") or ""
        author: str | None = raw_byline.removeprefix("By ").strip() or None

        return {
            "headline": item.get("title") or "",
            "abstract": item.get("abstract") or "",
            "author": author,
            "published_date": item.get("published_date") or "",
            "source_url": item.get("url") or "",
            "image_url": image_url,
            "source": "NYT",
            "category": item.get("section") or None,
        }

    @staticmethod
    def _normalize_most_popular_item(item: dict) -> dict:
        """Normalize a single item from the Most Popular API into an ArticleObject.

        The Most Popular API uses slightly different field names than Top Stories:
        ``title`` → headline, ``abstract`` → abstract, ``byline`` → author,
        ``published_date`` → published_date, ``url`` → source_url,
        ``media`` array → image_url, ``section`` → category.

        Args:
            item: A raw result dict from the NYT Most Popular ``results`` array.

        Returns:
            An ArticleObject dict with ``source="NYT"``.
        """
        # Most Popular uses a ``media`` array; each media item has a
        # ``media-metadata`` list with ``url`` and ``format`` fields.
        image_url: str | None = None
        for media_item in item.get("media") or []:
            metadata_list: list[dict] = media_item.get("media-metadata") or []
            if metadata_list:
                # The last entry is typically the largest.
                image_url = metadata_list[-1].get("url")
                break

        raw_byline: str = item.get("byline") or ""
        author: str | None = raw_byline.removeprefix("By ").strip() or None

        return {
            "headline": item.get("title") or "",
            "abstract": item.get("abstract") or "",
            "author": author,
            "published_date": item.get("published_date") or "",
            "source_url": item.get("url") or "",
            "image_url": image_url,
            "source": "NYT",
            "category": item.get("section") or None,
        }

    # ------------------------------------------------------------------
    # Retry policy constants
    # ------------------------------------------------------------------

    _RETRY_MAX_ATTEMPTS: int = 3
    _RETRY_BASE_SECONDS: float = 1.0
    _RETRY_MULTIPLIER: int = 2
    _RETRY_MAX_SECONDS: float = 16.0

    def _request_with_retry(self, url: str, params: dict | None = None) -> requests.Response:
        """Perform a GET request with exponential backoff retry.

        Retry policy (Requirement 1.7):
        - Max 3 retries (4 total attempts).
        - Base delay: 1 second; multiplier: 2 (exponential); cap: 16 seconds.
        - HTTP 429 (Too Many Requests) and 5xx errors are retried.
        - HTTP 4xx errors other than 429 raise ``APIError`` immediately.

        Args:
            url:    The full URL to request.
            params: Optional extra query parameters (API key is added automatically).

        Returns:
            The successful ``requests.Response`` object.

        Raises:
            APIError: On a non-retryable 4xx error, or after all retries are
                      exhausted for a 429 / 5xx error.
        """
        attempt = 0
        delay = self._RETRY_BASE_SECONDS

        while True:
            response = requests.get(url, params=self._build_params(params), timeout=10)
            status = response.status_code

            if status < 400:
                # Success — return immediately.
                return response

            # Decide whether to retry.
            retryable = status == 429 or status >= 500

            if not retryable:
                # 4xx (except 429) — fail immediately, no retry.
                raise APIError(
                    source="NYT",
                    status_code=status,
                    message=response.text[:200],
                )

            # Retryable error (429 or 5xx).
            if attempt >= self._RETRY_MAX_ATTEMPTS:
                # Exhausted all retries.
                raise APIError(
                    source="NYT",
                    status_code=status,
                    message=response.text[:200],
                )

            # Sleep and then retry.
            time.sleep(delay)
            delay = min(delay * self._RETRY_MULTIPLIER, self._RETRY_MAX_SECONDS)
            attempt += 1

    def _get_json(self, url: str, params: dict | None = None) -> Any:
        """Perform a GET request with retry and return the parsed JSON body.

        Delegates to :meth:`_request_with_retry` so all three endpoint methods
        automatically benefit from the exponential backoff policy.

        Raises:
            APIError: If the response status code is 4xx or 5xx (after retries
                      for 429 / 5xx).
        """
        response = self._request_with_retry(url, params)
        return response.json()

    # ------------------------------------------------------------------
    # Public endpoint methods
    # ------------------------------------------------------------------

    def get_top_stories(self, section: str = "home") -> list[dict]:
        """Fetch recent top stories using Article Search API (24h window).

        Falls back to Article Search when Top Stories API returns 404,
        querying for articles published in the last 24 hours sorted by newest.

        Args:
            section: NYT section slug. Used as a news_desk filter when not "home".

        Returns:
            A list of ArticleObject dicts with ``source="NYT"``.
        """
        # Try Top Stories API first
        try:
            url = f"{self._base_url}/v2/topstories/{section}.json"
            data = self._get_json(url)
            results: list[dict] = data.get("results") or []
            if results:
                return [self._normalize_top_stories_item(item) for item in results]
        except APIError:
            pass  # Fall through to Article Search

        # Fallback: Article Search API — last 24 hours, sorted newest first
        return self._get_recent_articles(section=section if section != "home" else None)

    def get_most_popular(self, period: int = 1) -> list[dict]:
        """Fetch recent articles using Article Search API (24h window).

        Falls back to Article Search when Most Popular API returns 404.

        Returns:
            A list of ArticleObject dicts with ``source="NYT"``.
        """
        # Try Most Popular API first
        try:
            url = f"{self._base_url}/v2/mostpopular/viewed/{period}.json"
            data = self._get_json(url)
            results: list[dict] = data.get("results") or []
            if results:
                return [self._normalize_most_popular_item(item) for item in results]
        except APIError:
            pass  # Fall through to Article Search

        # Fallback: Article Search — last 24 hours
        return self._get_recent_articles(section=None, page=1)

    def _get_recent_articles(self, section: str | None = None, page: int = 0) -> list[dict]:
        """Fetch recent NYT articles via Article Search API.

        Queries for articles published in the last 24 hours, sorted newest
        first. Optionally filters by section/news_desk.

        Args:
            section: NYT section slug to filter by, or None for all sections.
            page:    Result page (0-indexed). Each page returns up to 10 articles.

        Returns:
            A list of ArticleObject dicts with ``source="NYT"``.
        """
        from datetime import datetime, timedelta, timezone
        # Build date range: last 24 hours
        now = datetime.now(timezone.utc)
        yesterday = now - timedelta(hours=24)
        begin_date = yesterday.strftime("%Y%m%d")

        params: dict = {
            "sort": "newest",
            "begin_date": begin_date,
            "page": page,
            "fl": "headline,abstract,byline,pub_date,web_url,multimedia,section_name,news_desk",
        }

        # Only filter by section for preference-specific queries.
        # For general interest, skip the fq filter — the Classifier agent
        # already handles filtering out entertainment/sports/culture.
        if section is not None:
            desk_map = {
                "sports": "Sports",
                "arts": "Arts",
                "technology": "Technology",
                "health": "Health",
                "travel": "Travel",
            }
            desk = desk_map.get(section.lower(), section.title())
            params["fq"] = f'news_desk:("{desk}")'

        url = f"{self._base_url}/svc/search/v2/articlesearch.json"
        try:
            data = self._get_json(url, params)
            docs = (data.get("response") or {}).get("docs") or []
            results = []
            for doc in docs:
                desk = doc.get("news_desk") or ""
                section = (doc.get("section_name") or "").lower()
                # Skip low-value desk types
                if desk in self._EXCLUDED_DESKS:
                    continue
                if any(kw in section for kw in self._EXCLUDED_SECTION_KEYWORDS):
                    continue
                results.append(self._normalize_article_search_item(doc))
            return results
        except APIError:
            return []

    @staticmethod
    def _normalize_article_search_item(item: dict) -> dict:
        """Normalize a single Article Search API result to an ArticleObject."""
        headline = ""
        raw_headline = item.get("headline") or {}
        if isinstance(raw_headline, dict):
            headline = raw_headline.get("main") or raw_headline.get("print_headline") or ""
        elif isinstance(raw_headline, str):
            headline = raw_headline

        abstract = item.get("abstract") or item.get("snippet") or ""

        raw_byline = item.get("byline") or {}
        if isinstance(raw_byline, dict):
            author = raw_byline.get("original") or ""
            author = author.removeprefix("By ").strip() or None
        else:
            author = None

        published_date = item.get("pub_date") or ""
        source_url = item.get("web_url") or ""

        # Extract image from multimedia dict.
        # Article Search returns multimedia as a dict with 'default' and 'thumbnail' keys,
        # each containing a 'url' field with a full https URL.
        image_url: str | None = None
        mm = item.get("multimedia")
        if isinstance(mm, dict):
            for key in ("default", "thumbnail"):
                url = (mm.get(key) or {}).get("url") or ""
                if url and url.startswith("http"):
                    image_url = url
                    break
        elif isinstance(mm, list):
            # Fallback for list format (Top Stories API)
            for media in mm:
                if isinstance(media, dict):
                    url = media.get("url") or ""
                    if url:
                        if not url.startswith("http"):
                            url = "https://static01.nyt.com/" + url.lstrip("/")
                        image_url = url
                        break

        return {
            "headline": headline,
            "abstract": abstract,
            "author": author,
            "published_date": published_date,
            "source_url": source_url,
            "image_url": image_url,
            "source": "NYT",
            "category": item.get("section_name") or item.get("news_desk") or None,
        }

    # Desk/section values that should never appear in the feed
    _EXCLUDED_DESKS = {"Corrections", "Summary", "Games", "Obituaries", "Crosswords"}
    _EXCLUDED_SECTION_KEYWORDS = {"corrections", "obituar", "crossword", "games", "puzzle"}

    def get_keyword_stories(self, keywords: str) -> list[dict]:
        """Search NYT Article Search API for articles matching a free-form keyword string.

        Args:
            keywords: Natural-language search string (e.g. "AI startups investing").

        Returns:
            A list of ArticleObject dicts with source="NYT".
        """
        if not keywords or not keywords.strip():
            return []
        from datetime import datetime, timedelta, timezone
        now = datetime.now(timezone.utc)
        yesterday = now - timedelta(days=7)  # wider window for interest-based search
        begin_date = yesterday.strftime("%Y%m%d")

        params: dict = {
            "q": keywords.strip()[:200],
            "sort": "newest",
            "begin_date": begin_date,
            "fl": "headline,abstract,byline,pub_date,web_url,multimedia,section_name,news_desk",
        }

        url = f"{self._base_url}/svc/search/v2/articlesearch.json"
        try:
            data = self._get_json(url, params)
            docs = (data.get("response") or {}).get("docs") or []
            results = []
            for doc in docs:
                desk = doc.get("news_desk") or ""
                if desk in self._EXCLUDED_DESKS:
                    continue
                results.append(self._normalize_article_search_item(doc))
            return results
        except APIError:
            return []

    def get_section_stories(self, section: str) -> list[dict]:
        """Fetch top stories for a specific preference-mapped section.

        This is a thin wrapper around :meth:`get_top_stories` that makes the
        intent explicit: it is used by the Preference_Agent when fetching
        stories filtered by a user preference category.

        Args:
            section: NYT section slug (e.g. ``"sports"``, ``"arts"``).

        Returns:
            A list of ArticleObject dicts with ``source="NYT"``.

        Raises:
            APIError: On HTTP 4xx or 5xx responses.
        """
        return self.get_top_stories(section=section)
