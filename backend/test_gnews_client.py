"""
Unit tests for ap_client.py (GNews backend) — get_top_feed and get_category_feed.

Tests cover:
- Successful normalization of GNews article objects to ArticleObject dicts
- APIError raised on HTTP 4xx and 5xx responses
- Optional fields (author, image_url) handled correctly (null when absent)
- category field set correctly for top feed (None) and category feed (str)
- ValueError raised for unknown category names
- source is always "GNews"
- Retry logic: 4xx (non-429) raises immediately; 429/5xx retries up to 3 times
"""

import os
import unittest
from unittest.mock import MagicMock, patch

# Ensure GNEWS_API_KEY is set before importing the module under test.
os.environ.setdefault("GNEWS_API_KEY", "test-key")

from ap_client import APIError, APClient, CATEGORY_KEYWORD_MAP, _MAX_RETRIES  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gnews_item(
    *,
    title="Test Headline",
    description="Test abstract.",
    publishedAt="2025-01-15T12:00:00Z",
    url="https://example.com/article/abc123",
    image=None,
    source_name="Example News",
) -> dict:
    """Build a minimal GNews article object dict."""
    return {
        "title": title,
        "description": description,
        "publishedAt": publishedAt,
        "url": url,
        "image": image,
        "source": {"name": source_name, "url": "https://example.com"},
    }


def _mock_response(status_code: int, json_body: dict) -> MagicMock:
    """Return a mock requests.Response with the given status and JSON body."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.url = "https://gnews.io/api/v4/top-headlines"
    resp.json.return_value = json_body
    return resp


def _gnews_response(articles: list) -> dict:
    """Wrap a list of article dicts in the GNews response envelope."""
    return {"totalArticles": len(articles), "articles": articles}


# ---------------------------------------------------------------------------
# Tests: get_top_feed
# ---------------------------------------------------------------------------

class TestGetTopFeed(unittest.TestCase):

    def setUp(self):
        self.client = APClient()

    def _call(self, articles, status_code=200):
        """Helper: patch session.get and call get_top_feed()."""
        resp = _mock_response(status_code, _gnews_response(articles))
        self.client._session = MagicMock()
        self.client._session.get.return_value = resp
        return self.client.get_top_feed()

    def test_returns_list_of_article_objects(self):
        result = self._call([_make_gnews_item()])
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_required_fields_present(self):
        result = self._call([_make_gnews_item()])
        article = result[0]
        for field in ("headline", "abstract", "published_date", "source_url", "source"):
            self.assertIn(field, article)
            self.assertIsNotNone(article[field], f"{field} should not be None")

    def test_source_is_always_gnews(self):
        result = self._call([_make_gnews_item()])
        self.assertEqual(result[0]["source"], "GNews")

    def test_category_is_none_for_top_feed(self):
        result = self._call([_make_gnews_item()])
        self.assertIsNone(result[0]["category"])

    def test_headline_mapped_from_title(self):
        result = self._call([_make_gnews_item(title="Breaking News")])
        self.assertEqual(result[0]["headline"], "Breaking News")

    def test_abstract_mapped_from_description(self):
        result = self._call([_make_gnews_item(description="Some details.")])
        self.assertEqual(result[0]["abstract"], "Some details.")

    def test_published_date_from_publishedAt(self):
        result = self._call([_make_gnews_item(publishedAt="2025-06-01T08:30:00Z")])
        self.assertEqual(result[0]["published_date"], "2025-06-01T08:30:00Z")

    def test_source_url_from_url(self):
        result = self._call([_make_gnews_item(url="https://example.com/story")])
        self.assertEqual(result[0]["source_url"], "https://example.com/story")

    def test_image_url_is_none_when_absent(self):
        result = self._call([_make_gnews_item(image=None)])
        self.assertIsNone(result[0]["image_url"])

    def test_image_url_extracted_when_present(self):
        result = self._call([_make_gnews_item(image="https://cdn.example.com/img.jpg")])
        self.assertEqual(result[0]["image_url"], "https://cdn.example.com/img.jpg")

    def test_author_uses_source_name(self):
        result = self._call([_make_gnews_item(source_name="Reuters")])
        self.assertEqual(result[0]["author"], "Reuters")

    def test_empty_feed_returns_empty_list(self):
        result = self._call([])
        self.assertEqual(result, [])

    def test_optional_fields_present_as_null_not_absent(self):
        """author, image_url, category must be present (even if None)."""
        result = self._call([_make_gnews_item(image=None)])
        article = result[0]
        self.assertIn("author", article)
        self.assertIn("image_url", article)
        self.assertIn("category", article)

    def test_raises_api_error_on_404(self):
        self.client._session = MagicMock()
        self.client._session.get.return_value = _mock_response(404, {})
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.source, "GNews")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_raises_api_error_on_500(self):
        self.client._session = MagicMock()
        self.client._session.get.return_value = _mock_response(500, {})
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.source, "GNews")
        self.assertEqual(ctx.exception.status_code, 500)

    def test_raises_api_error_on_401(self):
        self.client._session = MagicMock()
        self.client._session.get.return_value = _mock_response(401, {})
        with self.assertRaises(APIError):
            self.client.get_top_feed()


# ---------------------------------------------------------------------------
# Tests: get_category_feed
# ---------------------------------------------------------------------------

class TestGetCategoryFeed(unittest.TestCase):

    def setUp(self):
        self.client = APClient()

    def _call(self, category, articles, status_code=200):
        resp = _mock_response(status_code, _gnews_response(articles))
        self.client._session = MagicMock()
        self.client._session.get.return_value = resp
        return self.client.get_category_feed(category)

    def test_returns_list_of_article_objects(self):
        result = self._call("Technology", [_make_gnews_item()])
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_category_field_set_on_articles(self):
        result = self._call("Health", [_make_gnews_item()])
        self.assertEqual(result[0]["category"], "Health")

    def test_source_is_always_gnews(self):
        result = self._call("Sports", [_make_gnews_item()])
        self.assertEqual(result[0]["source"], "GNews")

    def test_uses_topic_from_map_as_query_param(self):
        """Verify the correct topic is passed as the 'topic' query parameter."""
        resp = _mock_response(200, _gnews_response([_make_gnews_item()]))
        self.client._session = MagicMock()
        self.client._session.get.return_value = resp

        self.client.get_category_feed("Technology")

        call_kwargs = self.client._session.get.call_args
        params = call_kwargs.kwargs.get("params") or call_kwargs[1].get("params", {})
        self.assertEqual(params.get("topic"), CATEGORY_KEYWORD_MAP["Technology"])

    def test_raises_value_error_for_unknown_category(self):
        with self.assertRaises(ValueError):
            self.client.get_category_feed("Finance")

    def test_raises_api_error_on_4xx(self):
        self.client._session = MagicMock()
        self.client._session.get.return_value = _mock_response(403, {})
        with self.assertRaises(APIError) as ctx:
            self.client.get_category_feed("Sports")
        self.assertEqual(ctx.exception.source, "GNews")
        self.assertEqual(ctx.exception.status_code, 403)

    def test_raises_api_error_on_5xx(self):
        self.client._session = MagicMock()
        self.client._session.get.return_value = _mock_response(503, {})
        with self.assertRaises(APIError) as ctx:
            self.client.get_category_feed("Travel")
        self.assertEqual(ctx.exception.source, "GNews")
        self.assertEqual(ctx.exception.status_code, 503)

    def test_all_five_categories_accepted(self):
        for category in CATEGORY_KEYWORD_MAP:
            result = self._call(category, [_make_gnews_item()])
            self.assertEqual(result[0]["category"], category)

    def test_required_fields_always_present(self):
        result = self._call("Travel", [_make_gnews_item()])
        article = result[0]
        for field in ("headline", "abstract", "published_date", "source_url", "source"):
            self.assertIn(field, article)
            self.assertIsNotNone(article[field])

    def test_optional_fields_present_as_null_not_absent(self):
        result = self._call("Sports", [_make_gnews_item(image=None)])
        article = result[0]
        self.assertIn("author", article)
        self.assertIn("image_url", article)
        self.assertIn("category", article)


# ---------------------------------------------------------------------------
# Tests: APIError attributes
# ---------------------------------------------------------------------------

class TestAPIError(unittest.TestCase):

    def test_source_and_status_code_stored(self):
        err = APIError(source="GNews", status_code=429)
        self.assertEqual(err.source, "GNews")
        self.assertEqual(err.status_code, 429)

    def test_default_message_includes_status_code(self):
        err = APIError(source="GNews", status_code=503)
        self.assertIn("503", err.message)

    def test_custom_message_used_when_provided(self):
        err = APIError(source="GNews", status_code=404, message="Not found")
        self.assertEqual(err.message, "Not found")


# ---------------------------------------------------------------------------
# Tests: retry with exponential backoff
# ---------------------------------------------------------------------------

class TestRetryLogic(unittest.TestCase):
    """Verify _request_with_retry behaviour for 4xx, 429, and 5xx responses."""

    def setUp(self):
        self.client = APClient()

    def _make_response(self, status_code: int) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status_code
        resp.url = "https://gnews.io/api/v4/top-headlines"
        resp.json.return_value = _gnews_response([])
        return resp

    @patch("ap_client.time.sleep")
    def test_404_raises_immediately_no_retry(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(404)
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(self.client._session.get.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("ap_client.time.sleep")
    def test_401_raises_immediately_no_retry(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(401)
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(self.client._session.get.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("ap_client.time.sleep")
    def test_403_raises_immediately_no_retry(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(403)
        with self.assertRaises(APIError):
            self.client.get_top_feed()
        self.assertEqual(self.client._session.get.call_count, 1)
        mock_sleep.assert_not_called()

    @patch("ap_client.time.sleep")
    def test_429_retries_max_times_then_raises(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(429)
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(self.client._session.get.call_count, _MAX_RETRIES + 1)
        self.assertEqual(mock_sleep.call_count, _MAX_RETRIES)

    @patch("ap_client.time.sleep")
    def test_429_succeeds_on_second_attempt(self, mock_sleep):
        success_resp = self._make_response(200)
        fail_resp = self._make_response(429)
        self.client._session = MagicMock()
        self.client._session.get.side_effect = [fail_resp, success_resp]
        result = self.client.get_top_feed()
        self.assertIsInstance(result, list)
        self.assertEqual(self.client._session.get.call_count, 2)
        mock_sleep.assert_called_once()

    @patch("ap_client.time.sleep")
    def test_500_retries_max_times_then_raises(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(500)
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertEqual(self.client._session.get.call_count, _MAX_RETRIES + 1)
        self.assertEqual(mock_sleep.call_count, _MAX_RETRIES)

    @patch("ap_client.time.sleep")
    def test_503_retries_max_times_then_raises(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(503)
        with self.assertRaises(APIError) as ctx:
            self.client.get_top_feed()
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(self.client._session.get.call_count, _MAX_RETRIES + 1)

    @patch("ap_client.time.sleep")
    def test_5xx_succeeds_on_third_attempt(self, mock_sleep):
        success_resp = self._make_response(200)
        fail_resp = self._make_response(500)
        self.client._session = MagicMock()
        self.client._session.get.side_effect = [fail_resp, fail_resp, success_resp]
        result = self.client.get_top_feed()
        self.assertIsInstance(result, list)
        self.assertEqual(self.client._session.get.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    @patch("ap_client.time.sleep")
    def test_backoff_delays_are_exponential(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(500)
        with self.assertRaises(APIError):
            self.client.get_top_feed()
        sleep_calls = [call.args[0] for call in mock_sleep.call_args_list]
        self.assertEqual(sleep_calls, [1.0, 2.0, 4.0])

    @patch("ap_client.time.sleep")
    def test_backoff_capped_at_max(self, mock_sleep):
        self.client._session = MagicMock()
        import ap_client as _mod
        original = _mod._MAX_RETRIES
        _mod._MAX_RETRIES = 6
        try:
            self.client._session.get.return_value = self._make_response(500)
            with self.assertRaises(APIError):
                self.client.get_top_feed()
        finally:
            _mod._MAX_RETRIES = original
        sleep_calls = [call.args[0] for call in mock_sleep.call_args_list]
        self.assertTrue(all(d <= 16.0 for d in sleep_calls))

    @patch("ap_client.time.sleep")
    def test_category_feed_429_retries(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(429)
        with self.assertRaises(APIError) as ctx:
            self.client.get_category_feed("Technology")
        self.assertEqual(ctx.exception.status_code, 429)
        self.assertEqual(self.client._session.get.call_count, _MAX_RETRIES + 1)

    @patch("ap_client.time.sleep")
    def test_category_feed_404_raises_immediately(self, mock_sleep):
        self.client._session = MagicMock()
        self.client._session.get.return_value = self._make_response(404)
        with self.assertRaises(APIError) as ctx:
            self.client.get_category_feed("Health")
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(self.client._session.get.call_count, 1)
        mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
