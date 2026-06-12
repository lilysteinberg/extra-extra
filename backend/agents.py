"""
Agent definitions and system prompts for the Extra! Extra! pipeline.

All agents use the AWS Bedrock Converse API (bedrock_runtime.converse) with
a structured messages array and a system prompt, following the pattern
established in generative-ai-learning/Agents/bedrock-tools-converse/converse_tools_demo.py.

Model constants (Requirements 14.2, 14.3):
    HAIKU_MODEL_ID  — used by Preference, Dedup, Merger, Classifier, Formatter agents
    SONNET_MODEL_ID — used by the Synthesis agent
"""

import copy
import json
import os
from datetime import datetime, timezone

import boto3
import pathlib as _pathlib
from dotenv import load_dotenv

# Build the path relative to this file so it works regardless of cwd.
load_dotenv(_pathlib.Path(__file__).parent.parent / ".env")

from nyt_client import NYTClient, APIError as NYTAPIError
from ap_client import APClient, APIError as GNewsAPIError
from embeddings import get_embedding, find_duplicate_pairs

# ---------------------------------------------------------------------------
# Model constants (Requirements 14.2, 14.3)
# ---------------------------------------------------------------------------

HAIKU_MODEL_ID  = "us.anthropic.claude-3-haiku-20240307-v1:0"
SONNET_MODEL_ID = "us.anthropic.claude-sonnet-4-20250514-v1:0"  # reserved for future use if policy allows

# ---------------------------------------------------------------------------
# Shared JSON extraction helper
# ---------------------------------------------------------------------------

def _extract_json(text: str):
    """Robustly extract the first JSON object or array from a model response.

    Handles three common model output patterns:
    1. Pure JSON (ideal case)
    2. JSON wrapped in ```json ... ``` markdown fences
    3. Prose followed by JSON (e.g. "Here is the result: {...}")

    Returns the parsed Python object.
    Raises json.JSONDecodeError if no valid JSON can be found.
    """
    text = text.strip()

    # Strip markdown fences if present
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if "```" in text:
            text = text[:text.rfind("```")]
        text = text.strip()

    # Try parsing directly first (handles pure JSON)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first { or [ and try from there (handles prose prefix)
    for start_char, end_char in [('{', '}'), ('[', ']')]:
        start = text.find(start_char)
        if start != -1:
            # Find the matching closing bracket by counting depth
            depth = 0
            in_string = False
            escape_next = False
            for i, ch in enumerate(text[start:], start):
                if escape_next:
                    escape_next = False
                    continue
                if ch == '\\' and in_string:
                    escape_next = True
                    continue
                if ch == '"' and not escape_next:
                    in_string = not in_string
                if not in_string:
                    if ch == start_char:
                        depth += 1
                    elif ch == end_char:
                        depth -= 1
                        if depth == 0:
                            try:
                                return json.loads(text[start:i+1])
                            except json.JSONDecodeError:
                                break

    raise json.JSONDecodeError("No valid JSON found in model response", text, 0)

# ---------------------------------------------------------------------------
# Bedrock client — lazy-initialized, cached for the process lifetime
# ---------------------------------------------------------------------------

# AWS region from environment variable, defaulting to us-east-1
_AWS_REGION: str = os.environ.get("AWS_REGION", "us-east-1")

# Module-level cached client (None until first call to _get_bedrock_client)
_bedrock_runtime_client = None


def _get_bedrock_client():
    """Return a cached bedrock-runtime boto3 client.

    The client is created on the first call and reused for all subsequent
    calls within the same process (lazy initialization).

    Returns:
        A boto3 bedrock-runtime client configured for the region specified
        by the AWS_REGION environment variable (default: us-east-1).
    """
    global _bedrock_runtime_client
    if _bedrock_runtime_client is None:
        _bedrock_runtime_client = boto3.client(
            "bedrock-runtime", region_name=_AWS_REGION
        )
    return _bedrock_runtime_client


# ---------------------------------------------------------------------------
# Shared Converse API helper (Requirement 14.1)
# ---------------------------------------------------------------------------


def invoke_agent(model_id: str, system_prompt: str, user_message: str) -> str:
    """Invoke a Bedrock Claude model using the Converse API.

    Sends a single-turn conversation with a system prompt and a user message.
    Uses the structured ``messages`` array format required by the Converse API,
    following the pattern from converse_tools_demo.py.

    Args:
        model_id:      The Bedrock model ID to invoke (use HAIKU_MODEL_ID or
                       SONNET_MODEL_ID).
        system_prompt: The system-level instruction that sets the model's role
                       and behavior for this invocation.
        user_message:  The user-turn content — typically a JSON-serialized
                       input payload for the agent.

    Returns:
        The text content extracted from the model's response message.

    Raises:
        Exception: Propagates any boto3 / Bedrock errors to the caller so the
                   pipeline orchestrator can catch them and return a
                   PipelineError with the correct step name.
    """
    client = _get_bedrock_client()

    messages = [
        {
            "role": "user",
            "content": [{"text": user_message}],
        }
    ]

    system = [{"text": system_prompt}]

    response = client.converse(
        modelId=model_id,
        messages=messages,
        system=system,
    )

    # Extract the text content from the response message, matching the
    # pattern used in converse_tools_demo.py's ask_bedrock() function.
    output_message = response["output"]["message"]
    text_content = next(
        (block["text"] for block in output_message["content"] if "text" in block),
        "",
    )
    return text_content


# ---------------------------------------------------------------------------
# Agent 5: Synthesis_Agent (Sonnet) — Requirements 6.1–6.7
# ---------------------------------------------------------------------------


def run_synthesis_agent(
    top_stories: list[dict],
    tailored_stories: list[dict],
    user_preferences: str = "",
    geographic_interest: str = "",
) -> dict:
    """Generate a BriefingCard for each article using the Sonnet model.

    Processes top_stories and tailored_stories separately, setting the
    ``bucket`` field accordingly on each resulting BriefingCard.  Each
    article is processed independently — articles are never combined
    (Requirement 6.7).

    The system prompt includes the user's free-form interests and geographic
    preference so that the "impact" bullet can be personalised (Requirement 6.6).

    Args:
        top_stories:        List of ArticleObject dicts classified as top stories.
        tailored_stories:   List of ArticleObject dicts classified as tailored.
        user_preferences:   Free-form interest string, e.g. "AI, startups, investing".
        geographic_interest: Geographic focus string, e.g. "United States".

    Returns:
        A dict with two keys:
        ``{
            "top_stories":      [BriefingCard, ...],
            "tailored_stories": [BriefingCard, ...]
        }``

    Raises:
        Exception: Propagates any Bedrock / JSON-parse errors so the pipeline
                   orchestrator can catch them and return a PipelineError with
                   ``step="Synthesis"``.
    """
    # Build the system prompt with user context injected (Req 6.5, 6.6)
    context_parts = []
    if user_preferences:
        context_parts.append(f"interests: {user_preferences}")
    if geographic_interest:
        context_parts.append(f"geographic focus: {geographic_interest}")
    preferences_str = "; ".join(context_parts) if context_parts else "general interest"
    system_prompt = (
        "You are a news briefing writer. For each article, generate a structured briefing card. "
        "Never invent content not present in the source abstract. Avoid political bias. "
        f"The user's interests are: {preferences_str}.\n\n"
        "You MUST respond with ONLY a JSON array of objects and nothing else. "
        "Each object must have exactly these fields:\n"
        "- headline: string\n"
        "- bullets: object with 'what' (string), 'why' (string), 'impact' (string)\n"
        "- quote: string or null (only if a direct quote appears in the abstract)\n"
        "- source_name: string\n"
        "- author: string or null\n"
        "- source_url: string\n"
        "- image_url: string or null\n"
        "- bucket: string ('top' or 'tailored')\n\n"
        "Example of correct output format:\n"
        "[{\"headline\": \"...\", \"bullets\": {\"what\": \"...\", \"why\": \"...\", \"impact\": \"...\"}, "
        "\"quote\": null, \"source_name\": \"NYT\", \"author\": null, \"source_url\": \"https://...\", "
        "\"image_url\": null, \"bucket\": \"top\"}]\n\n"
        "Do not include any text, explanation, or markdown outside the JSON array."
    )

    def _synthesize_bucket(articles: list[dict], bucket: str) -> list[dict]:
        """Invoke Sonnet for a single bucket and return parsed BriefingCards."""
        if not articles:
            return []

        import logging as _logging
        _log = _logging.getLogger("extra_extra.synthesis")
        _log.info("Synthesizing %d %s articles", len(articles), bucket)

        # Strip embeddings and large fields to keep prompt size manageable
        slim = []
        for a in articles:
            # For merged articles, build a readable source name from the components
            raw_source = a.get("source", "")
            if raw_source == "MERGED":
                parts = [a.get("source_name"), a.get("source_name_secondary")]
                source_display = " & ".join(p for p in parts if p) or "Multiple Sources"
            else:
                source_display = a.get("source_name") or raw_source

            slim.append({
                "headline": a.get("headline", ""),
                "abstract": (a.get("abstract") or "")[:200],
                "author": a.get("author"),
                "source_url": a.get("source_url", ""),
                "source_url_secondary": a.get("source_url_secondary"),
                "image_url": a.get("image_url"),
                "source_name": source_display,
                "bucket": bucket,
            })

        user_message = json.dumps({"articles": slim, "bucket": bucket}, ensure_ascii=False)
        _log.debug("Synthesis prompt length: %d chars", len(user_message))

        try:
            raw_response = invoke_agent(HAIKU_MODEL_ID, system_prompt, user_message)
            _log.debug("Synthesis raw response (first 300 chars): %s", raw_response[:300])
            parsed = _extract_json(raw_response)
            # Ensure we have a list of dicts
            if isinstance(parsed, dict):
                # Model may have wrapped the array in an object
                for key in ("briefing_cards", "cards", "articles", "results"):
                    if key in parsed:
                        parsed = parsed[key]
                        break
                else:
                    parsed = [parsed]  # single card returned as object
            briefing_cards: list[dict] = [c for c in parsed if isinstance(c, dict)]
        except Exception as exc:
            _log.error("Synthesis failed for bucket=%s: %s", bucket, exc, exc_info=True)
            raise

        for card in briefing_cards:
            card["bucket"] = bucket

        return briefing_cards

    synthesized_top = _synthesize_bucket(top_stories, "top")
    synthesized_tailored = _synthesize_bucket(tailored_stories, "tailored")

    return {
        "top_stories": synthesized_top,
        "tailored_stories": synthesized_tailored,
    }


# ---------------------------------------------------------------------------
# Merger_Agent system prompt (Requirement 4.1, 14.2)
# ---------------------------------------------------------------------------

_MERGER_SYSTEM_PROMPT = (
    "You are a news editor. You will receive a JSON object with an 'articles' array "
    "containing 2 or more articles that all cover the same news story from different sources, "
    "and a 'primary_sources' array with the 2 most reputable sources to cite.\n\n"
    "Synthesize them into a single unified article object using the most complete and "
    "accurate information across all sources.\n\n"
    "Return ONLY a JSON object with these fields and nothing else:\n"
    "headline (string), abstract (string), author (string or null), "
    "published_date (most recent ISO-8601 string), "
    "source_url (URL of first primary source), "
    "source_url_secondary (URL of second primary source or null), "
    "source_name (name of first primary source), "
    "source_name_secondary (name of second primary source or null), "
    "image_url (best available image URL from any article, or null), "
    "source (always the string 'MERGED'), category (string or null)."
)


def run_merger_agent(
    duplicate_pairs: list[dict],
    unique_articles: list[dict],
) -> dict:
    """Merge clusters of articles covering the same story into one card each."""

    # Source reputation ranking — NYT and major wire services ranked highest
    _REPUTABLE_SOURCES = [
        "nytimes", "nyt", "new york times",
        "reuters", "associated press", "ap news",
        "bbc", "washington post", "wsj", "wall street journal",
        "bloomberg", "npr", "guardian", "economist",
        "politico", "axios", "the hill",
    ]

    def _source_rank(article: dict) -> int:
        """Lower rank = more reputable. NYT/Reuters/AP = 0, unknown = 99."""
        name = (article.get("source_name") or article.get("source") or article.get("author") or "").lower()
        url = (article.get("source_url") or "").lower()
        combined = name + " " + url
        for rank, keyword in enumerate(_REPUTABLE_SOURCES):
            if keyword in combined:
                return rank
        return 99

    merged_articles: list[dict] = []

    for pair in duplicate_pairs:
        cluster = pair.get("cluster") or [
            pair.get("nyt_article", {}),
            pair.get("gnews_article", {}),
        ]
        cluster = [a for a in cluster if isinstance(a, dict) and a]

        if not cluster:
            continue
        if len(cluster) == 1:
            merged_articles.append(cluster[0])
            continue

        # Sort cluster by source reputation; pick top 2 as primary sources
        sorted_cluster = sorted(cluster, key=_source_rank)
        primary_sources = [
            {
                "source_name": a.get("source_name") or a.get("source", ""),
                "source_url": a.get("source_url", ""),
                "author": a.get("author"),
            }
            for a in sorted_cluster[:2]
        ]

        # Find best image from any article in the cluster
        best_image = next(
            (a.get("image_url") for a in sorted_cluster if a.get("image_url")),
            None
        )

        cluster_summary = [
            {
                "headline": a.get("headline", ""),
                "abstract": (a.get("abstract") or "")[:300],
                "source": a.get("source_name") or a.get("source", ""),
                "author": a.get("author"),
                "published_date": a.get("published_date", ""),
                "source_url": a.get("source_url", ""),
                "image_url": a.get("image_url"),
            }
            for a in sorted_cluster
        ]

        user_message = json.dumps({
            "articles": cluster_summary,
            "primary_sources": primary_sources,
        })

        raw_response = invoke_agent(
            model_id=HAIKU_MODEL_ID,
            system_prompt=_MERGER_SYSTEM_PROMPT,
            user_message=user_message,
        )

        try:
            merged_article = _extract_json(raw_response)
            if isinstance(merged_article, dict):
                # Ensure image_url is set — use cluster's best if model returned null
                if not merged_article.get("image_url") and best_image:
                    merged_article["image_url"] = best_image
                merged_articles.append(merged_article)
            else:
                fallback = dict(sorted_cluster[0])
                if not fallback.get("image_url") and best_image:
                    fallback["image_url"] = best_image
                merged_articles.append(fallback)
        except Exception:
            fallback = dict(sorted_cluster[0])
            if not fallback.get("image_url") and best_image:
                fallback["image_url"] = best_image
            merged_articles.append(fallback)

    all_articles = merged_articles + list(unique_articles)
    return {"articles": all_articles}


# ---------------------------------------------------------------------------
# Classifier_Agent (Requirement 5, Requirements 14.2)
# ---------------------------------------------------------------------------

_CLASSIFIER_SYSTEM_PROMPT = (
    "You are a news editor classifying articles for a personalized news dashboard.\n\n"
    "You will receive a JSON object with:\n"
    "- 'articles': array (each has 'id', 'headline', 'abstract', 'source', 'category')\n"
    "- 'user_preferences': free-text string describing the user's interests\n"
    "- 'geographic_interest': free-text string describing the user's geographic focus\n\n"
    "Classify each article into exactly one bucket. "
    "An article placed in top_stories MUST NOT appear in tailored_stories, and vice versa.\n\n"
    "TOP STORIES (2-3 articles): Would a reasonable, informed adult feel they missed "
    "something important if they did not see this story today? Select stories with broad "
    "real-world consequences. Exclude entertainment, celebrity, and sports results unless "
    "they have major societal impact. Select stories on DIFFERENT topics.\n\n"
    "TAILORED STORIES (3-5 articles): Personalize using the user's stated interests and geographic preference. "
    "Only consider articles NOT already selected for top_stories. "
    "Apply this ranking: (1) stories matching the user's stated interests are prioritized first; "
    "(2) among those, prefer stories also relevant to the user's specified country or region — "
    "preference is given to articles satisfying both criteria; "
    "(3) when local coverage is thin, fall back to globally relevant stories tied to the user's interests. "
    "Respect negative preferences (e.g. 'avoid celebrity gossip'). "
    "The user's stated preferences ALWAYS take priority over default deprioritization rules. "
    "If user_preferences is empty, tailored_stories must be an empty array. "
    "Select stories on DIFFERENT topics — pick the single best article per topic.\n\n"
    "Respond with ONLY this JSON and nothing else — use the article 'id' values:\n"
    "{\"top_stories\": [{\"id\": 0}, {\"id\": 2}], \"tailored_stories\": [{\"id\": 1}]}"
)


def run_classifier_agent(
    articles: list[dict],
    user_preferences: str = "",
    geographic_interest: str = "",
) -> dict:
    """Sort article objects into Top_Stories and Tailored_Stories buckets."""

    # Send only the fields needed for classification — not full abstracts or image URLs.
    # This keeps the prompt small enough for Haiku to handle reliably.
    slim_articles = [
        {
            "id": i,
            "headline": a.get("headline", ""),
            "abstract": (a.get("abstract") or "")[:200],  # first 200 chars only
            "source": a.get("source", ""),
            "category": a.get("category"),
        }
        for i, a in enumerate(articles)
    ]

    user_message = json.dumps(
        {
            "articles": slim_articles,
            "user_preferences": user_preferences or "",
            "geographic_interest": geographic_interest or "",
        },
        ensure_ascii=False,
    )

    raw_response = invoke_agent(
        model_id=HAIKU_MODEL_ID,
        system_prompt=_CLASSIFIER_SYSTEM_PROMPT,
        user_message=user_message,
    )

    if not raw_response or not raw_response.strip():
        # Empty response — fall back: first 3 articles as top, rest as tailored
        top = articles[:3]
        tailored = articles[3:8] if user_preferences else []
        return {"top_stories": top, "tailored_stories": tailored}

    parsed = _extract_json(raw_response)

    # The model returns slim articles with just an "id" field.
    # Map the ids back to the original full article objects.
    article_by_id = {i: a for i, a in enumerate(articles)}

    if isinstance(parsed, list):
        # Model returned a flat list — treat first 3 as top stories
        top_ids = [item.get("id", i) if isinstance(item, dict) else i
                   for i, item in enumerate(parsed[:3])]
        return {
            "top_stories": [article_by_id.get(i, articles[i]) for i in top_ids if i < len(articles)],
            "tailored_stories": [],
        }

    def _resolve(slim_list: list) -> list[dict]:
        """Map slim article items back to full article objects by id."""
        result = []
        for item in slim_list:
            if isinstance(item, dict) and "id" in item:
                full = article_by_id.get(item["id"])
                if full:
                    result.append(full)
            elif isinstance(item, dict) and "headline" in item:
                # Model returned full objects — use as-is
                result.append(item)
        return result

    top = _resolve(parsed.get("top_stories", []))
    tailored = _resolve(parsed.get("tailored_stories", []))

    # If resolve returned nothing (model used different format), fall back to raw
    if not top and parsed.get("top_stories"):
        top = [a for a in parsed["top_stories"] if isinstance(a, dict)]
    if not tailored and parsed.get("tailored_stories"):
        tailored = [a for a in parsed["tailored_stories"] if isinstance(a, dict)]

    return {
        "top_stories": top,
        "tailored_stories": tailored,
    }


# ---------------------------------------------------------------------------
# Preference_Agent system prompt
# ---------------------------------------------------------------------------

_PREFERENCE_AGENT_SYSTEM_PROMPT = """\
You are a news data validator for the Extra! Extra! news dashboard.

You will receive a JSON array of article objects fetched from the NYT and GNews APIs.
Your job is to:
1. Deduplicate articles with exactly matching source_url values — keep only the first occurrence.
2. Flag any article that is missing one or more required fields: headline, abstract, published_date, source_url, source.
   For flagged articles, fill missing required fields with an empty string "" rather than null, so downstream agents always receive a string.
3. Ensure optional fields (author, image_url, category) are present in every object — set them to null if absent.
4. Return ONLY a valid JSON array of the cleaned article objects. Do not include any explanation or markdown.

Output format: a JSON array of ArticleObject dicts, each with keys:
  headline, abstract, author, published_date, source_url, image_url, source, category
"""


# ---------------------------------------------------------------------------
# Preference_Agent (Requirement 1.1–1.7, 8.3)
# ---------------------------------------------------------------------------


def _build_search_query(user_preferences: str, geographic_interest: str) -> str:
    """Build a concise search query from free-form preferences and geographic interest."""
    parts = []
    if user_preferences and user_preferences.strip():
        parts.append(user_preferences.strip()[:150])
    if geographic_interest and geographic_interest.strip():
        parts.append(geographic_interest.strip()[:60])
    return " ".join(parts)[:220]


def _expand_search_keywords(user_preferences: str, geographic_interest: str) -> list[str]:
    """Use Haiku to expand user preferences into multiple focused search queries.

    When a geographic_interest is provided, the first queries combine the user's
    interests with that region (e.g. 'jazz Japan', 'sumo wrestling Japan').
    Remaining query slots cover the interests globally so there is always a
    fallback pool if no geo+interest articles exist.

    Falls back to the raw preferences string if the LLM call fails.
    """
    import logging as _log
    log = _log.getLogger("extra_extra.keyword_expand")

    system_prompt = (
        "You are a news search optimizer. Given a user's interest preferences, "
        "generate focused search queries to find relevant news articles.\n\n"
        "Output ONLY valid JSON: {\"queries\": [\"query1\", \"query2\", ...]}\n\n"
        "Rules:\n"
        "- One short query (3-6 words) per distinct topic mentioned\n"
        "- Include synonyms and domain terms journalists use "
        "(e.g. 'F1 Grand Prix racing' for Formula 1, 'NVIDIA GPU AI chips' for Nvidia, "
        "'ATP tennis tournament' for tennis)\n"
        "- Maximum 4 queries\n"
        "- No explanation, no markdown — only the JSON object"
    )

    geo_note = f" Geographic focus: {geographic_interest}." if geographic_interest else ""
    user_message = f"Preferences: {user_preferences}.{geo_note}"

    try:
        raw = invoke_agent(HAIKU_MODEL_ID, system_prompt, user_message)
        parsed = _extract_json(raw)
        queries = parsed.get("queries", [])
        if isinstance(queries, list) and queries:
            result = [str(q)[:150] for q in queries[:4] if q]
            log.info("Expanded keywords: %s", result)
            return result
    except Exception as exc:
        log.warning("Keyword expansion failed (%s) — using raw preferences", exc)

    fallback = _build_search_query(user_preferences, geographic_interest)
    return [fallback] if fallback.strip() else []


def run_preference_agent(
    user_preferences: str,
    geographic_interest: str,
    mode: str,
) -> dict:
    """Fetch article abstracts from NYT and GNews based on free-form user preferences.

    Args:
        user_preferences:   Free-form interest string, e.g. "AI, startups, investing".
        geographic_interest: Geographic focus, e.g. "United States" or "Germany".
        mode:               "full"          — fetch general NYT top/popular content
                                              PLUS keyword-search content when preferences given.
                            "tailored_only" — skip general endpoints; keyword-search only.

    Returns:
        A dict with two keys:
            "articles"    — list of normalized ArticleObject dicts
            "failed_apis" — list of API source names that raised errors

    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 8.3
    """
    articles: list[dict] = []
    failed_apis: list[str] = []

    # ------------------------------------------------------------------
    # Instantiate API clients.  Missing key → record failure, skip calls.
    # ------------------------------------------------------------------
    nyt_client: NYTClient | None = None
    gnews_client: APClient | None = None

    try:
        nyt_client = NYTClient()
    except EnvironmentError:
        failed_apis.append("NYT")

    try:
        gnews_client = APClient()
    except EnvironmentError:
        failed_apis.append("GNews")

    has_preferences = bool(user_preferences and user_preferences.strip())

    # ------------------------------------------------------------------
    # Expand preferences into focused search queries via LLM
    # ------------------------------------------------------------------
    search_queries: list[str] = []
    if has_preferences:
        search_queries = _expand_search_keywords(user_preferences, geographic_interest)

    # ------------------------------------------------------------------
    # General interest content (skipped when mode="tailored_only")
    # Top Stories come from NYT only — editorially curated and authoritative.
    # ------------------------------------------------------------------
    if mode != "tailored_only":
        if nyt_client is not None:
            try:
                articles.extend(nyt_client.get_top_stories("home"))
            except (NYTAPIError, GNewsAPIError, Exception):
                if "NYT" not in failed_apis:
                    failed_apis.append("NYT")

            try:
                articles.extend(nyt_client.get_most_popular(1))
            except (NYTAPIError, GNewsAPIError, Exception):
                if "NYT" not in failed_apis:
                    failed_apis.append("NYT")

    # ------------------------------------------------------------------
    # Preference-driven keyword searches (one per expanded query)
    # ------------------------------------------------------------------
    for query in search_queries:
        if nyt_client is not None:
            try:
                articles.extend(nyt_client.get_keyword_stories(query))
            except (NYTAPIError, GNewsAPIError, Exception):
                if "NYT" not in failed_apis:
                    failed_apis.append("NYT")

        if gnews_client is not None:
            try:
                articles.extend(gnews_client.get_search_feed(query))
            except (NYTAPIError, GNewsAPIError, Exception):
                if "GNews" not in failed_apis:
                    failed_apis.append("GNews")

    # ------------------------------------------------------------------
    # If the interest searches returned fewer than 8 articles, top off with
    # general NYT top stories so downstream agents always have enough to work with.
    # ------------------------------------------------------------------
    if len(articles) < 8 and nyt_client is not None:
        try:
            articles.extend(nyt_client.get_top_stories("home"))
        except (NYTAPIError, GNewsAPIError, Exception):
            pass

    # ------------------------------------------------------------------
    # Normalize: deduplicate by URL and ensure all ArticleObject fields present.
    # ------------------------------------------------------------------
    if articles:
        articles = _normalize_articles_fallback(articles)

    import logging as _pref_log
    _log2 = _pref_log.getLogger("extra_extra.preference")

    nyt_count = sum(1 for a in articles if a.get("source") == "NYT")
    gnews_count = sum(1 for a in articles if a.get("source") == "GNews")
    _log2.info("Preference Agent: %d total articles (%d NYT, %d GNews), failed_apis=%s",
               len(articles), nyt_count, gnews_count, failed_apis)
    if nyt_count == 0 and "NYT" not in failed_apis:
        _log2.warning("NYT returned 0 articles — check that Top Stories API is enabled "
                      "for your key at developer.nytimes.com")

    return {"articles": articles, "failed_apis": failed_apis}


# ---------------------------------------------------------------------------
# Geo fallback — surfaces regional news when interest search returns nothing
# ---------------------------------------------------------------------------


def run_geo_fallback_synthesis(geographic_interest: str) -> list[dict]:
    """Fetch top news from a geographic region and synthesize as tailored briefing cards.

    Called when the tailored pipeline returns zero stories but the user has a
    geographic preference set.  Searches both NYT and GNews for the region name,
    normalizes the results, and runs them through the Synthesis agent so the
    caller gets ready-to-render BriefingCard dicts.

    Args:
        geographic_interest: Region string, e.g. "Japan" or "Latin America".

    Returns:
        A list of BriefingCard dicts (bucket="tailored"), or [] on failure.
    """
    import logging as _log
    log = _log.getLogger("extra_extra.geo_fallback")

    articles: list[dict] = []

    try:
        gnews = APClient()
        articles.extend(gnews.get_search_feed(geographic_interest))
    except Exception as exc:
        log.warning("Geo fallback GNews fetch failed: %s", exc)

    try:
        nyt = NYTClient()
        articles.extend(nyt.get_keyword_stories(geographic_interest))
    except Exception as exc:
        log.warning("Geo fallback NYT fetch failed: %s", exc)

    if not articles:
        return []

    articles = _normalize_articles_fallback(articles)[:6]
    log.info("Geo fallback: synthesizing %d articles for region=%r", len(articles), geographic_interest)

    result = run_synthesis_agent(
        top_stories=[],
        tailored_stories=articles,
        user_preferences="",
        geographic_interest=geographic_interest,
    )
    return result.get("tailored_stories", [])


# ---------------------------------------------------------------------------
# Fallback normalization (used when the Haiku call fails)
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = ("headline", "abstract", "published_date", "source_url", "source")
_OPTIONAL_FIELDS = ("author", "image_url", "category")


def _normalize_articles_fallback(articles: list[dict]) -> list[dict]:
    """Best-effort Python-side normalization when the Haiku call is unavailable.

    - Deduplicates by exact source_url match (keeps first occurrence).
    - Fills missing required fields with "".
    - Fills missing optional fields with None.

    Args:
        articles: Raw list of ArticleObject dicts.

    Returns:
        Cleaned list of ArticleObject dicts.
    """
    seen_urls: set[str] = set()
    normalized: list[dict] = []

    for article in articles:
        url = article.get("source_url", "")
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)

        cleaned = dict(article)
        for field in _REQUIRED_FIELDS:
            if not cleaned.get(field):
                cleaned[field] = ""
        for field in _OPTIONAL_FIELDS:
            if field not in cleaned:
                cleaned[field] = None

        normalized.append(cleaned)

    return normalized


# ---------------------------------------------------------------------------
# Dedup_Agent (Requirements 3.1, 3.2, 3.3, 3.4, 3.5)
# ---------------------------------------------------------------------------

_DEDUP_SYSTEM_PROMPT = """\
You are a news deduplication editor. You will be given a list of candidate \
duplicate article pairs, where each pair consists of one NYT article and one GNews \
article that have been flagged as potentially covering the same story based on \
embedding similarity.

Your task is to confirm or reject each pair. For each pair, decide whether the \
two articles genuinely cover the same underlying news story (even if the wording \
differs). Do NOT flag pairs as duplicates if they merely share a topic or theme \
but describe different events.

Return a JSON object with a single key "confirmed_pairs" whose value is a list \
of booleans — one per input pair, in the same order — where true means the pair \
is a confirmed duplicate and false means it is not.

Example response format:
{"confirmed_pairs": [true, false, true]}

Return only valid JSON. Do not include any explanation or commentary outside the \
JSON object.\
"""


def run_dedup_agent(articles: list[dict]) -> dict:
    """Detect near-duplicate articles across all sources using embeddings."""
    import logging as _logging
    _log = _logging.getLogger("extra_extra.dedup")
    _log.info("Dedup: generating embeddings for %d articles", len(articles))

    # --- Step 1: Generate embeddings for each article abstract ---------------
    articles_with_embeddings = []
    for article in articles:
        article_copy = copy.deepcopy(article)
        try:
            article_copy["embedding"] = get_embedding(article_copy.get("abstract", ""))
        except Exception as e:
            _log.warning("Embedding failed for article '%s': %s",
                         article_copy.get("headline", "?")[:50], e)
            # Use a zero vector so this article passes through as unmatched
            article_copy["embedding"] = [0.0] * 1024
        articles_with_embeddings.append(article_copy)

    # --- Step 2: Find candidate duplicate pairs via cosine similarity --------
    candidate_pairs, unmatched_articles = find_duplicate_pairs(articles_with_embeddings)
    _log.info("Dedup: found %d candidate pairs, %d unique articles",
              len(candidate_pairs), len(unmatched_articles))

    # --- Step 3: Ask Haiku to confirm each candidate pair --------------------
    confirmed_duplicate_pairs: list[dict] = []

    if candidate_pairs:
        # Build a compact representation for the LLM — just headlines and
        # abstracts, no embeddings (which would bloat the prompt).
        pairs_for_llm = [
            {
                "pair_index": i,
                "nyt_headline": pair["nyt_article"].get("headline", ""),
                "nyt_abstract": pair["nyt_article"].get("abstract", ""),
                "gnews_headline": pair["gnews_article"].get("headline", ""),
                "gnews_abstract": pair["gnews_article"].get("abstract", ""),
                "similarity_score": pair["similarity_score"],
            }
            for i, pair in enumerate(candidate_pairs)
        ]

        user_message = json.dumps({"candidate_pairs": pairs_for_llm})
        llm_response = invoke_agent(HAIKU_MODEL_ID, _DEDUP_SYSTEM_PROMPT, user_message)

        # Parse the model's confirmation list; default to confirming all pairs
        # if the response cannot be parsed (fail-safe: prefer fewer false negatives).
        try:
            parsed = json.loads(llm_response)
            confirmations: list[bool] = parsed.get("confirmed_pairs", [])
            # Pad with True if the model returned fewer booleans than pairs
            while len(confirmations) < len(candidate_pairs):
                confirmations.append(True)
        except (json.JSONDecodeError, AttributeError):
            # If the model returns unparseable output, confirm all pairs
            confirmations = [True] * len(candidate_pairs)

        # Separate confirmed from rejected pairs; rejected articles become unique
        for pair, confirmed in zip(candidate_pairs, confirmations):
            if confirmed:
                confirmed_duplicate_pairs.append(pair)
            else:
                # Both articles in a rejected pair are treated as unique
                unmatched_articles.append(pair["nyt_article"])
                unmatched_articles.append(pair["gnews_article"])

    # --- Step 4: Strip embeddings and preserve cluster info -----------------
    def _strip_embedding(article: dict) -> dict:
        return {k: v for k, v in article.items() if k != "embedding"}

    clean_pairs = []
    for pair in confirmed_duplicate_pairs:
        cluster = pair.get("cluster", [pair["nyt_article"], pair["gnews_article"]])
        clean_pairs.append({
            "nyt_article": _strip_embedding(pair["nyt_article"]),
            "gnews_article": _strip_embedding(pair["gnews_article"]),
            "cluster": [_strip_embedding(a) for a in cluster],
            "similarity_score": pair["similarity_score"],
        })

    clean_unique = [_strip_embedding(a) for a in unmatched_articles]

    _log.info("Dedup done: %d clusters to merge, %d unique articles",
              len(clean_pairs), len(clean_unique))

    return {
        "duplicate_pairs": clean_pairs,
        "unique_articles": clean_unique,
    }


# ---------------------------------------------------------------------------
# Agent 6: Formatter_Agent (Haiku) — Requirements 7.1–7.5
# ---------------------------------------------------------------------------

_FORMATTER_SYSTEM_PROMPT = (
    "You are a JSON payload validator. You will receive a DashboardPayload JSON "
    "object. Your job is to validate its structure and ensure every optional field "
    "that is missing or undefined is explicitly set to null. "
    "Do NOT change any existing non-null values. "
    "Return ONLY the validated JSON object with no additional commentary, "
    "no markdown fences, and no extra whitespace outside the JSON."
)


def run_formatter_agent(
    top_stories: list[dict],
    tailored_stories: list[dict],
    scheduler_state: dict,
) -> str:
    """Structure all briefing cards into the final DashboardPayload JSON string.

    Assembles the payload dict from the synthesized BriefingCards and scheduler
    state, then uses the Haiku model to validate the structure and fill any
    missing optional fields with null (Requirements 7.1–7.5).

    Args:
        top_stories:      List of BriefingCard dicts for the top-stories bucket.
        tailored_stories: List of BriefingCard dicts for the tailored-stories bucket.
        scheduler_state:  Dict containing scheduler metadata:
                          ``{
                              "next_refresh_in_seconds": int,
                              "refresh_count_today": int
                          }``

    Returns:
        The final DashboardPayload as a JSON string with the shape:
        ``{
            "top_stories": [BriefingCard, ...],
            "tailored_stories": [BriefingCard, ...],
            "metadata": {
                "last_refreshed": "<ISO-8601>",
                "refresh_count_today": <int>,
                "next_refresh_in_seconds": <int>
            }
        }``

    Raises:
        Exception: Propagates any boto3 / Bedrock / JSON-parse errors so the
                   pipeline orchestrator can catch them and return a
                   PipelineError with ``step="Formatter"``.
    """
    # --- Assemble the payload dict (Requirement 7.1, 7.2, 7.4) ---
    last_refreshed: str = datetime.now(timezone.utc).isoformat()

    payload: dict = {
        "top_stories": top_stories,
        "tailored_stories": tailored_stories,
        "metadata": {
            "last_refreshed": last_refreshed,
            "refresh_count_today": scheduler_state.get("refresh_count_today", 0),
            "next_refresh_in_seconds": scheduler_state.get(
                "next_refresh_in_seconds", 0
            ),
        },
    }

    # --- Use Haiku to validate structure and fill missing optional fields ---
    user_message = json.dumps(payload, ensure_ascii=False)

    validated_response = invoke_agent(
        model_id=HAIKU_MODEL_ID,
        system_prompt=_FORMATTER_SYSTEM_PROMPT,
        user_message=user_message,
    )

    try:
        validated_payload = _extract_json(validated_response)
        return json.dumps(validated_payload, ensure_ascii=False)
    except json.JSONDecodeError:
        return json.dumps(payload, ensure_ascii=False)
