"""
pipeline.py — 6-agent sequential orchestrator for Extra! Extra!

Exposes two public functions:

    run_full_pipeline(preferences)
        Runs all six agents in sequence (Preference → Dedup → Merger →
        Classifier → Synthesis → Formatter), performs content-hash dedup
        to skip unchanged article sets, and returns a DashboardPayload dict.

    run_tailored_pipeline(preferences)
        Runs the same pipeline with mode="tailored_only" for the
        Preference_Agent, then merges the new tailored_stories with the
        cached top_stories from the last full run.  Falls back to
        run_full_pipeline when no cached payload exists.

Requirements: 2.3, 2.4, 2.5, 8.2, 8.3, 14.1, 14.4
"""

import json
import logging
import traceback

logger = logging.getLogger("extra_extra.pipeline")

# ---------------------------------------------------------------------------
# Agent imports
# ---------------------------------------------------------------------------
from agents import (
    run_preference_agent,
    run_dedup_agent,
    run_merger_agent,
    run_classifier_agent,
    run_synthesis_agent,
    run_formatter_agent,
)

# ---------------------------------------------------------------------------
# Hash store imports
# ---------------------------------------------------------------------------
from hash_store import compute_hash, is_duplicate, store_hash

# ---------------------------------------------------------------------------
# Scheduler import — optional; scheduler.py may not exist yet.
# If it is absent, get_scheduler_state() returns a safe default dict.
# ---------------------------------------------------------------------------
try:
    from scheduler import get_scheduler_state  # type: ignore
except ImportError:
    def get_scheduler_state() -> dict:
        """Fallback when scheduler.py has not been created yet."""
        return {"next_refresh_in_seconds": 0, "refresh_count_today": 0}


# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

# Stores the last successfully produced DashboardPayload dict so that:
#   • run_full_pipeline can return it immediately when the article set is
#     unchanged (hash dedup, Requirements 2.3, 2.4, 2.5).
#   • run_tailored_pipeline can merge new tailored_stories with the cached
#     top_stories (Requirements 8.2, 8.3).
_cached_payload: dict | None = None


# ---------------------------------------------------------------------------
# Helper — build a PipelineError dict
# ---------------------------------------------------------------------------

def _pipeline_error(step: str, message: str, failed_apis: list[str] | None = None) -> dict:
    """Return a PipelineError dict with the failing step name and message.

    Args:
        step:        One of "Preference", "Dedup", "Merger", "Classifier",
                     "Synthesis", "Formatter".
        message:     Human-readable description of the failure.
        failed_apis: Optional list of API source names that raised errors
                     (e.g. ["NYT", "GNews"]).  Included only when non-empty.

    Returns:
        ``{ "error": { "step": ..., "message": ..., "failed_apis": [...] } }``
    """
    error: dict = {"step": step, "message": message}
    if failed_apis:
        error["failed_apis"] = failed_apis
    return {"error": error}


# ---------------------------------------------------------------------------
# Task 8.1 — run_full_pipeline
# ---------------------------------------------------------------------------

def run_full_pipeline(user_preferences: str = "", geographic_interest: str = "") -> dict:
    """Run the complete 6-agent pipeline and return a DashboardPayload dict.

    Pipeline sequence:
        1. Preference_Agent (mode="full")
        2. Hash dedup check — return cached payload if article set unchanged
        3. Dedup_Agent
        4. Merger_Agent
        5. Classifier_Agent
        6. Synthesis_Agent
        7. Formatter_Agent

    Args:
        user_preferences:   Free-form interest string, e.g. "AI, startups, investing".
        geographic_interest: Geographic focus, e.g. "United States".

    Returns:
        On success: a DashboardPayload dict with keys ``top_stories``,
        ``tailored_stories``, and ``metadata``.
        On failure: a PipelineError dict with key ``error`` containing
        ``step``, ``message``, and optionally ``failed_apis``.

    Requirements: 2.3, 2.4, 2.5, 14.1, 14.4
    """
    global _cached_payload

    # ------------------------------------------------------------------
    # Step 1: Preference_Agent
    # ------------------------------------------------------------------
    logger.info("Step 1: Preference_Agent starting (mode=full, prefs=%r, geo=%r)",
                user_preferences, geographic_interest)
    try:
        preference_output = run_preference_agent(user_preferences, geographic_interest, mode="full")
    except Exception as exc:
        logger.error("Step 1 Preference_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Preference", str(exc))

    articles: list[dict] = preference_output.get("articles", [])
    failed_apis: list[str] = preference_output.get("failed_apis", [])
    # Defensive: filter out any non-dict items the LLM normalization may have introduced
    articles = [a for a in articles if isinstance(a, dict)]
    logger.info("Step 1 done: %d articles, failed_apis=%s", len(articles), failed_apis)

    # If both APIs failed and we have no articles, surface the error now.
    if not articles and failed_apis:
        return _pipeline_error(
            "Preference",
            "Both APIs unavailable — no articles retrieved.",
            failed_apis,
        )

    # ------------------------------------------------------------------
    # Step 2: Content-hash dedup (Requirements 2.3, 2.4, 2.5)
    # ------------------------------------------------------------------
    article_urls: list[str] = [
        a.get("source_url", "") for a in articles if a.get("source_url")
    ]
    new_hash = compute_hash(article_urls)

    if is_duplicate(new_hash) and _cached_payload is not None:
        # Article set has not changed — return the last cached payload.
        logger.info("Content hash unchanged — returning cached payload (skipping pipeline)")
        return _cached_payload

    # New content detected — persist the hash for future dedup checks.
    store_hash(new_hash)

    # ------------------------------------------------------------------
    # Step 3: Dedup_Agent
    # ------------------------------------------------------------------
    logger.info("Step 3: Dedup_Agent starting")
    try:
        dedup_output = run_dedup_agent(articles)
    except Exception as exc:
        logger.error("Step 3 Dedup_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Dedup", str(exc))
    logger.info("Step 3 done: %d pairs, %d unique", len(dedup_output.get("duplicate_pairs",[])), len(dedup_output.get("unique_articles",[])))

    # ------------------------------------------------------------------
    # Step 4: Merger_Agent
    # ------------------------------------------------------------------
    logger.info("Step 4: Merger_Agent starting")
    try:
        merger_output = run_merger_agent(
            duplicate_pairs=dedup_output.get("duplicate_pairs", []),
            unique_articles=dedup_output.get("unique_articles", []),
        )
    except Exception as exc:
        logger.error("Step 4 Merger_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Merger", str(exc))
    logger.info("Step 4 done: %d articles", len(merger_output.get("articles",[])))

    # ------------------------------------------------------------------
    # Step 5: Classifier_Agent
    # ------------------------------------------------------------------
    logger.info("Step 5: Classifier_Agent starting")
    try:
        classifier_output = run_classifier_agent(
            articles=merger_output.get("articles", []),
            user_preferences=user_preferences,
            geographic_interest=geographic_interest,
        )
    except Exception as exc:
        logger.error("Step 5 Classifier_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Classifier", str(exc))
    logger.info("Step 5 done: %d top, %d tailored", len(classifier_output.get("top_stories",[])), len(classifier_output.get("tailored_stories",[])))

    # Safety net: remove any article from tailored that also appears in top stories.
    top_urls = {a.get("source_url") for a in classifier_output.get("top_stories", []) if a.get("source_url")}
    classifier_output["tailored_stories"] = [
        a for a in classifier_output.get("tailored_stories", [])
        if a.get("source_url") not in top_urls
    ]

    # ------------------------------------------------------------------
    # Step 6: Synthesis_Agent
    # ------------------------------------------------------------------
    logger.info("Step 6: Synthesis_Agent starting")
    try:
        synthesis_output = run_synthesis_agent(
            top_stories=classifier_output.get("top_stories", []),
            tailored_stories=classifier_output.get("tailored_stories", []),
            user_preferences=user_preferences,
            geographic_interest=geographic_interest,
        )
    except Exception as exc:
        logger.error("Step 6 Synthesis_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Synthesis", str(exc))
    logger.info("Step 6 done")

    # ------------------------------------------------------------------
    # Step 7: Formatter_Agent
    # ------------------------------------------------------------------
    logger.info("Step 7: Formatter_Agent starting")
    try:
        scheduler_state = get_scheduler_state()
        formatter_output_str = run_formatter_agent(
            top_stories=synthesis_output.get("top_stories", []),
            tailored_stories=synthesis_output.get("tailored_stories", []),
            scheduler_state=scheduler_state,
        )
        payload: dict = json.loads(formatter_output_str)
    except Exception as exc:
        logger.error("Step 7 Formatter_Agent exception:\n%s", traceback.format_exc())
        return _pipeline_error("Formatter", str(exc))

    # ------------------------------------------------------------------
    # Cache and return the successful payload
    # ------------------------------------------------------------------
    _cached_payload = payload
    return payload


# ---------------------------------------------------------------------------
# Task 8.2 — run_tailored_pipeline
# ---------------------------------------------------------------------------

def run_tailored_pipeline(user_preferences: str = "", geographic_interest: str = "") -> dict:
    """Run a preference-only pipeline and merge results with cached top_stories.

    Args:
        user_preferences:   Free-form interest string, e.g. "AI, startups, investing".
        geographic_interest: Geographic focus, e.g. "United States".

    Returns:
        On success: a DashboardPayload dict — ``top_stories`` from cache, fresh
        ``tailored_stories``, and updated ``metadata``.
        On failure: a PipelineError dict.

    Requirements: 8.2, 8.3
    """
    global _cached_payload

    # ------------------------------------------------------------------
    # Guard: if no cached top_stories exist, run the full pipeline instead.
    # ------------------------------------------------------------------
    if _cached_payload is None or not _cached_payload.get("top_stories"):
        return run_full_pipeline(user_preferences, geographic_interest)

    cached_top_stories: list[dict] = _cached_payload["top_stories"]

    # ------------------------------------------------------------------
    # Step 1: Preference_Agent (tailored_only — Requirement 8.3)
    # ------------------------------------------------------------------
    try:
        preference_output = run_preference_agent(
            user_preferences, geographic_interest, mode="tailored_only"
        )
    except Exception as exc:
        return _pipeline_error("Preference", str(exc))

    articles: list[dict] = preference_output.get("articles", [])
    failed_apis: list[str] = preference_output.get("failed_apis", [])
    # Defensive: filter out any non-dict items
    articles = [a for a in articles if isinstance(a, dict)]

    if not articles and failed_apis:
        return _pipeline_error(
            "Preference",
            "Both APIs unavailable — no tailored articles retrieved.",
            failed_apis,
        )

    # ------------------------------------------------------------------
    # Step 2: Dedup_Agent
    # ------------------------------------------------------------------
    try:
        dedup_output = run_dedup_agent(articles)
    except Exception as exc:
        return _pipeline_error("Dedup", str(exc))

    # ------------------------------------------------------------------
    # Step 3: Merger_Agent
    # ------------------------------------------------------------------
    try:
        merger_output = run_merger_agent(
            duplicate_pairs=dedup_output.get("duplicate_pairs", []),
            unique_articles=dedup_output.get("unique_articles", []),
        )
    except Exception as exc:
        return _pipeline_error("Merger", str(exc))

    # ------------------------------------------------------------------
    # Step 4: Classifier_Agent
    # ------------------------------------------------------------------
    try:
        classifier_output = run_classifier_agent(
            articles=merger_output.get("articles", []),
            user_preferences=user_preferences,
            geographic_interest=geographic_interest,
        )
    except Exception as exc:
        return _pipeline_error("Classifier", str(exc))

    # Remove any tailored article whose URL already appears in the cached top stories
    # that will actually be shown in the UI.
    cached_top_urls = {a.get("source_url") for a in cached_top_stories if a.get("source_url")}
    classifier_output["tailored_stories"] = [
        a for a in classifier_output.get("tailored_stories", [])
        if a.get("source_url") not in cached_top_urls
    ]

    # ------------------------------------------------------------------
    # Step 5: Synthesis_Agent
    # ------------------------------------------------------------------
    try:
        synthesis_output = run_synthesis_agent(
            top_stories=classifier_output.get("top_stories", []),
            tailored_stories=classifier_output.get("tailored_stories", []),
            user_preferences=user_preferences,
            geographic_interest=geographic_interest,
        )
    except Exception as exc:
        return _pipeline_error("Synthesis", str(exc))

    # ------------------------------------------------------------------
    # Step 6: Formatter_Agent
    # Merge fresh tailored_stories with cached top_stories (Requirement 8.2)
    # ------------------------------------------------------------------
    try:
        scheduler_state = get_scheduler_state()
        formatter_output_str = run_formatter_agent(
            top_stories=cached_top_stories,
            tailored_stories=synthesis_output.get("tailored_stories", []),
            scheduler_state=scheduler_state,
        )
        payload: dict = json.loads(formatter_output_str)
    except Exception as exc:
        return _pipeline_error("Formatter", str(exc))

    # Update the cache so subsequent tailored runs see the latest tailored stories.
    _cached_payload = payload
    return payload
