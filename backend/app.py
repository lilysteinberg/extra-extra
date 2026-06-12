"""
app.py — Flask HTTP server for the Extra! Extra! news dashboard.

Exposes three REST endpoints:

    GET  /dashboard          — run full pipeline; return DashboardPayload JSON
    POST /refresh/tailored   — run tailored pipeline with new preferences
    POST /preferences        — update server-side preferences state

The APScheduler background scheduler is started on app startup and stopped
on process exit via atexit.

Requirements: 8.1, 8.2, 8.5, 12.1, 12.2, 12.4
"""

from __future__ import annotations

import atexit
import logging
import threading
import traceback

from flask import Flask, jsonify, request
from flask_cors import CORS

from pipeline import run_full_pipeline, run_tailored_pipeline
from scheduler import start_scheduler, stop_scheduler, increment_refresh_count

# ---------------------------------------------------------------------------
# Logging — print everything to stdout so it appears in the terminal
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("extra_extra")

# ---------------------------------------------------------------------------
# Flask app setup
# ---------------------------------------------------------------------------

app = Flask(__name__)

# Allow all origins for local development (Requirement 8.5)
CORS(app)

# ---------------------------------------------------------------------------
# Server-side preferences state (module-level)
# ---------------------------------------------------------------------------

_user_preferences: str = ""
_geographic_interest: str = ""

# ---------------------------------------------------------------------------
# Tailored-refresh cancellation flag
#
# A threading.Event is used to signal an in-progress tailored refresh that
# it should be abandoned before a new one starts.  The event is set to
# "cancel" the current run; the new run clears it before proceeding.
# ---------------------------------------------------------------------------

_tailored_refresh_cancel: threading.Event = threading.Event()
_tailored_refresh_lock: threading.Lock = threading.Lock()

# ---------------------------------------------------------------------------
# Scheduler lifecycle
# ---------------------------------------------------------------------------


def _start_scheduler_once() -> None:
    """Start the APScheduler background scheduler (idempotent)."""
    start_scheduler()


def _stop_scheduler_on_exit() -> None:
    """Stop the APScheduler background scheduler on process exit."""
    stop_scheduler()


# Start scheduler when the first request context is available.
# Using with app.app_context() at module level ensures it runs at import time
# when the module is loaded by the Flask dev server or a WSGI host.
with app.app_context():
    _start_scheduler_once()

# Register shutdown hook so the scheduler is stopped cleanly on exit.
atexit.register(_stop_scheduler_on_exit)

# ---------------------------------------------------------------------------
# Helper — detect PipelineError dict
# ---------------------------------------------------------------------------


def _is_pipeline_error(result: dict) -> bool:
    """Return True if *result* is a PipelineError dict (has an "error" key)."""
    return isinstance(result, dict) and "error" in result


# ---------------------------------------------------------------------------
# Endpoint: GET /dashboard
# ---------------------------------------------------------------------------


@app.route("/dashboard", methods=["GET"])
def get_dashboard():
    logger.info("GET /dashboard — prefs=%r geo=%r", _user_preferences, _geographic_interest)
    force = request.args.get("force", "").lower() in ("true", "1", "yes")
    if force:
        from hash_store import store_hash
        store_hash("__forced__")
        logger.info("Force refresh requested — cache invalidated")
    try:
        result = run_full_pipeline(_user_preferences, _geographic_interest)
    except Exception as exc:
        logger.error("Unhandled exception in run_full_pipeline:\n%s", traceback.format_exc())
        return jsonify({"error": {"step": "Pipeline", "message": str(exc)}}), 500

    logger.info("Pipeline result keys: %s", list(result.keys()) if isinstance(result, dict) else type(result))
    if _is_pipeline_error(result):
        logger.error("Pipeline returned error: %s", result)
        return jsonify(result), 500

    return jsonify(result), 200


# ---------------------------------------------------------------------------
# Endpoint: POST /refresh/tailored
# ---------------------------------------------------------------------------


@app.route("/refresh/tailored", methods=["POST"])
def post_refresh_tailored():
    """Run the tailored pipeline with free-form preferences.

    Request body (JSON):
        { "user_preferences": "AI, startups", "geographic_interest": "United States" }

    Requirements: 8.2, 12.1, 12.2, 12.4
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    user_prefs = str(data.get("user_preferences", ""))
    geo = str(data.get("geographic_interest", ""))

    with _tailored_refresh_lock:
        _tailored_refresh_cancel.set()
        _tailored_refresh_cancel.clear()
        result = run_tailored_pipeline(user_prefs, geo)

    if _is_pipeline_error(result):
        return jsonify(result), 500

    increment_refresh_count()
    return jsonify(result), 200


# ---------------------------------------------------------------------------
# Endpoint: POST /preferences
# ---------------------------------------------------------------------------


@app.route("/preferences", methods=["POST"])
def post_preferences():
    """Update the server-side preferences state.

    Request body (JSON):
        { "user_preferences": "AI, startups", "geographic_interest": "United States" }

    Requirements: 8.5, 12.2
    """
    global _user_preferences, _geographic_interest

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Request body must be valid JSON."}), 400

    _user_preferences = str(data.get("user_preferences", ""))
    _geographic_interest = str(data.get("geographic_interest", ""))
    return jsonify({"status": "ok"}), 200


# ---------------------------------------------------------------------------
# Endpoint: GET /preferences
# ---------------------------------------------------------------------------


@app.route("/preferences", methods=["GET"])
def get_preferences():
    """Return the current server-side preferences state."""
    return jsonify({
        "user_preferences": _user_preferences,
        "geographic_interest": _geographic_interest,
    }), 200


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000, use_reloader=False)
