"""
APScheduler background refresh for the Extra! Extra! news dashboard.

Configures a BackgroundScheduler that triggers a full pipeline refresh every
6 hours (21600 seconds).  The scheduler runs in-process — no separate worker
process is needed.

Public API:
    start_scheduler()      — start the background scheduler (call on Flask startup)
    stop_scheduler()       — stop the background scheduler (call on Flask shutdown)
    get_scheduler_state()  — return current scheduler metadata for the Formatter_Agent

Requirements: 8.1, 8.4, 13.2, 13.4
"""

from __future__ import annotations

from datetime import datetime, timezone, date
from typing import Optional

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

# ---------------------------------------------------------------------------
# Module-level constant (Requirement 8.4, 13.4)
# ---------------------------------------------------------------------------

REFRESH_INTERVAL_SECONDS: int = 21600  # 6 hours

# ---------------------------------------------------------------------------
# Internal state
# ---------------------------------------------------------------------------

# The single BackgroundScheduler instance for this process.
_scheduler: BackgroundScheduler = BackgroundScheduler()

# Tracks how many successful pipeline runs have completed today.
# Reset to 0 at midnight by _reset_daily_count().
_refresh_count_today: int = 0

# The calendar date on which _refresh_count_today was last reset.
# Used to detect day rollovers without a separate midnight job.
_count_date: date = datetime.now(timezone.utc).date()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _maybe_reset_daily_count() -> None:
    """Reset _refresh_count_today to 0 if the UTC date has changed.

    Called at the start of every scheduled job execution so the counter
    rolls over at midnight UTC without requiring a separate cron job.
    """
    global _refresh_count_today, _count_date
    today = datetime.now(timezone.utc).date()
    if today != _count_date:
        _refresh_count_today = 0
        _count_date = today


def _scheduled_refresh_job() -> None:
    """Job function executed by the BackgroundScheduler every 6 hours.

    Uses a lazy import of ``run_full_pipeline`` from ``pipeline`` to avoid
    circular import issues at module load time (scheduler.py is imported by
    app.py, which is also imported by pipeline.py indirectly).

    On a successful pipeline run, increments ``_refresh_count_today``.
    Errors are caught and logged so a single failure does not stop the
    scheduler from firing on the next interval.

    Requirements: 8.1, 13.2
    """
    global _refresh_count_today

    # Roll over the daily counter if the date has changed (midnight reset).
    _maybe_reset_daily_count()

    try:
        # Lazy import to avoid circular imports (scheduler → pipeline → agents
        # → scheduler would create a cycle if imported at module level).
        from pipeline import run_full_pipeline  # noqa: PLC0415

        # Default: no preferences → general interest only
        # (Requirement 8.1: automatic refresh uses default preferences)
        run_full_pipeline()

        # Increment the daily counter on success (Requirement 13.2)
        _refresh_count_today += 1

    except Exception as exc:  # pylint: disable=broad-except
        # Log the error but do not re-raise — the scheduler must keep running
        # so subsequent intervals are not skipped.
        print(f"[scheduler] Scheduled refresh failed: {exc}")


# ---------------------------------------------------------------------------
# Public lifecycle functions
# ---------------------------------------------------------------------------


def start_scheduler() -> None:
    """Start the APScheduler BackgroundScheduler.

    Adds the 6-hour interval refresh job (if not already present) and starts
    the scheduler.  Safe to call multiple times — subsequent calls are no-ops
    if the scheduler is already running.

    Intended to be called from the Flask app factory / startup hook.

    Requirements: 8.1
    """
    if _scheduler.running:
        return

    # Add the refresh job with an IntervalTrigger of REFRESH_INTERVAL_SECONDS.
    # ``replace_existing=True`` prevents duplicate jobs if start_scheduler()
    # is called more than once before the scheduler is stopped.
    _scheduler.add_job(
        func=_scheduled_refresh_job,
        trigger=IntervalTrigger(seconds=REFRESH_INTERVAL_SECONDS),
        id="full_pipeline_refresh",
        name="Full pipeline refresh (every 6 hours)",
        replace_existing=True,
    )

    _scheduler.start()


def increment_refresh_count() -> None:
    """Increment the daily refresh counter for a manual pipeline run."""
    global _refresh_count_today
    _maybe_reset_daily_count()
    _refresh_count_today += 1


def stop_scheduler() -> None:
    """Stop the APScheduler BackgroundScheduler.

    Gracefully shuts down the scheduler, waiting for any currently running
    jobs to complete.  Safe to call when the scheduler is not running.

    Intended to be called from the Flask app teardown / shutdown hook.
    """
    if _scheduler.running:
        _scheduler.shutdown(wait=True)


# ---------------------------------------------------------------------------
# State introspection
# ---------------------------------------------------------------------------


def get_scheduler_state() -> dict:
    """Return current scheduler metadata for use by the Formatter_Agent.

    Computes ``next_refresh_in_seconds`` from the next scheduled run time.
    If the scheduler is not running or no job is found, returns 0 for the
    countdown and None for the next run time.

    Returns:
        A dict with the following keys:

        ``next_run_time`` (str | None):
            ISO-8601 UTC timestamp of the next scheduled refresh, or None
            if the scheduler is not running or no job is scheduled.

        ``next_refresh_in_seconds`` (int):
            Seconds until the next scheduled refresh.  0 if the scheduler
            is not running or the next run time cannot be determined.

        ``refresh_count_today`` (int):
            Number of successful pipeline runs completed today (resets at
            midnight UTC).

    Requirements: 8.4, 13.1, 13.4
    """
    # Roll over the daily counter if the date has changed before reporting.
    _maybe_reset_daily_count()

    next_run_time_iso: Optional[str] = None
    next_refresh_in_seconds: int = 0

    if _scheduler.running:
        job = _scheduler.get_job("full_pipeline_refresh")
        if job is not None and job.next_run_time is not None:
            next_run_dt: datetime = job.next_run_time
            next_run_time_iso = next_run_dt.isoformat()

            # Compute seconds until next run (floor to 0 if already past)
            now_utc = datetime.now(timezone.utc)
            # Ensure both datetimes are timezone-aware for subtraction
            if next_run_dt.tzinfo is None:
                next_run_dt = next_run_dt.replace(tzinfo=timezone.utc)
            delta_seconds = (next_run_dt - now_utc).total_seconds()
            next_refresh_in_seconds = max(0, int(delta_seconds))

    return {
        "next_run_time": next_run_time_iso,
        "next_refresh_in_seconds": next_refresh_in_seconds,
        "refresh_count_today": _refresh_count_today,
    }
