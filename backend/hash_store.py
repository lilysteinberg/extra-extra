"""
hash_store.py — SQLite-backed content hash persistence.

Auto-creates content_hashes.db (relative to this module) and the
content_hashes table on first import.

Schema:
    CREATE TABLE IF NOT EXISTS content_hashes (
        id         INTEGER PRIMARY KEY,
        hash       TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

Functions (added in task 2.2):
    compute_hash, get_stored_hash, store_hash, is_duplicate
"""

import hashlib
import os
import sqlite3
from datetime import datetime, timezone

# Resolve DB path relative to this module so it works regardless of cwd.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(_MODULE_DIR, "content_hashes.db")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS content_hashes (
    id         INTEGER PRIMARY KEY,
    hash       TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def _get_connection() -> sqlite3.Connection:
    """Return a new connection to the SQLite database."""
    return sqlite3.connect(DB_PATH)


def _init_db() -> None:
    """Create the database file and table if they do not already exist."""
    with _get_connection() as conn:
        conn.execute(_CREATE_TABLE_SQL)
        conn.commit()


# Auto-initialize on import.
_init_db()


def compute_hash(article_urls: list[str]) -> str:
    """Compute MD5 hash of sorted, joined article URLs.

    Sorting ensures the hash is deterministic regardless of the order
    in which URLs appear in the input list.

    Args:
        article_urls: A list of article URL strings.

    Returns:
        A hex-encoded MD5 digest string.
    """
    joined = "".join(sorted(article_urls))
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def get_stored_hash() -> str | None:
    """Return the most recently stored hash, or None if the table is empty.

    "Most recent" is determined by the highest ``id`` value (insertion order).

    Returns:
        The stored hash string, or None if no hash has been stored yet.
    """
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT hash FROM content_hashes ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return row[0] if row is not None else None


def store_hash(hash_value: str) -> None:
    """Delete all existing rows and insert the new hash with an ISO-8601 timestamp.

    Keeping only one row at a time ensures the table never grows unbounded
    and ``get_stored_hash`` always returns the single current hash.

    Args:
        hash_value: The hex-encoded hash string to persist.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        conn.execute("DELETE FROM content_hashes")
        conn.execute(
            "INSERT INTO content_hashes (hash, created_at) VALUES (?, ?)",
            (hash_value, created_at),
        )
        conn.commit()


def is_duplicate(new_hash: str) -> bool:
    """Return True if new_hash matches the currently stored hash.

    Args:
        new_hash: The hash to compare against the stored value.

    Returns:
        True when the hashes match (content unchanged), False otherwise
        (including when no hash has been stored yet).
    """
    stored = get_stored_hash()
    return stored is not None and stored == new_hash
