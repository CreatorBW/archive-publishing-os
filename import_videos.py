#!/usr/bin/env python3
"""
Import src_all_videos.json into SQLite.

Input:
    src_all_videos.json

Output:
    archive.db

Run:
    python import_videos.py --input src_all_videos.json
"""

import argparse
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv
import os


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    value = str(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def parse_int(value: Any) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(value)
    except Exception:
        return 0


def parse_iso8601_duration_seconds(duration: str) -> int:
    """
    Converts YouTube ISO8601 duration like PT1H2M30S / PT2M25S / PT20S to seconds.
    """
    if not duration:
        return 0

    pattern = re.compile(
        r"PT"
        r"(?:(?P<hours>\d+)H)?"
        r"(?:(?P<minutes>\d+)M)?"
        r"(?:(?P<seconds>\d+)S)?"
    )

    match = pattern.fullmatch(duration)
    if not match:
        return 0

    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)

    return hours * 3600 + minutes * 60 + seconds


def duration_bucket(seconds: int) -> str:
    if seconds <= 0:
        return "unknown"
    if seconds < 60:
        return "under_1_min"
    if seconds < 180:
        return "1_to_3_min"
    if seconds < 600:
        return "3_to_10_min"
    if seconds < 1800:
        return "10_to_30_min"
    return "30_min_plus"


def year_from_published_at(published_at: str) -> str:
    if not published_at or len(published_at) < 4:
        return ""
    return published_at[:4]


def classify_lane(title: str, description: str, tags: list) -> str:
    """
    First-pass metadata-only lane classification.
    This is intentionally simple and explainable.
    Later we improve using transcripts.
    """
    text = " ".join([
        title or "",
        description or "",
        " ".join(tags or []),
    ]).lower()

    politics_terms = [
        "modi", "rahul", "congress", "bjp", "kejriwal", "amit shah", "election",
        "lok sabha", "rajya sabha", "parliament", "uddhav", "yogi", "owaisi",
        "mamata", "pinarayi", "siddaramaiah", "dk shivakumar", "karnataka",
        "kerala", "delhi cm", "chief minister", "prime minister", "pm "
    ]

    markets_terms = [
        "sensex", "nifty", "stock", "stocks", "market", "markets", "share",
        "shares", "bse", "nse", "trading", "ipo", "investors", "mutual fund",
        "banknifty", "opening bell", "closing bell"
    ]

    economy_terms = [
        "rbi", "inflation", "gdp", "economy", "economic", "budget",
        "finance minister", "tax", "gst", "rupee", "crude", "oil price",
        "rate cut", "repo rate"
    ]

    corporate_terms = [
        "ceo", "founder", "startup", "company", "earnings", "results",
        "tcs", "infosys", "reliance", "adani", "tata", "hdfc", "sbi",
        "paytm", "byju", "zomato", "swiggy"
    ]

    global_terms = [
        "trump", "biden", "putin", "russia", "ukraine", "china", "pakistan",
        "us ", "usa", "united states", "israel", "gaza", "iran", "unsc"
    ]

    incident_terms = [
        "attack", "blast", "accident", "killed", "death", "dies", "crash",
        "collapse", "fire", "flood", "earthquake", "rescue", "terror",
        "pulwama", "encounter"
    ]

    tech_terms = [
        "whatsapp", "google", "apple", "meta", "facebook", "twitter", "x ",
        "ai", "chatgpt", "openai", "microsoft", "android", "iphone",
        "technology", "tech"
    ]

    def has_any(terms):
        return any(term in text for term in terms)

    # Priority matters. A "market crash" should be markets, not incident.
    if has_any(markets_terms):
        return "Markets"
    if has_any(economy_terms):
        return "Economy"
    if has_any(corporate_terms):
        return "Corporate"
    if has_any(politics_terms):
        return "Politics"
    if has_any(global_terms):
        return "Global"
    if has_any(tech_terms):
        return "Technology"
    if has_any(incident_terms):
        return "Breaking / Incident"

    return "General News"


def compute_republish_score(
    view_count: int,
    like_count: int,
    comment_count: int,
    duration_seconds: int,
    tag_count: int,
    description_length: int,
    has_maxres_thumbnail: bool,
    lane: str,
) -> float:
    """
    First-pass score. Metadata-only.
    We want candidates with historical proof, decent metadata, usable duration, and archive relevance.
    """
    score = 0.0

    # Views: capped so one viral video does not dominate everything.
    if view_count > 0:
        score += min(40.0, (view_count ** 0.5) / 10)

    # Engagement.
    if view_count > 0:
        like_rate = like_count / view_count
        comment_rate = comment_count / view_count
        score += min(15.0, like_rate * 1000)
        score += min(10.0, comment_rate * 2000)

    # Duration sweet spot.
    if 45 <= duration_seconds <= 600:
        score += 15
    elif duration_seconds < 45:
        score += 8
    elif duration_seconds <= 1800:
        score += 6

    # Metadata richness.
    if tag_count >= 8:
        score += 8
    elif tag_count >= 4:
        score += 4

    if description_length >= 300:
        score += 6
    elif description_length >= 120:
        score += 3

    if has_maxres_thumbnail:
        score += 6

    # Strategic lanes.
    if lane in {"Markets", "Economy", "Corporate", "Politics"}:
        score += 10
    elif lane in {"Global", "Technology"}:
        score += 6
    elif lane == "Breaking / Incident":
        score += 3

    return round(score, 2)


def connect_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            url TEXT,
            title_original TEXT,
            description_original TEXT,
            published_at TEXT,
            published_year TEXT,
            tags_json TEXT,
            category_id TEXT,
            duration_iso TEXT,
            duration_seconds INTEGER,
            duration_bucket TEXT,
            view_count INTEGER,
            like_count INTEGER,
            comment_count INTEGER,
            favorite_count INTEGER,
            thumbnails_json TEXT,
            best_thumbnail_url TEXT,
            has_maxres_thumbnail INTEGER,
            captions_json TEXT,
            has_captions_field INTEGER,
            metadata_lane TEXT,
            republish_score REAL,
            raw_json TEXT,
            imported_at TEXT
        );

        CREATE TABLE IF NOT EXISTS ai_metadata (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            model TEXT,
            prompt_version TEXT,
            generated_title TEXT,
            generated_description TEXT,
            generated_tags_json TEXT,
            recommended_playlist TEXT,
            recommended_lane TEXT,
            thumbnail_text TEXT,
            confidence REAL,
            created_at TEXT,
            FOREIGN KEY(video_id) REFERENCES videos(video_id)
        );

        CREATE TABLE IF NOT EXISTS publish_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            target_channel_id TEXT,
            playlist_id TEXT,
            playlist_name TEXT,
            title_final TEXT,
            description_final TEXT,
            tags_final_json TEXT,
            category_id TEXT,
            privacy_status TEXT,
            publish_at TEXT,
            video_file_path TEXT,
            thumbnail_file_path TEXT,
            status TEXT DEFAULT 'draft',
            youtube_video_id TEXT,
            youtube_url TEXT,
            error TEXT,
            created_at TEXT,
            updated_at TEXT,
            FOREIGN KEY(video_id) REFERENCES videos(video_id)
        );

        CREATE TABLE IF NOT EXISTS playlists (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lane TEXT,
            playlist_name TEXT,
            youtube_playlist_id TEXT,
            is_active INTEGER DEFAULT 1
        );

        CREATE INDEX IF NOT EXISTS idx_videos_year ON videos(published_year);
        CREATE INDEX IF NOT EXISTS idx_videos_lane ON videos(metadata_lane);
        CREATE INDEX IF NOT EXISTS idx_videos_score ON videos(republish_score);
        CREATE INDEX IF NOT EXISTS idx_videos_views ON videos(view_count);
        """
    )
    conn.commit()


def seed_playlists(conn: sqlite3.Connection) -> None:
    existing = conn.execute("SELECT COUNT(*) FROM playlists").fetchone()[0]
    if existing > 0:
        return

    default_playlists = [
        ("Politics", "India Political Archive", ""),
        ("Markets", "Stock Market Archive", ""),
        ("Economy", "India Economy Archive", ""),
        ("Corporate", "India Inc Archive", ""),
        ("Global", "World News Archive", ""),
        ("Technology", "Tech & Startups Archive", ""),
        ("Breaking / Incident", "Breaking News Archive", ""),
        ("General News", "ET News Archive", ""),
    ]

    conn.executemany(
        """
        INSERT INTO playlists (lane, playlist_name, youtube_playlist_id, is_active)
        VALUES (?, ?, ?, 1)
        """,
        default_playlists,
    )
    conn.commit()


def import_videos(input_path: Path, db_path: Path) -> None:
    print(f"Reading: {input_path}")
    data = json.loads(input_path.read_text(encoding="utf-8"))

    generated_at = data.get("generated_at", "")
    total_videos_declared = data.get("total_videos", "")
    videos = data.get("videos", [])

    print(f"Generated at: {generated_at}")
    print(f"Declared total videos: {total_videos_declared}")
    print(f"Videos found in JSON: {len(videos)}")

    conn = connect_db(db_path)
    create_schema(conn)
    seed_playlists(conn)

    rows = []
    seen = set()

    for item in videos:
        video_id = clean_text(item.get("video_id") or item.get("id"))

        if not video_id:
            continue

        if video_id in seen:
            continue

        seen.add(video_id)

        title = clean_text(item.get("title"))
        description = clean_text(item.get("description"))
        published_at = clean_text(item.get("published_at"))
        published_year = year_from_published_at(published_at)

        tags = item.get("tags") or []
        if not isinstance(tags, list):
            tags = []

        stats = item.get("stats") or {}
        thumbnails = item.get("thumbnails") or {}
        captions = item.get("captions") or []

        duration_iso = clean_text(item.get("duration"))
        duration_seconds = parse_iso8601_duration_seconds(duration_iso)

        view_count = parse_int(stats.get("viewCount"))
        like_count = parse_int(stats.get("likeCount"))
        comment_count = parse_int(stats.get("commentCount"))
        favorite_count = parse_int(stats.get("favoriteCount"))

        has_maxres_thumbnail = 1 if "maxres" in thumbnails else 0

        best_thumbnail_url = ""
        for quality in ["maxres", "standard", "high", "medium", "default"]:
            if isinstance(thumbnails.get(quality), dict) and thumbnails[quality].get("url"):
                best_thumbnail_url = thumbnails[quality]["url"]
                break

        lane = classify_lane(title, description, tags)

        score = compute_republish_score(
            view_count=view_count,
            like_count=like_count,
            comment_count=comment_count,
            duration_seconds=duration_seconds,
            tag_count=len(tags),
            description_length=len(description),
            has_maxres_thumbnail=bool(has_maxres_thumbnail),
            lane=lane,
        )

        rows.append(
            (
                video_id,
                clean_text(item.get("url") or f"https://www.youtube.com/watch?v={video_id}"),
                title,
                description,
                published_at,
                published_year,
                json.dumps(tags, ensure_ascii=False),
                clean_text(item.get("category_id")),
                duration_iso,
                duration_seconds,
                duration_bucket(duration_seconds),
                view_count,
                like_count,
                comment_count,
                favorite_count,
                json.dumps(thumbnails, ensure_ascii=False),
                best_thumbnail_url,
                has_maxres_thumbnail,
                json.dumps(captions, ensure_ascii=False),
                1 if captions else 0,
                lane,
                score,
                json.dumps(item, ensure_ascii=False),
                now_iso(),
            )
        )

    conn.executemany(
        """
        INSERT OR REPLACE INTO videos (
            video_id,
            url,
            title_original,
            description_original,
            published_at,
            published_year,
            tags_json,
            category_id,
            duration_iso,
            duration_seconds,
            duration_bucket,
            view_count,
            like_count,
            comment_count,
            favorite_count,
            thumbnails_json,
            best_thumbnail_url,
            has_maxres_thumbnail,
            captions_json,
            has_captions_field,
            metadata_lane,
            republish_score,
            raw_json,
            imported_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    conn.commit()

    count = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    print(f"Imported rows: {len(rows)}")
    print(f"Total videos in DB: {count}")

    conn.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to src_all_videos.json")
    parser.add_argument("--db", default="", help="Optional DB path. Defaults to .env DATABASE_PATH or archive.db")
    return parser.parse_args()


def main():
    load_dotenv()

    args = parse_args()
    input_path = Path(args.input).expanduser().resolve()

    db_from_env = os.getenv("DATABASE_PATH", "archive.db")
    db_path = Path(args.db or db_from_env).expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    import_videos(input_path=input_path, db_path=db_path)


if __name__ == "__main__":
    main()
