#!/usr/bin/env python3
"""
Create the largest possible demo SQLite DB under a target size.

Purpose:
- GitHub hard file limit is 100 MB.
- This creates archive_demo_under_95mb.db from archive.db.
- Keeps highest-value videos first using republish_score + views.
- Preserves ai_metadata and publish_jobs only for retained videos.
- Iteratively trims until DB is below target size.

Run:
    python create_max_demo_db.py

Optional:
    python create_max_demo_db.py --target-mb 95
"""

import argparse
import shutil
import sqlite3
from pathlib import Path


SOURCE_DB = "archive.db"
OUTPUT_DB = "archive_demo_under_95mb.db"


def size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return path.stat().st_size / (1024 * 1024)


def connect(path: Path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def get_video_count(conn) -> int:
    return conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]


def vacuum(conn):
    conn.execute("VACUUM")
    conn.commit()


def delete_to_limit(conn, keep_count: int):
    """
    Keeps top N videos by score/views, deletes the rest.
    Also cleans dependent tables.
    """
    keep_ids = [
        row["video_id"]
        for row in conn.execute(
            """
            SELECT video_id
            FROM videos
            ORDER BY
                republish_score DESC,
                view_count DESC,
                comment_count DESC,
                like_count DESC,
                published_at DESC
            LIMIT ?
            """,
            (keep_count,),
        ).fetchall()
    ]

    if not keep_ids:
        raise RuntimeError("No videos selected to keep.")

    conn.execute("DROP TABLE IF EXISTS keep_video_ids")
    conn.execute("CREATE TEMP TABLE keep_video_ids (video_id TEXT PRIMARY KEY)")

    conn.executemany(
        "INSERT INTO keep_video_ids (video_id) VALUES (?)",
        [(video_id,) for video_id in keep_ids],
    )

    # Delete videos not retained
    conn.execute(
        """
        DELETE FROM videos
        WHERE video_id NOT IN (
            SELECT video_id FROM keep_video_ids
        )
        """
    )

    # Clean AI metadata if table exists
    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }

    if "ai_metadata" in tables:
        conn.execute(
            """
            DELETE FROM ai_metadata
            WHERE video_id NOT IN (
                SELECT video_id FROM keep_video_ids
            )
            """
        )

    if "publish_jobs" in tables:
        conn.execute(
            """
            DELETE FROM publish_jobs
            WHERE video_id NOT IN (
                SELECT video_id FROM keep_video_ids
            )
            """
        )

    conn.commit()
    vacuum(conn)


def create_demo_db(source: Path, output: Path, target_mb: float, safety_margin_mb: float):
    if not source.exists():
        raise FileNotFoundError(f"Source DB not found: {source}")

    if output.exists():
        output.unlink()

    shutil.copy2(source, output)

    print(f"Copied {source} → {output}")
    print(f"Initial output size: {size_mb(output):.2f} MB")

    conn = connect(output)

    total_videos = get_video_count(conn)
    print(f"Initial videos: {total_videos:,}")

    hard_target = target_mb - safety_margin_mb

    if size_mb(output) <= hard_target:
        print(f"Already below target: {size_mb(output):.2f} MB")
        conn.close()
        return

    low = 1
    high = total_videos
    best_keep = 1
    best_size = None

    print()
    print(f"Target size: {hard_target:.2f} MB")
    print("Searching maximum keep count...")

    # Binary search by creating fresh copies each time.
    # This is slower than deleting in place, but safer and accurate.
    attempt = 0

    while low <= high:
        attempt += 1
        mid = (low + high) // 2

        temp_db = Path(f"{output.stem}.tmp.db")
        if temp_db.exists():
            temp_db.unlink()

        shutil.copy2(source, temp_db)
        temp_conn = connect(temp_db)

        delete_to_limit(temp_conn, mid)
        temp_conn.close()

        current_size = size_mb(temp_db)

        print(
            f"Attempt {attempt}: keep={mid:,} videos → {current_size:.2f} MB"
        )

        if current_size <= hard_target:
            best_keep = mid
            best_size = current_size
            low = mid + 1
        else:
            high = mid - 1

        temp_db.unlink(missing_ok=True)

    print()
    print(f"Best keep count: {best_keep:,} videos")
    print(f"Estimated DB size: {best_size:.2f} MB")

    # Recreate final output cleanly with best_keep
    conn.close()
    output.unlink(missing_ok=True)
    shutil.copy2(source, output)

    final_conn = connect(output)
    delete_to_limit(final_conn, best_keep)
    final_count = get_video_count(final_conn)
    final_conn.close()

    final_size = size_mb(output)

    print()
    print("=" * 80)
    print("DONE")
    print(f"Output DB:       {output}")
    print(f"Final videos:    {final_count:,}")
    print(f"Final size:      {final_size:.2f} MB")
    print(f"GitHub safe:     {final_size < 100}")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=SOURCE_DB)
    parser.add_argument("--output", default=OUTPUT_DB)
    parser.add_argument("--target-mb", type=float, default=100.0)
    parser.add_argument(
        "--safety-margin-mb",
        type=float,
        default=5.0,
        help="Keep DB this many MB below target. Default creates <95 MB DB.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    create_demo_db(
        source=Path(args.source),
        output=Path(args.output),
        target_mb=args.target_mb,
        safety_margin_mb=args.safety_margin_mb,
    )


if __name__ == "__main__":
    main()
