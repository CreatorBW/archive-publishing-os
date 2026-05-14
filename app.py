#!/usr/bin/env python3
"""
Archive Publishing OS - Streamlit UI

Run:
    streamlit run app.py
"""

import json
import os
import sqlite3
from pathlib import Path
import time

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from ai_metadata import generate_ai_metadata


load_dotenv()

def get_config(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return os.getenv(key, default)

APP_NAME = get_config("APP_NAME", "Archive Publishing OS")
DATABASE_PATH = get_config("DATABASE_PATH", "archive.db")

# -----------------------------
# DB helpers
# -----------------------------

def get_conn():
    return sqlite3.connect(DATABASE_PATH, check_same_thread=False)


@st.cache_data(ttl=30)
def load_summary():
    conn = get_conn()

    summary = {}

    summary["total_videos"] = conn.execute("SELECT COUNT(*) FROM videos").fetchone()[0]
    summary["total_views"] = conn.execute("SELECT COALESCE(SUM(view_count), 0) FROM videos").fetchone()[0]
    summary["avg_views"] = conn.execute("SELECT COALESCE(AVG(view_count), 0) FROM videos").fetchone()[0]
    summary["max_views"] = conn.execute("SELECT COALESCE(MAX(view_count), 0) FROM videos").fetchone()[0]
    summary["avg_score"] = conn.execute("SELECT COALESCE(AVG(republish_score), 0) FROM videos").fetchone()[0]

    year_df = pd.read_sql_query(
        """
        SELECT published_year, COUNT(*) AS videos
        FROM videos
        WHERE published_year != ''
        GROUP BY published_year
        ORDER BY published_year
        """,
        conn,
    )

    lane_df = pd.read_sql_query(
        """
        SELECT metadata_lane, COUNT(*) AS videos, SUM(view_count) AS views
        FROM videos
        GROUP BY metadata_lane
        ORDER BY videos DESC
        """,
        conn,
    )

    conn.close()

    return summary, year_df, lane_df


@st.cache_data(ttl=30)
def load_filter_options():
    conn = get_conn()

    years = pd.read_sql_query(
        """
        SELECT DISTINCT published_year
        FROM videos
        WHERE published_year != ''
        ORDER BY published_year DESC
        """,
        conn,
    )["published_year"].tolist()

    lanes = pd.read_sql_query(
        """
        SELECT DISTINCT metadata_lane
        FROM videos
        ORDER BY metadata_lane
        """,
        conn,
    )["metadata_lane"].tolist()

    buckets = pd.read_sql_query(
        """
        SELECT DISTINCT duration_bucket
        FROM videos
        ORDER BY duration_bucket
        """,
        conn,
    )["duration_bucket"].tolist()

    conn.close()

    return years, lanes, buckets


def query_videos(
    search_text: str,
    selected_years,
    selected_lanes,
    selected_buckets,
    min_views: int,
    min_score: float,
    limit: int,
    sort_by: str,
):
    conn = get_conn()

    where = []
    params = []

    if search_text:
        where.append(
            """
            (
                title_original LIKE ?
                OR description_original LIKE ?
                OR tags_json LIKE ?
                OR video_id LIKE ?
            )
            """
        )
        like = f"%{search_text}%"
        params.extend([like, like, like, like])

    if selected_years:
        placeholders = ",".join(["?"] * len(selected_years))
        where.append(f"published_year IN ({placeholders})")
        params.extend(selected_years)

    if selected_lanes:
        placeholders = ",".join(["?"] * len(selected_lanes))
        where.append(f"metadata_lane IN ({placeholders})")
        params.extend(selected_lanes)

    if selected_buckets:
        placeholders = ",".join(["?"] * len(selected_buckets))
        where.append(f"duration_bucket IN ({placeholders})")
        params.extend(selected_buckets)

    where.append("view_count >= ?")
    params.append(min_views)

    where.append("republish_score >= ?")
    params.append(min_score)

    where_sql = "WHERE " + " AND ".join(where) if where else ""

    allowed_sort = {
        "Republish score": "republish_score DESC",
        "Views": "view_count DESC",
        "Newest": "published_at DESC",
        "Oldest": "published_at ASC",
        "Duration longest": "duration_seconds DESC",
        "Duration shortest": "duration_seconds ASC",
        "Comments": "comment_count DESC",
        "Likes": "like_count DESC",
    }

    order_sql = allowed_sort.get(sort_by, "republish_score DESC")

    sql = f"""
        SELECT
            video_id,
            best_thumbnail_url,
            title_original,
            published_at,
            published_year,
            metadata_lane,
            duration_seconds,
            duration_bucket,
            view_count,
            like_count,
            comment_count,
            republish_score,
            url
        FROM videos
        {where_sql}
        ORDER BY {order_sql}
        LIMIT ?
    """

    params.append(limit)

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()

    return df


def load_video_detail(video_id: str):
    conn = get_conn()
    df = pd.read_sql_query(
        "SELECT * FROM videos WHERE video_id = ?",
        conn,
        params=[video_id],
    )
    conn.close()

    if df.empty:
        return None

    return df.iloc[0].to_dict()


def get_playlist_for_lane(lane: str):
    conn = get_conn()
    row = conn.execute(
        """
        SELECT playlist_name, youtube_playlist_id
        FROM playlists
        WHERE lane = ? AND is_active = 1
        LIMIT 1
        """,
        [lane],
    ).fetchone()
    conn.close()

    if not row:
        return "", ""

    return row[0], row[1]

def load_video_for_ai(video_id: str):
    detail = load_video_detail(video_id)

    if not detail:
        return None

    try:
        tags = json.loads(detail.get("tags_json") or "[]")
    except Exception:
        tags = []

    detail["tags"] = tags
    return detail


def save_ai_metadata(video_id: str, ai_data: dict, model: str, prompt_version: str = "metadata_v1"):
    conn = get_conn()

    conn.execute(
        """
        INSERT INTO ai_metadata (
            video_id,
            model,
            prompt_version,
            generated_title,
            generated_description,
            generated_tags_json,
            recommended_playlist,
            recommended_lane,
            thumbnail_text,
            confidence,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """,
        (
            video_id,
            model,
            prompt_version,
            ai_data.get("generated_title", ""),
            ai_data.get("generated_description", ""),
            json.dumps(ai_data.get("generated_tags", []), ensure_ascii=False),
            ai_data.get("recommended_playlist", ""),
            ai_data.get("recommended_lane", ""),
            ai_data.get("thumbnail_text", ""),
            float(ai_data.get("confidence", 0.0)),
        ),
    )

    conn.commit()
    conn.close()


def load_latest_ai_metadata(video_id: str):
    conn = get_conn()

    df = pd.read_sql_query(
        """
        SELECT *
        FROM ai_metadata
        WHERE video_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        conn,
        params=[video_id],
    )

    conn.close()

    if df.empty:
        return None

    row = df.iloc[0].to_dict()

    try:
        row["generated_tags"] = json.loads(row.get("generated_tags_json") or "[]")
    except Exception:
        row["generated_tags"] = []

    return row


def load_ai_metadata_history(video_id: str):
    conn = get_conn()

    df = pd.read_sql_query(
        """
        SELECT
            id,
            model,
            prompt_version,
            generated_title,
            recommended_playlist,
            recommended_lane,
            thumbnail_text,
            confidence,
            created_at
        FROM ai_metadata
        WHERE video_id = ?
        ORDER BY id DESC
        LIMIT 20
        """,
        conn,
        params=[video_id],
    )

    conn.close()
    return df

def load_batch_candidates(
    selected_lane: str,
    min_score: float,
    min_views: int,
    limit: int,
    skip_existing_ai: bool,
):
    conn = get_conn()

    where = [
        "v.republish_score >= ?",
        "v.view_count >= ?",
    ]
    params = [min_score, min_views]

    if selected_lane and selected_lane != "All":
        where.append("v.metadata_lane = ?")
        params.append(selected_lane)

    if skip_existing_ai:
        where.append(
            """
            NOT EXISTS (
                SELECT 1
                FROM ai_metadata am
                WHERE am.video_id = v.video_id
            )
            """
        )

    where_sql = "WHERE " + " AND ".join(where)

    sql = f"""
        SELECT
            v.video_id,
            v.title_original,
            v.description_original,
            v.published_at,
            v.published_year,
            v.tags_json,
            v.category_id,
            v.duration_seconds,
            v.view_count,
            v.like_count,
            v.comment_count,
            v.metadata_lane,
            v.republish_score,
            v.best_thumbnail_url,
            v.url
        FROM videos v
        {where_sql}
        ORDER BY v.republish_score DESC, v.view_count DESC
        LIMIT ?
    """

    params.append(limit)

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()

    return df


def video_row_to_ai_payload(row: dict):
    try:
        tags = json.loads(row.get("tags_json") or "[]")
    except Exception:
        tags = []

    return {
        "video_id": row.get("video_id", ""),
        "title_original": row.get("title_original", ""),
        "description_original": row.get("description_original", ""),
        "published_at": row.get("published_at", ""),
        "duration_seconds": row.get("duration_seconds", 0),
        "view_count": row.get("view_count", 0),
        "like_count": row.get("like_count", 0),
        "comment_count": row.get("comment_count", 0),
        "metadata_lane": row.get("metadata_lane", ""),
        "republish_score": row.get("republish_score", 0),
        "tags": tags,
    }


@st.cache_data(ttl=30)
def load_ai_generation_summary():
    conn = get_conn()

    total_ai = conn.execute(
        "SELECT COUNT(*) FROM ai_metadata"
    ).fetchone()[0]

    unique_videos = conn.execute(
        "SELECT COUNT(DISTINCT video_id) FROM ai_metadata"
    ).fetchone()[0]

    by_lane = pd.read_sql_query(
        """
        SELECT
            v.metadata_lane,
            COUNT(DISTINCT am.video_id) AS videos_with_ai
        FROM ai_metadata am
        LEFT JOIN videos v ON v.video_id = am.video_id
        GROUP BY v.metadata_lane
        ORDER BY videos_with_ai DESC
        """,
        conn,
    )

    recent = pd.read_sql_query(
        """
        SELECT
            am.id,
            am.video_id,
            v.title_original,
            am.generated_title,
            am.recommended_playlist,
            am.recommended_lane,
            am.confidence,
            am.created_at
        FROM ai_metadata am
        LEFT JOIN videos v ON v.video_id = am.video_id
        ORDER BY am.id DESC
        LIMIT 100
        """,
        conn,
    )

    conn.close()

    return total_ai, unique_videos, by_lane, recent

def create_draft_publish_job(video_id: str, title: str, description: str, tags: list, playlist_name: str):
    conn = get_conn()

    detail = load_video_detail(video_id)
    if not detail:
        conn.close()
        raise ValueError("Video not found")

    conn.execute(
        """
        INSERT INTO publish_jobs (
            video_id,
            target_channel_id,
            playlist_id,
            playlist_name,
            title_final,
            description_final,
            tags_final_json,
            category_id,
            privacy_status,
            publish_at,
            video_file_path,
            thumbnail_file_path,
            status,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', datetime('now'), datetime('now'))
        """,
        (
            video_id,
            os.getenv("YOUTUBE_TARGET_CHANNEL_ID", ""),
            "",
            playlist_name,
            title,
            description,
            json.dumps(tags, ensure_ascii=False),
            detail.get("category_id", "25") or "25",
            os.getenv("DEFAULT_PRIVACY_STATUS", "private"),
            "",
            "",
            "",
        ),
    )

    conn.commit()
    conn.close()


@st.cache_data(ttl=20)
def load_ai_review_queue(
    selected_lane: str,
    min_confidence: float,
    min_score: float,
    limit: int,
    hide_already_queued: bool,
):
    conn = get_conn()

    where = [
        "am.id IN (SELECT MAX(id) FROM ai_metadata GROUP BY video_id)",
        "am.confidence >= ?",
        "v.republish_score >= ?",
    ]

    params = [min_confidence, min_score]

    if selected_lane and selected_lane != "All":
        where.append("v.metadata_lane = ?")
        params.append(selected_lane)

    if hide_already_queued:
        where.append(
            """
            NOT EXISTS (
                SELECT 1
                FROM publish_jobs pj
                WHERE pj.video_id = am.video_id
            )
            """
        )

    where_sql = "WHERE " + " AND ".join(where)

    sql = f"""
        SELECT
            am.id AS ai_metadata_id,
            am.video_id,
            v.title_original,
            v.description_original,
            v.published_at,
            v.metadata_lane,
            v.republish_score,
            v.view_count,
            v.like_count,
            v.comment_count,
            v.duration_seconds,
            v.best_thumbnail_url,
            v.url,
            am.generated_title,
            am.generated_description,
            am.generated_tags_json,
            am.recommended_playlist,
            am.recommended_lane,
            am.thumbnail_text,
            am.confidence,
            am.created_at
        FROM ai_metadata am
        LEFT JOIN videos v ON v.video_id = am.video_id
        {where_sql}
        ORDER BY v.republish_score DESC, v.view_count DESC, am.created_at DESC
        LIMIT ?
    """

    params.append(limit)

    df = pd.read_sql_query(sql, conn, params=params)
    conn.close()

    return df


def update_publish_job_status(job_id: int, status: str):
    conn = get_conn()
    conn.execute(
        """
        UPDATE publish_jobs
        SET status = ?, updated_at = datetime('now')
        WHERE id = ?
        """,
        (status, job_id),
    )
    conn.commit()
    conn.close()


def create_publish_job_from_ai(ai_metadata_id: int):
    conn = get_conn()

    row = conn.execute(
        """
        SELECT
            am.id,
            am.video_id,
            am.generated_title,
            am.generated_description,
            am.generated_tags_json,
            am.recommended_playlist,
            v.category_id
        FROM ai_metadata am
        LEFT JOIN videos v ON v.video_id = am.video_id
        WHERE am.id = ?
        """,
        (ai_metadata_id,),
    ).fetchone()

    if not row:
        conn.close()
        raise ValueError("AI metadata row not found")

    (
        _id,
        video_id,
        generated_title,
        generated_description,
        generated_tags_json,
        recommended_playlist,
        category_id,
    ) = row

    existing = conn.execute(
        """
        SELECT id
        FROM publish_jobs
        WHERE video_id = ?
        ORDER BY id DESC
        LIMIT 1
        """,
        (video_id,),
    ).fetchone()

    if existing:
        conn.close()
        return {
            "created": False,
            "job_id": existing[0],
            "message": "Publish job already exists for this video.",
        }

    conn.execute(
        """
        INSERT INTO publish_jobs (
            video_id,
            target_channel_id,
            playlist_id,
            playlist_name,
            title_final,
            description_final,
            tags_final_json,
            category_id,
            privacy_status,
            publish_at,
            video_file_path,
            thumbnail_file_path,
            status,
            created_at,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', datetime('now'), datetime('now'))
        """,
        (
            video_id,
            os.getenv("YOUTUBE_TARGET_CHANNEL_ID", ""),
            "",
            recommended_playlist or "",
            generated_title or "",
            generated_description or "",
            generated_tags_json or "[]",
            category_id or os.getenv("DEFAULT_CATEGORY_ID", "25"),
            os.getenv("DEFAULT_PRIVACY_STATUS", "private"),
            "",
            "",
            "",
        ),
    )

    job_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    conn.commit()
    conn.close()

    return {
        "created": True,
        "job_id": job_id,
        "message": "Draft publish job created.",
    }


def reject_ai_metadata(ai_metadata_id: int):
    """
    Lightweight rejection model:
    We do not delete AI metadata. We create a rejected publish job marker only if needed later.
    For now, rejection is operationally handled by not creating a publish job.
    """
    conn = get_conn()

    row = conn.execute(
        """
        SELECT video_id
        FROM ai_metadata
        WHERE id = ?
        """,
        (ai_metadata_id,),
    ).fetchone()

    conn.close()

    if not row:
        raise ValueError("AI metadata row not found")

    return True

@st.cache_data(ttl=15)
def load_publish_jobs():
    conn = get_conn()
    df = pd.read_sql_query(
        """
        SELECT
            pj.id,
            pj.video_id,
            v.title_original,
            pj.title_final,
            pj.playlist_name,
            pj.status,
            pj.publish_at,
            pj.youtube_video_id,
            pj.youtube_url,
            pj.created_at
        FROM publish_jobs pj
        LEFT JOIN videos v ON v.video_id = pj.video_id
        ORDER BY pj.id DESC
        LIMIT 500
        """,
        conn,
    )
    conn.close()
    return df


# -----------------------------
# UI helpers
# -----------------------------

def format_number(n):
    try:
        n = int(n)
    except Exception:
        return "0"

    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def seconds_to_label(seconds):
    try:
        seconds = int(seconds)
    except Exception:
        return ""

    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60

    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def parse_tags(tags_json):
    try:
        tags = json.loads(tags_json or "[]")
        if isinstance(tags, list):
            return tags
    except Exception:
        pass
    return []


# -----------------------------
# App
# -----------------------------

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(APP_NAME)

db_exists = Path(DATABASE_PATH).exists()

if not db_exists:
    st.error(f"Database not found: {DATABASE_PATH}")
    st.code("python import_videos.py --input src_all_videos.json")
    st.stop()


tab_dashboard, tab_inventory, tab_detail, tab_ai_batch, tab_ai_review, tab_queue, tab_settings = st.tabs(
    [
        "Dashboard",
        "Inventory",
        "Video Detail",
        "AI Batch",
        "AI Review",
        "Publish Queue",
        "Settings",
    ]
)


# -----------------------------
# Dashboard
# -----------------------------

with tab_dashboard:
    st.subheader("Archive overview")

    summary, year_df, lane_df = load_summary()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Videos", format_number(summary["total_videos"]))
    c2.metric("Total views", format_number(summary["total_views"]))
    c3.metric("Avg views/video", format_number(summary["avg_views"]))
    c4.metric("Max views", format_number(summary["max_views"]))
    c5.metric("Avg score", f"{summary['avg_score']:.1f}")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Videos by year")
        if not year_df.empty:
            st.bar_chart(year_df.set_index("published_year")["videos"])

    with right:
        st.subheader("Videos by lane")
        if not lane_df.empty:
            st.dataframe(lane_df, use_container_width=True, hide_index=True)


# -----------------------------
# Inventory
# -----------------------------

with tab_inventory:
    st.subheader("Video inventory")

    years, lanes, buckets = load_filter_options()

    with st.sidebar:
        st.header("Filters")

        search_text = st.text_input("Search title / description / tags / video ID")

        selected_years = st.multiselect("Year", years)
        selected_lanes = st.multiselect("Lane", lanes)
        selected_buckets = st.multiselect("Duration bucket", buckets)

        min_views = st.number_input("Minimum views", min_value=0, value=0, step=100)
        min_score = st.number_input("Minimum republish score", min_value=0.0, value=0.0, step=1.0)

        sort_by = st.selectbox(
            "Sort by",
            [
                "Republish score",
                "Views",
                "Newest",
                "Oldest",
                "Duration longest",
                "Duration shortest",
                "Comments",
                "Likes",
            ],
        )

        limit = st.slider("Rows", 25, 1000, 100, 25)

    df = query_videos(
        search_text=search_text,
        selected_years=selected_years,
        selected_lanes=selected_lanes,
        selected_buckets=selected_buckets,
        min_views=min_views,
        min_score=min_score,
        limit=limit,
        sort_by=sort_by,
    )

    st.caption(f"Showing {len(df)} videos")

    if df.empty:
        st.warning("No videos match current filters.")
    else:
        display_df = df.copy()
        display_df["duration"] = display_df["duration_seconds"].apply(seconds_to_label)
        display_df["views"] = display_df["view_count"].apply(format_number)
        display_df["likes"] = display_df["like_count"].apply(format_number)
        display_df["comments"] = display_df["comment_count"].apply(format_number)

        st.dataframe(
            display_df[
                [
                    "video_id",
                    "title_original",
                    "published_at",
                    "metadata_lane",
                    "duration",
                    "views",
                    "likes",
                    "comments",
                    "republish_score",
                    "url",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        st.info("Copy a video_id from the table and open the Video Detail tab.")


# -----------------------------
# Video Detail
# -----------------------------

with tab_detail:
    st.subheader("Video detail and draft publishing metadata")

    video_id_input = st.text_input("Enter video_id")

    if not video_id_input:
        st.info("Paste a video_id from the Inventory tab to load video details.")
    else:
        detail = load_video_detail(video_id_input.strip())

        if not detail:
            st.error("Video not found.")
        else:
            left, right = st.columns([1, 2])

            with left:
                thumb = detail.get("best_thumbnail_url", "")
                if thumb:
                    st.image(thumb, use_container_width=True)

                st.markdown(f"**Video ID:** `{detail['video_id']}`")
                st.markdown(f"**Lane:** {detail['metadata_lane']}")
                st.markdown(f"**Score:** {detail['republish_score']}")
                st.markdown(f"**Published:** {detail['published_at']}")
                st.markdown(f"**Duration:** {seconds_to_label(detail['duration_seconds'])}")
                st.markdown(f"**Views:** {format_number(detail['view_count'])}")
                st.markdown(f"**Likes:** {format_number(detail['like_count'])}")
                st.markdown(f"**Comments:** {format_number(detail['comment_count'])}")

                if detail.get("url"):
                    st.link_button("Open original YouTube video", detail["url"])

            with right:
                st.markdown("### Original metadata")
                st.text_input("Original title", detail["title_original"], disabled=True)
                st.text_area(
                    "Original description",
                    detail["description_original"],
                    height=220,
                    disabled=True,
                )

                original_tags = parse_tags(detail["tags_json"])
                st.write("Original tags")
                st.code(", ".join(original_tags[:40]))

                st.divider()

                st.markdown("### AI metadata generation")

                ai_col1, ai_col2 = st.columns([1, 1])

                with ai_col1:
                    if st.button("Generate AI metadata with Azure OpenAI", type="primary"):
                        try:
                            with st.spinner("Generating metadata via Azure OpenAI..."):
                                video_for_ai = load_video_for_ai(detail["video_id"])
                                ai_data = generate_ai_metadata(video_for_ai)

                                save_ai_metadata(
                                    video_id=detail["video_id"],
                                    ai_data=ai_data,
                                    model=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""),
                                    prompt_version="metadata_v1",
                                )

                            st.success("AI metadata generated and saved.")
                            st.cache_data.clear()
                            st.rerun()

                        except Exception as e:
                            st.error(f"AI generation failed: {e}")

                with ai_col2:
                    if st.button("Refresh AI metadata"):
                        st.cache_data.clear()
                        st.rerun()

                latest_ai = load_latest_ai_metadata(detail["video_id"])

                history_df = load_ai_metadata_history(detail["video_id"])
                if not history_df.empty:
                    with st.expander("AI metadata history"):
                        st.dataframe(
                            history_df,
                            use_container_width=True,
                            hide_index=True,
                        )

                st.divider()

                st.markdown("### Draft publishing metadata")

                playlist_name, playlist_id = get_playlist_for_lane(detail["metadata_lane"])

                if latest_ai:
                    default_title = (
                        latest_ai.get("generated_title", "")
                        or f"{detail['title_original']} | Archive"
                    )

                    default_description = latest_ai.get("generated_description", "")

                    default_tags = latest_ai.get("generated_tags", [])
                    if not default_tags:
                        default_tags = original_tags[:20]

                    default_playlist = (
                        latest_ai.get("recommended_playlist", "")
                        or playlist_name
                        or detail["metadata_lane"]
                    )

                    default_thumbnail_text = latest_ai.get("thumbnail_text", "")
                    ai_confidence = latest_ai.get("confidence", 0.0)

                    st.info(
                        f"Using latest Azure OpenAI metadata suggestion. "
                        f"Confidence: {ai_confidence:.2f}"
                    )

                    if default_thumbnail_text:
                        st.text_input(
                            "AI thumbnail text suggestion",
                            default_thumbnail_text,
                            disabled=True,
                        )

                else:
                    default_title = f"{detail['title_original']} | Archive"

                    default_description = (
                        f"{detail['description_original']}\n\n"
                        f"From the Economic Times archive.\n\n"
                        f"Original publish date: {detail['published_at']}\n"
                        f"Archive ID: {detail['video_id']}"
                    )

                    default_tags = original_tags[:20]
                    default_playlist = playlist_name or detail["metadata_lane"]

                    st.warning("No AI metadata generated yet. Using original metadata fallback.")

                draft_title = st.text_input(
                    "Final title",
                    value=default_title,
                )

                draft_description = st.text_area(
                    "Final description",
                    value=default_description,
                    height=300,
                )

                draft_tags_raw = st.text_area(
                    "Final tags, comma-separated",
                    value=", ".join(default_tags[:25]),
                    height=100,
                )

                draft_playlist = st.text_input(
                    "Playlist name",
                    value=default_playlist,
                )

                if st.button("Create draft publish job"):
                    final_tags = [
                        tag.strip()
                        for tag in draft_tags_raw.split(",")
                        if tag.strip()
                    ]

                    create_draft_publish_job(
                        video_id=detail["video_id"],
                        title=draft_title,
                        description=draft_description,
                        tags=final_tags,
                        playlist_name=draft_playlist,
                    )

                    st.success("Draft publish job created.")
                    st.cache_data.clear()


# -----------------------------
# AI Batch
# -----------------------------

with tab_ai_batch:
    st.subheader("Bulk Azure OpenAI metadata generation")

    st.markdown(
        """
        Use this to pre-generate metadata for filtered video batches.
        This does not create publish jobs. It only saves AI metadata suggestions.
        """
    )

    total_ai, unique_ai_videos, ai_by_lane_df, recent_ai_df = load_ai_generation_summary()

    c1, c2 = st.columns(2)
    c1.metric("AI metadata rows", format_number(total_ai))
    c2.metric("Unique videos with AI metadata", format_number(unique_ai_videos))

    with st.expander("AI coverage by lane"):
        if ai_by_lane_df.empty:
            st.info("No AI metadata generated yet.")
        else:
            st.dataframe(ai_by_lane_df, use_container_width=True, hide_index=True)

    st.divider()

    years, lanes, buckets = load_filter_options()
    lane_options = ["All"] + lanes

    left, right = st.columns([1, 2])

    with left:
        st.markdown("### Batch controls")

        selected_batch_lane = st.selectbox(
            "Lane",
            lane_options,
            index=0,
        )

        min_batch_score = st.number_input(
            "Minimum republish score",
            min_value=0.0,
            value=35.0,
            step=1.0,
        )

        min_batch_views = st.number_input(
            "Minimum views",
            min_value=0,
            value=1000,
            step=500,
        )

        batch_limit = st.selectbox(
            "Batch size",
            [5, 10, 25, 50, 100, 200],
            index=1,
        )

        skip_existing_ai = st.checkbox(
            "Skip videos that already have AI metadata",
            value=True,
        )

        delay_between_calls = st.number_input(
            "Delay between Azure calls, seconds",
            min_value=0.0,
            value=0.5,
            step=0.5,
        )

        dry_run = st.checkbox(
            "Preview only, do not generate",
            value=True,
        )

    candidates_df = load_batch_candidates(
        selected_lane=selected_batch_lane,
        min_score=min_batch_score,
        min_views=min_batch_views,
        limit=batch_limit,
        skip_existing_ai=skip_existing_ai,
    )

    with right:
        st.markdown("### Candidate preview")

        if candidates_df.empty:
            st.warning("No candidates match current filters.")
        else:
            preview_df = candidates_df.copy()
            preview_df["duration"] = preview_df["duration_seconds"].apply(seconds_to_label)
            preview_df["views"] = preview_df["view_count"].apply(format_number)

            st.dataframe(
                preview_df[
                    [
                        "video_id",
                        "title_original",
                        "metadata_lane",
                        "published_at",
                        "duration",
                        "views",
                        "republish_score",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    st.markdown("### Run batch")

    if dry_run:
        st.info("Preview mode is ON. Turn it off to actually call Azure OpenAI.")
    else:
        st.warning(
            "This will call Azure OpenAI sequentially for the candidate list above "
            "and save results into the ai_metadata table."
        )

    run_batch = st.button(
        "Generate AI metadata for this batch",
        type="primary",
        disabled=dry_run or candidates_df.empty,
    )

    if run_batch:
        progress = st.progress(0)
        status_box = st.empty()
        log_box = st.container()

        success_count = 0
        fail_count = 0

        total = len(candidates_df)

        for idx, row in candidates_df.iterrows():
            current_number = success_count + fail_count + 1
            video_id = row["video_id"]

            status_box.info(
                f"Processing {current_number}/{total}: {video_id} — {row['title_original'][:90]}"
            )

            try:
                payload = video_row_to_ai_payload(row.to_dict())
                ai_data = generate_ai_metadata(payload)

                save_ai_metadata(
                    video_id=video_id,
                    ai_data=ai_data,
                    model=os.getenv("AZURE_OPENAI_DEPLOYMENT", ""),
                    prompt_version="metadata_v1_batch",
                )

                success_count += 1

                with log_box:
                    st.success(
                        f"OK {video_id}: {ai_data.get('generated_title', '')[:100]}"
                    )

            except Exception as e:
                fail_count += 1

                with log_box:
                    st.error(f"FAILED {video_id}: {e}")

            progress.progress((success_count + fail_count) / total)

            if delay_between_calls > 0:
                time.sleep(delay_between_calls)

        status_box.success(
            f"Batch complete. Success: {success_count}. Failed: {fail_count}."
        )

        st.cache_data.clear()

    st.divider()

    st.markdown("### Recent AI metadata")

    if recent_ai_df.empty:
        st.info("No recent AI metadata yet.")
    else:
        st.dataframe(
            recent_ai_df,
            use_container_width=True,
            hide_index=True,
        )

# -----------------------------
# AI Review
# -----------------------------

with tab_ai_review:
    st.subheader("AI Metadata Review Queue")

    st.markdown(
        """
        Review latest AI-generated metadata and convert approved videos into draft publish jobs.
        This is still pre-publishing. Nothing is uploaded to YouTube from this screen.
        """
    )

    years, lanes, buckets = load_filter_options()
    lane_options = ["All"] + lanes

    with st.sidebar:
        st.header("AI Review Filters")

        review_lane = st.selectbox(
            "Review lane",
            lane_options,
            index=0,
            key="review_lane",
        )

        review_min_confidence = st.number_input(
            "Minimum AI confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.50,
            step=0.05,
            key="review_min_confidence",
        )

        review_min_score = st.number_input(
            "Minimum republish score",
            min_value=0.0,
            value=35.0,
            step=1.0,
            key="review_min_score",
        )

        review_limit = st.selectbox(
            "Review rows",
            [10, 25, 50, 100, 200],
            index=1,
            key="review_limit",
        )

        hide_already_queued = st.checkbox(
            "Hide videos already in publish queue",
            value=True,
            key="hide_already_queued",
        )

    review_df = load_ai_review_queue(
        selected_lane=review_lane,
        min_confidence=review_min_confidence,
        min_score=review_min_score,
        limit=review_limit,
        hide_already_queued=hide_already_queued,
    )

    if review_df.empty:
        st.info("No AI metadata rows match current filters.")
    else:
        st.caption(f"Showing {len(review_df)} AI metadata rows")

        for _, row in review_df.iterrows():
            video_id = row["video_id"]
            ai_metadata_id = int(row["ai_metadata_id"])

            with st.container(border=True):
                top_left, top_right = st.columns([1, 3])

                with top_left:
                    thumb = row.get("best_thumbnail_url", "")
                    if thumb:
                        st.image(thumb, use_container_width=True)

                    st.markdown(f"**Video ID:** `{video_id}`")
                    st.markdown(f"**Lane:** {row.get('metadata_lane', '')}")
                    st.markdown(f"**Score:** {row.get('republish_score', 0)}")
                    st.markdown(f"**Views:** {format_number(row.get('view_count', 0))}")
                    st.markdown(f"**Confidence:** {float(row.get('confidence', 0.0)):.2f}")
                    st.markdown(f"**Duration:** {seconds_to_label(row.get('duration_seconds', 0))}")

                    if row.get("url"):
                        st.link_button("Open original", row["url"])

                with top_right:
                    st.markdown("#### Original")
                    st.write(row.get("title_original", ""))

                    st.markdown("#### AI Generated Title")
                    st.success(row.get("generated_title", ""))

                    st.markdown("#### AI Generated Description")
                    st.text_area(
                        "Generated description",
                        value=row.get("generated_description", ""),
                        height=160,
                        disabled=True,
                        key=f"review_desc_{ai_metadata_id}",
                    )

                    try:
                        generated_tags = json.loads(row.get("generated_tags_json") or "[]")
                    except Exception:
                        generated_tags = []

                    st.markdown("#### AI Tags")
                    st.code(", ".join(generated_tags[:25]))

                    meta_cols = st.columns(3)
                    meta_cols[0].markdown(f"**Recommended playlist:** {row.get('recommended_playlist', '')}")
                    meta_cols[1].markdown(f"**Recommended lane:** {row.get('recommended_lane', '')}")
                    meta_cols[2].markdown(f"**Thumbnail text:** {row.get('thumbnail_text', '')}")

                    st.divider()

                    action_col1, action_col2, action_col3 = st.columns([1, 1, 2])

                    with action_col1:
                        if st.button(
                            "Approve → Draft Job",
                            type="primary",
                            key=f"approve_ai_{ai_metadata_id}",
                        ):
                            try:
                                result = create_publish_job_from_ai(ai_metadata_id)

                                if result["created"]:
                                    st.success(
                                        f"{result['message']} Job ID: {result['job_id']}"
                                    )
                                else:
                                    st.warning(
                                        f"{result['message']} Existing Job ID: {result['job_id']}"
                                    )

                                st.cache_data.clear()
                                st.rerun()

                            except Exception as e:
                                st.error(f"Could not create publish job: {e}")

                    with action_col2:
                        if st.button(
                            "Skip",
                            key=f"skip_ai_{ai_metadata_id}",
                        ):
                            st.info("Skipped for now. No job created.")

                    with action_col3:
                        st.caption(
                            "For editing, open this video in the Video Detail tab. "
                            "Bulk inline editing comes after the publishing queue is stable."
                        )
                        
# -----------------------------
# Publish Queue
# -----------------------------

with tab_queue:
    st.subheader("Publish queue")

    jobs_df = load_publish_jobs()

    if jobs_df.empty:
        st.info("No publish jobs yet. Create one from the Video Detail tab.")
    else:
        st.dataframe(jobs_df, use_container_width=True, hide_index=True)


# -----------------------------
# Settings
# -----------------------------

with tab_settings:
    st.subheader("Settings")

    st.write("Current `.env` values:")

    settings = {
        "APP_NAME": os.getenv("APP_NAME", ""),
        "DATABASE_PATH": os.getenv("DATABASE_PATH", ""),
        "YOUTUBE_TARGET_CHANNEL_ID": os.getenv("YOUTUBE_TARGET_CHANNEL_ID", ""),
        "DEFAULT_PRIVACY_STATUS": os.getenv("DEFAULT_PRIVACY_STATUS", ""),
        "DEFAULT_CATEGORY_ID": os.getenv("DEFAULT_CATEGORY_ID", ""),
    }

    st.json(settings)

    st.divider()

    st.subheader("Playlist mapping")

    conn = get_conn()
    playlists_df = pd.read_sql_query(
        """
        SELECT id, lane, playlist_name, youtube_playlist_id, is_active
        FROM playlists
        ORDER BY lane
        """,
        conn,
    )
    conn.close()

    st.dataframe(playlists_df, use_container_width=True, hide_index=True)
