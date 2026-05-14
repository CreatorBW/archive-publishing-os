#!/usr/bin/env python3
"""
Azure OpenAI metadata generator for Archive Publishing OS.
"""

import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import AzureOpenAI

try:
    import streamlit as st
except Exception:
    st = None


load_dotenv()


def get_config(key: str, default: str = "") -> str:
    if st is not None:
        try:
            if key in st.secrets:
                return str(st.secrets[key])
        except Exception:
            pass
    return os.getenv(key, default)


def get_azure_client() -> AzureOpenAI:
    endpoint = get_config("AZURE_OPENAI_ENDPOINT", "").strip()
    api_key = get_config("AZURE_OPENAI_API_KEY", "").strip()
    api_version = get_config("AZURE_OPENAI_API_VERSION", "2024-10-21").strip()

    if not endpoint:
        raise ValueError("Missing AZURE_OPENAI_ENDPOINT")

    if not api_key:
        raise ValueError("Missing AZURE_OPENAI_API_KEY")

    return AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=api_version,
    )


def safe_json_loads(text: str) -> Dict[str, Any]:
    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start >= 0 and end > start:
        text = text[start:end + 1]

    return json.loads(text)


def normalize_tags(tags: Any) -> List[str]:
    if not tags:
        return []

    if isinstance(tags, str):
        tags = [x.strip() for x in tags.split(",") if x.strip()]

    if not isinstance(tags, list):
        return []

    cleaned = []
    seen = set()

    for tag in tags:
        tag = str(tag).strip()
        if not tag:
            continue

        tag = tag.replace("#", "").strip()

        key = tag.lower()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(tag)

    return cleaned[:25]


def build_metadata_prompt(video: Dict[str, Any]) -> str:
    original_tags = video.get("tags", [])
    if isinstance(original_tags, list):
        original_tags_text = ", ".join(original_tags[:40])
    else:
        original_tags_text = str(original_tags or "")

    return f"""
You are building metadata for a YouTube archive channel.

Goal:
Convert old Economic Times video metadata into clean, archive-friendly YouTube publishing metadata.

Rules:
- Do not invent facts not present in the input.
- Do not claim the video is new/current.
- Make it clear this is archive/historical footage where relevant.
- Keep title under 95 characters.
- Keep title strong but sober.
- Description should be 2-4 short paragraphs.
- Add "Original publish date" in the description if available.
- Add "From the ETNow archives" in the description.
- Tags should be YouTube tag phrases, not hashtags.
- Recommend one playlist from the allowed list.
- Return valid JSON only. No markdown.

Allowed playlists:
- India Political Archive
- Stock Market Archive
- India Economy Archive
- India Inc Archive
- World News Archive
- Tech & Startups Archive
- Breaking News Archive
- ET News Archive

Allowed lanes:
- Politics
- Markets
- Economy
- Corporate
- Global
- Technology
- Breaking / Incident
- General News

Input video:
video_id: {video.get("video_id", "")}
original_title: {video.get("title_original", "")}
original_description: {video.get("description_original", "")}
original_tags: {original_tags_text}
published_at: {video.get("published_at", "")}
duration_seconds: {video.get("duration_seconds", "")}
view_count: {video.get("view_count", "")}
like_count: {video.get("like_count", "")}
comment_count: {video.get("comment_count", "")}
current_metadata_lane: {video.get("metadata_lane", "")}
current_republish_score: {video.get("republish_score", "")}

Return JSON with this exact schema:
{{
  "generated_title": "string",
  "generated_description": "string",
  "generated_tags": ["string"],
  "recommended_playlist": "string",
  "recommended_lane": "string",
  "thumbnail_text": "string",
  "rationale": "string",
  "confidence": 0.0
}}
""".strip()


def generate_ai_metadata(video: Dict[str, Any]) -> Dict[str, Any]:
    client = get_azure_client()
    deployment = get_config("AZURE_OPENAI_DEPLOYMENT", "").strip()

    if not deployment:
        raise ValueError("Missing AZURE_OPENAI_DEPLOYMENT")

    prompt = build_metadata_prompt(video)

    response = client.chat.completions.create(
        model=deployment,
        temperature=0.4,
        max_tokens=1400,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a senior YouTube archive metadata strategist. "
                    "You return strict JSON only."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    content = response.choices[0].message.content or ""
    data = safe_json_loads(content)

    generated_title = str(data.get("generated_title", "")).strip()
    generated_description = str(data.get("generated_description", "")).strip()
    generated_tags = normalize_tags(data.get("generated_tags", []))
    recommended_playlist = str(data.get("recommended_playlist", "")).strip()
    recommended_lane = str(data.get("recommended_lane", "")).strip()
    thumbnail_text = str(data.get("thumbnail_text", "")).strip()
    rationale = str(data.get("rationale", "")).strip()

    try:
        confidence = float(data.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))

    if not generated_title:
        generated_title = f"{video.get('title_original', '').strip()} | Archive"

    if not generated_description:
        generated_description = (
            f"{video.get('description_original', '').strip()}\n\n"
            f"From the Economic Times archive.\n"
            f"Original publish date: {video.get('published_at', '')}"
        ).strip()

    if not generated_tags:
        raw_tags = video.get("tags", [])
        generated_tags = normalize_tags(raw_tags)

    if not recommended_playlist:
        recommended_playlist = "ET News Archive"

    if not recommended_lane:
        recommended_lane = video.get("metadata_lane", "") or "General News"

    return {
        "generated_title": generated_title[:100],
        "generated_description": generated_description,
        "generated_tags": generated_tags[:25],
        "recommended_playlist": recommended_playlist,
        "recommended_lane": recommended_lane,
        "thumbnail_text": thumbnail_text[:80],
        "rationale": rationale,
        "confidence": confidence,
    }