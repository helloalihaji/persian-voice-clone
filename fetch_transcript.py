#!/usr/bin/env python3
"""Fetch YouTube video metadata + English transcript for the podcast pipeline."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def extract_video_id(url_or_id: str) -> str:
    m = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})", url_or_id)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id.strip()):
        return url_or_id.strip()
    raise ValueError(f"Could not extract YouTube video ID from: {url_or_id}")


def fetch_via_api(video_id: str) -> list[dict]:
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB"])
    return [
        {"start": float(item.start), "duration": float(item.duration), "text": str(item.text)}
        for item in fetched
    ]


def fetch_via_ytdlp(video_id: str, out_dir: Path) -> list[dict]:
    url = f"https://www.youtube.com/watch?v={video_id}"
    sub_tpl = str(out_dir / f"_sub_{video_id}")
    subprocess.run(
        [
            sys.executable, "-m", "yt_dlp",
            "--skip-download", "--write-subs", "--write-auto-subs",
            "--sub-lang", "en", "--sub-format", "json3",
            "-o", sub_tpl, url,
        ],
        check=True,
    )
    candidates = list(out_dir.glob(f"_sub_{video_id}*.json3"))
    if not candidates:
        raise RuntimeError("yt-dlp did not download any English subtitles.")
    data = json.loads(candidates[0].read_text(encoding="utf-8"))
    items = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        txt = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
        if txt:
            items.append({
                "start": ev.get("tStartMs", 0) / 1000.0,
                "duration": ev.get("dDurationMs", 0) / 1000.0,
                "text": txt,
            })
    for c in candidates:
        c.unlink(missing_ok=True)
    return items


def fetch_metadata(video_id: str) -> dict:
    url = f"https://www.youtube.com/watch?v={video_id}"
    try:
        raw = subprocess.check_output(
            [sys.executable, "-m", "yt_dlp", "--dump-single-json", "--skip-download", url],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        info = json.loads(raw)
        return {
            "id": video_id,
            "url": url,
            "title": info.get("title", ""),
            "channel": info.get("channel", ""),
            "upload_date": info.get("upload_date", ""),
            "duration_s": info.get("duration", 0),
            "chapters": info.get("chapters") or [],
            "description": info.get("description", ""),
        }
    except Exception:
        return {"id": video_id, "url": url}


def fmt_ts(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def main():
    parser = argparse.ArgumentParser(description="Extract YouTube transcript for podcast pipeline")
    parser.add_argument("url", help="YouTube URL or 11-char video ID")
    parser.add_argument("--out-dir", default="episodes")
    args = parser.parse_args()

    vid = extract_video_id(args.url)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Fetching metadata for {vid}...")
    meta = fetch_metadata(vid)
    (out_dir / f"{vid}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[2/2] Fetching English transcript for {vid}...")
    try:
        items = fetch_via_api(vid)
        source = "youtube-transcript-api"
    except Exception as e:
        print(f"  API failed ({e}), trying yt-dlp fallback...")
        items = fetch_via_ytdlp(vid, out_dir)
        source = "yt-dlp"

    ts_lines = [f"[{fmt_ts(it['start'])}] {it['text']}" for it in items]
    (out_dir / f"{vid}_transcript_ts.txt").write_text("\n".join(ts_lines), encoding="utf-8")

    clean_text = re.sub(r"\s+", " ", " ".join(it["text"] for it in items)).strip()
    (out_dir / f"{vid}_transcript.txt").write_text(clean_text, encoding="utf-8")

    words = len(clean_text.split())
    print(f"Done via {source}! Title: {meta.get('title', vid)}")
    print(f"Words: {words} | Saved to: {out_dir / f'{vid}_transcript_ts.txt'}")


if __name__ == "__main__":
    main()
