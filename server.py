#!/usr/bin/env python3
"""Local Persian Voice Cloning Studio — FastAPI backend for Apple Silicon (16GB-safe)."""

import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
UI_DIR = ROOT / "ui"
VOICES_DIR = ROOT / "voices"
OUTPUTS_DIR = ROOT / "outputs"
VOICES_META = VOICES_DIR / "voices.json"
HISTORY_META = OUTPUTS_DIR / "history.json"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"

VOICES_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

OMNI_PY = ROOT / ".venv-omnivoice" / "bin" / "python"
CHAT_PY = ROOT / ".venv-chatterbox" / "bin" / "python"

app = FastAPI(title="Persian Voice Clone Studio")
app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
app.mount("/audio/voices", StaticFiles(directory=str(VOICES_DIR)), name="voices_audio")
app.mount("/audio/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs_audio")

_meta_lock = threading.Lock()
_gen_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_procs: dict[str, subprocess.Popen] = {}
MLX_CHAT_DIR = ROOT / "models" / "chatterbox-fa-mlx"


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _write_json(path: Path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _hf_has_file(repo_slug: str, filename: str) -> bool:
    snaps = HF_HUB / f"models--{repo_slug}" / "snapshots"
    if not snaps.exists():
        return False
    return any((snap / filename).exists() for snap in snaps.iterdir() if snap.is_dir())


def _hf_downloading(repo_slug: str) -> bool:
    blobs = HF_HUB / f"models--{repo_slug}" / "blobs"
    if not blobs.exists():
        return False
    return any(p.name.endswith(".incomplete") for p in blobs.iterdir())


def _audio_duration(path: Path) -> float:
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            text=True,
        ).strip()
        return round(float(out), 2)
    except Exception:
        return 0.0


@app.get("/")
def index():
    return FileResponse(UI_DIR / "index.html")


@app.get("/api/status")
def status():
    omni_ready = _hf_has_file("mlx-community--OmniVoice-bfloat16", "model.safetensors")
    chat_ready = (MLX_CHAT_DIR / "model.safetensors").exists() or (
        _hf_has_file("ramin-mahmoodi--Chatterbox-Persian-Expressive", "t3_fa_expressive.safetensors")
        and _hf_has_file("ResembleAI--chatterbox", "s3gen.pt")
    )
    higgs_ready = (
        _hf_has_file("whitelabel--mlx-q6-higgs-tts-3-4b", "model.safetensors")
        and _hf_has_file("whitelabel--mlx-q6-higgs-tts-3-4b", "codec.safetensors")
    )
    chat_dl = (
        not chat_ready
        and (
            _hf_downloading("ramin-mahmoodi--Chatterbox-Persian-Expressive")
            or _hf_downloading("ResembleAI--chatterbox")
        )
    )
    higgs_dl = not higgs_ready and _hf_downloading("whitelabel--mlx-q6-higgs-tts-3-4b")
    omni_dl = not omni_ready and _hf_downloading("mlx-community--OmniVoice-bfloat16")
    active = next((j["id"] for j in _jobs.values() if j["state"] in ("queued", "running")), None)
    return {
        "omnivoice": {"ready": omni_ready, "downloading": omni_dl},
        "chatterbox": {"ready": chat_ready, "downloading": chat_dl, "mlx": (MLX_CHAT_DIR / "model.safetensors").exists()},
        "higgs": {"ready": higgs_ready, "downloading": higgs_dl, "mlx": True},
        "active_job": active,
    }


@app.get("/api/voices")
def list_voices():
    with _meta_lock:
        voices = _read_json(VOICES_META, [])
        voices = [v for v in voices if (VOICES_DIR / v["filename"]).exists()]
    return {"voices": voices}


@app.post("/api/voices")
async def upload_voice(
    file: UploadFile = File(...),
    name: str = Form("صدای من"),
    ref_text: str = Form(""),
):
    vid = uuid.uuid4().hex[:10]
    raw_ext = Path(file.filename or "audio.webm").suffix or ".webm"
    raw_path = VOICES_DIR / f"_raw_{vid}{raw_ext}"
    wav_name = f"voice_{vid}.wav"
    wav_path = VOICES_DIR / wav_name

    content = await file.read()
    if len(content) < 500:
        raise HTTPException(status_code=400, detail="فایل صوتی خیلی کوتاه یا خالی است.")
    raw_path.write_bytes(content)

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(raw_path), "-t", "15", "-ac", "1", "-ar", "24000",
                "-c:a", "pcm_s16le", str(wav_path),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as exc:
        raise HTTPException(status_code=400, detail=f"خطا در تبدیل فایل صوتی: {exc}")
    finally:
        raw_path.unlink(missing_ok=True)

    dur = _audio_duration(wav_path)
    entry = {
        "id": vid,
        "name": (name or "صدای من").strip()[:60],
        "filename": wav_name,
        "url": f"/audio/voices/{wav_name}",
        "duration_s": dur,
        "ref_text": ref_text.strip(),
        "created_at": int(time.time()),
    }
    with _meta_lock:
        voices = _read_json(VOICES_META, [])
        voices.insert(0, entry)
        _write_json(VOICES_META, voices)
    return entry


@app.delete("/api/voices/{voice_id}")
def delete_voice(voice_id: str):
    with _meta_lock:
        voices = _read_json(VOICES_META, [])
        kept = []
        for v in voices:
            if v["id"] == voice_id:
                (VOICES_DIR / v["filename"]).unlink(missing_ok=True)
            else:
                kept.append(v)
        _write_json(VOICES_META, kept)
    return {"ok": True}


class GenerateRequest(BaseModel):
    voice_id: str
    text: str
    mode: str = "chatterbox"  # "chatterbox" | "higgs" | "both" | "omnivoice"
    exaggeration: float = 0.52
    higgs_temp: float = 0.85
    omni_steps: int = 32
    ref_text: Optional[str] = None


def _upsert_history(job_id: str, voice_name: str, text: str, results: list[dict]):
    record = {
        "id": job_id,
        "voice_name": voice_name,
        "text": text,
        "created_at": int(time.time()),
        "results": list(results),
    }
    with _meta_lock:
        hist = _read_json(HISTORY_META, [])
        hist = [h for h in hist if h.get("id") != job_id]
        hist.insert(0, record)
        _write_json(HISTORY_META, hist[:40])


def _run_subprocess(cmd: list[str], job: dict, label: str) -> tuple[bool, float]:
    job["current_model"] = label
    job["logs"].append(f"▶ شروع {label}...")
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    _procs[job["id"]] = proc
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = line.strip()
            if clean:
                job["logs"].append(clean)
                if len(job["logs"]) > 60:
                    job["logs"] = job["logs"][-60:]
        rc = proc.wait()
    finally:
        _procs.pop(job["id"], None)
    elapsed = round(time.time() - t0, 1)
    return rc == 0 and not job.get("cancelled"), elapsed


def _worker(job_id: str, req: GenerateRequest, voice: dict):
    job = _jobs[job_id]
    with _gen_lock:
        if job.get("cancelled"):
            job["state"] = "cancelled"
            return
        job["state"] = "running"
        voice_path = str(VOICES_DIR / voice["filename"])
        txt_path = OUTPUTS_DIR / f"_tmp_{job_id}.txt"
        txt_path.write_text(req.text.strip(), encoding="utf-8")
        ref_text = (req.ref_text if req.ref_text is not None else voice.get("ref_text", "")).strip()

        models = ["chatterbox", "higgs"] if req.mode == "both" else [req.mode]
        results = []

        try:
            for m in models:
                if job.get("cancelled"):
                    break
                out_name = f"{m}_{job_id}.wav"
                out_path = OUTPUTS_DIR / out_name
                if m == "omnivoice":
                    cmd = [
                        str(OMNI_PY), str(ROOT / "test_omnivoice.py"),
                        "--voice", voice_path,
                        "--text-file", str(txt_path),
                        "--output", str(out_path),
                        "--steps", str(max(8, min(64, req.omni_steps))),
                    ]
                    if ref_text:
                        cmd += ["--ref-text", ref_text]
                    ok, elapsed = _run_subprocess(cmd, job, "OmniVoice (MLX)")
                    label = "OmniVoice (MLX)"
                elif m == "higgs":
                    cmd = [
                        str(OMNI_PY), str(ROOT / "test_higgs.py"),
                        "--voice", voice_path,
                        "--text-file", str(txt_path),
                        "--output", str(out_path),
                        "--temperature", str(round(req.higgs_temp, 2)),
                    ]
                    if ref_text:
                        cmd += ["--ref-text", ref_text]
                    ok, elapsed = _run_subprocess(cmd, job, "Higgs Audio v3 (4B MLX)")
                    label = "Higgs Audio v3 (4B • MLX)"
                else:
                    if (MLX_CHAT_DIR / "model.safetensors").exists():
                        cmd = [
                            str(OMNI_PY), str(ROOT / "test_chatterbox_mlx.py"),
                            "--voice", voice_path,
                            "--text-file", str(txt_path),
                            "--output", str(out_path),
                            "--exaggeration", str(round(req.exaggeration, 2)),
                        ]
                        ok, elapsed = _run_subprocess(cmd, job, "Chatterbox Persian V2.5 (MLX)")
                    else:
                        cmd = [
                            str(CHAT_PY), str(ROOT / "test_chatterbox.py"),
                            "--voice", voice_path,
                            "--text-file", str(txt_path),
                            "--output", str(out_path),
                            "--exaggeration", str(round(req.exaggeration, 2)),
                        ]
                        ok, elapsed = _run_subprocess(cmd, job, "Chatterbox Persian V2.5")
                    label = "Chatterbox Persian V2.5 (MLX • MIT)"

                if ok and out_path.exists():
                    dur = _audio_duration(out_path)
                    results.append({
                        "model": m,
                        "label": label,
                        "filename": out_name,
                        "url": f"/audio/outputs/{out_name}",
                        "duration_s": dur,
                        "elapsed_s": elapsed,
                        "rtf": round(elapsed / max(dur, 0.1), 2),
                    })
                    job["results"] = list(results)
                    _upsert_history(job_id, voice["name"], req.text.strip(), results)
                elif not job.get("cancelled"):
                    job["logs"].append(f"❌ خطا در اجرای {m}")

            if job.get("cancelled"):
                job["state"] = "cancelled"
                job["logs"].append("⏹ توسط کاربر متوقف شد.")
            elif not results:
                job["state"] = "error"
                job["error"] = "تولید صدا ناموفق بود. لاگ‌ها را بررسی کنید."
            else:
                job["state"] = "done"
        except Exception as exc:
            job["state"] = "error"
            job["error"] = str(exc)
        finally:
            txt_path.unlink(missing_ok=True)
            job["current_model"] = None


@app.post("/api/generate")
def generate(req: GenerateRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="متن فارسی خالی است.")
    with _meta_lock:
        voices = _read_json(VOICES_META, [])
    voice = next((v for v in voices if v["id"] == req.voice_id), None)
    if not voice:
        raise HTTPException(status_code=404, detail="صدای مرجع پیدا نشد.")

    job_id = uuid.uuid4().hex[:8]
    _jobs[job_id] = {
        "id": job_id,
        "state": "queued",
        "cancelled": False,
        "current_model": None,
        "logs": ["در صف اجرا (یک مدل در هر لحظه برای حفظ رم مک)..."],
        "results": [],
        "error": None,
    }
    threading.Thread(target=_worker, args=(job_id, req, voice), daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    job["cancelled"] = True
    proc = _procs.get(job_id)
    if proc and proc.poll() is None:
        proc.terminate()
    if job["state"] == "queued":
        job["state"] = "cancelled"
    return {"ok": True}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/history")
def get_history():
    with _meta_lock:
        hist = _read_json(HISTORY_META, [])
    return {"history": hist}


@app.delete("/api/history/{item_id}")
def delete_history(item_id: str):
    with _meta_lock:
        hist = _read_json(HISTORY_META, [])
        kept = []
        for h in hist:
            if h["id"] == item_id:
                for r in h.get("results", []):
                    (OUTPUTS_DIR / r["filename"]).unlink(missing_ok=True)
            else:
                kept.append(h)
        _write_json(HISTORY_META, kept)
    return {"ok": True}
