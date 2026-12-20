#!/usr/bin/env python3
"""Produce a full mastered Persian podcast episode (WAV + broadcast MP3 -16 LUFS)
using Higgs Audio v3 (4B, MLX) with per-chunk checkpointing, so interrupted runs can resume."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from test_higgs import DEFAULT_MODEL as HIGGS_MODEL, normalize_fa, split_persian_paragraphs


def master_to_mp3(wav_path: Path, mp3_path: Path):
    """Apply clean podcast mastering (80Hz highpass, gentle compression, -16 LUFS loudnorm) -> MP3."""
    af = (
        "highpass=f=80,"
        "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=2dB,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(wav_path),
            "-af", af,
            "-ar", "44100", "-ac", "1", "-b:a", "192k",
            str(mp3_path),
        ],
        check=True,
    )


def trim_and_fade(w: np.ndarray, sr: int, fade_ms: float = 12.0) -> np.ndarray:
    nz = np.where(np.abs(w) > 0.008)[0]
    if len(nz) > 0:
        s_i = max(0, nz[0] - int(0.025 * sr))
        e_i = min(len(w), nz[-1] + int(0.045 * sr))
        w = w[s_i:e_i].copy()
    fade_len = int((fade_ms / 1000.0) * sr)
    if len(w) > 2 * fade_len:
        w[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        w[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    return w


def main():
    parser = argparse.ArgumentParser(description="Render and master a full Persian podcast episode with Higgs Audio v3 (MLX)")
    parser.add_argument("--script", required=True, help="Path to Persian TTS-ready script .txt")
    parser.add_argument("--voice", required=True, help="Path to user's own reference WAV")
    parser.add_argument("--ref-text", default="", help="Transcript of reference WAV (recommended for Higgs v3)")
    parser.add_argument("--out-prefix", required=True, help="Output path prefix without extension")
    parser.add_argument("--temperature", type=float, default=0.80)
    parser.add_argument("--max-chars", type=int, default=220)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--add-to-ui-history", action="store_true")
    parser.add_argument("--voice-label", default="صدای خودم")
    args = parser.parse_args()

    from mlx_audio.tts.utils import load_model

    script_path = Path(args.script)
    text = normalize_fa(script_path.read_text(encoding="utf-8").strip())
    chunks = split_persian_paragraphs(text, max_chars=args.max_chars)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_prefix.parent / f"_chunks_{out_prefix.name}"
    ckpt_dir.mkdir(exist_ok=True)

    print(f"[Producer] Script: {script_path.name} -> {len(chunks)} chunks")
    t0 = time.time()
    model = load_model(HIGGS_MODEL)
    print(f"[Producer] Loaded Higgs Audio v3 (4B MLX) in {time.time() - t0:.1f}s")

    ref_codes = model.encode_reference_audio(args.voice)
    ref_text = args.ref_text.strip() or None
    sr = model.sample_rate

    audio_parts = []
    t_gen = time.time()
    for idx, (ch_text, is_para_end) in enumerate(chunks):
        chunk_wav = ckpt_dir / f"chunk_{idx:03d}.wav"
        if chunk_wav.exists():
            w, _ = sf.read(str(chunk_wav), dtype="float32")
            print(f"  [{idx + 1}/{len(chunks)}] cached ({len(w)/sr:.1f}s)")
        else:
            tc = time.time()
            mx.random.seed(args.seed + idx)
            res = next(
                model.generate(
                    text=ch_text,
                    ref_audio_codes=ref_codes,
                    ref_text=ref_text,
                    temperature=args.temperature,
                    max_new_tokens=1536,
                )
            )
            w = trim_and_fade(np.array(res.audio, dtype=np.float32).squeeze(), sr)
            sf.write(str(chunk_wav), w, sr)
            mx.clear_cache()
            print(f"  [{idx + 1}/{len(chunks)}] {len(w)/sr:.1f}s audio in {time.time() - tc:.1f}s")

        audio_parts.append(w)
        if idx < len(chunks) - 1:
            pause_s = 0.50 if is_para_end else 0.24
            audio_parts.append(np.zeros(int(pause_s * sr), dtype=np.float32))

    full_wav = np.concatenate(audio_parts)
    peak = float(np.max(np.abs(full_wav))) if len(full_wav) > 0 else 0.0
    if peak > 0.01:
        full_wav = full_wav * (0.92 / peak)

    wav_out = out_prefix.with_suffix(".wav")
    mp3_out = out_prefix.with_suffix(".mp3")
    sf.write(str(wav_out), full_wav, sr)

    print("[Producer] Mastering podcast MP3 (-16 LUFS, 192kbps)...")
    master_to_mp3(wav_out, mp3_out)

    elapsed = round(time.time() - t_gen, 1)
    dur_s = round(len(full_wav) / sr, 1)
    print(f"[Producer] DONE! {dur_s/60:.1f} min ({dur_s}s) audio in {elapsed/60:.1f} min (RTF={elapsed/max(dur_s,1):.2f}x)")
    print(f"  WAV: {wav_out}")
    print(f"  MP3: {mp3_out}")

    if args.add_to_ui_history:
        root = Path(__file__).resolve().parent
        out_dir = root / "outputs"
        ui_mp3 = out_dir / mp3_out.name
        ui_mp3.write_bytes(mp3_out.read_bytes())
        hist_path = out_dir / "history.json"
        hist = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
        hist.insert(0, {
            "id": f"ep_{out_prefix.name[-8:]}",
            "voice_name": f"{args.voice_label} — اپیزود کامل پادکست",
            "text": text[:220] + "...",
            "created_at": int(time.time()),
            "results": [{
                "model": "higgs",
                "label": "اپیزود مسترشده MP3 — Higgs Audio v3 (4B MLX)",
                "filename": ui_mp3.name,
                "url": f"/audio/outputs/{ui_mp3.name}",
                "duration_s": dur_s,
                "elapsed_s": elapsed,
                "rtf": round(elapsed / max(dur_s, 1), 2),
            }],
        })
        hist_path.write_text(json.dumps(hist[:40], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
