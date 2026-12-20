#!/usr/bin/env python3
"""Run Higgs Audio v3 TTS (4B, 6-bit MLX) Persian zero-shot voice cloning on Apple Silicon."""

import argparse
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model

try:
    from num2fawords import words as num2words
except Exception:
    num2words = None

DEFAULT_MODEL = "whitelabel/mlx-q6-higgs-tts-3-4b"


def normalize_fa(text: str) -> str:
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه")
    text = text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
    if num2words is not None:
        def _rep(m):
            try:
                val = int(m.group(0))
                if val < 10**12:
                    return " " + num2words(val) + " "
            except Exception:
                pass
            return " " + m.group(0) + " "

        text = re.sub(r"\d+", _rep, text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def split_persian_paragraphs(text: str, max_chars: int = 240):
    """Higgs v3 handles natural multi-sentence turns; split long text at paragraph/sentence bounds."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out = []
    for p_idx, para in enumerate(paragraphs):
        if len(para) <= max_chars:
            chunks = [para]
        else:
            sents = [s.strip() for s in re.findall(r"[^.!؟?؛]+[.!؟?؛]*", para) if s.strip()]
            chunks = []
            buf = ""
            for s in sents:
                if buf and len(buf) + len(s) + 1 <= max_chars:
                    buf = f"{buf} {s}"
                else:
                    if buf:
                        chunks.append(buf)
                    buf = s
            if buf:
                chunks.append(buf)
        for ci, ch in enumerate(chunks):
            is_para_end = (ci == len(chunks) - 1) and (p_idx < len(paragraphs) - 1)
            out.append((ch, is_para_end))
    return out


def main():
    parser = argparse.ArgumentParser(description="Higgs Audio v3 TTS (4B MLX) Persian Voice Cloning")
    parser.add_argument("--voice", required=True, help="Path to clean 5-15s reference WAV")
    parser.add_argument("--ref-text", default=None, help="Optional transcript of reference WAV")
    parser.add_argument("--text", help="Persian text to synthesize")
    parser.add_argument("--text-file", help="Path to UTF-8 text file")
    parser.add_argument("--output", default="outputs/higgs.wav")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--max-tokens", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text.strip()
    else:
        raise SystemExit("Provide either --text or --text-file")

    print(f"[Higgs v3] Loading {args.model} on Apple Silicon (MLX 6-bit)...")
    t0 = time.time()
    model = load_model(args.model)
    print(f"[Higgs v3] Loaded in {time.time() - t0:.1f}s")

    print(f"[Higgs v3] Encoding reference voice: {args.voice}")
    ref_codes = model.encode_reference_audio(args.voice)
    ref_text = args.ref_text.strip() if args.ref_text and args.ref_text.strip() else None

    normalized = normalize_fa(text)
    chunks = split_persian_paragraphs(normalized)
    sr = model.sample_rate
    fade_len = int(0.012 * sr)
    audio_parts = []

    t1 = time.time()
    for idx, (ch_text, is_para_end) in enumerate(chunks):
        print(f"  [Higgs v3] Chunk {idx + 1}/{len(chunks)}: {ch_text}")
        base_len = len(re.sub(r"[\u064e\u064f\u0650\u0651\u0654]", "", ch_text))
        min_cps = 6.5 if base_len < 45 else 8.0
        max_cps = 18.5 if base_len < 45 else 16.5
        best_w, best_err = None, 1e9

        for attempt in range(3):
            if args.seed is not None:
                mx.random.seed(args.seed + idx * 17 + attempt * 101)
            res = next(
                model.generate(
                    text=ch_text,
                    ref_audio_codes=ref_codes,
                    ref_text=ref_text,
                    temperature=args.temperature,
                    max_new_tokens=args.max_tokens,
                )
            )
            w = np.array(res.audio, dtype=np.float32).squeeze()
            nz = np.where(np.abs(w) > 0.008)[0]
            if len(nz) > 0:
                s_i = max(0, nz[0] - int(0.025 * sr))
                e_i = min(len(w), nz[-1] + int(0.045 * sr))
                w = w[s_i:e_i].copy()
            dur = len(w) / sr
            cps = base_len / max(dur, 0.1)
            err = abs(cps - 12.0)
            if err < best_err:
                best_w, best_err = w, err
            mx.clear_cache()
            if min_cps <= cps <= max_cps:
                break
            print(f"    [Auto-Retry {attempt + 1}/3] abnormal speed ({dur:.1f}s, {cps:.1f} cps), retrying...")

        w = best_w
        if len(w) > 2 * fade_len:
            w[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
            w[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

        audio_parts.append(w)
        if idx < len(chunks) - 1:
            pause_s = 0.42 if is_para_end else 0.22
            audio_parts.append(np.zeros(int(pause_s * sr), dtype=np.float32))

    gen_s = time.time() - t1
    full_wav = np.concatenate(audio_parts) if audio_parts else np.zeros(sr // 2, dtype=np.float32)
    peak = float(np.max(np.abs(full_wav))) if len(full_wav) > 0 else 0.0
    if peak > 0.01:
        full_wav = full_wav * (0.90 / peak)

    dur_s = len(full_wav) / sr
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), full_wav, sr)
    peak_gb = mx.get_peak_memory() / 1e9
    print(
        f"[Higgs v3] Saved {out_path} ({dur_s:.1f}s audio in {gen_s:.1f}s, "
        f"RTF={gen_s / max(dur_s, 0.01):.2f}x, peak MLX RAM={peak_gb:.2f} GB)"
    )


if __name__ == "__main__":
    main()
