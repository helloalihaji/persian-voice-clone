#!/usr/bin/env python3
"""Run OmniVoice (MLX) Persian zero-shot voice cloning locally on Apple Silicon."""

import argparse
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.tts.utils import load_model
from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt

try:
    from num2fawords import words as num2words
except Exception:
    num2words = None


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


def split_persian_sentences(text: str, max_chars: int = 160):
    """Split Persian script into clean sentence chunks for stable diffusion synthesis."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out = []
    for p_idx, para in enumerate(paragraphs):
        sents = [s.strip() for s in re.findall(r"[^.!؟?؛]+[.!؟?؛]*", para) if s.strip()]
        chunks = []
        for s in sents:
            if len(s) <= max_chars:
                chunks.append(s)
            else:
                clauses = [c.strip() for c in re.split(r"(?<=،)", s) if c.strip()]
                buf = ""
                for cl in clauses:
                    if buf and len(buf) + len(cl) + 1 <= max_chars:
                        buf = f"{buf} {cl}"
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = cl
                if buf:
                    chunks.append(buf)
        packed = []
        for ch in chunks:
            if packed and len(packed[-1]) < 35 and len(packed[-1]) + len(ch) + 1 <= max_chars:
                packed[-1] = f"{packed[-1]} {ch}"
            else:
                packed.append(ch)
        for ci, ch in enumerate(packed):
            is_para_end = (ci == len(packed) - 1) and (p_idx < len(paragraphs) - 1)
            out.append((ch, is_para_end))
    return out


def main():
    parser = argparse.ArgumentParser(description="OmniVoice MLX Persian Voice Cloning")
    parser.add_argument("--voice", required=True, help="Path to clean 5-12s reference WAV")
    parser.add_argument("--ref-text", default=None, help="Optional exact Persian transcript of reference WAV")
    parser.add_argument("--text", help="Persian text to synthesize")
    parser.add_argument("--text-file", help="Path to UTF-8 text file with Persian script")
    parser.add_argument("--output", default="outputs/omnivoice.wav", help="Output WAV path")
    parser.add_argument(
        "--model",
        default="mlx-community/OmniVoice-bfloat16",
        help="HF MLX repo (e.g. mlx-community/OmniVoice-bfloat16 or mlx-community/OmniVoice-8bit)",
    )
    parser.add_argument("--steps", type=int, default=32, help="Diffusion steps (16=fast, 32=best)")
    parser.add_argument("--guidance", type=float, default=2.0)
    args = parser.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text.strip()
    else:
        raise SystemExit("Provide either --text or --text-file")

    print(f"[OmniVoice] Loading {args.model} on Apple Silicon (MLX)...")
    t0 = time.time()
    model = load_model(args.model)
    print(f"[OmniVoice] Loaded in {time.time() - t0:.1f}s")

    print(f"[OmniVoice] Encoding reference voice: {args.voice}")
    ref_tokens = create_voice_clone_prompt(
        args.voice,
        tokenizer=model.audio_tokenizer,
        ref_text=args.ref_text,
        max_duration_s=12.0,
    )

    normalized = normalize_fa(text)
    chunks = split_persian_sentences(normalized)
    sr = model.sample_rate
    fade_len = int(0.012 * sr)
    audio_parts = []

    t1 = time.time()
    for idx, (ch_text, is_para_end) in enumerate(chunks):
        print(f"  [OmniVoice] Chunk {idx + 1}/{len(chunks)}: {ch_text}")
        res = next(
            model.generate(
                text=ch_text,
                language="fa",
                ref_tokens=ref_tokens,
                ref_text=args.ref_text,
                duration_s=None,
                num_steps=args.steps,
                guidance_scale=args.guidance,
            )
        )
        w = np.array(res.audio, dtype=np.float32).squeeze()

        nz = np.where(np.abs(w) > 0.008)[0]
        if len(nz) > 0:
            s_i = max(0, nz[0] - int(0.025 * sr))
            e_i = min(len(w), nz[-1] + int(0.045 * sr))
            w = w[s_i:e_i].copy()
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
        f"[OmniVoice] Saved {out_path} ({dur_s:.1f}s audio in {gen_s:.1f}s, "
        f"RTF={gen_s / max(dur_s, 0.01):.2f}x, peak MLX RAM={peak_gb:.2f} GB)"
    )


if __name__ == "__main__":
    main()
