#!/usr/bin/env python3
"""Run Chatterbox Persian Expressive (V2.5, MIT license) locally on Mac."""

import argparse
import time
from pathlib import Path
import soundfile as sf
import torch

from persian_tts_engine import PersianExpressiveEngine


def main():
    parser = argparse.ArgumentParser(description="Chatterbox Persian Expressive V2.5 Voice Cloning")
    parser.add_argument("--voice", required=True, help="Path to clean 5-12s reference WAV")
    parser.add_argument("--text", help="Persian text to synthesize")
    parser.add_argument("--text-file", help="Path to UTF-8 text file with Persian script")
    parser.add_argument("--output", default="outputs/chatterbox.wav", help="Output WAV path")
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=0.52,
        help="0.35-0.42 formal | 0.50-0.60 podcast conversational | 0.62-0.70 dramatic",
    )
    parser.add_argument("--temperature", type=float, default=0.60)
    parser.add_argument("--cfg-weight", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text.strip()
    else:
        raise SystemExit("Provide either --text or --text-file")

    device = args.device
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    print(f"[Chatterbox] Loading Persian Expressive V2.5 on {device}...")
    t0 = time.time()
    engine = PersianExpressiveEngine(device=device)
    load_s = time.time() - t0
    print(f"[Chatterbox] Loaded in {load_s:.1f}s")

    t1 = time.time()
    try:
        wav = engine.synthesize(
            text=text,
            audio_prompt_path=args.voice,
            exaggeration=args.exaggeration,
            cfg_weight=args.cfg_weight,
            temperature=args.temperature,
            seed=args.seed,
        )
    except Exception as e:
        if device == "mps":
            print(f"[Chatterbox] MPS error ({e}); retrying cleanly on CPU...")
            engine = PersianExpressiveEngine(device="cpu")
            t1 = time.time()
            wav = engine.synthesize(
                text=text,
                audio_prompt_path=args.voice,
                exaggeration=args.exaggeration,
                cfg_weight=args.cfg_weight,
                temperature=args.temperature,
                seed=args.seed,
            )
        else:
            raise

    gen_s = time.time() - t1
    dur_s = len(wav) / engine.sr
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), wav, engine.sr)
    print(
        f"[Chatterbox] Saved {out_path} ({dur_s:.1f}s audio in {gen_s:.1f}s, "
        f"RTF={gen_s / max(dur_s, 0.01):.2f}x)"
    )


if __name__ == "__main__":
    main()
