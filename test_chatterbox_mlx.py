#!/usr/bin/env python3
"""Run Chatterbox Persian Expressive (V2.5, MIT) natively on Apple Silicon via MLX."""

import argparse
import json
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf

from mlx_audio.tts.models.chatterbox.chatterbox import Model, punc_norm as _orig_punc_norm
from mlx_audio.tts.models.chatterbox.config import ModelConfig
from mlx_audio.tts.models.chatterbox.s3tokenizer import S3TokenizerV2

try:
    from num2fawords import words as num2words
except Exception:
    num2words = None


def persian_punc_norm(text: str) -> str:
    res = _orig_punc_norm(text, capitalize=False)
    if res.endswith(("؟.", "؛.")):
        res = res[:-1]
    return res


def normalize_fa(text: str) -> str:
    text = text.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("\u200c", " ")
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


_DIAC_STRIP_RE = re.compile(r"[\u064e\u064f\u0650\u0651\u0654]")


def _base_len(s: str) -> int:
    return len(_DIAC_STRIP_RE.sub("", s))


def chunk_persian_paragraphs(text: str, max_chars: int = 105, min_chars: int = 35):
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    out = []
    for p_idx, para in enumerate(paragraphs):
        sents = [s.strip() for s in re.findall(r"[^.!؟?؛]+[.!؟?؛]*", para) if s.strip()]
        pieces = []
        for s in sents:
            if _base_len(s) <= max_chars:
                pieces.append(s)
            else:
                clauses = [c.strip() for c in re.split(r"(?<=،)", s) if c.strip()]
                cbuf = ""
                for cl in clauses:
                    if cbuf and _base_len(cbuf) + _base_len(cl) + 1 <= max_chars:
                        cbuf = (cbuf + " " + cl).strip()
                    else:
                        if cbuf:
                            pieces.append(cbuf)
                        cbuf = cl
                if cbuf:
                    pieces.append(cbuf)

        para_chunks = []
        for pc in pieces:
            if (
                para_chunks
                and (
                    _base_len(para_chunks[-1]) < min_chars
                    or (_base_len(para_chunks[-1]) + _base_len(pc) + 1 <= 95)
                )
                and (_base_len(para_chunks[-1]) + _base_len(pc) + 1 <= max_chars + 10)
            ):
                para_chunks[-1] = (para_chunks[-1] + " " + pc).strip()
            else:
                para_chunks.append(pc)

        if len(para_chunks) >= 2 and _base_len(para_chunks[-1]) < min_chars:
            para_chunks[-2] = (para_chunks[-2] + " " + para_chunks[-1]).strip()
            para_chunks.pop()

        for ci, ch in enumerate(para_chunks):
            is_p_end = (ci == len(para_chunks) - 1) and (p_idx < len(paragraphs) - 1)
            out.append((ch, is_p_end))
    return out


def load_local_mlx_chatterbox(model_dir: Path) -> Model:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = Model(ModelConfig.from_dict(cfg))

    all_w = mx.load(str(model_dir / "model.safetensors"))
    ve_w = {k[3:]: v for k, v in all_w.items() if k.startswith("ve.")}
    t3_w = {k[3:]: v for k, v in all_w.items() if k.startswith("t3.")}
    s3g_w = {k[6:]: v for k, v in all_w.items() if k.startswith("s3gen.")}

    model.ve.load_weights(list(ve_w.items()), strict=True)
    model.t3.load_weights(list(t3_w.items()), strict=False)
    model.s3gen.load_weights(list(s3g_w.items()), strict=False)

    s3tok_w = mx.load(str(model_dir / "s3tokenizer" / "model.safetensors"))
    model._s3_tokenizer = S3TokenizerV2("speech_tokenizer_v2_25hz")
    model._s3_tokenizer.load_weights(list(s3tok_w.items()), strict=False)

    model._init_text_tokenizers(model_dir)
    mx.eval(model.parameters(), model._s3_tokenizer.parameters())
    model.eval()

    # Override tokenizer hook for Persian (language_id=None + Persian punctuation norm)
    def _persian_tokenize(text: str, lang_code: str = None) -> mx.array:
        return model.mtl_tokenizer.text_to_tokens(persian_punc_norm(text), language_id=None)

    model._tokenize_text = _persian_tokenize
    return model


def main():
    parser = argparse.ArgumentParser(description="Chatterbox Persian Expressive V2.5 (MLX)")
    parser.add_argument("--voice", required=True, help="Path to clean 5-12s reference WAV")
    parser.add_argument("--text", help="Persian text to synthesize")
    parser.add_argument("--text-file", help="Path to UTF-8 text file")
    parser.add_argument("--output", default="outputs/chatterbox.wav")
    parser.add_argument("--exaggeration", type=float, default=0.52)
    parser.add_argument("--temperature", type=float, default=0.60)
    parser.add_argument("--cfg-weight", type=float, default=0.50)
    parser.add_argument("--repetition-penalty", type=float, default=1.6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8").strip()
    elif args.text:
        text = args.text.strip()
    else:
        raise SystemExit("Provide either --text or --text-file")

    model_dir = Path(__file__).resolve().parent / "models" / "chatterbox-fa-mlx"
    if not (model_dir / "model.safetensors").exists():
        raise SystemExit(f"MLX weights not found at {model_dir}. Run convert_chatterbox_mlx.py first.")

    print("[Chatterbox MLX] Loading Persian Expressive V2.5 on Apple Silicon...")
    t0 = time.time()
    model = load_local_mlx_chatterbox(model_dir)
    print(f"[Chatterbox MLX] Loaded in {time.time() - t0:.1f}s")

    base_exag = float(min(0.70, max(0.25, args.exaggeration)))
    conds = model.prepare_conditionals(args.voice, 24000, exaggeration=base_exag)

    normalized = normalize_fa(text)
    chunks = chunk_persian_paragraphs(normalized, max_chars=105, min_chars=35)
    sr = 24000
    fade_len = int(0.012 * sr)
    audio_parts = []

    t1 = time.time()
    for idx, (ch_text, is_para_end) in enumerate(chunks):
        print(f"  [Chatterbox MLX] Chunk {idx + 1}/{len(chunks)}: {ch_text}")
        if ch_text.endswith("!"):
            seg_exag = min(0.70, base_exag + 0.10)
        elif ch_text.endswith(("؟", "?")):
            seg_exag = min(0.68, base_exag + 0.05)
        else:
            seg_exag = base_exag

        blen = _base_len(ch_text)
        min_cps = 6.5 if blen < 45 else 8.0
        max_cps = 18.5 if blen < 45 else 16.5
        best_w, best_err = None, 1e9

        for attempt in range(3):
            if args.seed is not None:
                mx.random.seed(args.seed + idx * 17 + attempt * 101)
            res = next(
                model.generate(
                    text=ch_text,
                    conds=conds,
                    exaggeration=seg_exag,
                    cfg_weight=args.cfg_weight,
                    temperature=args.temperature,
                    repetition_penalty=args.repetition_penalty,
                    min_p=0.05,
                    top_p=1.0,
                    max_new_tokens=1000,
                    lang_code="fa",
                )
            )
            w = np.array(res.audio, dtype=np.float32).squeeze()
            nz = np.where(np.abs(w) > 0.008)[0]
            if len(nz) > 0:
                s_i = max(0, nz[0] - int(0.025 * sr))
                e_i = min(len(w), nz[-1] + int(0.045 * sr))
                w = w[s_i:e_i].copy()
            dur = len(w) / sr
            cps = blen / max(dur, 0.1)
            err = abs(cps - 12.4)
            if err < best_err:
                best_w, best_err = w, err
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
        f"[Chatterbox MLX] Saved {out_path} ({dur_s:.1f}s audio in {gen_s:.1f}s, "
        f"RTF={gen_s / max(dur_s, 0.01):.2f}x, peak MLX RAM={peak_gb:.2f} GB)"
    )


if __name__ == "__main__":
    main()
