#!/usr/bin/env python3
"""Convert already-downloaded Chatterbox Persian Expressive V2.5 PyTorch weights to native MLX."""

import json
import shutil
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.numpy import save_file
from safetensors.torch import load_file as torch_load_safetensors

from mlx_audio.tts.models.chatterbox.config import T3Config
from mlx_audio.tts.models.chatterbox.s3gen import S3Token2Wav
from mlx_audio.tts.models.chatterbox.s3tokenizer import S3TokenizerV2
from mlx_audio.tts.models.chatterbox.t3 import T3
from mlx_audio.tts.models.chatterbox.voice_encoder import VoiceEncoder


def to_mlx(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        out[k] = mx.array(arr)
    return out


def to_numpy(sd: dict, cast_fp16: bool = False) -> dict:
    out = {}
    for k, v in sd.items():
        if cast_fp16 and v.dtype == mx.float32:
            v = v.astype(mx.float16)
        arr = np.ascontiguousarray(np.array(v))
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        out[k] = arr
    return out


def main():
    root = Path(__file__).resolve().parent
    out_dir = root / "models" / "chatterbox-fa-mlx"
    s3tok_dir = out_dir / "s3tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    s3tok_dir.mkdir(parents=True, exist_ok=True)

    base_dir = Path(
        snapshot_download(
            repo_id="ResembleAI/chatterbox",
            allow_patterns=[
                "ve.pt",
                "s3gen.pt",
                "grapheme_mtl_merged_expanded_v1.json",
                "Cangjie5_TC.json",
            ],
        )
    )
    t3_fa_path = Path(
        hf_hub_download(
            repo_id="ramin-mahmoodi/Chatterbox-Persian-Expressive",
            filename="t3_fa_expressive.safetensors",
        )
    )

    all_weights = {}

    print("1/4 Converting VoiceEncoder (ve.pt)...")
    ve_sd = torch.load(base_dir / "ve.pt", map_location="cpu", weights_only=True)
    ve_mx = VoiceEncoder().sanitize(to_mlx(ve_sd))
    for k, v in to_numpy(ve_mx).items():
        all_weights[f"ve.{k}"] = v

    print("2/4 Converting Persian T3 (t3_fa_expressive.safetensors -> fp16)...")
    t3_sd = torch_load_safetensors(str(t3_fa_path), device="cpu")
    t3_sd = {k: v for k, v in t3_sd.items() if not k.startswith("patched_model.")}
    t3_mx = T3(T3Config.multilingual()).sanitize(to_mlx(t3_sd))
    for k, v in to_numpy(t3_mx, cast_fp16=True).items():
        all_weights[f"t3.{k}"] = v

    print("3/4 Converting S3Gen & S3TokenizerV2 (s3gen.pt)...")
    s3_full = torch.load(base_dir / "s3gen.pt", map_location="cpu", weights_only=True)
    s3gen_sd = {k: v for k, v in s3_full.items() if not k.startswith("tokenizer.")}
    s3tok_sd = {k[len("tokenizer."):]: v for k, v in s3_full.items() if k.startswith("tokenizer.")}

    s3gen_mx = S3Token2Wav().sanitize(to_mlx(s3gen_sd))
    for k, v in to_numpy(s3gen_mx).items():
        all_weights[f"s3gen.{k}"] = v

    s3tok_mx = S3TokenizerV2("speech_tokenizer_v2_25hz").sanitize(to_mlx(s3tok_sd))
    s3tok_np = to_numpy(s3tok_mx)

    print("4/4 Saving MLX safetensors & configs...")
    save_file(all_weights, str(out_dir / "model.safetensors"))
    save_file(s3tok_np, str(s3tok_dir / "model.safetensors"))

    shutil.copy2(base_dir / "grapheme_mtl_merged_expanded_v1.json", out_dir / "tokenizer.json")
    if (base_dir / "Cangjie5_TC.json").exists():
        shutil.copy2(base_dir / "Cangjie5_TC.json", out_dir / "Cangjie5_TC.json")

    config = {
        "model_type": "chatterbox",
        "multilingual": True,
        "t3_model": "v2",
        "text_preprocessing": "legacy",
        "vocab_size": 2454,
        "sample_rate": 24000,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (s3tok_dir / "config.json").write_text(
        json.dumps({"model_type": "s3_tokenizer_v2", "sample_rate": 16000, "token_rate": 25}, indent=2),
        encoding="utf-8",
    )

    mb_main = (out_dir / "model.safetensors").stat().st_size / 1e6
    mb_tok = (s3tok_dir / "model.safetensors").stat().st_size / 1e6
    print(f"Done! model.safetensors={mb_main:.1f} MB, s3tokenizer={mb_tok:.1f} MB")


if __name__ == "__main__":
    main()
