import os
import re
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download, snapshot_download
from chatterbox import mtl_tts
from chatterbox.models.t3 import T3
from chatterbox.models.t3.modules.t3_config import T3Config
from chatterbox.models.s3gen import S3Gen
from chatterbox.models.tokenizers import MTLTokenizer
from chatterbox.models.voice_encoder import VoiceEncoder

try:
    from num2fawords import words as num2words
except Exception:
    num2words = None


def patch_chatterbox_runtime():
    """Apply Persian runtime patches for Chatterbox inference:
    1. Relax AlignmentStreamAnalyzer false-positive repetition cutoff (2x -> 6x).
    2. Recognize Persian question mark '؟' and semicolon '؛' in punc_norm.
    """
    import chatterbox.models.t3.inference.alignment_stream_analyzer as asa_mod

    asa_path = asa_mod.__file__
    code = open(asa_path, "r", encoding="utf-8").read()
    old_snip = (
        "len(self.generated_tokens) >= 3 and\n"
        "            len(set(self.generated_tokens[-2:])) == 1"
    )
    new_snip = (
        "len(self.generated_tokens) >= 6 and\n"
        "            len(set(self.generated_tokens[-6:])) == 1"
    )
    if old_snip in code:
        open(asa_path, "w", encoding="utf-8").write(code.replace(old_snip, new_snip))

    _orig_punc_norm = mtl_tts.punc_norm

    def _persian_punc_norm(text: str) -> str:
        res = _orig_punc_norm(text)
        if res.endswith(("؟.", "؛.")):
            res = res[:-1]
        return res

    mtl_tts.punc_norm = _persian_punc_norm


def normalize_fa(text: str) -> str:
    """Normalize Persian text: unify Arabic glyphs, convert digits to words, keep diacritics."""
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
    """Split multi-paragraph Persian text into clean 3-7s chunks (35..105 base chars)."""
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


def load_persian_chatterbox(device: str = "mps") -> mtl_tts.ChatterboxMultilingualTTS:
    """Download only required base Chatterbox assets (skips unused 2.1GB base T3) + Persian T3."""
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"

    ckpt_dir = Path(
        snapshot_download(
            repo_id="ResembleAI/chatterbox",
            repo_type="model",
            revision="main",
            allow_patterns=[
                "ve.pt",
                "s3gen.pt",
                "grapheme_mtl_merged_expanded_v1.json",
                "conds.pt",
                "Cangjie5_TC.json",
            ],
            token=os.getenv("HF_TOKEN"),
        )
    )
    t3_fa_path = hf_hub_download(
        repo_id="ramin-mahmoodi/Chatterbox-Persian-Expressive",
        filename="t3_fa_expressive.safetensors",
    )

    map_location = torch.device("cpu")

    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(ckpt_dir / "ve.pt", map_location=map_location, weights_only=True))
    ve.to(device).eval()

    t3 = T3(T3Config.multilingual())
    sd = load_file(t3_fa_path, device="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("patched_model.")}
    t3.load_state_dict(sd, strict=True)
    t3.to(device).eval()

    s3gen = S3Gen()
    s3gen.load_state_dict(torch.load(ckpt_dir / "s3gen.pt", map_location=map_location, weights_only=True))
    s3gen.to(device).eval()

    tokenizer = MTLTokenizer(str(ckpt_dir / "grapheme_mtl_merged_expanded_v1.json"))
    conds = None
    if (builtin_voice := ckpt_dir / "conds.pt").exists():
        conds = mtl_tts.Conditionals.load(builtin_voice, map_location=map_location).to(device)

    return mtl_tts.ChatterboxMultilingualTTS(t3, s3gen, ve, tokenizer, device, conds=conds)


class PersianExpressiveEngine:
    def __init__(self, device: str = "mps"):
        patch_chatterbox_runtime()
        self.device = device
        self.model = load_persian_chatterbox(device=device)
        self.sr = 24000
        self._cached_ref = None

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        audio_prompt_path: str,
        exaggeration: float = 0.52,
        cfg_weight: float = 0.50,
        temperature: float = 0.60,
        repetition_penalty: float = 1.6,
        min_p: float = 0.05,
        seed: int | None = 42,
    ) -> np.ndarray:
        normalized = normalize_fa(text)
        base_exag = float(min(0.70, max(0.25, exaggeration)))
        chunks = chunk_persian_paragraphs(normalized, max_chars=105, min_chars=35)
        if not chunks:
            return np.zeros(self.sr // 2, dtype=np.float32)

        if self._cached_ref != audio_prompt_path:
            self.model.prepare_conditionals(audio_prompt_path, exaggeration=base_exag)
            self._cached_ref = audio_prompt_path

        audio_parts = []
        fade_len = int(0.012 * self.sr)

        for idx, (ch_text, is_para_end) in enumerate(chunks):
            print(f"  [Chatterbox] Chunk {idx + 1}/{len(chunks)}: {ch_text}")
            if ch_text.endswith("!"):
                seg_exag = min(0.70, base_exag + 0.10)
            elif ch_text.endswith(("؟", "?")):
                seg_exag = min(0.68, base_exag + 0.05)
            else:
                seg_exag = base_exag

            if seed is not None:
                torch.manual_seed(seed + idx)

            wav = self.model.generate(
                ch_text,
                language_id=None,
                audio_prompt_path=None,
                exaggeration=seg_exag,
                cfg_weight=cfg_weight,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
            )
            w = wav.squeeze().cpu().numpy().astype(np.float32)

            nz = np.where(np.abs(w) > 0.008)[0]
            if len(nz) > 0:
                s_i = max(0, nz[0] - int(0.025 * self.sr))
                e_i = min(len(w), nz[-1] + int(0.045 * self.sr))
                w = w[s_i:e_i].copy()
            if len(w) > 2 * fade_len:
                w[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                w[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)

            audio_parts.append(w)
            if idx < len(chunks) - 1:
                pause_s = 0.42 if is_para_end else 0.22
                audio_parts.append(np.zeros(int(pause_s * self.sr), dtype=np.float32))

        full_wav = np.concatenate(audio_parts)
        peak = float(np.max(np.abs(full_wav))) if len(full_wav) > 0 else 0.0
        if peak > 0.01:
            full_wav = full_wav * (0.90 / peak)
        return full_wav
