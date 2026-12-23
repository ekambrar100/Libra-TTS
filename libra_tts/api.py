"""LibraTTS: text in, 24 kHz speech out."""
from __future__ import annotations

import platform
import sys
from typing import List, Optional

import numpy as np

from .config import Config, Sampling, model_dir
from .frontend import FrontEnd, language_runs
from .prompt import Tokenizer, build_prompt


def end_run_on(audio: np.ndarray, estimated_frames: float, sample_rate: int = 24000, frame_rate: float = 12.5,
               silence_db: float = -50.0, silent_s: float = 3.5, min_fraction: float = 0.3,
               tail_s: float = 0.35) -> np.ndarray:
    """An utterance the voice has finished but kept padding with near-silence instead of stopping: once speech has
    been heard, ``silent_s`` of consecutive near-silent frames (RMS at or below ``silence_db`` dBFS) ends it, but not
    before ``min_fraction`` of its estimated frames; ``tail_s`` of the silence after the last voiced frame is kept."""
    n = int(round(sample_rate / frame_rate))
    k = len(audio) // n
    loud = np.square(audio[:k * n].reshape(k, n).astype(np.float64)).mean(1) > 10 ** (silence_db / 10)
    need = max(1, int(round(silent_s * frame_rate)))
    voiced, run, last = False, 0, 0
    for i, v in enumerate(loud):
        if v:
            voiced, run, last = True, 0, i + 1
        elif voiced:
            run += 1
            if run >= need and i + 1 >= min_fraction * estimated_frames:
                return audio[:last * n + int(round(tail_s * sample_rate))]
    return audio


def _moving_rms(x: np.ndarray, win: int) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    n = len(x64)
    if win <= 1 or n == 0:
        return np.abs(x64)
    left = (win - 1) // 2
    right = win - 1 - left
    cs = np.zeros(n + win, dtype=np.float64)
    np.cumsum(x64 * x64, out=cs[left + 1:left + 1 + n])
    if right > 0:
        cs[left + 1 + n:] = cs[left + n]
    return np.sqrt(np.maximum((cs[win:] - cs[:-win]) / float(win), 0.0))


def _cosine_fade(n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    return 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float64)))


def trim_end_blip(audio: np.ndarray, sr: int = 24000, win_s: float = 0.010, rms_thr: float = 0.01,
                  max_blip_s: float = 0.12, min_silence_s: float = 0.15, end_margin_s: float = 0.020,
                  fade_s: float = 0.015) -> np.ndarray:
    """Remove a stray end-of-clip blip (<= ``max_blip_s`` following >= ``min_silence_s`` of silence and running
    to within ``end_margin_s`` of the end), replacing everything after the silence with a short raised-cosine fade.
    Speech before the silence stays bit-identical; clips without a blip are returned bit-identical."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return arr
    mono = arr if arr.ndim == 1 else arr.mean(axis=1)
    n = len(mono)
    win = max(1, int(round(win_s * sr)))
    if n < win:
        return arr
    e = _moving_rms(mono, win)
    on = e > rms_thr
    z = np.flatnonzero(on)
    if len(z) == 0 or (n - int(z[-1])) > int(round(end_margin_s * sr)):
        return arr
    last_on = int(z[-1])
    off = np.flatnonzero(~on[:last_on])
    if len(off) == 0:
        return arr
    st = int(off[-1]) + 1
    if (last_on - st) / float(sr) > max_blip_s:
        return arr
    prev = np.flatnonzero(on[:st])
    if len(prev) == 0:
        return arr
    prev_end = int(prev[-1])
    if (st - prev_end) / float(sr) < min_silence_s:
        return arr
    fade_n = max(1, int(round(fade_s * sr)))
    cut_end = max(prev_end + 1, st - win)
    fade_start = max(prev_end + 1, cut_end - fade_n)
    out = arr[:cut_end].copy()
    n_fade = cut_end - fade_start
    if n_fade > 0:
        ramp = _cosine_fade(n_fade)
        if out.ndim == 1:
            out[fade_start:] = (out[fade_start:].astype(np.float64) * ramp).astype(arr.dtype)
        else:
            out[fade_start:] = (out[fade_start:].astype(np.float64) * ramp[:, None]).astype(arr.dtype)
    return out


def _default_backend() -> str:
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401
            return "mlx"
        except ImportError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "onnx"


class LibraTTS:
    def __init__(self, model: Optional[str] = None, backend: str = "auto", threads: Optional[int] = None,
                 batch_size: int = 64, compile: Optional[bool] = None):
        """model: a local model folder or a Hugging Face repo id (default: the released model).
        backend: "mlx" (Apple silicon GPU), "cuda" (NVIDIA GPU, PyTorch), "onnx" (ONNX Runtime, CPU) or "auto" (the
        first of these that is installed).
        batch_size: utterances of a long text generated together on a GPU (64: ~4 GB peak).
        compile: on CUDA, compile each layer with torch.compile where Triton is available (Linux): ~15% faster one
        sentence at a time, ~6 s more to load (default on; off for one-shot use)."""
        self.backend_name = _default_backend() if backend == "auto" else backend
        self.batch_size = batch_size
        self.cfg = Config(model_dir(model, self.backend_name))
        self.tok = Tokenizer(self.cfg)
        self.front = FrontEnd(self.cfg, self.tok)
        if self.backend_name == "mlx":
            from .mlx_backend import MLXBackend
            self.backend = MLXBackend(self.cfg)
        elif self.backend_name == "cuda":
            from .torch_backend import TorchBackend
            self.backend = TorchBackend(self.cfg, compile=compile)
        elif self.backend_name == "onnx":
            from .onnx_backend import OnnxBackend
            self.backend = OnnxBackend(self.cfg, threads=threads)
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.sample_rate = self.cfg.sample_rate

    @property
    def voices(self) -> List[str]:
        return list(self.cfg.voices)

    @property
    def languages(self) -> List[str]:
        return sorted(self.cfg.languages)

    @property
    def styles(self) -> List[str]:
        return list(self.cfg.styles)

    @property
    def tags(self) -> List[str]:
        return list(self.cfg.tags)

    def synthesize(self, text: str, voice: Optional[str] = None, lang: str = "auto", style: Optional[str] = None,
                   pace: Optional[str] = None, seed: int = 0, sampling: Optional[Sampling] = None,
                   gap: float = 0.3) -> np.ndarray:
        """Speech for ``text`` as float32 samples at ``sample_rate``. lang: an ISO code ("en", "zh", ...) or "auto"
        (each sentence by its script, so one text can mix languages; Latin script = English). style: "warm",
        "whispering", ... (``styles``); pace: "slow" or "fast", with a style. Inline tags in the text (``tags``:
        <laugh>, <sigh>, ...) are performed where they stand. Long text is read utterance by utterance, joined by
        ``gap`` s."""
        voice = voice or self.cfg.default_voice
        runs = language_runs(text) if lang == "auto" else [(lang, text)]
        s = sampling or self.cfg.sampling
        instruction = self.cfg.style_text(style, pace)
        style_ids = self.tok.encode_style(instruction) if instruction else None
        utts = [(lg, u) for lg, t in runs for u in self.front.utterances(t, lg)]
        if not utts:
            return np.zeros(0, np.float32)
        prompts = [build_prompt(self.cfg, self.front.encode(u, lg), voice, lg, style_ids) for lg, u in utts]
        est = [len(u) / self.cfg.language(lg)["chars_per_second"] * self.cfg.frame_rate for lg, u in utts]
        caps = [min(self.cfg.max_frames, int(e * 2.5) + 75) for e in est]
        seeds = [(seed * 1000003 + 7919 * i) & 0x7FFFFFFF for i in range(len(utts))]
        if self.backend_name in ("mlx", "cuda"):
            B = self.batch_size
            codes = [c for i in range(0, len(prompts), B)
                     for c in self.backend.generate(prompts[i:i + B], seeds[i:i + B], caps[i:i + B], s)]
        else:
            codes = [self.backend.generate(p, sd, cap, s) for p, sd, cap in zip(prompts, seeds, caps)]
        pause = np.zeros(int(gap * self.sample_rate), np.float32)
        parts: List[np.ndarray] = []
        for c, e in zip(codes, est):
            parts += [trim_end_blip(end_run_on(self.backend.decode(c), e, self.sample_rate, self.cfg.frame_rate), self.sample_rate), pause]
        return np.concatenate(parts[:-1])

    def save(self, path: str, audio: np.ndarray):
        import soundfile as sf
        sf.write(path, audio, self.sample_rate, subtype="PCM_16")
