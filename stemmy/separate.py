"""Audio I/O and chunked separation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
import torch
import yaml

from . import bs_roformer
from .bs_roformer import BSRoformer
from .device import pick_device
from .models import DEFAULT_MODEL, ensure_model

SAMPLE_RATE = 44100
# Display order in outputs / UI.
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")

ProgressFn = Callable[[float, str], None]


# ---------------------------------------------------------------- audio io

def load_audio(path: str | Path) -> np.ndarray:
    """Decode any audio file to float32 stereo (2, samples) at 44.1 kHz."""
    path = Path(path)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le",
               "-ac", "2", "-ar", str(SAMPLE_RATE), "-"]
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).T.copy()
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != SAMPLE_RATE:
        raise RuntimeError(f"{path.name} is {sr} Hz; install ffmpeg to resample automatically")
    data = data.T
    if data.shape[0] == 1:
        data = np.repeat(data, 2, axis=0)
    return np.ascontiguousarray(data[:2])


def waveform_peaks(audio: np.ndarray, points: int = 2000) -> list[float]:
    mono = np.abs(audio).max(axis=0)
    n = max(1, len(mono) // points)
    usable = mono[: (len(mono) // n) * n].reshape(-1, n).max(axis=1)
    return [round(float(v), 4) for v in usable]


def safe_name(name: str) -> str:
    return re.sub(r"[^\w\-. ]+", "_", name).strip() or "track"


# ---------------------------------------------------------------- model

class _TupleSafeLoader(yaml.SafeLoader):
    pass


_TupleSafeLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
)


class Separator:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str = "auto", log: Callable[[str], None] = print):
        self.spec = ensure_model(model_id)
        self.log = log
        with open(self.spec.config_path, encoding="utf-8") as f:
            self.config = yaml.load(f, Loader=_TupleSafeLoader)
        self.chunk_size = int(self.config["audio"]["chunk_size"])
        self.instruments = list(self.config["training"]["instruments"])

        self.model = BSRoformer(**self.config["model"])
        state = torch.load(self.spec.ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        # rotary 'freqs' buffers are recomputed deterministically; anything else is a real mismatch
        real_missing = [k for k in missing if not k.endswith("rotary_embed.freqs")]
        if real_missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch. missing={real_missing[:5]} unexpected={unexpected[:5]}")
        self.model.eval()

        dev, label = pick_device(device)
        self._set_device(dev, label)

    def _set_device(self, dev, label):
        self.model.to(dev)
        self.device_label = label
        is_dml = getattr(dev, "type", "") == "privateuseone"
        # DirectML: no fused attention; bound per-call memory (tuned on a 12 GB RX 6700 XT).
        bs_roformer.USE_SDPA = not is_dml
        bs_roformer.MAX_TOKENS = 32768 if is_dml else None
        self.log(f"Device: {label}")

    def _fallback_to_cpu(self, err: Exception):
        self.log(f"Accelerator failed ({type(err).__name__}: {err}); falling back to CPU")
        self._set_device(torch.device("cpu"), "cpu")

    @torch.no_grad()  # inference_mode() tensors break on DirectML
    def _run(self, chunk: torch.Tensor) -> torch.Tensor:
        try:
            return self.model(chunk)
        except Exception as e:  # noqa: BLE001 - any backend op failure
            if self.device_label == "cpu":
                raise
            self._fallback_to_cpu(e)
            return self.model(chunk)

    def demix(self, mix: np.ndarray, overlap: int = 2, progress: ProgressFn | None = None) -> dict[str, np.ndarray]:
        """Overlap-add chunked inference. mix: (2, T) float32."""
        C = self.chunk_size
        step = C // overlap
        fade = C // 10
        border = C - step
        x = torch.from_numpy(mix)
        T = x.shape[-1]

        padded = border > 0 and T > 2 * border
        if padded:
            x = torch.nn.functional.pad(x[None], (border, border), mode="reflect")[0]
        L = x.shape[-1]

        window = torch.ones(C)
        window[:fade] = torch.linspace(0, 1, fade)
        window[-fade:] = torch.linspace(1, 0, fade)

        n_stems = len(self.instruments)
        result = torch.zeros(n_stems, 2, L)
        counter = torch.zeros(L)
        starts = list(range(0, L, step))
        t0 = time.time()
        for idx, i in enumerate(starts):
            part = x[:, i : i + C]
            length = part.shape[-1]
            if length < C:
                mode = "reflect" if length > C // 2 + 1 else "constant"
                part = torch.nn.functional.pad(part[None], (0, C - length), mode=mode)[0]
            out = self._run(part[None])[0]  # (stems, 2, C)

            w = window.clone()
            if idx == 0:
                w[:fade] = 1
            if i + C >= L:
                w[-fade:] = 1
            result[..., i : i + length] += out[..., :length] * w[:length]
            counter[i : i + length] += w[:length]

            if progress:
                done = idx + 1
                eta = (time.time() - t0) / done * (len(starts) - done)
                progress(done / len(starts), f"chunk {done}/{len(starts)} · ~{eta:.0f}s left")
            if i + C >= L:
                break

        result = result / counter.clamp(min=1e-8)
        if padded:
            result = result[..., border:-border]
        return {name: result[k].numpy() for k, name in enumerate(self.instruments)}

    def separate_file(self, path: str | Path, out_root: str | Path, overlap: int = 2,
                      progress: ProgressFn | None = None, name: str | None = None) -> Path:
        """Separate one file into out_root/<track>/<stem>.wav plus meta.json. Returns the folder."""
        path = Path(path)
        out_dir = Path(out_root) / safe_name(name or path.stem)
        out_dir.mkdir(parents=True, exist_ok=True)

        if progress:
            progress(0.0, "decoding audio")
        mix = load_audio(path)
        t0 = time.time()
        stems = self.demix(mix, overlap=overlap, progress=progress)
        elapsed = time.time() - t0

        if progress:
            progress(1.0, "writing stems")
        peaks = {}
        for stem in STEM_ORDER:
            if stem not in stems:
                continue
            audio = stems[stem]
            sf.write(out_dir / f"{stem}.wav", audio.T, SAMPLE_RATE, subtype="PCM_24")
            peaks[stem] = waveform_peaks(audio)

        meta = {
            "title": name or path.stem,
            "source": path.name,
            "model": self.spec.id,
            "device": self.device_label,
            "overlap": overlap,
            "duration": mix.shape[-1] / SAMPLE_RATE,
            "seconds": round(elapsed, 1),
            "stems": [s for s in STEM_ORDER if s in stems],
            "peaks": peaks,
        }
        (out_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return out_dir
