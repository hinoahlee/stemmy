"""Model registry and downloader."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

MODEL_DIR = Path(os.environ.get("STEMMY_MODEL_DIR", Path.home() / ".stemmy" / "models"))


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    description: str
    stems: tuple[str, ...]  # order of the model's output heads
    config_url: str
    ckpt_url: str
    ckpt_sha256: str
    license: str

    @property
    def dir(self) -> Path:
        return MODEL_DIR / self.id

    @property
    def config_path(self) -> Path:
        return self.dir / "config.yaml"

    @property
    def ckpt_path(self) -> Path:
        return self.dir / "model.ckpt"


_HF = "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/main"

MODELS: dict[str, ModelSpec] = {
    "bs-roformer-sw": ModelSpec(
        id="bs-roformer-sw",
        name="BS-RoFormer SW (6 stems)",
        description="jarredou's 6-stem BS-RoFormer: vocals, drums, bass, guitar, piano, other.",
        stems=("bass", "drums", "other", "vocals", "guitar", "piano"),
        config_url=f"{_HF}/BS-Rofo-SW-Fixed.yaml",
        ckpt_url=f"{_HF}/BS-Rofo-SW-Fixed.ckpt",
        ckpt_sha256="24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
        license="CC-BY-NC-SA-4.0 (non-commercial)",
    ),
}

DEFAULT_MODEL = "bs-roformer-sw"


def _download(url: str, dest: Path, sha256: str | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=f"Downloading {dest.name}"
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                h.update(chunk)
                bar.update(len(chunk))
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {url}")
    tmp.replace(dest)


def ensure_model(model_id: str = DEFAULT_MODEL) -> ModelSpec:
    """Download the model files if missing and return its spec."""
    if model_id not in MODELS:
        raise KeyError(f"Unknown model '{model_id}'. Available: {', '.join(MODELS)}")
    spec = MODELS[model_id]
    if not spec.config_path.exists():
        _download(spec.config_url, spec.config_path)
    if not spec.ckpt_path.exists():
        _download(spec.ckpt_url, spec.ckpt_path, spec.ckpt_sha256)
    return spec
