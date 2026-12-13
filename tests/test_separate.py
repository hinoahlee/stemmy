"""Tests that don't need the 700 MB checkpoint, plus one real-model test (skipped if absent)."""

import numpy as np
import pytest
import torch

from stemmy import bs_roformer
from stemmy.models import MODELS, DEFAULT_MODEL
from stemmy.separate import Separator, waveform_peaks


class _IdentitySeparator(Separator):
    """Separator whose 'model' returns the input for every stem: exposes overlap-add math."""

    def __init__(self, chunk_size=44100, stems=("bass", "drums", "other", "vocals", "guitar", "piano")):
        self.chunk_size = chunk_size
        self.instruments = list(stems)
        self.device_label = "cpu"

    def _run(self, chunk):
        return chunk[:, None].repeat(1, len(self.instruments), 1, 1)


@pytest.mark.parametrize("overlap", [2, 4])
@pytest.mark.parametrize("seconds", [0.3, 1.0, 2.7, 9.1])
def test_overlap_add_reconstructs_input(overlap, seconds):
    rng = np.random.default_rng(0)
    mix = rng.standard_normal((2, int(44100 * seconds))).astype(np.float32) * 0.1
    out = _IdentitySeparator().demix(mix, overlap=overlap)
    assert set(out) == {"bass", "drums", "other", "vocals", "guitar", "piano"}
    for stem in out.values():
        assert stem.shape == mix.shape
        np.testing.assert_allclose(stem, mix, atol=1e-5)


def test_waveform_peaks():
    audio = np.zeros((2, 10000), dtype=np.float32)
    audio[1, 5000] = -0.5
    peaks = waveform_peaks(audio, points=100)
    assert len(peaks) == 100 and max(peaks) == 0.5


def test_rotary_matches_reference_library():
    ref_lib = pytest.importorskip("rotary_embedding_torch")
    ours = bs_roformer.RotaryEmbedding(dim=64)
    ref = ref_lib.RotaryEmbedding(dim=64)
    q = torch.randn(2, 8, 37, 64)
    torch.testing.assert_close(ours.rotate_queries_or_keys(q), ref.rotate_queries_or_keys(q))


@pytest.mark.skipif(not MODELS[DEFAULT_MODEL].ckpt_path.exists(), reason="model not downloaded")
def test_real_model_sums_to_mix():
    sep = Separator(device="cpu", log=lambda m: None)
    t = np.arange(44100 * 3) / 44100
    mix = np.stack([0.3 * np.sin(2 * np.pi * 110 * t)] * 2).astype(np.float32)
    out = sep.demix(mix)
    assert len(out) == 6
    total = sum(out.values())
    resid = np.sqrt(np.mean((total - mix) ** 2)) / np.sqrt(np.mean(mix**2))
    assert resid < 0.3
