"""Inference-only BS-RoFormer.

Adapted from ZFTurbo/Music-Source-Separation-Training (MIT License, (c) 2023 Roman Solovyev)
and lucidrains/BS-RoFormer (MIT License). Parameter names match the original so MSST/UVR
checkpoints load unchanged. Training-only code (losses, checkpointing) is removed.

Device split: STFT/iSTFT and complex math run on CPU (DirectML has no complex support);
the transformer and mask estimators run on whatever device the module's weights live on.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from torch import nn
from torch.nn import Module, ModuleList

# Set to False if the backend lacks scaled_dot_product_attention (falls back to explicit math).
USE_SDPA = True


class RotaryEmbedding(Module):
    """Full-dim rotary embedding, numerically identical to rotary_embedding_torch's default
    (theta=10000, interleaved pairs). Reimplemented because that library concatenates empty
    tensors, which DirectML rejects. Keeps a `freqs` parameter so checkpoints load as-is."""

    def __init__(self, dim, theta=10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)
        self._cache: dict = {}

    def _cos_sin(self, n, device, dtype):
        key = (n, str(device), dtype)
        if key not in self._cache:
            f = torch.einsum("i,j->ij", torch.arange(n, dtype=torch.float32), self.freqs.detach().float().cpu())
            f = f.repeat_interleave(2, dim=-1)  # (n, dim)
            self._cache[key] = (f.cos().to(device, dtype), f.sin().to(device, dtype))
        return self._cache[key]

    def rotate_queries_or_keys(self, t):
        cos, sin = self._cos_sin(t.shape[-2], t.device, t.dtype)
        pairs = t.reshape(*t.shape[:-1], -1, 2)
        x1, x2 = pairs[..., 0], pairs[..., 1]
        rotated = torch.stack((-x2, x1), dim=-1).reshape(t.shape)
        return t * cos + rotated * sin


class RMSNorm(Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# Max attention-matrix elements per block on the explicit-math path (~256 MB in fp32).
ATTN_BLOCK_ELEMS = 64 * 1024 * 1024


def _attend(q, k, v):
    if USE_SDPA:
        return F.scaled_dot_product_attention(q, k, v)
    # Explicit math, split over the batch dim so the (b, h, n, n) matrix fits in VRAM.
    b, h, n, _ = q.shape
    step = max(1, ATTN_BLOCK_ELEMS // (h * n * k.shape[-2]))
    scale = q.shape[-1] ** -0.5
    outs = []
    for i in range(0, b, step):
        sim = torch.matmul(q[i : i + step], k[i : i + step].transpose(-1, -2)) * scale
        outs.append(torch.matmul(sim.softmax(dim=-1), v[i : i + step]))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


class Attention(Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, rotary_embed=None):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(dropout))

    def forward(self, x):
        x = self.norm(x)
        q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = _attend(q, k, v)
        gates = self.to_gates(x)
        out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
        return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


class Transformer(Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0,
                 ff_mult=4, rotary_embed=None):
        super().__init__()
        self.layers = ModuleList(
            ModuleList([
                Attention(dim, heads, dim_head, attn_dropout, rotary_embed),
                FeedForward(dim, ff_mult, ff_dropout),
            ])
            for _ in range(depth)
        )
        self.norm = nn.Identity()

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return x


# Max tokens (batch * seq) per transformer call; bounds peak memory on GPUs. None = no slicing.
MAX_TOKENS: int | None = None


def _sync(t):
    """DirectML queues work asynchronously and only recycles freed memory once the queue
    drains; a tiny device->host read forces that so intermediates don't pile up in VRAM."""
    if t.device.type == "privateuseone":
        t.reshape(-1)[:1].cpu()
    return t


def _sliced(tf, x):
    if MAX_TOKENS is None or x.shape[0] * x.shape[1] <= MAX_TOKENS:
        return _sync(tf(x))
    step = max(1, MAX_TOKENS // x.shape[1])
    return torch.cat([_sync(tf(x[i : i + step])) for i in range(0, x.shape[0], step)], dim=0)


class BandSplit(Module):
    def __init__(self, dim, dim_inputs):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = ModuleList(
            nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs
        )

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


def _mlp(dim_in, dim_out, dim_hidden, depth):
    dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
    layers = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class GLU(Module):
    """nn.GLU equivalent; DirectML has no native glu kernel (silently runs on CPU)."""

    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return a * b.sigmoid()


class MaskEstimator(Module):
    def __init__(self, dim, dim_inputs, depth, mlp_expansion_factor=4):
        super().__init__()
        hidden = dim * mlp_expansion_factor
        self.to_freqs = ModuleList(
            nn.Sequential(_mlp(dim, d * 2, hidden, depth), GLU()) for d in dim_inputs
        )

    def forward(self, x):
        return torch.cat([mlp(b) for b, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


class BSRoformer(Module):
    def __init__(
        self,
        dim,
        *,
        depth,
        stereo=False,
        num_stems=1,
        time_transformer_depth=2,
        freq_transformer_depth=2,
        freqs_per_bands=(),
        dim_head=64,
        heads=8,
        attn_dropout=0.0,
        ff_dropout=0.0,
        stft_n_fft=2048,
        stft_hop_length=512,
        stft_win_length=2048,
        stft_normalized=False,
        zero_dc=True,
        mask_estimator_depth=2,
        mlp_expansion_factor=4,
        **_unused,  # training-only options from MSST configs
    ):
        super().__init__()
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc

        tkw = dict(dim=dim, heads=heads, dim_head=dim_head, attn_dropout=attn_dropout, ff_dropout=ff_dropout)
        time_rot = RotaryEmbedding(dim=dim_head)
        freq_rot = RotaryEmbedding(dim=dim_head)
        self.layers = ModuleList(
            ModuleList([
                Transformer(depth=time_transformer_depth, rotary_embed=time_rot, **tkw),
                Transformer(depth=freq_transformer_depth, rotary_embed=freq_rot, **tkw),
            ])
            for _ in range(depth)
        )
        self.final_norm = RMSNorm(dim)

        self.stft_kwargs = dict(n_fft=stft_n_fft, hop_length=stft_hop_length,
                                win_length=stft_win_length, normalized=stft_normalized)
        self.stft_win_length = stft_win_length

        freqs = stft_n_fft // 2 + 1
        assert sum(freqs_per_bands) == freqs, f"bands must sum to {freqs}, got {sum(freqs_per_bands)}"
        dims_c = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim, dims_c)
        self.mask_estimators = ModuleList(
            MaskEstimator(dim, dims_c, mask_estimator_depth, mlp_expansion_factor) for _ in range(num_stems)
        )

    @property
    def device(self):
        return self.final_norm.gamma.device

    def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
        """raw_audio: (batch, channels, time) on CPU. Returns (batch, stems, channels, time) on CPU."""
        dev = self.device
        b, s, t = raw_audio.shape
        window = torch.hann_window(self.stft_win_length)

        flat = raw_audio.reshape(b * s, t).float().cpu()
        spec = torch.stft(flat, **self.stft_kwargs, window=window, return_complex=True)  # (bs, f, frames)
        spec = torch.view_as_real(spec).reshape(b, s, *spec.shape[1:], 2)
        spec = rearrange(spec, "b s f t c -> b (f s) t c")

        x = rearrange(spec, "b f t c -> b t (f c)").to(dev)
        x = self.band_split(x)

        for time_tf, freq_tf in self.layers:
            x = rearrange(x, "b t f d -> b f t d")
            x, ps = pack([x], "* t d")
            x = _sliced(time_tf, x)
            (x,) = unpack(x, ps, "* t d")
            x = rearrange(x, "b f t d -> b t f d")
            x, ps = pack([x], "* f d")
            x = _sliced(freq_tf, x)
            (x,) = unpack(x, ps, "* f d")

        x = self.final_norm(x)
        mask = torch.stack([m(x) for m in self.mask_estimators], dim=1)
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2).float().cpu()

        spec_c = torch.view_as_complex(rearrange(spec, "b f t c -> b 1 f t c").contiguous())
        out = spec_c * torch.view_as_complex(mask.contiguous())
        out = rearrange(out, "b n (f s) t -> (b n s) f t", s=self.audio_channels)
        if self.zero_dc:
            out[:, 0] = 0.0
        audio = torch.istft(out, **self.stft_kwargs, window=window, return_complex=False, length=t)
        return rearrange(audio, "(b n s) t -> b n s t", s=self.audio_channels, n=self.num_stems)
