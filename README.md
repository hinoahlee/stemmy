# 🎛️ Stemmy

**Split any song into 6 stems and study the arrangement in a browser mixer.**
Runs 100% locally and offline.

🎤 Vocals · 🥁 Drums · 🎸 Bass · 🎸 Guitar · 🎹 Piano · 🎶 Other

---

## ⚡ Quick start

> 🔧 Needs [uv](https://docs.astral.sh/uv/) and `ffmpeg` on your PATH.

```powershell
uv sync
```

```powershell
uv run stemmy-ui
```

Your browser opens at <http://127.0.0.1:7860>. Drop in a song and go. 🎉

---

## 🔄 How it works

```mermaid
flowchart LR
    A["🎵 song.mp3<br/>(mp3 · flac · m4a · wav)"] --> B["🎚️ ffmpeg<br/>decode"]
    B --> C["🧠 BS-RoFormer SW<br/>6-stem model"]
    C --> D["📁 output/&lt;song&gt;/<br/>6 × .wav"]
    D --> E["🎛️ Browser mixer<br/>solo · mute · loop"]
```

| | |
|---|---|
| 🧠 **Model** | BS-RoFormer SW by jarredou — RoFormer family, the strongest open multi-stem architecture |
| 💾 **Weights** | ~700 MB, auto-downloaded on first run to `~/.stemmy/models` (override with `STEMMY_MODEL_DIR`) |
| 🔊 **Output** | `output/<song>/<stem>.wav` — 24-bit / 44.1 kHz |

---

## 🖥️ Hardware

Stemmy picks the fastest device it finds:

```mermaid
flowchart LR
    S([auto]) --> C{"NVIDIA CUDA?"}
    C -- yes --> CU["🟢 CUDA"]
    C -- no --> D{"DirectML GPU?<br/>(AMD · Intel · NVIDIA)"}
    D -- yes --> DM["🟢 DirectML"]
    D -- no --> CPU["🟡 CPU"]
```

| Device | 4-min song |
|---|---|
| 🚀 GPU (RX 6700 XT, DirectML) | ~3–4 min |
| 🐢 CPU only | ~7× slower |

---

## 💻 Command line

```powershell
uv run stemmy "song.mp3" "other song.flac" -o output
```

| Flag | Default | What it does |
|---|---|---|
| `--device` | `auto` | `auto` · `dml` · `cuda` · `cpu` |
| `--overlap` | `2` | `4` = slightly cleaner chunk seams, 2× slower |
| `-o` | `output` | Output folder |

---

## 🎛️ Mixer controls

| Input | Action |
|---|---|
| `Space` | ▶️ Play / pause |
| `1`–`6` | 🎧 Solo a stem (stackable) |
| `Shift` + `1`–`6` | 🔇 Mute a stem |
| Click waveform | ⏩ Seek |
| Drag on waveform | 🔁 Loop region |
| `Esc` | ❌ Clear loop |
| `←` / `→` | ⏪ ⏩ Jump 5 s |
| Speed `0.5` / `0.75` | 🐌 Slow down, same pitch |

---

## 🧪 Tests

```powershell
uv run pytest
```

---

## 📜 License notes

- 💻 **Code** — `stemmy/bs_roformer.py` is adapted from ZFTurbo/Music-Source-Separation-Training and lucidrains/BS-RoFormer (both MIT).
- ⚠️ **Model weights** — BS-RoFormer SW is **CC-BY-NC-SA-4.0** (non-commercial). Fine for personal study; check the license before any commercial use.
