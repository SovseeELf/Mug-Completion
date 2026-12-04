# Mugcompletion

English | [简体中文](README_ZH.md)

A **4K rhythm game chart completion tool** built on top of [Mapperatorinator v32](https://github.com/OliBomby/Mapperatorinator), supporting Malody (`.mcz`) and osu!mania (`.osz` / `.osu`).

When I make charts, I often lose motivation after mapping the main challenging sections. I ended up with a pile of unfinished charts, so I built Mugcompletion to fill in the gaps.

Both `v1` and `v2` model weights are bundled with the repository (you can switch between them directly in the WebUI). On first launch, the official `Mapperatorinator-v32` base model (~830 MB) is automatically downloaded from Hugging Face and verified by SHA-256.

---

## Features

- **Half-chart completion**: Drop in a `.mcz`, `.osz`, or `.osu` file to fill empty gaps (auto-detected or manually marked) while keeping all existing notes and timing points untouched.
- **Live streaming preview & audio playback**: 4K playfield with scroll navigation, beat-grid snapping, and synchronized audio + hitsound playback.
- **Region refinement & version history**: Select any region on the overview strip, fine-tune boundaries on the 4K playfield, and regenerate locally while keeping previous versions for A/B comparison.
- **Resume after stop**: Stopping mid-run preserves generated notes so you can continue filling remaining gaps or refine regions immediately.
- **Multi-format export**: Export directly to `.mcz` (Malody), `.osz` (osu!), and `.osu`.

---

## Quick Start (Windows)

Requirements: **Python 3.10+** and **Git** (NVIDIA GPU recommended; CPU mode is also supported).

**VRAM / RAM**: GPU mode requires **2 GB of VRAM**.

```bash
git clone https://github.com/SovseeELf/Mugcompletion.git
cd Mugcompletion
```

Double-click **`start.bat`**:

1. Detects your environment; if dependencies are missing, automatically creates a local `.venv` and installs PyTorch (auto-detecting NVIDIA CUDA or CPU) plus `requirements.txt`.
2. Downloads and verifies the official `Mapperatorinator-v32` base model into `models/`.
3. Picks the first available port (starting at `5001`, auto-incrementing if occupied) and opens the WebUI in your browser.

> To install manually or specify a PyTorch backend:
> - `install.bat` (auto-detect GPU)
> - `install.bat cu124` (older NVIDIA drivers)
> - `install.bat cpu` (CPU-only)

### Hugging Face Mirror

If Hugging Face is slow in your region, set `HF_ENDPOINT` before starting:

```bat
set HF_ENDPOINT=https://hf-mirror.com
start.bat
```

---

## Manual Setup (Linux / macOS / CLI)

```bash
git clone https://github.com/SovseeELf/Mugcompletion.git
cd Mugcompletion

python -m venv .venv
source .venv/bin/activate

# Install PyTorch for your platform (see https://pytorch.org/get-started/locally/)
pip install torch torchaudio
pip install -r requirements.txt

# Download and verify the official Mapperatorinator-v32 base model
python restore_p6_base.py --checkpoint preserved_checkpoints/v1

# Start the WebUI
python fill_webui.py --port 5001 --open-browser
```

---

## Project Structure

```text
Mugcompletion/
├── start.bat               # Check dependencies and launch the WebUI
├── install.bat             # Create .venv, install dependencies, download base model
├── fill_webui.py           # WebUI server entry point
├── restore_p6_base.py      # Official v32 base model downloader & SHA-256 verifier
├── requirements.txt        # Studio & inference dependencies
├── preserved_checkpoints/  # Bundled v1 & v2 model weights
├── static/                 # WebUI frontend & hitsounds
├── core/                   # Inference, chart I/O, export, and refinement modules
├── configs/                # v32 inference configs
├── osuT5/                  # Model architecture and runtime
├── osu_diffusion/          # Upstream config & tokenizer dependency
└── conditioning_prep/      # Atomic file & guide helpers
```

---

## Author's Notes

- Generation quality is fairly sensitive to the random seed. If the opening section doesn't feel right, stopping and hitting **Retry** for a fresh seed usually helps a lot. `v2` is less consistent than `v1` and is kept as an experimental option — `v1` is recommended for everyday use.
- This is my first deep learning project. Many thanks to **Mugdiffusion** and **Mapperatorinator** for all the technical inspiration along the way — the repository name `Mugcompletion` is a tribute to Mugdiffusion.
- Bilibili: **@黑前白屋**

---

## Credits & License

- Base model: [OliBomby/Mapperatorinator](https://github.com/OliBomby/Mapperatorinator) (`Mapperatorinator-v32`).
- License: [MIT License](LICENSE).
