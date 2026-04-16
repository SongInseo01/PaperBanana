# PaperBanana Fork

This fork keeps the original PaperBanana generation pipeline, but narrows the focus to one practical addition:

- a live monitoring web on port `7861`
- automatically launched when `python app.py` starts
- shows where the current run is in the pipeline and what each candidate is doing

Original upstream project:

- PaperBanana repo: https://github.com/dwzhu-pku/PaperBanana
- Paper: https://arxiv.org/abs/2601.23265

## What This Fork Adds

The original Gradio app on port `7860` is still the main UI.

This fork adds a second lightweight monitoring page on port `7861` that tracks:

- current input caption and method preview
- selected pipeline mode, retrieval setting, and model names
- retrieval status and reference count
- per-candidate status
- current stage for each candidate
- critic round progress
- recent pipeline events

The monitor is read-only and runs in the same process as `app.py`.

## Monitor Pages

When you run:

```bash
python app.py
```

you get:

- main app: `http://127.0.0.1:7860`
- monitor: `http://127.0.0.1:7861`

The monitor is started automatically from `app.py`.

## Monitored Pipeline Stages

This fork emits live events for:

- retrieval start and completion
- candidate start
- planner start and completion
- stylist start and completion
- initial visualization start and completion
- critic round feedback start and completion
- critic round re-visualization start and completion
- candidate completion or failure
- overall batch progress

## Quick Start

### 1. Clone

```bash
git clone https://github.com/SongInseo01/PaperBanana.git
cd PaperBanana
```

### 2. Create environment

```bash
uv venv
source .venv/bin/activate
uv python install 3.12
uv pip install -r requirements.txt
```

### 3. Configure models

Edit `configs/model_config.yaml`.

Recommended Google-only setup:

```yaml
defaults:
  main_model_name: "gemini-3.1-pro-preview"
  image_gen_model_name: "gemini-3.1-flash-image-preview"

api_keys:
  google_api_key: "YOUR_GOOGLE_API_KEY"
  openai_api_key: ""
  anthropic_api_key: ""
  openrouter_api_key: ""
```

If both Google and OpenRouter keys are configured, the code may prefer OpenRouter for some routing paths. If you want pure Gemini usage, leave `openrouter_api_key` empty.

Local setup is also supported end-to-end for:

- text-side agents with `Qwen3.5` on `vLLM`
- draft image generation with `Stable Diffusion 3.5 Large`
- edit / critic-refine / polish / refine-image with `FLUX.1-Kontext-dev`

Copy the example config:

```bash
cp configs/model_config.local.example.yaml configs/model_config.yaml
```

This enables:

- `main_model_name: local/Qwen/Qwen3.5-9B`
- `image_gen_model_name: local/best`

Important:

- `local/best` maps to `SD 3.5 Large` for initial drafts
- `local/best` maps to `FLUX Kontext` for image edits and refinements
- the Hugging Face licenses for both models must be accepted in advance
- if either model is gated, set `HF_TOKEN` or `local_image.huggingface_token`

### 3a. Start a local Qwen3.5 server

Install `vllm` in the same environment, then launch:

```bash
pip install -U vllm
./scripts/serve_qwen35_vllm.sh
```

The default script serves:

- model: `Qwen/Qwen3.5-9B`
- endpoint: `http://127.0.0.1:8000/v1`

If you want a different model:

```bash
MODEL_ID=Qwen/Qwen3.5-27B ./scripts/serve_qwen35_vllm.sh
```

### 3b. Install local image dependencies

For the local image stack, install the extra packages:

```bash
pip install -U transformers accelerate safetensors sentencepiece
pip install -U git+https://github.com/huggingface/diffusers.git
```

If the models are gated, authenticate first:

```bash
export HF_TOKEN=...
huggingface-cli login
```

### 4. Download the dataset

PaperBanana works without the dataset, but retrieval will fall back to `none`.

To enable reference-driven retrieval, download `PaperBananaBench`:

```bash
mkdir -p data
wget -O /tmp/PaperBananaBench.zip \
  'https://huggingface.co/datasets/dwzhu/PaperBananaBench/resolve/main/PaperBananaBench.zip?download=true'
python - <<'PY'
from pathlib import Path
import zipfile

zip_path = Path("/tmp/PaperBananaBench.zip")
out_dir = Path("data")
out_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(zip_path) as zf:
    zf.extractall(out_dir)
print("Extracted to", out_dir.resolve())
PY
```

After extraction, this path should exist:

```bash
data/PaperBananaBench/diagram/ref.json
```

Optional original PDFs:

- https://huggingface.co/datasets/dwzhu/PaperBananaDiagramPDFs

### 5. Launch

```bash
python app.py
```

Open:

- `http://127.0.0.1:7860` for generation
- `http://127.0.0.1:7861` for monitoring

## Recommended First Run

If you are using the local stack for the first time, start small:

- `Pipeline Mode`: `demo_planner_critic`
- `Retrieval Setting`: `none` or `auto`
- `Number of Candidates`: `1`
- `Max Critic Rounds`: `1`

This reduces API pressure while you verify that the app and monitor are working.

Recommended first local run:

- `main_model_name`: `local/Qwen/Qwen3.5-9B`
- `image_gen_model_name`: `local/best`
- `Retrieval Setting`: `none`
- `Number of Candidates`: `1`
- `Max Critic Rounds`: `1`

## How the Monitor Works

The monitor is implemented in:

- `monitoring_web.py`

The main generation app registers a run and forwards live status events from:

- `app.py`
- `utils/paperviz_processor.py`

No extra external web dependency was added for monitoring. It uses the Python standard library HTTP server and in-memory state.

## Current Limitations

- monitoring state is in memory only
- data resets when the `app.py` process restarts
- the monitor is intended for live visibility, not long-term history
- if port `7861` is already in use, the main app can still run, but the monitor will not bind

## Files Changed In This Fork

- `app.py`
- `utils/paperviz_processor.py`
- `monitoring_web.py`

## Repo Notes

This fork does not try to rewrite the whole upstream project. It keeps the original generation flow and adds process visibility around it.

If you need the full original documentation, benchmark details, or broader project context, see the upstream repository:

- https://github.com/dwzhu-pku/PaperBanana

## License

This fork follows the upstream repository license. See `LICENSE`.
