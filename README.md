# PaperBanana Local Fork

This branch focuses on running PaperBanana with local models instead of hosted image APIs.

It keeps the original multi-agent pipeline, and adds two practical changes:

- a local model stack for both text-side agents and image generation
- a live monitoring page on port `7861`

Upstream project:

- Repo: https://github.com/dwzhu-pku/PaperBanana
- Paper: https://arxiv.org/abs/2601.23265

## What This Branch Adds

### 1. Local text-side agents

Retriever / Planner / Stylist / Critic can run through a local OpenAI-compatible VLM server.

Current local setup:

- `Qwen/Qwen3.5-9B`
- served through `vLLM`
- endpoint: `http://127.0.0.1:8000/v1`

### 2. Local image generation stack

`image_gen_model_name: local/best` routes image work through two local diffusion models:

- draft generation: `stabilityai/stable-diffusion-3.5-large`
- critic refinement / image edit: `black-forest-labs/FLUX.1-Kontext-dev`

If those gated models are unavailable, the code can fall back to:

- `stabilityai/stable-diffusion-xl-base-1.0`
- `diffusers/sdxl-instructpix2pix-768`

### 3. Live monitoring web

When `python app.py` starts, a second read-only page is launched automatically:

- main app: `http://127.0.0.1:7860`
- monitor: `http://127.0.0.1:7861`

The monitor shows:

- current input caption and method preview
- selected models and pipeline settings
- retrieval status
- selected reference ids
- compact render-prompt previews
- per-candidate stage and progress
- diffusion step progress during local image generation
- recent pipeline events
- rough GPU memory stats reported from the local image backend

## Local Stack Summary

This branch is documented for the local workflow first.

Recommended local configuration:

- `main_model_name: local/Qwen/Qwen3.5-9B`
- `image_gen_model_name: local/best`

`local/best` means:

- initial draft: `SD 3.5 Large`
- critic round edit: `FLUX.1-Kontext-dev`

## Requirements

Practical assumptions for the current setup:

- Linux
- CUDA GPU
- enough VRAM to run `Qwen3.5-9B` and diffusion models in the same machine

This branch was tuned around a single `A100 80GB`.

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

### 3. Install local model dependencies

```bash
pip install -U vllm
pip install -U transformers accelerate safetensors sentencepiece
pip install -U git+https://github.com/huggingface/diffusers.git
```

### 4. Accept gated model licenses

Before first run, accept the Hugging Face licenses for:

- `stabilityai/stable-diffusion-3.5-large`
- `black-forest-labs/FLUX.1-Kontext-dev`

Then authenticate:

```bash
export HF_TOKEN=...
huggingface-cli login
```

### 5. Configure local mode

Copy the example config:

```bash
cp configs/model_config.local.example.yaml configs/model_config.yaml
```

Important defaults in the local example:

- `main_model_name: local/Qwen/Qwen3.5-9B`
- `image_gen_model_name: local/best`
- `local.max_model_len: 8192`
- `local.max_output_tokens: 3072`

### 6. Start the local Qwen server

```bash
./scripts/serve_qwen35_vllm.sh
```

Default script behavior:

- model: `Qwen/Qwen3.5-9B`
- host: `127.0.0.1`
- port: `8000`
- prefix caching: enabled
- GPU memory utilization: `0.45`

If you want to override the model:

```bash
MODEL_ID=Qwen/Qwen3.5-27B ./scripts/serve_qwen35_vllm.sh
```

### 7. Download the benchmark dataset

PaperBanana can run without retrieval examples, but then retrieval falls back to `none`.

To enable reference-driven retrieval:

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

Expected path after extraction:

```bash
data/PaperBananaBench/diagram/ref.json
```

In the current local path, retrieval is not a naive full-pool LLM scan anymore.
It first prefilters the reference pool lexically, then reranks a much smaller candidate set with the local VLM.

### 8. Launch the app

```bash
python app.py
```

Open:

- `http://127.0.0.1:7860` for generation
- `http://127.0.0.1:7861` for monitoring

Generated images are also saved under:

```bash
results/demo/demo_<timestamp>/candidate_00.png
```

## Recommended First Test

Use a small run first:

- `Pipeline Mode`: `demo_planner_critic`
- `Retrieval Setting`: `none`
- `Number of Candidates`: `1`
- `Max Critic Rounds`: `1`
- `main_model_name`: `local/Qwen/Qwen3.5-9B`
- `image_gen_model_name`: `local/best`

This is the cheapest way to verify:

- vLLM is reachable
- local draft generation works
- critic round edit works
- monitor updates in real time

## Current Behavior

What is working:

- end-to-end local run with `Qwen3.5-9B`
- draft generation with `SD 3.5 Large`
- critic refine with `FLUX.1-Kontext-dev`
- local retrieval with lightweight prefilter + rerank
- planner-side compact render-prompt generation for local diffusion models
- live monitor with stage-level and diffusion-step updates

What is still weak:

- image quality is not yet consistently publication-grade
- diffusion models still truncate some long prompts
- text rendering inside generated diagrams is still not reliable enough for final paper figures

So the local stack is operational, but prompt compaction and quality tuning are still needed.

## Monitoring Details

The monitor is implemented in:

- `monitoring_web.py`

It is fed from:

- `app.py`
- `utils/paperviz_processor.py`
- agent-level status callbacks
- local image backend progress events

The monitor state is in memory only.

## Important Files In This Branch

- `app.py`
- `monitoring_web.py`
- `utils/generation_utils.py`
- `utils/local_image_backends.py`
- `scripts/serve_qwen35_vllm.sh`
- `configs/model_config.local.example.yaml`

## Notes

- If port `7861` is occupied, the main app can still run without the monitor.
- If local image models are gated and not approved, the code falls back to public alternatives.
- The local working config file `configs/model_config.yaml` is usually ignored; use the example file as the shareable template.

## Upstream Documentation

This README is intentionally focused on the local branch workflow.

If you need the original benchmark details, full API-oriented usage, or broader project context, see upstream:

- https://github.com/dwzhu-pku/PaperBanana

## License

This fork follows the upstream repository license. See `LICENSE`.
