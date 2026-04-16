# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Local diffusion-based image backends for PaperBanana_Local.

Best-quality path:
- Draft generation: Stable Diffusion 3.5 Large
- Image editing / refinement: FLUX.1-Kontext-dev

If those gated models are unavailable, the backend automatically falls back to:
- Draft generation: SDXL Base 1.0
- Image editing / refinement: SDXL InstructPix2Pix
"""

from __future__ import annotations

import asyncio
import base64
import gc
import inspect
import io
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml
from PIL import Image, ImageOps


_PIPELINE_LOCK = threading.Lock()
_PIPELINES: dict[str, Any] = {}
_PIPELINE_MODEL_IDS: dict[str, str] = {}
_PRELOAD_THREAD: threading.Thread | None = None


def is_local_image_model(model_name: str) -> bool:
    return str(model_name or "").startswith("local/")


def _config_path() -> Path:
    return Path(__file__).parent.parent / "configs" / "model_config.yaml"


def _load_model_config() -> Dict[str, Any]:
    path = _config_path()
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _get_section_value(cfg: Dict[str, Any], section: str, key: str, env_var: str, default: Any = "") -> Any:
    val = os.getenv(env_var)
    if not val and section in cfg:
        val = cfg[section].get(key)
    return default if val in (None, "") else val


def _get_section_bool(cfg: Dict[str, Any], section: str, key: str, env_var: str, default: bool = False) -> bool:
    val = os.getenv(env_var)
    if val is None and section in cfg:
        val = cfg[section].get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _resolve_settings() -> Dict[str, Any]:
    cfg = _load_model_config()
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or _get_section_value(cfg, "local_image", "huggingface_token", "LOCAL_IMAGE_HF_TOKEN", "")
    )
    return {
        "draft_model_id": _get_section_value(
            cfg,
            "local_image",
            "draft_model_id",
            "LOCAL_IMAGE_DRAFT_MODEL_ID",
            "stabilityai/stable-diffusion-3.5-large",
        ),
        "edit_model_id": _get_section_value(
            cfg,
            "local_image",
            "edit_model_id",
            "LOCAL_IMAGE_EDIT_MODEL_ID",
            "black-forest-labs/FLUX.1-Kontext-dev",
        ),
        "draft_fallback_model_id": _get_section_value(
            cfg,
            "local_image",
            "draft_fallback_model_id",
            "LOCAL_IMAGE_DRAFT_FALLBACK_MODEL_ID",
            "stabilityai/stable-diffusion-xl-base-1.0",
        ),
        "edit_fallback_model_id": _get_section_value(
            cfg,
            "local_image",
            "edit_fallback_model_id",
            "LOCAL_IMAGE_EDIT_FALLBACK_MODEL_ID",
            "diffusers/sdxl-instructpix2pix-768",
        ),
        "huggingface_token": token,
        "device": _get_section_value(cfg, "local_image", "device", "LOCAL_IMAGE_DEVICE", "cuda"),
        "dtype": _get_section_value(cfg, "local_image", "dtype", "LOCAL_IMAGE_DTYPE", "bfloat16"),
        "default_size": str(
            _get_section_value(cfg, "local_image", "default_size", "LOCAL_IMAGE_DEFAULT_SIZE", "2k")
        ).lower(),
        "draft_num_inference_steps": int(
            _get_section_value(cfg, "local_image", "draft_num_inference_steps", "LOCAL_IMAGE_DRAFT_STEPS", 32)
        ),
        "draft_guidance_scale": float(
            _get_section_value(cfg, "local_image", "draft_guidance_scale", "LOCAL_IMAGE_DRAFT_GUIDANCE", 4.5)
        ),
        "edit_num_inference_steps": int(
            _get_section_value(cfg, "local_image", "edit_num_inference_steps", "LOCAL_IMAGE_EDIT_STEPS", 28)
        ),
        "edit_guidance_scale": float(
            _get_section_value(cfg, "local_image", "edit_guidance_scale", "LOCAL_IMAGE_EDIT_GUIDANCE", 2.5)
        ),
        "edit_image_guidance_scale": float(
            _get_section_value(
                cfg,
                "local_image",
                "edit_image_guidance_scale",
                "LOCAL_IMAGE_EDIT_IMAGE_GUIDANCE",
                1.5,
            )
        ),
        "max_sequence_length": int(
            _get_section_value(cfg, "local_image", "max_sequence_length", "LOCAL_IMAGE_MAX_SEQUENCE_LENGTH", 512)
        ),
        "cpu_offload": _get_section_bool(cfg, "local_image", "cpu_offload", "LOCAL_IMAGE_CPU_OFFLOAD", False),
        "attention_slicing": _get_section_bool(
            cfg, "local_image", "attention_slicing", "LOCAL_IMAGE_ATTENTION_SLICING", False
        ),
        "vae_slicing": _get_section_bool(cfg, "local_image", "vae_slicing", "LOCAL_IMAGE_VAE_SLICING", False),
        "vae_tiling": _get_section_bool(cfg, "local_image", "vae_tiling", "LOCAL_IMAGE_VAE_TILING", False),
        "keep_warm_pipelines": _get_section_bool(
            cfg, "local_image", "keep_warm_pipelines", "LOCAL_IMAGE_KEEP_WARM_PIPELINES", True
        ),
    }


def _require_backend_imports():
    try:
        import torch
        from diffusers import (
            AutoPipelineForImage2Image,
            AutoPipelineForText2Image,
            FluxKontextPipeline,
            StableDiffusion3Pipeline,
            StableDiffusionXLInstructPix2PixPipeline,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Local image backend requires a GPU PyTorch install plus "
            "`transformers`, `accelerate`, and a recent `diffusers` with `FluxKontextPipeline`."
        ) from exc
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    return {
        "torch": torch,
        "sd3": StableDiffusion3Pipeline,
        "flux_kontext": FluxKontextPipeline,
        "sdxl_instruct_pix2pix": StableDiffusionXLInstructPix2PixPipeline,
        "auto_t2i": AutoPipelineForText2Image,
        "auto_i2i": AutoPipelineForImage2Image,
    }


def _resolve_device_and_dtype(settings: Dict[str, Any], torch_mod) -> Tuple[str, Any]:
    device = settings["device"]
    if device == "auto":
        device = "cuda" if torch_mod.cuda.is_available() else "cpu"
    if device == "cuda" and not torch_mod.cuda.is_available():
        raise RuntimeError("Configured local image backend for CUDA, but no CUDA device is available.")

    dtype_name = str(settings["dtype"]).lower()
    if device == "cpu":
        return device, torch_mod.float32
    dtype_map = {
        "float16": torch_mod.float16,
        "fp16": torch_mod.float16,
        "bfloat16": torch_mod.bfloat16,
        "bf16": torch_mod.bfloat16,
        "float32": torch_mod.float32,
        "fp32": torch_mod.float32,
    }
    return device, dtype_map.get(dtype_name, torch_mod.bfloat16)


def _emit_progress(progress_callback, event_name: str, **payload) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(event_name, **payload)
    except Exception as exc:
        print(f"[LocalImageStatus] failed to emit {event_name}: {exc}")


def _gpu_stats(torch_mod) -> Dict[str, float]:
    if not torch_mod.cuda.is_available():
        return {}
    return {
        "gpu_memory_allocated_gb": round(torch_mod.cuda.memory_allocated() / (1024 ** 3), 2),
        "gpu_memory_reserved_gb": round(torch_mod.cuda.memory_reserved() / (1024 ** 3), 2),
    }


def _unload_pipeline(kind: str, torch_mod) -> None:
    pipe = _PIPELINES.pop(kind, None)
    _PIPELINE_MODEL_IDS.pop(kind, None)
    if pipe is None:
        return
    try:
        del pipe
    finally:
        gc.collect()
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()


def _unload_all_pipelines(torch_mod) -> None:
    for kind in list(_PIPELINES.keys()):
        _unload_pipeline(kind, torch_mod)


def _prepare_pipeline(pipe, settings: Dict[str, Any], device: str) -> Any:
    pipe.set_progress_bar_config(disable=True)
    if settings["attention_slicing"] and hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if settings["vae_slicing"] and hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if settings["vae_tiling"] and hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    if settings["cpu_offload"] and device == "cuda" and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    return pipe


def _resolve_pipeline_cls(kind: str, model_id: str, imports: Dict[str, Any]):
    normalized = str(model_id or "").lower()
    if kind == "draft":
        if "stable-diffusion-3" in normalized:
            return imports["sd3"]
        return imports["auto_t2i"]
    if "flux.1-kontext" in normalized:
        return imports["flux_kontext"]
    if "instructpix2pix" in normalized or "instruct-pix2pix" in normalized:
        return imports["sdxl_instruct_pix2pix"]
    return imports["auto_i2i"]


def _build_model_candidates(kind: str, settings: Dict[str, Any]) -> list[str]:
    primary = settings["draft_model_id"] if kind == "draft" else settings["edit_model_id"]
    fallback = settings.get("draft_fallback_model_id") if kind == "draft" else settings.get("edit_fallback_model_id")
    candidates = [primary]
    if fallback and fallback not in candidates:
        candidates.append(fallback)
    return [item for item in candidates if item]


def _get_pipeline(kind: str, settings: Dict[str, Any], progress_callback=None, progress_context: Optional[Dict[str, Any]] = None):
    imports = _require_backend_imports()
    torch_mod = imports["torch"]
    device, torch_dtype = _resolve_device_and_dtype(settings, torch_mod)
    model_candidates = _build_model_candidates(kind, settings)
    model_id = model_candidates[0]
    progress_context = progress_context or {}

    active_model_id = _PIPELINE_MODEL_IDS.get(kind)
    if kind in _PIPELINES and active_model_id in model_candidates:
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind=kind,
            backend_model=active_model_id,
            message=f"Reusing warm {kind} pipeline",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        return _PIPELINES[kind], torch_mod

    load_kwargs: Dict[str, Any] = {"torch_dtype": torch_dtype}
    if settings["huggingface_token"]:
        load_kwargs["token"] = settings["huggingface_token"]

    pipe = None
    loaded_model_id = None
    last_error: Exception | None = None
    for candidate_model_id in model_candidates:
        pipeline_cls = _resolve_pipeline_cls(kind, candidate_model_id, imports)
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind=kind,
            backend_model=candidate_model_id,
            message=f"Loading {kind} pipeline: {candidate_model_id}",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        try:
            pipe = pipeline_cls.from_pretrained(candidate_model_id, **load_kwargs)
            loaded_model_id = candidate_model_id
            if candidate_model_id != model_id:
                _emit_progress(
                    progress_callback,
                    "backend_detail",
                    backend_kind=kind,
                    backend_model=candidate_model_id,
                    level="warn",
                    message=f"Primary {kind} model unavailable; using fallback {candidate_model_id}",
                    **progress_context,
                    **_gpu_stats(torch_mod),
                )
            break
        except Exception as exc:
            last_error = exc
            if candidate_model_id == model_candidates[-1]:
                break
            _emit_progress(
                progress_callback,
                "backend_detail",
                backend_kind=kind,
                backend_model=candidate_model_id,
                level="warn",
                message=f"Failed to load {candidate_model_id}; trying fallback model",
                **progress_context,
                **_gpu_stats(torch_mod),
            )
    if pipe is None or loaded_model_id is None:
        raise RuntimeError(
            f"Failed to load local image model '{model_id}'. "
            "Make sure you accepted the model license on Hugging Face and that "
            "HF_TOKEN is configured if the model is gated."
        ) from last_error

    try:
        prepared = _prepare_pipeline(pipe, settings, device)
    except Exception as exc:
        if "out of memory" not in str(exc).lower():
            raise
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind=kind,
            backend_model=model_id,
            message=f"OOM while loading {kind}; unloading other pipelines and retrying",
            level="warn",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        _unload_all_pipelines(torch_mod)
        prepared = _prepare_pipeline(pipe, settings, device)

    _PIPELINES[kind] = prepared
    _PIPELINE_MODEL_IDS[kind] = loaded_model_id
    if not settings.get("keep_warm_pipelines", True):
        other_kind = "edit" if kind == "draft" else "draft"
        _unload_pipeline(other_kind, torch_mod)

    _emit_progress(
        progress_callback,
        "backend_detail",
        backend_kind=kind,
        backend_model=loaded_model_id,
        message=f"{kind.capitalize()} pipeline ready",
        **progress_context,
        **_gpu_stats(torch_mod),
    )
    return prepared, torch_mod


def _resolve_dimensions(aspect_ratio: str, size_key: Optional[str], default_size: str) -> Tuple[int, int]:
    ratio = str(aspect_ratio or "16:9").strip()
    key = str(size_key or default_size or "2k").strip().lower()
    dimension_map = {
        "1k": {
            "1:1": (1024, 1024),
            "3:2": (1216, 832),
            "16:9": (1344, 768),
            "21:9": (1536, 640),
        },
        "2k": {
            "1:1": (1536, 1536),
            "3:2": (1536, 1024),
            "16:9": (1792, 1024),
            "21:9": (2048, 896),
        },
        "4k": {
            "1:1": (2048, 2048),
            "3:2": (2304, 1536),
            "16:9": (2688, 1536),
            "21:9": (3072, 1344),
        },
    }
    size_table = dimension_map.get(key, dimension_map["2k"])
    return size_table.get(ratio, size_table["16:9"])


def _decode_base64_image(image_b64: str) -> Image.Image:
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(image_b64))).convert("RGB")


def _fit_image_to_canvas(image: Image.Image, width: int, height: int) -> Image.Image:
    contained = ImageOps.contain(image.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), color="white")
    offset = ((width - contained.width) // 2, (height - contained.height) // 2)
    canvas.paste(contained, offset)
    return canvas


def _encode_png_base64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _format_draft_prompt(prompt: str) -> str:
    return (
        "Scientific method diagram, clean vector layout, white background, "
        "clear boxes, arrows, and labels. "
        f"{prompt.strip()}"
    )


def _format_edit_prompt(prompt: str) -> str:
    return (
        "Edit this scientific diagram while preserving the method logic. "
        "Improve layout, spacing, clarity, and label readability. "
        f"{prompt.strip()}"
    )


def _build_step_callback(
    progress_callback,
    *,
    kind: str,
    model_id: str,
    total_steps: int,
    progress_context: Dict[str, Any],
    torch_mod,
):
    def _callback(pipe, step_index: int, timestep: Any, callback_kwargs: Dict[str, Any]):
        current_step = step_index + 1
        percent = min(100, round((current_step / max(total_steps, 1)) * 100))
        _emit_progress(
            progress_callback,
            "backend_progress",
            backend_kind=kind,
            backend_model=model_id,
            step=current_step,
            total_steps=total_steps,
            percent=percent,
            message=f"{kind.capitalize()} diffusion step {current_step}/{total_steps}",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        return callback_kwargs

    return _callback


def _attach_callback_if_supported(pipe, run_kwargs: Dict[str, Any], callback, total_steps: int) -> None:
    signature = inspect.signature(pipe.__call__)
    params = signature.parameters
    if "callback_on_step_end" in params:
        run_kwargs["callback_on_step_end"] = callback
    if "callback_on_step_end_tensor_inputs" in params:
        run_kwargs["callback_on_step_end_tensor_inputs"] = []
    if "num_inference_steps" in params and "num_inference_steps" not in run_kwargs:
        run_kwargs["num_inference_steps"] = total_steps


def _filter_supported_kwargs(pipe, run_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    signature = inspect.signature(pipe.__call__)
    params = signature.parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return run_kwargs
    return {key: value for key, value in run_kwargs.items() if key in params}


def preload_local_pipelines_sync(progress_callback=None, progress_context: Optional[Dict[str, Any]] = None) -> None:
    settings = _resolve_settings()
    preload_kinds = ("draft", "edit") if settings.get("keep_warm_pipelines", True) else ("draft",)
    with _PIPELINE_LOCK:
        for kind in preload_kinds:
            _get_pipeline(kind, settings, progress_callback=progress_callback, progress_context=progress_context)


def preload_local_pipelines_async(progress_callback=None, progress_context: Optional[Dict[str, Any]] = None) -> None:
    global _PRELOAD_THREAD
    with _PIPELINE_LOCK:
        if _PRELOAD_THREAD is not None and _PRELOAD_THREAD.is_alive():
            return

        def _worker():
            try:
                preload_local_pipelines_sync(progress_callback=progress_callback, progress_context=progress_context)
            except Exception as exc:
                _emit_progress(
                    progress_callback,
                    "backend_detail",
                    backend_kind="system",
                    backend_model="preload",
                    level="warn",
                    message=f"Pipeline preload skipped: {exc}",
                    **(progress_context or {}),
                )

        _PRELOAD_THREAD = threading.Thread(
            target=_worker,
            name="paperbanana-local-image-preload",
            daemon=True,
        )
        _PRELOAD_THREAD.start()


def _generate_draft_image_sync(
    prompt: str,
    aspect_ratio: str,
    image_size: Optional[str],
    negative_prompt: Optional[str] = None,
    progress_callback=None,
    progress_context: Optional[Dict[str, Any]] = None,
) -> str:
    settings = _resolve_settings()
    width, height = _resolve_dimensions(aspect_ratio, image_size, settings["default_size"])
    progress_context = progress_context or {}
    with _PIPELINE_LOCK:
        pipe, torch_mod = _get_pipeline(
            "draft",
            settings,
            progress_callback=progress_callback,
            progress_context=progress_context,
        )
        model_id = _PIPELINE_MODEL_IDS.get("draft", settings["draft_model_id"])
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind="draft",
            backend_model=model_id,
            message=f"Running draft generation at {width}x{height}",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        run_kwargs = {
            "prompt": _format_draft_prompt(prompt),
            "negative_prompt": negative_prompt,
            "num_inference_steps": settings["draft_num_inference_steps"],
            "guidance_scale": settings["draft_guidance_scale"],
            "max_sequence_length": settings["max_sequence_length"],
            "width": width,
            "height": height,
        }
        callback = _build_step_callback(
            progress_callback,
            kind="draft",
            model_id=model_id,
            total_steps=settings["draft_num_inference_steps"],
            progress_context=progress_context,
            torch_mod=torch_mod,
        )
        _attach_callback_if_supported(pipe, run_kwargs, callback, settings["draft_num_inference_steps"])
        run_kwargs = _filter_supported_kwargs(pipe, run_kwargs)
        with torch_mod.inference_mode():
            result = pipe(**run_kwargs)
        image = result.images[0]
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind="draft",
            backend_model=model_id,
            message="Draft image generation completed",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
    return _encode_png_base64(image)


def _edit_image_sync(
    prompt: str,
    source_image_b64: str,
    aspect_ratio: str,
    image_size: Optional[str],
    negative_prompt: Optional[str] = None,
    progress_callback=None,
    progress_context: Optional[Dict[str, Any]] = None,
) -> str:
    settings = _resolve_settings()
    width, height = _resolve_dimensions(aspect_ratio, image_size, settings["default_size"])
    progress_context = progress_context or {}
    with _PIPELINE_LOCK:
        pipe, torch_mod = _get_pipeline(
            "edit",
            settings,
            progress_callback=progress_callback,
            progress_context=progress_context,
        )
        model_id = _PIPELINE_MODEL_IDS.get("edit", settings["edit_model_id"])
        effective_width, effective_height = width, height
        if "instructpix2pix" in str(model_id).lower() or "instruct-pix2pix" in str(model_id).lower():
            effective_width, effective_height = _resolve_dimensions(aspect_ratio, "1k", "1k")
        source_image = _fit_image_to_canvas(
            _decode_base64_image(source_image_b64),
            effective_width,
            effective_height,
        )
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind="edit",
            backend_model=model_id,
            message=f"Running edit generation at {effective_width}x{effective_height}",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
        run_kwargs = {
            "image": source_image,
            "prompt": _format_edit_prompt(prompt),
            "negative_prompt": negative_prompt,
            "num_inference_steps": settings["edit_num_inference_steps"],
            "guidance_scale": settings["edit_guidance_scale"],
            "image_guidance_scale": settings["edit_image_guidance_scale"],
            "width": effective_width,
            "height": effective_height,
        }
        callback = _build_step_callback(
            progress_callback,
            kind="edit",
            model_id=model_id,
            total_steps=settings["edit_num_inference_steps"],
            progress_context=progress_context,
            torch_mod=torch_mod,
        )
        _attach_callback_if_supported(pipe, run_kwargs, callback, settings["edit_num_inference_steps"])
        run_kwargs = _filter_supported_kwargs(pipe, run_kwargs)
        with torch_mod.inference_mode():
            result = pipe(**run_kwargs)
        image = result.images[0]
        if image.size != (width, height):
            image = image.resize((width, height), resample=Image.Resampling.LANCZOS)
        _emit_progress(
            progress_callback,
            "backend_detail",
            backend_kind="edit",
            backend_model=model_id,
            message="Edit image generation completed",
            **progress_context,
            **_gpu_stats(torch_mod),
        )
    return _encode_png_base64(image)


async def render_local_image_b64_async(
    prompt: str,
    *,
    aspect_ratio: str = "16:9",
    image_size: Optional[str] = None,
    source_image_b64: Optional[str] = None,
    negative_prompt: Optional[str] = None,
    progress_callback=None,
    progress_context: Optional[Dict[str, Any]] = None,
) -> str:
    if source_image_b64:
        return await asyncio.to_thread(
            _edit_image_sync,
            prompt,
            source_image_b64,
            aspect_ratio,
            image_size,
            negative_prompt,
            progress_callback,
            progress_context,
        )
    return await asyncio.to_thread(
        _generate_draft_image_sync,
        prompt,
        aspect_ratio,
        image_size,
        negative_prompt,
        progress_callback,
        progress_context,
    )
