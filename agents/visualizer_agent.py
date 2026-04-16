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
Vanilla Agent - Directly rendering images based on the method section.
"""

from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Any
from google.genai import types
import base64, io, asyncio, re
import matplotlib.pyplot as plt
from PIL import Image

from utils import generation_utils, image_utils, local_image_backends, render_prompt_utils
from .base_agent import BaseAgent


def _execute_plot_code_worker(code_text: str) -> str:
    """
    Independent plot code execution worker:
    1. Extract code
    2. Execute plotting
    3. Return JPEG as Base64 string
    """
    match = re.search(r"```python(.*?)```", code_text, re.DOTALL)
    code_clean = match.group(1).strip() if match else code_text.strip()

    plt.switch_backend("Agg")
    plt.close("all")
    plt.rcdefaults()

    try:
        exec_globals = {}
        exec(code_clean, exec_globals)
        if plt.get_fignums():
            buf = io.BytesIO()
            plt.savefig(buf, format="jpeg", bbox_inches="tight", dpi=300)
            plt.close("all")

            buf.seek(0)
            img_bytes = buf.read()
            return base64.b64encode(img_bytes).decode("utf-8")
        else:
            return None

    except Exception as e:
        print(f"Error executing plot code: {e}")
        return None


class VisualizerAgent(BaseAgent):
    """Visualizer Agent to generate images based on user queries"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Task-specific configurations
        if "plot" in self.exp_config.task_name:
            self.model_name = self.exp_config.main_model_name
            self.system_prompt = PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT
            self.process_executor = ProcessPoolExecutor(max_workers=32)
            self.task_config = {
                "task_name": "plot",
                "use_image_generation": False,  # Use code generation instead
                "prompt_template": "Use python matplotlib to generate a statistical plot based on the following detailed description: {desc}\n Only provide the code without any explanations. Code:",
                "max_output_tokens": 50000,
            }
            # The code below is for applying image generation models to statistics plots:
            # self.model_name = self.exp_config.image_gen_model_name
            # self.system_prompt = """You are an expert statistical plot illustrator. Generate high-quality statistical plots based on user requests. Note that you should not use code, but directly generate the image."""
            # self.process_executor = None
            # self.task_config = {
            #     "task_name": "plot",
            #     "use_image_generation": True,  # Use direct image generation
            #     "prompt_template": "Render an image based on the following description: {desc}\n Plot:",
            #     "max_output_tokens": 50000,
            # }

        else:
            self.model_name = self.exp_config.image_gen_model_name
            self.system_prompt = DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT
            self.process_executor = None  # Not needed for diagrams
            self.task_config = {
                "task_name": "diagram",
                "use_image_generation": True,  # Use direct image generation
                "prompt_template": "Render an image based on the following detailed description: {desc}\n Note that do not include figure titles in the image. Diagram: ",
                "max_output_tokens": 50000,
            }

    def __del__(self):
        if self.process_executor:
            self.process_executor.shutdown(wait=True)

    def _content_excerpt(self, raw_content: Any, max_chars: int = 1200) -> str:
        if isinstance(raw_content, (dict, list)):
            raw_content = str(raw_content)
        text = render_prompt_utils.clean_text(raw_content)
        if len(text) <= max_chars:
            return text
        shortened = text[: max_chars - 3].rsplit(" ", 1)[0].rstrip(",;:- ")
        return f"{shortened}..."

    def _critic_suggestions_for_desc_key(self, data: Dict[str, Any], desc_key: str, task_name: str) -> str:
        critic_prefix = f"target_{task_name}_critic_desc"
        if not desc_key.startswith(critic_prefix):
            return ""
        round_idx = int(desc_key.split("critic_desc", 1)[1])
        return data.get(f"target_{task_name}_critic_suggestions{round_idx}", "")

    async def _build_local_render_prompt(
        self,
        data: Dict[str, Any],
        desc_key: str,
        task_name: str,
        source_image_b64: str | None,
    ) -> tuple[str, str]:
        prompt_key = f"{desc_key}_render_prompt"
        negative_key = f"{desc_key}_negative_prompt"
        if data.get(prompt_key):
            return data[prompt_key], data.get(negative_key, render_prompt_utils.DEFAULT_NEGATIVE_PROMPT)

        description = data.get(desc_key, "")
        caption = data.get("visual_intent", "")
        critic_suggestions = self._critic_suggestions_for_desc_key(data, desc_key, task_name)
        preserve_existing = bool(source_image_b64)
        method_excerpt = self._content_excerpt(data.get("content", ""))
        source_label = desc_key.replace(f"target_{task_name}_", "").replace("_", " ")

        request_text = (
            "Rewrite the academic figure specification into a short local image-model prompt.\n"
            "Return exactly two lines and nothing else.\n"
            "PROMPT: <at most 72 words; semicolon-separated; focus on layout, major components, arrows, "
            "and only the few labels that must be readable>\n"
            "AVOID: <at most 24 words; comma-separated bad traits to suppress>\n\n"
            f"Figure caption: {caption}\n"
            f"Method excerpt: {method_excerpt}\n"
            f"Detailed description: {description}\n"
        )
        if critic_suggestions and critic_suggestions.strip() != "No changes needed.":
            request_text += f"Critic fixes: {critic_suggestions}\n"
        if preserve_existing:
            request_text += "Editing mode: preserve the current composition and only apply the requested fixes.\n"

        self._emit_status(
            "detail_update",
            data,
            detail_kind="render_prompt",
            stage="Render Prompt",
            model=self.exp_config.main_model_name,
            message=f"Compressing {source_label} into a local render prompt",
            prompt_chars=len(description or ""),
        )

        prompt_text = ""
        negative_prompt = render_prompt_utils.DEFAULT_NEGATIVE_PROMPT
        try:
            response_list = await generation_utils.call_model_with_retry_async(
                model_name=self.exp_config.main_model_name,
                contents=[{"type": "text", "text": request_text}],
                config=types.GenerateContentConfig(
                    system_instruction=LOCAL_RENDER_PROMPT_SYSTEM_PROMPT,
                    temperature=0.2,
                    candidate_count=1,
                    max_output_tokens=400,
                ),
                max_attempts=5,
                retry_delay=5,
            )
            prompt_text, avoid_text = render_prompt_utils.parse_render_prompt_response(response_list[0])
            negative_prompt = render_prompt_utils.merge_negative_prompt(avoid_text)
        except Exception as exc:
            print(f"[Visualizer] Render prompt compression failed for {desc_key}: {exc}")

        if not prompt_text:
            prompt_text, negative_prompt = render_prompt_utils.build_fallback_render_prompt(
                caption=caption,
                description=description,
                critic_suggestions=critic_suggestions,
                preserve_existing=preserve_existing,
            )

        data[prompt_key] = prompt_text
        data[negative_key] = negative_prompt
        self._emit_status(
            "detail_update",
            data,
            detail_kind="render_prompt",
            stage="Render Prompt",
            model=self.exp_config.main_model_name,
            message=(
                f"Render prompt ready ({len(prompt_text.split())} words): "
                f"{render_prompt_utils.preview_text(prompt_text, max_chars=160)}"
            ),
            prompt_chars=len(prompt_text),
        )
        return prompt_text, negative_prompt

    def _resolve_local_source_image_b64(self, data: Dict[str, Any], desc_key: str, task_name: str) -> str | None:
        if desc_key == f"target_{task_name}_stylist_desc0":
            return data.get(f"target_{task_name}_desc0_base64_jpg")

        critic_prefix = f"target_{task_name}_critic_desc"
        if desc_key.startswith(critic_prefix):
            round_idx = int(desc_key.split("critic_desc", 1)[1])
            if round_idx > 0:
                previous_round_key = f"target_{task_name}_critic_desc{round_idx - 1}_base64_jpg"
                if data.get(previous_round_key):
                    return data[previous_round_key]
            stylist_key = f"target_{task_name}_stylist_desc0_base64_jpg"
            if data.get(stylist_key):
                return data[stylist_key]
            planner_key = f"target_{task_name}_desc0_base64_jpg"
            if data.get(planner_key):
                return data[planner_key]

        return None

    async def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified processing method that works for both diagram and plot tasks.
        Uses task_config to determine task-specific parameters.
        """
        cfg = self.task_config
        task_name = cfg["task_name"]
        
        desc_keys_to_process = []
        for key in [
            f"target_{task_name}_desc0",
            f"target_{task_name}_stylist_desc0",
        ]:
            if key in data and f"{key}_base64_jpg" not in data:
                desc_keys_to_process.append(key)
        
        max_critic_rounds = int(data.get("max_critic_rounds", 5))
        for round_idx in range(max_critic_rounds):
            key = f"target_{task_name}_critic_desc{round_idx}"
            if key in data and f"{key}_base64_jpg" not in data:
                critic_suggestions_key = f"target_{task_name}_critic_suggestions{round_idx}"
                critic_suggestions = data.get(critic_suggestions_key, "")
                
                if critic_suggestions.strip() == "No changes needed." and round_idx > 0:
                    # Reuse previous round's base64
                    prev_base64_key = f"target_{task_name}_critic_desc{round_idx - 1}_base64_jpg"
                    if prev_base64_key in data:
                        data[f"{key}_base64_jpg"] = data[prev_base64_key]
                        print(f"[Visualizer] Reused base64 from round {round_idx - 1} for {key}")
                        continue
                
                desc_keys_to_process.append(key)
        
        if not cfg["use_image_generation"]:
            loop = asyncio.get_running_loop()
        
        for desc_key in desc_keys_to_process:
            prompt_text = cfg["prompt_template"].format(desc=data[desc_key])
            content_list = [{"type": "text", "text": prompt_text}]
            
            gen_config_args = {
                "system_instruction": self.system_prompt,
                "temperature": self.exp_config.temperature,
                "candidate_count": 1,
                "max_output_tokens": cfg["max_output_tokens"],
            }
            
            # Resolve aspect ratio for image generation
            aspect_ratio = "1:1"
            if "additional_info" in data and "rounded_ratio" in data["additional_info"]:
                aspect_ratio = data["additional_info"]["rounded_ratio"]

            if cfg["use_image_generation"]:
                if local_image_backends.is_local_image_model(self.model_name):
                    source_image_b64 = self._resolve_local_source_image_b64(data, desc_key, task_name)
                    negative_prompt = None
                    if task_name == "diagram":
                        prompt_text, negative_prompt = await self._build_local_render_prompt(
                            data,
                            desc_key,
                            task_name,
                            source_image_b64,
                        )
                    stage_label = desc_key.replace(f"target_{task_name}_", "").replace("_", " ")
                    response_list = [
                        await local_image_backends.render_local_image_b64_async(
                            prompt_text,
                            aspect_ratio=aspect_ratio,
                            image_size=None,
                            source_image_b64=source_image_b64,
                            negative_prompt=negative_prompt,
                            progress_callback=self.status_callback,
                            progress_context={
                                "candidate_id": self._candidate_id(data),
                                "stage": "local-image",
                                "stage_label": stage_label,
                                "detail_kind": "image_model",
                            },
                        )
                    ]
                elif "gpt-image" in self.model_name:
                    image_config = {
                        "size": "1536x1024",
                        "quality": "high",
                        "background": "opaque",
                        "output_format": "png",
                    }
                    response_list = await generation_utils.call_openai_image_generation_with_retry_async(
                        model_name=self.model_name,
                        prompt=prompt_text,
                        config=image_config,
                        max_attempts=5,
                        retry_delay=30,
                    )
                elif generation_utils.openrouter_client is not None:
                    # OpenRouter image generation
                    image_config = {
                        "system_prompt": self.system_prompt,
                        "temperature": self.exp_config.temperature,
                        "aspect_ratio": aspect_ratio,
                        "image_size": "1k",
                    }
                    response_list = await generation_utils.call_openrouter_image_generation_with_retry_async(
                        model_name=self.model_name,
                        contents=content_list,
                        config=image_config,
                        max_attempts=5,
                        retry_delay=30,
                    )
                else:
                    # Gemini direct image generation
                    gen_config_args["response_modalities"] = ["IMAGE"]
                    gen_config_args["image_config"] = types.ImageConfig(
                        aspect_ratio=aspect_ratio,
                        image_size="1k",
                    )
                    response_list = await generation_utils.call_gemini_with_retry_async(
                        model_name=self.model_name,
                        contents=content_list,
                        config=types.GenerateContentConfig(**gen_config_args),
                        max_attempts=5,
                        retry_delay=30,
                    )
            else:
                # Code generation for plots — use the unified router
                response_list = await generation_utils.call_model_with_retry_async(
                    model_name=self.model_name,
                    contents=content_list,
                    config=types.GenerateContentConfig(**gen_config_args),
                    max_attempts=5,
                    retry_delay=30,
                )
            
            if not response_list or not response_list[0]:
                continue
            
            # Post-process based on task type
            if cfg["use_image_generation"]:
                # Convert PNG to JPG
                converted_jpg = await asyncio.to_thread(
                    image_utils.convert_png_b64_to_jpg_b64, response_list[0]
                )
                if converted_jpg:
                    data[f"{desc_key}_base64_jpg"] = converted_jpg
                else:
                    print(f"⚠️  Skipping {desc_key}: image conversion failed")
            else:
                # Plot: execute generated code
                raw_code = response_list[0]
                
                if not hasattr(self, "process_executor") or self.process_executor is None:
                    print("Warning: Creating temporary ProcessPoolExecutor. Initialize one in __init__ for better performance.")
                    self.process_executor = ProcessPoolExecutor(max_workers=4)
                
                base64_jpg = await loop.run_in_executor(
                    self.process_executor, _execute_plot_code_worker, raw_code
                )
                data[f"{desc_key}_code"] = raw_code
                
                if base64_jpg:
                    data[f"{desc_key}_base64_jpg"] = base64_jpg
        
        return data


DIAGRAM_VISUALIZER_AGENT_SYSTEM_PROMPT = """You are an expert scientific diagram illustrator. Generate high-quality scientific diagrams based on user requests."""

PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT = """You are an expert statistical plot illustrator. Write code to generate high-quality statistical plots based on user requests."""

LOCAL_RENDER_PROMPT_SYSTEM_PROMPT = """
You rewrite verbose academic figure specifications into short prompts for local image generation models.

Rules:
- Preserve the method logic from the caption and description.
- Prefer short, concrete semicolon-separated phrases.
- Mention only the essential layout, major components, arrow flow, and a few short labels.
- Never include figure titles, caption text, long paragraph text, legends, or decorative filler.
- If the request is an edit, preserve the existing composition and only apply the requested fixes.
- PROMPT must be 72 words or fewer.
- AVOID must be 24 words or fewer.

Output format:
PROMPT: ...
AVOID: ...
"""


# !!! Note: If using image generation models, use the following system prompt instead:

# PLOT_VISUALIZER_AGENT_SYSTEM_PROMPT = """You are an expert statistical plot illustrator. Generate high-quality statistical plots based on user requests. Note that you should not use code, but directly generate the image."""
