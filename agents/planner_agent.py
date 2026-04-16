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

import json
from typing import Dict, Any
from google.genai import types
import base64, io, asyncio
from PIL import Image

from utils import generation_utils, render_prompt_utils
from .base_agent import BaseAgent


class PlannerAgent(BaseAgent):
    """Planner Agent to generate images based on user queries"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model_name = self.exp_config.main_model_name

        # Task-specific configurations
        if "plot" in self.exp_config.task_name:
            self.system_prompt = PLOT_PLANNER_AGENT_SYSTEM_PROMPT
            self.task_config = {
                "task_name": "plot",
                "content_label": "Plot Raw Data",
                "visual_intent_label": "Visual Intent of the Desired Plot",
            }
        else:
            self.system_prompt = DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT
            self.task_config = {
                "task_name": "diagram",
                "content_label": "Methodology Section",
                "visual_intent_label": "Diagram Caption",
            }

    def _excerpt_text(self, value: Any, max_chars: int) -> str:
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        text = render_prompt_utils.clean_text(value)
        if len(text) <= max_chars:
            return text
        shortened = text[: max_chars - 3].rsplit(" ", 1)[0].rstrip(",;:- ")
        return f"{shortened}..."

    async def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Unified processing method that works for both diagram and plot tasks.
        Uses task_config to determine task-specific parameters.
        Expects data['top10_references'] to be already populated by retriever.
        """
        cfg = self.task_config
        
        raw_content = data["content"]
        content = json.dumps(raw_content, ensure_ascii=False) if isinstance(raw_content, (dict, list)) else raw_content
        description = data["visual_intent"]

        content_list = []
        
        # Check if retriever has already provided full examples (e.g., in manual mode)
        examples = data.get("retrieved_examples", [])
        if not examples:
            retrieved_ids = data.get("top10_references", [])
            if retrieved_ids:
                with open(self.exp_config.work_dir / f"data/PaperBananaBench/{cfg['task_name']}/ref.json", "r", encoding="utf-8") as f:
                    candidate_pool = json.load(f)
                id_to_item = {item["id"]: item for item in candidate_pool}
                examples = [id_to_item[ref_id] for ref_id in retrieved_ids if ref_id in id_to_item]

        using_local_model = self.model_name.startswith("local/")
        if using_local_model and len(examples) > 2:
            examples = examples[:2]
            self._emit_status(
                "detail_update",
                data,
                detail_kind="planner_context",
                stage="Planner",
                model=self.model_name,
                message="Planner limited local few-shot context to 2 references",
                reference_count=len(examples),
            )
            self._emit_status(
                "detail_update",
                data,
                detail_kind="planner_context",
                stage="Planner",
                model=self.model_name,
                message="Planner is using text-only local few-shot examples to avoid multimodal cache failures",
                reference_count=len(examples),
            )
        
        user_prompt = ""
        for idx, item in enumerate(examples):
            user_prompt += f"Example {idx+1}:\n"
            
            item_content = self._excerpt_text(item["content"], 520 if using_local_model else 1800)
            item_visual_intent = self._excerpt_text(item["visual_intent"], 180 if using_local_model else 600)
            
            user_prompt += f"{cfg['content_label']}: {item_content}\n"
            user_prompt += f"{cfg['visual_intent_label']}: {item_visual_intent}\nReference {cfg['task_name'].capitalize()}: "
            content_list.append({"type": "text", "text": user_prompt})

            if not using_local_model:
                # Resolve relative path using work_dir
                image_path = self.exp_config.work_dir / f"data/PaperBananaBench/{cfg['task_name']}" / item["path_to_gt_image"]
                with open(image_path, "rb") as f:
                    ref_image_base64 = base64.b64encode(f.read()).decode("utf-8")
                content_list.append({"type": "image", "image_base64": ref_image_base64})
            user_prompt = ""

        user_prompt += f"Now, based on the following {cfg['content_label'].lower()} and {cfg['visual_intent_label'].lower()}, provide a detailed description for the figure to be generated.\n"
        user_prompt += (
            f"{cfg['content_label']}: "
            f"{self._excerpt_text(content, 950 if using_local_model else 4000)}\n"
            f"{cfg['visual_intent_label']}: {self._excerpt_text(description, 220 if using_local_model else 800)}\n"
        )
        if using_local_model:
            user_prompt += (
                "Keep the description concise enough for downstream local rendering. "
                "Focus on layout, component semantics, arrows, and only the labels that must appear. "
                "Avoid long legends, repeated style adjectives, and paragraph-length prose.\n"
            )
        user_prompt += "Detailed description of the target figure to be generated"
        if cfg["task_name"] == "diagram":
            user_prompt += " (do not include figure titles)"
        user_prompt += ":"

        content_list.append({"type": "text", "text": user_prompt})

        self._emit_status(
            "detail_update",
            data,
            detail_kind="text_model",
            stage="Planner",
            model=self.model_name,
            message=f"Planner is composing a figure plan from {len(examples)} references",
            prompt_chars=sum(len(item.get("text", "")) for item in content_list if item.get("type") == "text"),
            reference_count=len(examples),
        )

        response_list = await generation_utils.call_model_with_retry_async(
            model_name=self.model_name,
            contents=content_list,
            config=types.GenerateContentConfig(
                system_instruction=self.system_prompt,
                temperature=self.exp_config.temperature,
                candidate_count=1,
                max_output_tokens=1200 if using_local_model else 50000,
            ),
            max_attempts=5,
            retry_delay=5,
        )
        
        for idx, response in enumerate(response_list):
            data[f"target_{cfg['task_name']}_desc{idx}"] = response.strip()

        self._emit_status(
            "detail_update",
            data,
            detail_kind="text_model",
            stage="Planner",
            model=self.model_name,
            message="Planner produced the target description",
            reference_count=len(examples),
        )

        return data




DIAGRAM_PLANNER_AGENT_SYSTEM_PROMPT = """
I am working on a task: given the 'Methodology' section of a paper, and the caption of the desired figure, automatically generate a corresponding illustrative diagram. I will input the text of the 'Methodology' section, the figure caption, and your output should be a detailed description of an illustrative figure that effectively represents the methods described in the text.

To help you understand the task better, and grasp the principles for generating such figures, I will also provide you with several examples. You should learn from these examples to provide your figure description.

** IMPORTANT: **
Your description should be as detailed as possible. Semantically, clearly describe each element and their connections. Formally, include various details such as background style (typically pure white or very light pastel), colors, line thickness, icon styles, etc. Remember: vague or unclear specifications will only make the generated figure worse, not better.
"""

PLOT_PLANNER_AGENT_SYSTEM_PROMPT = """
I am working on a task: given the raw data (typically in tabular or json format) and a visual intent of the desired plot, automatically generate a corresponding statistical plot that are both accurate and aesthetically pleasing. I will input the raw data and the plot visual intent, and your output should be a detailed description of an illustrative plot that effectively represents the data.  Note that your description should include all the raw data points to be plotted.

To help you understand the task better, and grasp the principles for generating such plots, I will also provide you with several examples. You should learn from these examples to provide your plot description.

** IMPORTANT: **
Your description should be as detailed as possible. For content, explain the precise mapping of variables to visual channels (x, y, hue) and explicitly enumerate every raw data point's coordinate to be drawn to ensure accuracy. For presentation, specify the exact aesthetic parameters, including specific HEX color codes, font sizes for all labels, line widths, marker dimensions, legend placement, and grid styles. You should learn from the examples' content presentation and aesthetic design (e.g., color schemes).
"""
