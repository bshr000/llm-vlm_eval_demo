from __future__ import annotations

import os
import io
import json
import base64
import mimetypes
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image, ImageDraw


#  API Key
# OPENAI_API_KEY = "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"
# DEEPSEEK_API_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
# QWEN_API_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
# GEMINI_API_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
# TOGETHER_API_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"
# ANTHROPIC_API_KEY = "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"

OPENAI_API_KEY = ""
DEEPSEEK_API_KEY = ""
QWEN_API_KEY = ""
GEMINI_API_KEY = ""
TOGETHER_API_KEY = ""
ANTHROPIC_API_KEY = ""
# =========================================================
# 1. MODEL REGISTRY
# =========================================================
MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "Qwen/qwen3-vl-plus": {
        "vendor": "Qwen",
        "backend": "qwen_vlm",
        "model": "qwen3-vl-plus",
    },
    "Qwen/qwen3-vl-flash": {
        "vendor": "Qwen",
        "backend": "qwen_vlm",
        "model": "qwen3-vl-flash",
    },
}

SUPPORTED_TASKS = {
    "caption",
    "vqa",
    "counting",
    "scene_classification",
    "change_caption",
    "reasoning",
    "anomaly_detection",
    "object_description",
}


# =========================================================
# 2. RESULT SCHEMA
# =========================================================
@dataclass
class VLMTaskResult:
    provider: str
    vendor: str
    model: str
    task_type: str
    ok: bool
    response: str
    image_path: Optional[str] = None
    image_path2: Optional[str] = None
    question: Optional[str] = None
    bbox: Optional[List[int]] = None
    error: Optional[str] = None
    raw: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "vendor": self.vendor,
            "model": self.model,
            "task_type": self.task_type,
            "ok": self.ok,
            "response": self.response,
            "image_path": self.image_path,
            "image_path2": self.image_path2,
            "question": self.question,
            "bbox": self.bbox,
            "error": self.error,
        }


# =========================================================
# 3. UTILS
# =========================================================
def ensure_file_exists(path: Optional[str], field_name: str = "file") -> None:
    if not path:
        raise ValueError(f"{field_name} is required.")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{field_name} not found: {path}")


def guess_mime_type(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    return mime or "image/jpeg"


def encode_file_to_data_url(image_path: str) -> str:
    mime_type = guess_mime_type(image_path)
    with open(image_path, "rb") as f:
        image_b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime_type};base64,{image_b64}"


def encode_pil_image_to_data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{image_b64}"


def parse_bbox(bbox_str: Optional[str]) -> Optional[List[int]]:
    if bbox_str is None:
        return None
    parts = [p.strip() for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox format must be: x1,y1,x2,y2")
    bbox = [int(x) for x in parts]
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must satisfy x2>x1 and y2>y1")
    return bbox


def draw_bbox_on_image(image_path: str, bbox: List[int], color: str = "red", width: int = 4) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return image


def list_images(image_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    root = Path(image_dir)
    if not root.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")
    results = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            results.append(str(p))
    return sorted(results)


def save_jsonl(results: List[VLMTaskResult], output_path: str) -> None:
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


# =========================================================
# 4. PROMPT ROUTER
# =========================================================
def build_prompt(
    task_type: str,
    question: Optional[str] = None,
) -> str:
    if task_type not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task_type: {task_type}")

    if task_type == "caption":
        return (
            "Generate a concise English caption for this remote sensing image. "
            "Focus on major land-cover types, scene structure, roads, buildings, water bodies, vegetation, bare land, "
            "and major object distribution. "
            "Be objective and do not speculate. "
            "Output only one sentence within 20 tokens."
        )

    if task_type == "vqa":
        if not question:
            raise ValueError("question is required for task_type='vqa'")
        return (
            "Answer the question based on this remote sensing image. "
            "Provide a short and precise answer.\n"
            f"Question: {question}"
        )

    if task_type == "counting":
        if not question:
            raise ValueError("question is required for task_type='counting'")
        return (
            "Answer the counting question based on this remote sensing image. "
            "Return only an integer without any explanation.\n"
            f"Question: {question}"
        )

    if task_type == "scene_classification":
        return (
            "Classify the scene category of this remote sensing image. "
            "Return only one short category name, such as airport, harbor, forest, farmland, "
            "residential area, industrial area, bridge, parking lot, river, or stadium."
        )

    if task_type == "change_caption":
        return (
            "Two remote sensing images were captured at different times. "
            "Describe the major changes between them in one concise English sentence. "
            "Do not mention uncertain changes."
        )

    if task_type == "reasoning":
        return (
            "Explain what type of area is shown in this remote sensing image and briefly justify your answer "
            "based on visible features such as roads, buildings, vegetation, water, and spatial layout."
        )

    if task_type == "anomaly_detection":
        return (
            "Analyze this remote sensing image and determine whether there is any abnormal or unusual object, "
            "structure, or event. "
            "If yes, describe it briefly. If not, output exactly: No obvious anomaly."
        )

    if task_type == "object_description":
        return (
            "Describe the object highlighted by the red bounding box in this remote sensing image. "
            "Focus on object type, appearance, and nearby context. "
            "Output one concise English sentence."
        )

    raise ValueError(f"Unsupported task_type: {task_type}")


# =========================================================
# 5. CLIENT
# =========================================================
class MultiQwenVLMClient:
    def __init__(self) -> None:
        if not QWEN_API_KEY or QWEN_API_KEY == "YOUR_QWEN_API_KEY":
            raise ValueError("Please set QWEN_API_KEY in the code before running.")

        self.client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def _chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> Any:
        return self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _build_single_image_message(
        self,
        prompt: str,
        image_path: str,
    ) -> List[Dict[str, Any]]:
        data_url = encode_file_to_data_url(image_path)
        return [
            {
                "role": "system",
                "content": "You are a professional remote sensing vision-language assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]

    def _build_two_image_message(
        self,
        prompt: str,
        image_path1: str,
        image_path2: str,
    ) -> List[Dict[str, Any]]:
        data_url1 = encode_file_to_data_url(image_path1)
        data_url2 = encode_file_to_data_url(image_path2)
        return [
            {
                "role": "system",
                "content": "You are a professional remote sensing vision-language assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url1}},
                    {"type": "image_url", "image_url": {"url": data_url2}},
                ],
            },
        ]

    def _build_object_description_message(
        self,
        prompt: str,
        image_path: str,
        bbox: List[int],
    ) -> List[Dict[str, Any]]:
        boxed_image = draw_bbox_on_image(image_path, bbox)
        data_url = encode_pil_image_to_data_url(boxed_image, fmt="PNG")
        return [
            {
                "role": "system",
                "content": "You are a professional remote sensing vision-language assistant.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]

    def run_task(
        self,
        provider: str,
        task_type: str,
        image_path: Optional[str] = None,
        question: Optional[str] = None,
        image_path2: Optional[str] = None,
        bbox: Optional[List[int]] = None,
        max_tokens: int = 256,
        temperature: float = 0.2,
    ) -> VLMTaskResult:
        if provider not in MODEL_REGISTRY:
            return VLMTaskResult(
                provider=provider,
                vendor="UNKNOWN",
                model="",
                task_type=task_type,
                ok=False,
                response="",
                image_path=image_path,
                image_path2=image_path2,
                question=question,
                bbox=bbox,
                error=f"Unsupported provider: {provider}",
            )

        cfg = MODEL_REGISTRY[provider]
        vendor = cfg["vendor"]
        model = cfg["model"]

        try:
            if task_type not in SUPPORTED_TASKS:
                raise ValueError(f"Unsupported task_type: {task_type}")

            if task_type == "change_caption":
                ensure_file_exists(image_path, "image_path")
                ensure_file_exists(image_path2, "image_path2")
                prompt = build_prompt(task_type, question=question)
                messages = self._build_two_image_message(prompt, image_path, image_path2)

            elif task_type == "object_description":
                ensure_file_exists(image_path, "image_path")
                if bbox is None:
                    raise ValueError("bbox is required for task_type='object_description'")
                prompt = build_prompt(task_type, question=question)
                messages = self._build_object_description_message(prompt, image_path, bbox)

            else:
                ensure_file_exists(image_path, "image_path")
                prompt = build_prompt(task_type, question=question)
                messages = self._build_single_image_message(prompt, image_path)

            resp = self._chat(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            content = resp.choices[0].message.content or ""
            if isinstance(content, list):
                content = "".join([str(x) for x in content])

            return VLMTaskResult(
                provider=provider,
                vendor=vendor,
                model=model,
                task_type=task_type,
                ok=True,
                response=str(content).strip(),
                image_path=image_path,
                image_path2=image_path2,
                question=question,
                bbox=bbox,
                raw=resp,
            )
        except Exception as e:
            return VLMTaskResult(
                provider=provider,
                vendor=vendor,
                model=model,
                task_type=task_type,
                ok=False,
                response="",
                image_path=image_path,
                image_path2=image_path2,
                question=question,
                bbox=bbox,
                error=str(e),
            )


# =========================================================
# 6. RUNNERS
# =========================================================
def run_single(
    provider: str,
    task_type: str,
    image_path: Optional[str],
    question: Optional[str],
    image_path2: Optional[str],
    bbox: Optional[List[int]],
    max_tokens: int,
    temperature: float,
    output_path: Optional[str] = None,
) -> VLMTaskResult:
    client = MultiQwenVLMClient()
    result = client.run_task(
        provider=provider,
        task_type=task_type,
        image_path=image_path,
        question=question,
        image_path2=image_path2,
        bbox=bbox,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    print("=" * 80)
    print(f"Task      : {task_type}")
    print(f"Provider  : {provider}")
    print(f"OK        : {result.ok}")
    if image_path:
        print(f"Image 1   : {image_path}")
    if image_path2:
        print(f"Image 2   : {image_path2}")
    if question:
        print(f"Question  : {question}")
    if bbox:
        print(f"BBox      : {bbox}")
    print("-" * 80)
    if result.ok:
        print(result.response)
    else:
        print(f"[ERROR] {result.error}")
    print("=" * 80)

    if output_path:
        save_jsonl([result], output_path)
        print(f"Saved result to: {output_path}")

    return result


def run_directory(
    provider: str,
    task_type: str,
    image_dir: str,
    question: Optional[str],
    max_tokens: int,
    temperature: float,
    output_path: str,
) -> List[VLMTaskResult]:
    if task_type in {"change_caption", "object_description"}:
        raise ValueError("Directory mode currently supports only single-image tasks.")

    image_paths = list_images(image_dir)
    if not image_paths:
        raise ValueError(f"No images found in directory: {image_dir}")

    client = MultiQwenVLMClient()
    results: List[VLMTaskResult] = []

    for idx, image_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] Processing: {image_path}")
        result = client.run_task(
            provider=provider,
            task_type=task_type,
            image_path=image_path,
            question=question,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        results.append(result)

        if result.ok:
            print(result.response)
        else:
            print(f"[ERROR] {result.error}")
        print("-" * 80)

    save_jsonl(results, output_path)
    print(f"Saved {len(results)} results to: {output_path}")
    return results


# =========================================================
# 7. CLI
# =========================================================
def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Multi-task Qwen VLM runner for remote sensing images."
    )

    parser.add_argument(
        "--provider",
        type=str,
        default="Qwen/qwen3-vl-plus",
        choices=list(MODEL_REGISTRY.keys()),
        help="VLM provider name.",
    )
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_TASKS),
        help="Task type.",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to the first image.",
    )
    parser.add_argument(
        "--image2",
        type=str,
        default=None,
        help="Path to the second image (required for change_caption).",
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        default=None,
        help="Directory of images for batch processing of single-image tasks.",
    )
    parser.add_argument(
        "--question",
        type=str,
        default=None,
        help="Question text for vqa/counting.",
    )
    parser.add_argument(
        "--bbox",
        type=str,
        default=None,
        help="Bounding box for object_description, format: x1,y1,x2,y2",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Maximum output tokens.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output jsonl file.",
    )

    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    bbox = parse_bbox(args.bbox)

    # 批量目录模式
    if args.image_dir:
        if args.output is None:
            args.output = "./outputs/results.jsonl"
        run_directory(
            provider=args.provider,
            task_type=args.task,
            image_dir=args.image_dir,
            question=args.question,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            output_path=args.output,
        )
        return

    # 单样本模式
    run_single(
        provider=args.provider,
        task_type=args.task,
        image_path=args.image,
        question=args.question,
        image_path2=args.image2,
        bbox=bbox,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
    
"""
python rs_qwen_vlm_tasks.py --task caption --image ./data/example.png
python rs_qwen_vlm_tasks.py --task vqa --image ./data/example.png --question "What is the dominant land cover in the image?"
python rs_qwen_vlm_tasks.py --task counting --image ./data/ships.png --question "How many ships are visible in the image?"
python rs_qwen_vlm_tasks.py --task scene_classification --image ./data/scene.png
python rs_qwen_vlm_tasks.py --task change_caption --image ./data/t1.png --image2 ./data/t2.png
python rs_qwen_vlm_tasks.py --task reasoning --image ./data/example.png
python rs_qwen_vlm_tasks.py --task anomaly_detection --image ./data/example.png
python rs_qwen_vlm_tasks.py --task object_description --image ./data/example.png --bbox 120,80,260,210

python rs_qwen_vlm_tasks.py --task caption --image_dir ./data/images --output ./outputs/caption_results.jsonl
遥感图像描述
遥感视觉问答
遥感目标计数
遥感场景分类
遥感变化描述
遥感图像解释
遥感异常检测
遥感目标描述

"""