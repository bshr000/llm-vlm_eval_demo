from __future__ import annotations

import os
import json
import base64
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI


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

# =========================
# 1. Model Registry
# =========================
MODEL_REGISTRY = {
    "Qwen/qwen3-vl-plus": {
        "vendor": "Qwen",
        "backend": "qwen_vision",
        "model": "qwen3-vl-plus",
    },
    "Qwen/qwen3-vl-flash": {
        "vendor": "Qwen",
        "backend": "qwen_vision",
        "model": "qwen3-vl-flash",
    },
}


# =========================
# 2. Result Schema
# =========================
@dataclass
class VLMResult:
    provider: str
    vendor: str
    model: str
    image_path: str
    ok: bool
    caption: str
    error: Optional[str] = None
    raw: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "vendor": self.vendor,
            "model": self.model,
            "image_path": self.image_path,
            "ok": self.ok,
            "caption": self.caption,
            "error": self.error,
        }


# =========================
# 3. Utils
# =========================
def encode_image_to_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def guess_mime_type(image_path: str) -> str:
    mime, _ = mimetypes.guess_type(image_path)
    return mime or "image/jpeg"


def list_images(image_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    paths = []
    image_dir_path = Path(image_dir)

    if not image_dir_path.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    for p in image_dir_path.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            paths.append(str(p))

    return sorted(paths)


# =========================
# 4. Multi VLM Client
# =========================
class MultiVLMClient:
    def __init__(self) -> None:
        # 按你的要求：直接从代码中的 QWEN_API_KEY 读取
        self.qwen_client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

    def caption_qwen(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        prompt: str,
        system_prompt: str = "你是一个遥感图像理解助手。请准确、简洁、客观地描述图像内容。",
        max_tokens: int = 300,
    ) -> VLMResult:
        try:
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found: {image_path}")

            mime_type = guess_mime_type(image_path)
            image_b64 = encode_image_to_base64(image_path)

            resp = self.qwen_client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": system_prompt,
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt,
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{mime_type};base64,{image_b64}"
                                },
                            },
                        ],
                    },
                ],
                max_tokens=max_tokens,
            )

            caption = resp.choices[0].message.content or ""

            return VLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                image_path=image_path,
                ok=True,
                caption=caption.strip(),
                raw=resp,
            )
        except Exception as e:
            return VLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                image_path=image_path,
                ok=False,
                caption="",
                error=str(e),
            )

    def caption_image(
        self,
        provider: str,
        image_path: str,
        prompt: str,
        **kwargs: Any,
    ) -> VLMResult:
        if provider not in MODEL_REGISTRY:
            return VLMResult(
                provider=provider,
                vendor="UNKNOWN",
                model="",
                image_path=image_path,
                ok=False,
                caption="",
                error=f"Unsupported provider: {provider}",
            )

        cfg = MODEL_REGISTRY[provider]
        vendor = cfg["vendor"]
        backend = cfg["backend"]
        model = cfg["model"]

        if backend == "qwen_vision":
            return self.caption_qwen(
                provider=provider,
                vendor=vendor,
                model=model,
                image_path=image_path,
                prompt=prompt,
                **kwargs,
            )

        return VLMResult(
            provider=provider,
            vendor=vendor,
            model=model,
            image_path=image_path,
            ok=False,
            caption="",
            error=f"Unknown backend: {backend}",
        )


# =========================
# 5. Prompt Builder
# =========================
def build_remote_sensing_caption_prompt() -> str:
    return (
        # "请对这张遥感图像生成中文描述。"
        # "重点关注主要地物类型、场景结构、道路、建筑、水体、植被、裸地以及目标分布情况。"
        # "输出1到3句话，尽量客观准确，不要臆测无法从图像中直接判断的信息。"
        "Generate a concise English caption for this remote sensing image. "
        "Describe the main land-cover types and spatial layout, such as roads, buildings, water, vegetation, bare land, "
        "and major object distribution. "
        "Be objective and do not speculate. "
        "Output only one sentence within 20 tokens."
    )


# =========================
# 6. Dataset Runner
# =========================
def run_caption_on_directory(
    provider: str,
    image_dir: str,
    output_path: str,
) -> None:
    client = MultiVLMClient()
    image_paths = list_images(image_dir)

    if len(image_paths) == 0:
        print(f"No images found in: {image_dir}")
        return

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as fout:
        for image_path in image_paths:
            prompt = build_remote_sensing_caption_prompt()
            result = client.caption_image(
                provider=provider,
                image_path=image_path,
                prompt=prompt,
            )

            fout.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

            print(f"[{'OK' if result.ok else 'ERR'}] {image_path}")
            if result.ok:
                print(result.caption)
            else:
                print(result.error)
            print("-" * 80)

    print(f"Saved results to: {output_path}")


# =========================
# 7. Main
# =========================
if __name__ == "__main__":
    # 可选：Qwen/qwen3-vl-plus 或 Qwen/qwen3-vl-flash
    provider = "Qwen/qwen3-vl-plus"

    # 改成你的遥感图像目录
    image_dir = "./remote_sensing_images"

    # 输出 jsonl
    output_path = "./outputs/qwen_caption_results.jsonl"

    run_caption_on_directory(
        provider=provider,
        image_dir=image_dir,
        output_path=output_path,
    )