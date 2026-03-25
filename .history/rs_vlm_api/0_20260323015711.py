from __future__ import annotations

import os
import json
import base64
import mimetypes
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from google import genai
import anthropic

#  API Key
OPENAI_API_KEY = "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"
DEEPSEEK_API_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_API_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_API_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
TOGETHER_API_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"
ANTHROPIC_API_KEY = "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" 


# =========================
# 1. Model Registry
# =========================
MODEL_REGISTRY = {
    "OpenAI/gpt-4.1-mini": {
        "vendor": "OpenAI",
        "backend": "openai_vision",
        "model": "gpt-4.1-mini",
    },
    "Google/gemini-2.5-flash": {
        "vendor": "Google",
        "backend": "gemini_vision",
        "model": "gemini-2.5-flash",
    },
    "Anthropic/claude-sonnet-4-0": {
        "vendor": "Anthropic",
        "backend": "claude_vision",
        "model": "claude-sonnet-4-0",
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
    for p in Path(image_dir).rglob("*"):
        if p.suffix.lower() in exts:
            paths.append(str(p))
    return sorted(paths)


# =========================
# 4. Multi VLM Client
# =========================
class MultiVLMClient:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.anthropic_client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY")
        )

    def caption_openai(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        prompt: str,
        system_prompt: str = "你是一个遥感图像理解助手。请准确、简洁地描述图像内容。",
        max_tokens: int = 100,
    ) -> VLMResult:
        try:
            mime_type = guess_mime_type(image_path)
            image_b64 = encode_image_to_base64(image_path)

            resp = self.openai_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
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

    def caption_gemini(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        prompt: str,
        system_prompt: str = "你是一个遥感图像理解助手。请准确、简洁地描述图像内容。",
        max_tokens: int = 300,
    ) -> VLMResult:
        try:
            with open(image_path, "rb") as f:
                image_bytes = f.read()

            mime_type = guess_mime_type(image_path)

            resp = self.gemini_client.models.generate_content(
                model=model,
                contents=[
                    prompt,
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": image_bytes,
                        }
                    },
                ],
                config={
                    "system_instruction": system_prompt,
                    "max_output_tokens": max_tokens,
                },
            )

            caption = getattr(resp, "text", "") or ""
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

    def caption_claude(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        prompt: str,
        system_prompt: str = "你是一个遥感图像理解助手。请准确、简洁地描述图像内容。",
        max_tokens: int = 300,
    ) -> VLMResult:
        try:
            mime_type = guess_mime_type(image_path)
            image_b64 = encode_image_to_base64(image_path)

            resp = self.anthropic_client.messages.create(
                model=model,
                system=system_prompt,
                max_tokens=max_tokens,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": mime_type,
                                    "data": image_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt,
                            },
                        ],
                    }
                ],
            )

            text_parts = []
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    text_parts.append(block.text)

            caption = "\n".join(text_parts).strip()

            return VLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                image_path=image_path,
                ok=True,
                caption=caption,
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

        if backend == "openai_vision":
            return self.caption_openai(provider, vendor, model, image_path, prompt, **kwargs)
        if backend == "gemini_vision":
            return self.caption_gemini(provider, vendor, model, image_path, prompt, **kwargs)
        if backend == "claude_vision":
            return self.caption_claude(provider, vendor, model, image_path, prompt, **kwargs)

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
        "请对这张遥感图像生成中文描述。"
        "重点关注：主要地物类型、场景结构、目标分布、道路/建筑/水体/植被等关键元素。"
        "输出1到3句话，尽量客观，不要臆测图像中无法明确判断的信息。"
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


# =========================
# 7. Main
# =========================
if __name__ == "__main__":
    provider = "Google/gemini-2.5-flash"
    image_dir = "./remote_sensing_images"
    output_path = "./outputs/caption_results.jsonl"

    run_caption_on_directory(
        provider=provider,
        image_dir=image_dir,
        output_path=output_path,
    )