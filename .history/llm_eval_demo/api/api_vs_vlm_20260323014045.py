from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import OpenAI
from google import genai
import re

#  API Key
OPENAI_API_KEY = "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"
DEEPSEEK_API_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_API_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_API_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
TOGETHER_API_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"
ANTHROPIC_API_KEY = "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" 


#  VLM 模型注册表：厂家 + 模型

MODEL_REGISTRY = {
    "OpenAI/gpt-4o-mini": {
        "vendor": "OpenAI",
        "backend": "openai",
        "model": "gpt-4o-mini",
    },
    "OpenAI/gpt-4o": {
        "vendor": "OpenAI",
        "backend": "openai",
        "model": "gpt-4o",
    },
    "Qwen/qwen-vl-max": {
        "vendor": "Qwen",
        "backend": "qwen",
        "model": "qwen-vl-max",
    },
    "Qwen/qwen-vl-plus": {
        "vendor": "Qwen",
        "backend": "qwen",
        "model": "qwen-vl-plus",
    },
    "Google/gemini-2.5-flash": {
        "vendor": "Google",
        "backend": "gemini",
        "model": "gemini-2.5-flash",
    },
}


# 3) 数据结构

@dataclass
class VLMSample:
    id: str
    image: str
    question: str
    answer: str


@dataclass
class VLMResult:
    sample_id: str
    provider: str
    vendor: str
    model: str
    image: str
    question: str
    gt_answer: str
    pred_answer: str
    ok: bool
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "provider": self.provider,
            "vendor": self.vendor,
            "model": self.model,
            "image": self.image,
            "question": self.question,
            "gt_answer": self.gt_answer,
            "pred_answer": self.pred_answer,
            "ok": self.ok,
            "error": self.error,
        }


# 4) 工具函数
def load_dataset(json_path: str) -> List[VLMSample]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples: List[VLMSample] = []
    for item in data:
        samples.append(
            VLMSample(
                id=str(item["id"]),
                image=item["image"],
                question=item["question"],
                answer=str(item["answer"]).strip(),
            )
        )
    return samples


# def normalize_text(text: str) -> str:
#     return " ".join(str(text).strip().lower().split())


# def exact_match(pred: str, gt: str) -> bool:
#     return normalize_text(pred) == normalize_text(gt)



def normalize_text(text: str) -> str:
    text = str(text).strip().lower()
    text = text.replace("，", ",").replace("。", ".").replace("：", ":")
    return " ".join(text.split())


def remove_punctuation(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]", "", text)


CN_NUM_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def extract_number(text: str):
    """
    从文本中提取阿拉伯数字或简单中文数字。
    例如：
    '图中有6个人' -> 6
    '六' -> 6
    '共有五只猫' -> 5
    """
    text = normalize_text(text)

    # 先找阿拉伯数字
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())

    # 再找中文数字
    for cn, num in CN_NUM_MAP.items():
        if cn in text:
            return num

    return None


def exact_match(pred: str, gt: str) -> bool:
    return normalize_text(pred) == normalize_text(gt)


def contains_match(pred: str, gt: str) -> bool:
    pred_norm = remove_punctuation(normalize_text(pred))
    gt_norm = remove_punctuation(normalize_text(gt))
    return gt_norm in pred_norm


def number_match(pred: str, gt: str) -> bool:
    pred_num = extract_number(pred)
    gt_num = extract_number(gt)
    return pred_num is not None and gt_num is not None and pred_num == gt_num


def judge_answer(pred: str, gt: str) -> bool:
    """
    宽松评测规则：
    1. 严格匹配
    2. 包含匹配
    3. 数字匹配
    """
    if exact_match(pred, gt):
        return True

    if contains_match(pred, gt):
        return True

    if number_match(pred, gt):
        return True

    return False

def image_to_data_url(image_path: str) -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    mime_type, _ = mimetypes.guess_type(str(path))
    if mime_type is None:
        mime_type = "image/jpeg"

    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{b64}"


# 5) 多模型 VLM 客户端
class MultiVLMClient:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)

        self.qwen_client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)

    def _ask_openai_style_vlm(
        self,
        client: OpenAI,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        question: str,
        max_tokens: int = 256,
    ) -> str:
        image_url = image_to_data_url(image_path)

        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url,
                            },
                        },
                    ],
                }
            ],
            max_tokens=max_tokens,
        )

        content = resp.choices[0].message.content
        return content.strip() if content else ""

    def ask_openai_vlm(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        question: str,
        **kwargs: Any,
    ) -> str:
        return self._ask_openai_style_vlm(
            client=self.openai_client,
            provider=provider,
            vendor=vendor,
            model=model,
            image_path=image_path,
            question=question,
            **kwargs,
        )

    def ask_qwen_vlm(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        question: str,
        **kwargs: Any,
    ) -> str:
        return self._ask_openai_style_vlm(
            client=self.qwen_client,
            provider=provider,
            vendor=vendor,
            model=model,
            image_path=image_path,
            question=question,
            **kwargs,
        )

    def ask_gemini_vlm(
        self,
        provider: str,
        vendor: str,
        model: str,
        image_path: str,
        question: str,
        max_tokens: int = 256,
    ) -> str:
        image_bytes = Path(image_path).read_bytes()

        resp = self.gemini_client.models.generate_content(
            model=model,
            contents=[
                question,
                {
                    "mime_type": mimetypes.guess_type(image_path)[0] or "image/jpeg",
                    "data": image_bytes,
                },
            ],
            config={
                "max_output_tokens": max_tokens,
            },
        )

        return (getattr(resp, "text", "") or "").strip()

    def ask(
        self,
        provider: str,
        image_path: str,
        question: str,
        **kwargs: Any,
    ) -> str:
        provider = provider.strip()

        if provider not in MODEL_REGISTRY:
            raise ValueError(f"Unsupported provider: {provider}")

        cfg = MODEL_REGISTRY[provider]
        vendor = cfg["vendor"]
        backend = cfg["backend"]
        model = cfg["model"]

        if backend == "openai":
            return self.ask_openai_vlm(provider, vendor, model, image_path, question, **kwargs)
        if backend == "qwen":
            return self.ask_qwen_vlm(provider, vendor, model, image_path, question, **kwargs)
        if backend == "gemini":
            return self.ask_gemini_vlm(provider, vendor, model, image_path, question, **kwargs)

        raise ValueError(f"Unknown backend: {backend}")


# 6) 评测主流程
def evaluate_vlm(
    dataset_path: str,
    providers: List[str],
    save_path: str = "vlm_eval_results.json",
) -> None:
    samples = load_dataset(dataset_path)
    client = MultiVLMClient()

    all_results: List[VLMResult] = []

    for provider in providers:
        print("=" * 80)
        print(f"Evaluating provider: {provider}")

        for sample in samples:
            try:
                query = sample.question + "\n请只回答最终答案，不要解释。"
                pred = client.ask(
                    provider=provider,
                    image_path=sample.image,
                    # question=sample.question,
                    question=query,
                    max_tokens=256,
                )
                # ok = exact_match(pred, sample.answer)
                ok = judge_answer(pred, sample.answer)

                result = VLMResult(
                    sample_id=sample.id,
                    provider=provider,
                    vendor=MODEL_REGISTRY[provider]["vendor"],
                    model=MODEL_REGISTRY[provider]["model"],
                    image=sample.image,
                    question=sample.question,
                    gt_answer=sample.answer,
                    pred_answer=pred,
                    ok=ok,
                    error=None,
                )

            except Exception as e:
                result = VLMResult(
                    sample_id=sample.id,
                    provider=provider,
                    vendor=MODEL_REGISTRY.get(provider, {}).get("vendor", "UNKNOWN"),
                    model=MODEL_REGISTRY.get(provider, {}).get("model", ""),
                    image=sample.image,
                    question=sample.question,
                    gt_answer=sample.answer,
                    pred_answer="",
                    ok=False,
                    error=str(e),
                )

            all_results.append(result)

            print("-" * 80)
            print(f"sample_id : {result.sample_id}")
            print(f"image     : {result.image}")
            print(f"question  : {result.question}")
            print(f"gt_answer : {result.gt_answer}")
            print(f"pred      : {result.pred_answer}")
            print(f"ok        : {result.ok}")
            if result.error:
                print(f"error     : {result.error}")

    # 统计每个 provider 的准确率
    print("\n" + "=" * 80)
    print("Summary")
    summary: Dict[str, Dict[str, Any]] = {}

    for provider in providers:
        subset = [r for r in all_results if r.provider == provider]
        total = len(subset)
        correct = sum(r.ok for r in subset if r.error is None)
        acc = correct / total if total > 0 else 0.0

        summary[provider] = {
            "total": total,
            "correct": correct,
            "accuracy": round(acc, 4),
        }

        print(f"{provider}: total={total}, correct={correct}, accuracy={acc:.4f}")

    output = {
        "summary": summary,
        "results": [r.to_dict() for r in all_results],
    }

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results to: {save_path}")


# 7) 测试入口

if __name__ == "__main__":
    providers = [
        # "OpenAI/gpt-4o-mini",
        # "OpenAI/gpt-4o",
        "Qwen/qwen-vl-max",
        "Qwen/qwen-vl-plus",
        # "Google/gemini-2.5-flash",
    ]

    evaluate_vlm(
        dataset_path="vlm_samples.json",
        providers=providers,
        save_path="vlm_eval_results.json",
    )