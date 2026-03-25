from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from openai import OpenAI
from google import genai
import anthropic
from together import Together


#  API Key
OPENAI_API_KEY = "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"
DEEPSEEK_API_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_API_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_API_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
TOGETHER_API_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"
ANTHROPIC_API_KEY = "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" 


# 具体品牌 + 具体模型
MODEL_REGISTRY = {
    "OpenAI/gpt-4.1-mini": {
        "vendor": "OpenAI",
        "backend": "openai",
        "model": "gpt-4.1-mini",
    },
    # DeepSeek
    "DeepSeek/deepseek-chat": {
        "vendor": "DeepSeek",
        "backend": "deepseek",
        "model": "deepseek-chat",
    },
    "DeepSeek/deepseek-reasoner": {
        "vendor": "DeepSeek",
        "backend": "deepseek",
        "model": "deepseek-reasoner",
    },

    # Qwen
    "Qwen/qwen-plus": {
        "vendor": "Qwen",
        "backend": "qwen",
        "model": "qwen-plus",
    },
    "Qwen/qwen-math-turbo": {
        "vendor": "Qwen",
        "backend": "qwen",
        "model": "qwen-math-turbo",
    },
    "Qwen/qwen-coder-turbo": {
        "vendor": "Qwen",
        "backend": "qwen",
        "model": "qwen-coder-turbo",
    },

    # Gemini
    "Google/gemini-2.5-flash": {
        "vendor": "Google",
        "backend": "gemini",
        "model": "gemini-2.5-flash",
    },
    "Google/gemini-2.5-flash-lite": {
        "vendor": "Google",
        "backend": "gemini",
        "model": "gemini-2.5-flash-lite",
    },

    "Meta-Llama/Llama-3.3-70B-Instruct-Turbo": {
        "vendor": "Meta-Llama",
        "backend": "llama",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    },
    "Anthropic/claude-sonnet-4-0": {
        "vendor": "Anthropic",
        "backend": "claude",
        "model": "claude-sonnet-4-0",
    },
}


DEFAULT_PROVIDER = "OpenAI/gpt-4.1-mini"


@dataclass
class LLMResult:
    provider: str          # 品牌/模型，例如 OpenAI/gpt-4.1-mini
    vendor: str            # 品牌，例如 OpenAI
    model: str             # 实际 API 模型名
    ok: bool
    content: str
    raw: Optional[Any] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "vendor": self.vendor,
            "model": self.model,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
        }


class MultiLLMClient:
    def __init__(self) -> None:
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)

        self.deepseek_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com",
        )

        self.qwen_client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)

        self.together_client = Together(api_key=TOGETHER_API_KEY)

        self.anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def _ask_openai_style(
        self,
        client: OpenAI,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        system_prompt: str = "你是一个有帮助的助手。",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResult:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    def ask_openai(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.openai_client,
            provider=provider,
            vendor=vendor,
            model=model,
            prompt=prompt,
            **kwargs,
        )

    def ask_deepseek(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.deepseek_client,
            provider=provider,
            vendor=vendor,
            model=model,
            prompt=prompt,
            **kwargs,
        )

    def ask_qwen(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.qwen_client,
            provider=provider,
            vendor=vendor,
            model=model,
            prompt=prompt,
            **kwargs,
        )

    def ask_gemini(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        system_prompt: str = "你是一个有帮助的助手。",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResult:
        try:
            resp = self.gemini_client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "system_instruction": system_prompt,
                    "temperature": temperature,
                    "max_output_tokens": max_tokens,
                },
            )
            content = getattr(resp, "text", "") or ""
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    def ask_llama(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        system_prompt: str = "你是一个有帮助的助手。",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResult:
        try:
            resp = self.together_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = resp.choices[0].message.content or ""
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    def ask_claude(
        self,
        provider: str,
        vendor: str,
        model: str,
        prompt: str,
        system_prompt: str = "你是一个有帮助的助手。",
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> LLMResult:
        try:
            resp = self.anthropic_client.messages.create(
                model=model,
                system=system_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[
                    {"role": "user", "content": prompt},
                ],
            )

            text_parts = []
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    text_parts.append(block.text)

            content = "\n".join(text_parts).strip()

            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider=provider,
                vendor=vendor,
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    def ask(
        self,
        provider: str,
        prompt: str,
        **kwargs: Any,
    ) -> LLMResult:
        provider = provider.strip()

        if provider not in MODEL_REGISTRY:
            return LLMResult(
                provider=provider,
                vendor="UNKNOWN",
                model="",
                ok=False,
                content="",
                error=f"Unsupported provider: {provider}",
            )

        cfg = MODEL_REGISTRY[provider]
        vendor = cfg["vendor"]
        backend = cfg["backend"]
        model = cfg["model"]

        if backend == "openai":
            return self.ask_openai(provider, vendor, model, prompt, **kwargs)
        if backend == "deepseek":
            return self.ask_deepseek(provider, vendor, model, prompt, **kwargs)
        if backend == "qwen":
            return self.ask_qwen(provider, vendor, model, prompt, **kwargs)
        if backend == "gemini":
            return self.ask_gemini(provider, vendor, model, prompt, **kwargs)
        if backend == "llama":
            return self.ask_llama(provider, vendor, model, prompt, **kwargs)
        if backend == "claude":
            return self.ask_claude(provider, vendor, model, prompt, **kwargs)

        return LLMResult(
            provider=provider,
            vendor=vendor,
            model=model,
            ok=False,
            content="",
            error=f"Unknown backend: {backend}",
        )


if __name__ == "__main__":
    client = MultiLLMClient()

    prompt = "请用三句话解释什么是 Transformer。"

    providers = [
        # LLM benchmark
        # "OpenAI/gpt-4.1-mini",
        # "DeepSeek/deepseek-chat",
        # "DeepSeek/deepseek-reasoner",
        # "Qwen/qwen-math-turbo",
        # "Qwen/qwen-plus",
        "Qwen/qwen-coder-turbo",
        # "Google/gemini-2.5-flash",
        # "Google/gemini-2.5-flash-lite"
        
        # "Meta-Llama/Llama-3.3-70B-Instruct-Turbo",
        # "Anthropic/claude-sonnet-4-0",
    ]

    for p in providers:
        print("=" * 70)
        print(f"Provider: {p}")
        result = client.ask(
            provider=p,
            prompt=prompt,
            temperature=0.7,
            max_tokens=512,
        )

        if result.ok:
            print(result.content)
        else:
            print(f"[ERROR] {result.error}")