from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from openai import OpenAI
from google import genai
import anthropic
from together import Together


# =========================================================
# 1) 在这里填写你的 API Key
# =========================================================
OPENAI_API_KEY = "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"
DEEPSEEK_API_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_API_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_API_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
TOGETHER_API_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"
ANTHROPIC_API_KEY = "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"   # 用于调用 Claude


# =========================================================
# 2) 默认模型配置
#    这些模型名是“当前常用”的安全默认值，后续你可自行替换
# =========================================================
DEFAULT_MODELS = {
    "gpt": "gpt-4.1-mini",
    "deepseek": "deepseek-chat",
    "qwen": "qwen-plus",
    "gemini": "gemini-2.5-flash",
    "llama": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "claude": "claude-sonnet-4-0",
}


# =========================================================
# 3) 统一返回结构
# =========================================================
@dataclass
class LLMResult:
    provider: str
    model: str
    ok: bool
    content: str
    raw: Optional[Any] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
        }


# =========================================================
# 4) 多模型客户端
# =========================================================
class MultiLLMClient:
    def __init__(self) -> None:
        # OpenAI
        self.openai_client = OpenAI(api_key=OPENAI_API_KEY)

        # DeepSeek（OpenAI-compatible）
        self.deepseek_client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com",
        )

        # Qwen（OpenAI-compatible）
        self.qwen_client = OpenAI(
            api_key=QWEN_API_KEY,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )

        # Gemini
        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY)

        # Llama（Together 官方 SDK）
        self.together_client = Together(api_key=TOGETHER_API_KEY)

        # Claude
        self.anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # -------------------------
    # OpenAI-compatible helper
    # -------------------------
    def _ask_openai_style(
        self,
        client: OpenAI,
        provider: str,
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
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider=provider,
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    # -------------------------
    # GPT
    # -------------------------
    def ask_gpt(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["gpt"],
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.openai_client,
            provider="gpt",
            model=model,
            prompt=prompt,
            **kwargs,
        )

    # -------------------------
    # DeepSeek
    # -------------------------
    def ask_deepseek(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["deepseek"],
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.deepseek_client,
            provider="deepseek",
            model=model,
            prompt=prompt,
            **kwargs,
        )

    # -------------------------
    # Qwen
    # -------------------------
    def ask_qwen(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["qwen"],
        **kwargs: Any,
    ) -> LLMResult:
        return self._ask_openai_style(
            client=self.qwen_client,
            provider="qwen",
            model=model,
            prompt=prompt,
            **kwargs,
        )

    # -------------------------
    # Gemini
    # -------------------------
    def ask_gemini(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["gemini"],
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
                provider="gemini",
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider="gemini",
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    # -------------------------
    # Llama（Together）
    # -------------------------
    def ask_llama(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["llama"],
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
                provider="llama",
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider="llama",
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    # -------------------------
    # Claude
    # -------------------------
    def ask_claude(
        self,
        prompt: str,
        model: str = DEFAULT_MODELS["claude"],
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

            # Claude 返回 content 列表，通常取 text 块拼接
            text_parts = []
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    text_parts.append(block.text)

            content = "\n".join(text_parts).strip()

            return LLMResult(
                provider="claude",
                model=model,
                ok=True,
                content=content,
                raw=resp,
            )
        except Exception as e:
            return LLMResult(
                provider="claude",
                model=model,
                ok=False,
                content="",
                error=str(e),
            )

    # -------------------------
    # 统一入口
    # -------------------------
    def ask(
        self,
        provider: str,
        prompt: str,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> LLMResult:
        provider = provider.lower().strip()

        if provider == "gpt":
            return self.ask_gpt(prompt, model or DEFAULT_MODELS["gpt"], **kwargs)
        if provider == "deepseek":
            return self.ask_deepseek(prompt, model or DEFAULT_MODELS["deepseek"], **kwargs)
        if provider == "qwen":
            return self.ask_qwen(prompt, model or DEFAULT_MODELS["qwen"], **kwargs)
        if provider == "gemini":
            return self.ask_gemini(prompt, model or DEFAULT_MODELS["gemini"], **kwargs)
        if provider == "llama":
            return self.ask_llama(prompt, model or DEFAULT_MODELS["llama"], **kwargs)
        if provider == "claude":
            return self.ask_claude(prompt, model or DEFAULT_MODELS["claude"], **kwargs)

        return LLMResult(
            provider=provider,
            model=model or "",
            ok=False,
            content="",
            error=f"Unsupported provider: {provider}",
        )


# =========================================================
# 5) 测试入口
# =========================================================
if __name__ == "__main__":
    client = MultiLLMClient()

    prompt = "请用三句话解释什么是 Transformer。"

    providers = ["gpt", "deepseek", "qwen", "gemini", "llama", "claude"]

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