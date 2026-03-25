import time
from typing import Any, Dict, Optional

import requests


def _build_chat_url(base_url: str) -> str:
    """拼接 OpenAI 兼容接口地址。"""
    clean_base = base_url.rstrip("/")
    return f"{clean_base}/chat/completions"


def call_openai_compatible_model(
    base_url: str,
    api_key: str,
    model_name: str,
    user_input: str,
    temperature: float = 0.2,
    system_prompt: Optional[str] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    """
    统一调用 OpenAI 兼容模型接口，返回标准化结果。
    返回字段：
    - success: 是否调用成功
    - output: 模型输出文本
    - latency_sec: 耗时（秒）
    - total_tokens: token 数（无则返回 0）
    - error: 错误信息
    """
    url = _build_chat_url(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_input})

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
    }

    start_time = time.perf_counter()
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        latency_sec = time.perf_counter() - start_time

        # 即使非 200，也尽量读取 body 以提供更清晰错误信息
        if response.status_code != 200:
            return {
                "success": False,
                "output": "",
                "latency_sec": round(latency_sec, 4),
                "total_tokens": 0,
                "error": f"HTTP {response.status_code}: {response.text}",
            }

        data = response.json()
        output_text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        total_tokens = data.get("usage", {}).get("total_tokens", 0)

        return {
            "success": True,
            "output": output_text,
            "latency_sec": round(latency_sec, 4),
            "total_tokens": total_tokens,
            "error": "",
        }
    except requests.RequestException as req_err:
        latency_sec = time.perf_counter() - start_time
        return {
            "success": False,
            "output": "",
            "latency_sec": round(latency_sec, 4),
            "total_tokens": 0,
            "error": f"请求异常: {str(req_err)}",
        }
    except ValueError as json_err:
        latency_sec = time.perf_counter() - start_time
        return {
            "success": False,
            "output": "",
            "latency_sec": round(latency_sec, 4),
            "total_tokens": 0,
            "error": f"JSON 解析异常: {str(json_err)}",
        }
    except Exception as err:  # noqa: BLE001
        latency_sec = time.perf_counter() - start_time
        return {
            "success": False,
            "output": "",
            "latency_sec": round(latency_sec, 4),
            "total_tokens": 0,
            "error": f"未知异常: {str(err)}",
        }
