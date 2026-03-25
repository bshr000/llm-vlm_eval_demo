import os
from openai import OpenAI


# config.py
OPENAI_KEY = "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"
DEEPSEEK_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

resp = client.chat.completions.create(
    model="gpt-4.1-mini",
    messages=[
        {"role": "system", "content": "你是一个有帮助的助手。"},
        {"role": "user", "content": "请简要介绍你自己。"}
    ],
    temperature=0.7,
)

print(resp.choices[0].message.content)