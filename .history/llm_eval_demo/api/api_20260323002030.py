import os
from openai import OpenAI


# config.py
OPENAI_KEY = "sk-xxxx"
DEEPSEEK_KEY = "sk-xxxx"
QWEN_KEY = "sk-xxxx"
GEMINI_KEY = "AIzaSyxxxx"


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