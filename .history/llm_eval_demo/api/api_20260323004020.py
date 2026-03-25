import os
from openai import OpenAI
from google import genai

# API KEY
OPENAI_KEY = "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"
DEEPSEEK_KEY = "sk-931bc456f9584a06ac979a49c9e473b4"
QWEN_KEY = "sk-4182d12a465c42ef99dcde702d8a743a"
GEMINI_KEY = "AIzaSyAf_MXHOBVwBbo47n7LlsvwSWAo8UzDawo"
TOGETHER_KEY = "tgp_v1_ehYZtxXGMTJ8kjd9mrjxXrQcpl_7muZYtEfxcZGax4c"


# # ---------------- GPT ----------------
# gpt_client = OpenAI(api_key=OPENAI_KEY)
# resp = gpt_client.chat.completions.create(
#     model="gpt-4.1-mini",
#     messages=[
#         {"role": "system", "content": "你是一个有帮助的助手。"},
#         {"role": "user", "content": "请简要介绍你自己。"}
#     ],
# )
# print("GPT:")
# print(gpt_resp.choices[0].message.content)


# # ---------------- DeepSeek ----------------
# deepseek_client = OpenAI(
#     api_key=DEEPSEEK_KEY,
#     base_url="https://api.deepseek.com"
# )

# deepseek_resp = deepseek_client.chat.completions.create(
#     model="deepseek-chat",
#     messages=[
#         {"role": "system", "content": "你是一个有帮助的助手"},
#         {"role": "user", "content": "请简要介绍你自己"}
#     ]
# )

# print("\nDeepSeek:")
# print(deepseek_resp.choices[0].message.content)


# # ---------------- Qwen ----------------
# qwen_client = OpenAI(
#     api_key=QWEN_KEY,
#     base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
# )

# qwen_resp = qwen_client.chat.completions.create(
#     model="qwen-plus",
#     messages=[
#         {"role": "system", "content": "你是一个有帮助的助手"},
#         {"role": "user", "content": "请简要介绍你自己"}
#     ]
# )

# print("\nQwen:")
# print(qwen_resp.choices[0].message.content)

# ---------------- Gemini ----------------
gemini_client = genai.Client(api_key=GEMINI_KEY)

gemini_resp = gemini_client.models.generate_content(
    model="gemini-2.5-flash",
    contents="请简要介绍你自己"
)

print("\nGemini:")
print(gemini_resp.text)



llama_client = OpenAI(
    api_key=TOGETHER_KEY,
    base_url="https://api.together.xyz/v1"
)

resp = llama_client.chat.completions.create(
    model="meta-llama/Llama-3.1-8B-Instruct-Turbo",
    messages=[
        {"role": "user", "content": "请介绍一下自己"}
    ],
)

print(resp.choices[0].message.content)