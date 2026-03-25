import os
from openai import OpenAI
from google import genai

# API KEY
OPENAI_KEY = ""
DEEPSEEK_KEY = ""
QWEN_KEY = ""
GEMINI_KEY = ""
TOGETHER_KEY = ""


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
    model="meta-llama/Llama-3.2-3B",
    messages=[
        {"role": "user", "content": "请介绍一下自己"}
    ],
)

print(resp.choices[0].message.content)