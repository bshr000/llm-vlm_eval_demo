# 轻量级大模型应用评测 Demo

核心目标：可展示“多模型对比评测”能力的小项目。

---

## 1. 项目简介

本项目基于 Streamlit 实现单页面评测应用，可对比两个大模型在多类任务上的表现，并输出自动评分结果与失败案例分析。  

---

## 3. 技术栈

- Python
- Streamlit
- Pandas
- OpenAI 兼容接口（HTTP 调用）
- 本地文件存储（JSON / CSV）

---
## 5. 运行方法

```bash
streamlit run app.py
```

启动后在浏览器中：
1. 在左侧输入 Base URL、API Key、模型名称
2. 点击“开始评测”
3. 查看概览、明细和失败案例
4. 点击“保存结果到 results.csv”

---

## 6. 数据格式说明（questions.json）

每条样本结构：

```json
{
  "id": 1,
  "task_type": "qa",
  "input": "问题或任务输入",
  "reference": "参考答案或参考结构"
}
```

字段说明：
- `id`：样本唯一标识
- `task_type`：任务类型，仅支持 `qa` / `summary` / `json`
- `input`：给模型的原始输入
- `reference`：
  - `qa`：字符串答案
  - `summary`：关键词列表（推荐）
  - `json`：目标 JSON 对象

---

## 7. 输出结果说明（results.csv）

评测结果包含以下字段：

- `sample_id`：样本 ID
- `scenario`：场景标签（可选）
- `task_type`：任务类型
- `eval_mode`：评测模式（`candidate_ab` / `prompt_ab`）
- `platform_name`：平台标识（多平台模式）
- `prompt_variant`：Prompt 变体（`A` / `B` / 空）
- `candidate_name`：统一比较对象名称
- `model_name`：模型名称
- `input`：输入文本
- `reference`：参考答案（JSON 字符串）
- `output`：模型输出
- `success`：调用是否成功
- `score`：自动评分（0~1）
- `score_reason`：评分原因
- `latency_sec`：响应时间（秒）
- `total_tokens`：token 数
- `error`：错误信息

---

## 9. 运行步骤说明

1. 进入项目目录：`cd llm_eval_demo`  
2. 创建虚拟环境：`python -m venv .venv`  
3. 激活环境并安装依赖：`pip install -r requirements.txt`  
4. 启动应用：`streamlit run app.py`  
5. 在页面左侧选择评测模式，并填写候选或 Prompt 对比配置（含 `temperature`）  
6. 点击 **开始评测**，查看四个 Tab：`结果概览`、`模型明细`、`失败案例`、`基准榜单`  
7. 点击 **保存结果到 results.csv** 导出全量结果  

