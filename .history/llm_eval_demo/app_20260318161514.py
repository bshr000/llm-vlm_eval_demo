import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from evaluator import evaluate_output
from model_api import call_openai_compatible_model


st.set_page_config(
    page_title="轻量级大模型应用评测 Demo",
    page_icon="📊",
    layout="wide",
)


SUPPORTED_TASK_TYPES = {"qa", "summary", "json"}
QUESTIONS_PATH = Path("questions.json")
RESULTS_PATH = Path("results.csv")


def load_questions(file_path: Path) -> List[Dict[str, Any]]:
    """读取并校验本地问题数据集。"""
    if not file_path.exists():
        raise FileNotFoundError(f"未找到数据集文件: {file_path}")

    with file_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if not isinstance(questions, list):
        raise ValueError("questions.json 顶层必须是列表")

    checked_questions: List[Dict[str, Any]] = []
    for idx, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx + 1} 条样本不是对象")

        required_fields = ["id", "task_type", "input", "reference"]
        missing = [field for field in required_fields if field not in item]
        if missing:
            raise ValueError(f"样本 {item} 缺少字段: {missing}")

        task_type = str(item["task_type"]).strip().lower()
        if task_type not in SUPPORTED_TASK_TYPES:
            raise ValueError(f"样本 id={item['id']} 的 task_type 不支持: {task_type}")

        checked_questions.append(
            {
                "id": item["id"],
                # scenario 为可选字段：兼容旧数据集，没有时给默认值
                "scenario": str(item.get("scenario", "未分场景")),
                "task_type": task_type,
                "input": str(item["input"]),
                "reference": item["reference"],
            }
        )

    return checked_questions


def build_prompt(prompt_template: str, sample_input: str) -> str:
    """
    将样本输入填入 Prompt 模板。
    低成本优化 1：可在页面直接调 Prompt，提升演示观感。
    """
    template = prompt_template.strip()
    if "{input}" not in template:
        # 容错：如果用户忘记写占位符，则自动拼接
        template = f"{template}\n\n用户输入：{{input}}"
    return template.replace("{input}", sample_input)


def evaluate_dataset(
    questions: List[Dict[str, Any]],
    base_url: str,
    api_key: str,
    temperature: float,
    eval_mode: str,
    candidate_configs: List[Dict[str, str]],
    max_workers: int = 1,
) -> pd.DataFrame:
    """批量评测候选对象（模型或Prompt变体）并返回结果表。"""
    all_rows: List[Dict[str, Any]] = []
    total_calls = len(questions) * len(candidate_configs)
    progress_bar = st.progress(0, text="正在评测...")
    current = 0

    # 统一单次评测任务：兼容单平台与多平台
    def _run_one(sample: Dict[str, Any], candidate: Dict[str, str]) -> Dict[str, Any]:
        model_name = candidate["model_name"]
        prompt_variant = candidate.get("prompt_variant", "")
        candidate_name = candidate.get("candidate_name", model_name)
        prompt_template = candidate["prompt_template"]
        candidate_base_url = candidate.get("base_url", base_url)
        candidate_api_key = candidate.get("api_key", api_key)
        platform_name = candidate.get("platform_name", "")

        user_prompt = build_prompt(prompt_template, sample["input"])
        api_result = call_openai_compatible_model(
            base_url=candidate_base_url,
            api_key=candidate_api_key,
            model_name=model_name,
            user_input=user_prompt,
            temperature=temperature,
        )

        if api_result["success"]:
            eval_result = evaluate_output(
                task_type=sample["task_type"],
                output_text=api_result["output"],
                reference=sample["reference"],
            )
            score = eval_result["score"]
            reason = eval_result["reason"]
        else:
            score = 0.0
            reason = "调用失败，无法评分"

        return {
            "sample_id": sample["id"],
            "scenario": sample.get("scenario", "未分场景"),
            "task_type": sample["task_type"],
            "eval_mode": eval_mode,
            "platform_name": platform_name,
            "prompt_variant": prompt_variant,
            "candidate_name": candidate_name,
            "model_name": model_name,
            "input": sample["input"],
            "reference": json.dumps(sample["reference"], ensure_ascii=False),
            "output": api_result["output"],
            "success": api_result["success"],
            "score": score,
            "score_reason": reason,
            "latency_sec": api_result["latency_sec"],
            "total_tokens": api_result["total_tokens"],
            "error": api_result["error"],
        }

    task_items = [
        (sample, candidate)
        for candidate in candidate_configs
        for sample in questions
    ]

    if max_workers <= 1:
        for sample, candidate in task_items:
            all_rows.append(_run_one(sample, candidate))
            current += 1
            progress_bar.progress(current / total_calls, text=f"评测进度: {current}/{total_calls}")
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_run_one, sample, candidate)
                for sample, candidate in task_items
            ]
            for future in as_completed(futures):
                all_rows.append(future.result())
                current += 1
                progress_bar.progress(current / total_calls, text=f"评测进度: {current}/{total_calls}")

    progress_bar.empty()
    return pd.DataFrame(all_rows)


def render_overview(df: pd.DataFrame) -> None:
    """渲染结果概览页。"""
    st.subheader("整体统计")

    if df.empty:
        st.info("暂无结果，请先执行评测。")
        return

    compare_col = "candidate_name" if "candidate_name" in df.columns else "model_name"
    summary = (
        df.groupby(compare_col, as_index=False)
        .agg(
            sample_count=("sample_id", "count"),
            avg_score=("score", "mean"),
            avg_latency_sec=("latency_sec", "mean"),
            json_full_score_rate=(
                "score",
                lambda s: (
                    ((df.loc[s.index, "task_type"] == "json") & (s == 1.0)).sum()
                    / max((df.loc[s.index, "task_type"] == "json").sum(), 1)
                ),
            ),
        )
        .round(4)
    )
    summary = summary.rename(columns={compare_col: "candidate_name"})

    st.dataframe(summary, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**候选对象平均得分对比**")
        chart_score = summary.set_index("candidate_name")[["avg_score"]]
        st.bar_chart(chart_score)
    with c2:
        st.markdown("**候选对象平均延迟对比（秒）**")
        chart_latency = summary.set_index("candidate_name")[["avg_latency_sec"]]
        st.bar_chart(chart_latency)

    if "scenario" in df.columns:
        st.markdown("**按场景的平均分对比表**")
        scenario_score_table = (
            df.groupby(["scenario", compare_col], as_index=False)["score"]
            .mean()
            .round(4)
            .pivot(index="scenario", columns=compare_col, values="score")
            .reset_index()
        )
        st.dataframe(scenario_score_table, use_container_width=True)


def render_benchmark(df: pd.DataFrame) -> None:
    """渲染轻量基准榜单页。"""
    st.subheader("轻量基准榜单")
    if df.empty:
        st.info("暂无结果。")
        return

    compare_col = "candidate_name" if "candidate_name" in df.columns else "model_name"
    leaderboard = (
        df.groupby(compare_col, as_index=False)
        .agg(
            sample_count=("sample_id", "count"),
            avg_score=("score", "mean"),
            avg_latency_sec=("latency_sec", "mean"),
            success_rate=("success", "mean"),
            avg_tokens=("total_tokens", "mean"),
        )
        .round(4)
        .sort_values(by=["avg_score", "success_rate", "avg_latency_sec"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    leaderboard.insert(0, "rank", leaderboard.index + 1)
    leaderboard = leaderboard.rename(columns={compare_col: "candidate_name"})
    st.dataframe(leaderboard, use_container_width=True)

    if "scenario" in df.columns:
        st.markdown("**分场景榜单（按平均得分）**")
        scenario_board = (
            df.groupby(["scenario", compare_col], as_index=False)["score"]
            .mean()
            .round(4)
            .sort_values(["scenario", "score"], ascending=[True, False])
        )
        scenario_board = scenario_board.rename(columns={compare_col: "candidate_name", "score": "avg_score"})
        st.dataframe(scenario_board, use_container_width=True, height=360)


def render_detail(df: pd.DataFrame) -> None:
    """渲染模型明细页。"""
    st.subheader("模型明细")
    if df.empty:
        st.info("暂无结果。")
        return

    # 低成本优化 2：按任务类型筛选，方便面试时快速展示某类能力
    selected_tasks = st.multiselect(
        "按任务类型筛选",
        options=sorted(df["task_type"].unique().tolist()),
        default=sorted(df["task_type"].unique().tolist()),
    )

    if "scenario" in df.columns:
        selected_scenarios = st.multiselect(
            "按场景筛选",
            options=sorted(df["scenario"].unique().tolist()),
            default=sorted(df["scenario"].unique().tolist()),
        )
    else:
        selected_scenarios = []

    filtered = df.copy()
    if selected_tasks:
        filtered = filtered[filtered["task_type"].isin(selected_tasks)]
    else:
        filtered = filtered.iloc[0:0]

    if "scenario" in df.columns:
        if selected_scenarios:
            filtered = filtered[filtered["scenario"].isin(selected_scenarios)]
        else:
            filtered = filtered.iloc[0:0]

    st.dataframe(filtered, use_container_width=True, height=420)


def render_badcases(df: pd.DataFrame) -> None:
    """渲染失败案例页。"""
    st.subheader("失败案例（score < 1）")
    if df.empty:
        st.info("暂无结果。")
        return

    badcases = df[df["score"] < 1].copy()
    if badcases.empty:
        st.success("当前结果中没有失败案例。")
        return

    if "scenario" in badcases.columns:
        selected_scenarios = st.multiselect(
            "失败案例按场景筛选",
            options=sorted(badcases["scenario"].unique().tolist()),
            default=sorted(badcases["scenario"].unique().tolist()),
            key="badcase_scenario_filter",
        )
        if selected_scenarios:
            badcases = badcases[badcases["scenario"].isin(selected_scenarios)]
        else:
            badcases = badcases.iloc[0:0]

    st.dataframe(badcases, use_container_width=True, height=420)

    # 附加小能力：可导出 badcase，便于复盘
    csv_data = badcases.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="导出 badcase.csv",
        data=csv_data,
        file_name="badcase.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("轻量级大模型应用评测 Demo")
    st.caption("面向 2~3 天可完成的学生简历项目：多模型对比 + 自动评分 + 可视化")

    st.sidebar.header("模型配置")
    # Prompt 对比模式使用全局模型配置；候选对比模式下每个候选独立配置
    base_url = st.sidebar.text_input("Base URL（Prompt 对比模式）", value="https://api.openai.com/v1")
    api_key = st.sidebar.text_input("API Key（Prompt 对比模式）", type="password")
    temperature = st.sidebar.slider("temperature", min_value=0.0, max_value=1.0, value=0.2, step=0.1)

    st.sidebar.markdown("---")
    st.sidebar.subheader("评测模式")
    eval_mode_label = st.sidebar.radio(
        "选择评测模式",
        options=["候选对比", "Prompt 对比"],
        index=0,
    )
    eval_mode = "candidate_ab" if eval_mode_label == "候选对比" else "prompt_ab"

    st.sidebar.markdown("---")
    st.sidebar.subheader("Prompt 模板")
    default_prompt = (
        "你是一个严谨的助手，请根据用户输入完成任务。\n"
        "如果任务要求 JSON，请只输出 JSON，不要输出额外解释。\n"
        "用户输入：{input}"
    )

    candidate_configs: List[Dict[str, str]] = []
    if eval_mode == "candidate_ab":
        # 候选对比模式：统一替代“模型对比 + 多平台并行”
        candidate_count = st.sidebar.slider("候选数量", min_value=2, max_value=6, value=2, step=1)
        max_workers = st.sidebar.slider("并行线程数", min_value=1, max_value=16, value=4, step=1)
        st.sidebar.caption("每个候选都可独立配置 base_url / api_key / model / prompt。")

        for i in range(1, candidate_count + 1):
            with st.sidebar.expander(f"候选 {i} 配置", expanded=(i <= 2)):
                platform_name = st.text_input(
                    "平台名称",
                    value=f"platform_{i}",
                    key=f"candidate_platform_{i}",
                ).strip()
                candidate_name = st.text_input(
                    "候选名称",
                    value=f"candidate_{i}",
                    key=f"candidate_name_{i}",
                ).strip()
                candidate_base_url = st.text_input(
                    "Base URL",
                    value="https://api.openai.com/v1",
                    key=f"candidate_base_url_{i}",
                ).strip()
                candidate_api_key = st.text_input(
                    "API Key",
                    type="password",
                    key=f"candidate_api_key_{i}",
                ).strip()
                model_name = st.text_input(
                    "模型名",
                    value="gpt-4o-mini" if i == 1 else "gpt-4.1-mini",
                    key=f"candidate_model_{i}",
                ).strip()
                prompt_template = st.text_area(
                    "Prompt 模板（可使用 {input}）",
                    value=default_prompt,
                    height=120,
                    key=f"candidate_prompt_{i}",
                )

            candidate_configs.append(
                {
                    "platform_name": platform_name or f"platform_{i}",
                    "candidate_name": candidate_name or f"candidate_{i}",
                    "base_url": candidate_base_url,
                    "api_key": candidate_api_key,
                    "model_name": model_name,
                    "prompt_variant": "",
                    "prompt_template": prompt_template,
                }
            )
    else:
        eval_model_name = st.sidebar.text_input("评测模型名称", value="gpt-4o-mini")
        prompt_a = st.sidebar.text_area(
            "Prompt A（可使用 {input}）",
            value=default_prompt,
            height=120,
        )
        prompt_b = st.sidebar.text_area(
            "Prompt B（可使用 {input}）",
            value=(
                "你是一个严格遵循格式的助手。\n"
                "请准确执行用户任务，避免冗余内容。\n"
                "若任务要求 JSON，仅返回 JSON。\n"
                "用户输入：{input}"
            ),
            height=120,
        )
        candidate_configs = [
            {
                "model_name": eval_model_name,
                "prompt_variant": "A",
                "candidate_name": f"{eval_model_name}-PromptA",
                "prompt_template": prompt_a,
            },
            {
                "model_name": eval_model_name,
                "prompt_variant": "B",
                "candidate_name": f"{eval_model_name}-PromptB",
                "prompt_template": prompt_b,
            },
        ]
        max_workers = 1

    if eval_mode != "candidate_ab":
        max_workers = 1

    st.sidebar.markdown("---")
    st.sidebar.caption("数据文件默认读取当前目录下的 questions.json")

    if "result_df" not in st.session_state:
        st.session_state["result_df"] = pd.DataFrame()

    col_run, col_save = st.columns([1, 1])
    with col_run:
        if st.button("开始评测", type="primary", use_container_width=True):
            if eval_mode == "prompt_ab" and not api_key.strip():
                st.error("请先填写 API Key。")
            elif not candidate_configs:
                st.error("请先完成候选配置。")
            elif eval_mode == "candidate_ab":
                missing_idx = []
                for idx, cfg in enumerate(candidate_configs, start=1):
                    if not cfg.get("base_url", "").strip() or not cfg.get("api_key", "").strip() or not cfg.get("model_name", "").strip():
                        missing_idx.append(idx)
                if missing_idx:
                    st.error(f"候选配置不完整，请检查候选: {missing_idx}")
                    return
            else:
                try:
                    questions = load_questions(QUESTIONS_PATH)
                except Exception as err:  # noqa: BLE001
                    st.error(f"读取 questions.json 失败: {str(err)}")
                else:
                    with st.spinner("正在调用模型并评分，请稍候..."):
                        result_df = evaluate_dataset(
                            questions=questions,
                            base_url=base_url,
                            api_key=api_key,
                            temperature=temperature,
                            eval_mode=eval_mode,
                            candidate_configs=candidate_configs,
                            max_workers=max_workers,
                        )
                        st.session_state["result_df"] = result_df
                        st.success("评测完成。")

    with col_save:
        if st.button("保存结果到 results.csv", use_container_width=True):
            df = st.session_state["result_df"]
            if df.empty:
                st.warning("当前没有可保存的结果。")
            else:
                df.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
                st.success(f"已保存到 {RESULTS_PATH}")

    tab1, tab2, tab3, tab4 = st.tabs(["结果概览", "模型明细", "失败案例", "基准榜单"])
    with tab1:
        render_overview(st.session_state["result_df"])
    with tab2:
        render_detail(st.session_state["result_df"])
    with tab3:
        render_badcases(st.session_state["result_df"])
    with tab4:
        render_benchmark(st.session_state["result_df"])


if __name__ == "__main__":
    main()
