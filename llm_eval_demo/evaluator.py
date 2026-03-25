import json
from typing import Any, Dict, List, Tuple


def _normalize_text(text: str) -> str:
    """做基础文本标准化，减少大小写和空白带来的误差。"""
    return (text or "").strip().lower()


def score_qa(output_text: str, reference: Any) -> Tuple[float, str]:
    """
    QA 任务评分：
    - 参考答案出现在输出中 => 1.0
    - 否则 => 0.0
    """
    pred = _normalize_text(output_text)
    ref = _normalize_text(str(reference))
    if not ref:
        return 0.0, "参考答案为空，无法评分"
    if ref in pred:
        return 1.0, "命中参考答案"
    return 0.0, "未命中参考答案"


def score_summary(output_text: str, reference: Any) -> Tuple[float, str]:
    """
    summary 任务评分（关键词命中）：
    - reference 建议为关键词列表
    - 得分 = 命中关键词数 / 关键词总数
    """
    pred = _normalize_text(output_text)

    # 兼容多种 reference 形式：list、逗号分隔字符串、普通字符串
    keywords: List[str]
    if isinstance(reference, list):
        keywords = [_normalize_text(str(item)) for item in reference if str(item).strip()]
    elif isinstance(reference, str):
        if "," in reference or "，" in reference:
            ref_str = reference.replace("，", ",")
            keywords = [_normalize_text(item) for item in ref_str.split(",") if item.strip()]
        else:
            keywords = [_normalize_text(reference)] if reference.strip() else []
    else:
        keywords = [_normalize_text(str(reference))] if str(reference).strip() else []

    if not keywords:
        return 0.0, "关键词为空，无法评分"

    hit_keywords = [kw for kw in keywords if kw and kw in pred]
    score = len(hit_keywords) / len(keywords)
    reason = f"命中关键词 {len(hit_keywords)}/{len(keywords)}: {hit_keywords}"
    return round(score, 4), reason


def score_json(output_text: str, reference: Any) -> Tuple[float, str]:
    """
    json 任务评分：
    - 尝试解析输出 JSON
    - 仅检查 reference 中字段是否存在且值匹配
    - 得分 = 匹配字段数 / 参考字段总数
    """
    if not isinstance(reference, dict):
        return 0.0, "reference 不是 JSON 对象，无法评分"

    try:
        parsed = json.loads(output_text)
    except json.JSONDecodeError as err:
        return 0.0, f"输出 JSON 解析失败: {str(err)}"

    if not isinstance(parsed, dict):
        return 0.0, "输出不是 JSON 对象"

    total_fields = len(reference)
    if total_fields == 0:
        return 0.0, "参考字段为空，无法评分"

    matched = 0
    mismatched_fields = []
    for key, ref_val in reference.items():
        if key in parsed and parsed[key] == ref_val:
            matched += 1
        else:
            mismatched_fields.append(key)

    score = matched / total_fields
    if score == 1.0:
        return 1.0, "JSON 字段全部匹配"
    return round(score, 4), f"匹配字段 {matched}/{total_fields}，未匹配字段: {mismatched_fields}"


def evaluate_output(task_type: str, output_text: str, reference: Any) -> Dict[str, Any]:
    """根据任务类型路由到对应评分逻辑。"""
    task = (task_type or "").strip().lower()
    if task == "qa":
        score, reason = score_qa(output_text, reference)
    elif task == "summary":
        score, reason = score_summary(output_text, reference)
    elif task == "json":
        score, reason = score_json(output_text, reference)
    else:
        score, reason = 0.0, f"不支持的任务类型: {task_type}"

    return {
        "score": score,
        "reason": reason,
    }
