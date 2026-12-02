"""Prompt construction and strict validation for active UAV reconstruction."""

import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_MISSION_TEXT = (
    "尽可能补全建图区域内的 Unknown 未知区域，在有限时间内最大化语义地图覆盖率。"
)

MAX_SANDBOX_QUERIES = 2
SANDBOX_TOOLS = ("query_3d_view", "query_semantic_stats")
SANDBOX_VIEWS = ("oblique", "topdown", "slice")
SANDBOX_Z_BANDS = ("all", "ground", "facade", "roof")


def _coerce_plan_limit(value: Any, minimum: int = 1) -> int:
    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = 3
    return max(minimum, limit)


def _coerce_finite_float(value: Any) -> Optional[float]:
    """Return ``value`` as a finite float, or ``None`` when unusable."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _clean_sandbox_queries(raw_queries: Any) -> List[Dict[str, Any]]:
    """Strictly sanitize optional 3D sandbox tool queries."""
    if not isinstance(raw_queries, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    for item in raw_queries:
        if len(cleaned) >= MAX_SANDBOX_QUERIES:
            break
        if not isinstance(item, dict):
            continue

        tool = item.get("tool")
        if tool not in SANDBOX_TOOLS:
            continue

        center_x = _coerce_finite_float(item.get("center_x"))
        center_y = _coerce_finite_float(item.get("center_y"))
        if center_x is None or center_y is None:
            continue

        default_radius = 22.0 if tool == "query_3d_view" else 20.0
        radius_m = _coerce_finite_float(item.get("radius_m"))
        if radius_m is None:
            radius_m = default_radius
        radius_m = min(50.0, max(8.0, radius_m))

        query: Dict[str, Any] = {
            "tool": tool,
            "center_x": center_x,
            "center_y": center_y,
            "radius_m": radius_m,
        }
        if tool == "query_3d_view":
            view = item.get("view")
            query["view"] = view if view in SANDBOX_VIEWS else "oblique"
            z_band = item.get("z_band")
            query["z_band"] = z_band if z_band in SANDBOX_Z_BANDS else "all"
        cleaned.append(query)

    return cleaned


def _coerce_optional_text(raw: Dict[str, Any], key: str, limit: int) -> Optional[str]:
    if key not in raw:
        return None
    value = raw.get(key)
    text = "" if value is None else str(value)
    return text[:limit]


def build_recon_prompts(
    payload: Dict[str, Any],
    include_image: bool = False,
    max_plan_length: int = 3,
    allow_sandbox_query: bool = False,
    sandbox_results: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[str, str]:
    """Build the (system_prompt, user_text) pair for a recon decision.

    ``user_text`` is compact JSON.  A mission is inserted when the caller did
    not provide one, using ``DEFAULT_MISSION_TEXT``.

    When ``sandbox_results`` is a non-empty sequence it is embedded in the
    JSON as evidence and the model is told not to request further sandbox
    queries.  When ``allow_sandbox_query`` is true and no results are
    supplied, the model may instead emit up to two ``sandbox_queries``.
    With both options at their defaults the prompt is byte-for-byte identical
    to the legacy behaviour.
    """
    limit = _coerce_plan_limit(max_plan_length, minimum=1)

    if isinstance(payload, dict):
        context: Dict[str, Any] = dict(payload)
    else:
        context = {"payload": payload}

    has_sandbox_results = bool(
        isinstance(sandbox_results, (list, tuple)) and len(sandbox_results) > 0
    )
    if has_sandbox_results:
        context["sandbox_results"] = list(sandbox_results)

    mission_mode = bool(allow_sandbox_query) and not has_sandbox_results

    mission_value = context.get("mission")
    if mission_value is None or not str(mission_value).strip():
        mission_value = context.get("mission_text", DEFAULT_MISSION_TEXT)
    if mission_value is None or not str(mission_value).strip():
        mission_value = DEFAULT_MISSION_TEXT
    mission_text = str(mission_value).strip()
    context["mission"] = mission_text

    user_text = json.dumps(
        context,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    system_parts = [
        "你是无人机主动三维语义建图调度员，负责在有限时间内决定下一批 "
        "Unknown 未知区域的清扫目标与顺序，以最大化语义地图覆盖率。",
        "任务目标：{0}".format(mission_text),
        "输入是一个紧凑 JSON，主要字段如下："
        "candidates（候选区域，含 id、expected_gain、cost_m 等）、"
        "history（各区域历史访问与实际收益）、"
        "uav（UAV 当前位置/高度）、budget（剩余时间或电量预算）。",
        "决策规则：",
        "1. plan：只能从 candidates[*].id 中选择，并按建议访问顺序排列，"
        "数量必须为 1 到 {0} 个。请综合预期增益 expected_gain、飞行代价 "
        "cost_m、高度切换代价、相邻区域连贯性，以及 history 中的实际收益，"
        "优先选择高收益、低代价且空间连续的候选序列；避免在已反复清扫过的局部街区"
        "来回折返，当周边残洞收益递减时应果断规划跨区推进路线覆盖大块未扫区域。".format(limit),
        "2. skip：仅列出被树冠/墙体严重遮挡、或 history 中实测收益极低、确实不值得去的候选 ID；"
        "仅仅当前距离较远但增益可观的区域不要放入 skip；没有则填 []。",
        "3. done：仅当剩余候选收益极低或预算将尽时设为 true，否则设为 false。",
        "4. reason：给出简短中文理由，不超过 200 字符。",
    ]

    if mission_mode:
        system_parts.append(
            "提交沙盘查询时 plan 可为空数组且 done=false；不查沙盘时 plan 仍需 "
            "1 到 {0} 个候选。".format(limit)
        )

    if has_sandbox_results:
        system_parts.append(
            "已附上对应的局部三维沙盘渲染图与三维统计结果（见输入 JSON 的 "
            "sandbox_results 字段）。请结合这些证据做出最终飞行或结论决策，"
            "不要再请求新的沙盘查询。"
        )
        system_parts.append(
            "可在 JSON 中附加可选字段 mission_report（不超过 500 字符的中文任务结论，"
            "包含坐标与观测依据）与 mission_progress（简短进度说明）；"
            "任务已完成时 done=true 并给出 mission_report。"
        )
    elif mission_mode:
        system_parts.extend(
            [
                "沙盘工具（可选）：若仅凭全局俯视图信息不足（例如需要确认低空道路上有无车辆/障碍、"
                "或查看建筑立面/屋顶三维细节），可在 JSON 中增加可选字段 sandbox_queries"
                "（最多 2 条），例如：",
                '{"sandbox_queries":[{"tool":"query_3d_view","center_x":50.0,'
                '"center_y":0.0,"radius_m":22.0,"view":"oblique","z_band":"all"}],'
                '"plan":[],"skip":[],"done":false,"reason":"先查看东侧路口三维斜视图"}',
                "- query_3d_view：center_x、center_y、radius_m（8..50，默认 22）、"
                "view（oblique/topdown/slice）、z_band（all/ground/facade/roof）。",
                "- query_semantic_stats：center_x、center_y、radius_m（8..50，默认 20）。",
                "也可不查沙盘，直接输出 plan；任务已完成时输出 done=true，并可选给出 "
                "mission_report（不超过 500 字符的中文任务结论，包含坐标与观测依据）与 "
                "mission_progress（简短进度说明）。",
            ]
        )

    if include_image:
        system_parts.append(
            "附图为俯视语义图：高亮品红色区域为 Unknown 未知区域，"
            "图中标注了候选编号 H01.. 及 UAV 位置。请结合空间分布规划高效"
            "清扫顺序，优先处理相邻的 Unknown 区域，形成连续覆盖。"
        )

    if mission_mode:
        system_parts.extend(
            [
                "只输出一个严格 JSON 对象，不要输出 Markdown 代码块、注释或任何"
                "额外文字。JSON 必须且只能包含以下结构（sandbox_queries、"
                "mission_report、mission_progress 为可选字段）：",
                '{"plan":["H01"],"skip":[],"done":false,"reason":"简短中文理由",'
                '"sandbox_queries":[{"tool":"query_3d_view","center_x":50.0,'
                '"center_y":0.0,"radius_m":22.0,"view":"oblique","z_band":"all"}]}',
                '{"plan":[],"skip":[],"done":true,"reason":"任务完成",'
                '"mission_report":"中文任务结论，包含坐标与观测依据",'
                '"mission_progress":"简短进度说明"}',
            ]
        )
    elif has_sandbox_results:
        system_parts.extend(
            [
                "只输出一个严格 JSON 对象，不要输出 Markdown 代码块、注释或任何"
                "额外文字。JSON 必须且只能包含以下结构：",
                '{"plan":["H01"],"skip":[],"done":false,"reason":"简短中文理由",'
                '"mission_report":"可选中文任务结论","mission_progress":"可选进度说明"}',
            ]
        )
    else:
        system_parts.extend(
            [
                "只输出一个严格 JSON 对象，不要输出 Markdown 代码块、注释或任何"
                "额外文字。JSON 必须且只能包含以下结构：",
                '{"plan":["H01"],"skip":["H02"],"done":false,"reason":"简短中文理由"}',
            ]
        )

    return "\n".join(system_parts), user_text


def validate_recon_decision(
    raw: Any,
    valid_ids: Sequence[str],
    max_plan_length: int = 3,
    allow_sandbox_query: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Validate and sanitize a model-produced reconstruction decision.

    Returns ``(clean_decision, None)`` on success, otherwise
    ``(None, error_code)``.

    ``allow_sandbox_query`` enables the optional ``sandbox_queries`` field.
    A decision with one or more valid sandbox queries may leave ``plan``
    empty while ``done`` is false; invalid queries are dropped and remaining
    numeric/range/enum fields are clamped.  When the flag is false the field
    is ignored exactly as in the legacy behaviour.
    """
    if not isinstance(raw, dict):
        return None, "not_a_dict"

    if "done" not in raw or not isinstance(raw.get("done"), bool):
        return None, "done_missing_or_not_bool"

    raw_plan = raw.get("plan")
    if not isinstance(raw_plan, list):
        return None, "plan_not_list"

    try:
        valid_set = {item for item in valid_ids if isinstance(item, str)}
    except TypeError:
        valid_set = set()

    limit = _coerce_plan_limit(max_plan_length, minimum=0)
    plan = []
    plan_seen = set()
    if limit > 0:
        for item in raw_plan:
            if not isinstance(item, str):
                continue
            if item not in valid_set or item in plan_seen:
                continue
            plan.append(item)
            plan_seen.add(item)
            if len(plan) >= limit:
                break

    sandbox_queries = (
        _clean_sandbox_queries(raw.get("sandbox_queries"))
        if allow_sandbox_query
        else []
    )

    done = raw["done"]
    if not done and not plan and not sandbox_queries:
        return None, "empty_or_invalid_plan"

    raw_skip = raw.get("skip", [])
    if not isinstance(raw_skip, list):
        raw_skip = []
    skip = []
    skip_seen = set()
    for item in raw_skip:
        if not isinstance(item, str):
            continue
        if item not in valid_set or item in plan_seen or item in skip_seen:
            continue
        skip.append(item)
        skip_seen.add(item)

    reason_value = raw.get("reason", "")
    reason = "" if reason_value is None else str(reason_value)
    reason = reason[:200]

    decision: Dict[str, Any] = {
        "plan": plan,
        "skip": skip,
        "done": done,
        "reason": reason,
    }

    mission_report = _coerce_optional_text(raw, "mission_report", 500)
    if mission_report is not None:
        decision["mission_report"] = mission_report
    mission_progress = _coerce_optional_text(raw, "mission_progress", 200)
    if mission_progress is not None:
        decision["mission_progress"] = mission_progress

    if allow_sandbox_query:
        decision["sandbox_queries"] = sandbox_queries

    return decision, None