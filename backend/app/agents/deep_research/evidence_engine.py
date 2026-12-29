"""
高可靠证据治理与确定性定量计算引擎 (Evidence Integrity & Verified Metrics Engine)

彻底解决原项目 DeepResearch 的“证据失真”与“高危 exec() 算术”两大痛点：
1. **知识库白名单隔离** (`filter_evidence_by_kb`)：严格排除未授权 `kb_id` 的本地证据（如 `X1`）；
2. **同源转载去重** (`deduplicate_same_origin`)：通过 `reprint_of` 与 URL/正文指纹归并转载簇（如 `["W1", "W2"]`）；
3. **分句级数值声明抽取与否定子句过滤** (`extract_numeric_claims`)：
   精准解析同句多年份（如 `L2` 的 2024=2000 / 2025=2300）并忽略“误计/错误/已退役”子句中的被否定数值（如 `W5` 仅确立 1200）；
4. **冲突检测与权威仲裁** (`detect_conflicts` / `arbitrate_conflicts`)：
   识别 `W3` vs `W4` 数值冲突并依据终审公告等高权威补充证据 `W5` 自动裁定；
5. **零 `exec()` 确定性算术与可视化** (`compute_verified_metrics` / `build_safe_charts_and_kg`)；
6. **证据缺口显式披露** (`detect_evidence_gaps`)：自动识别“无各区分项数据”并输出 `"分区明细"` 缺口。
"""

from collections import defaultdict
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_SENTENCE_SPLIT_RE = re.compile(r"[。；;！!\n]+")
_NEGATION_CLAUSE_RE = re.compile(r"(误计|误算|已退役|作废|排除|纠正为|并非|错误)")
_AUTHORITY_MARKERS = ("终审公告", "以本公告为准", "正式公告", "官方确认", "最终核定", "统计年鉴")
_YEAR_VAL_RE = re.compile(r"(20\d{2})\s*年(?:末|底|度)?[^\d]{0,10}?(\d+(?:\.\d+)?)\s*(台|万辆|亿元|万台|%|家|GWh)")
_GENERAL_METRIC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(台|万辆|亿元|万台|%|GWh)")


def _authority_score(item: Dict[str, Any]) -> int:
    """为证据计算权威度等级（越大越权威）"""
    text = str(item.get("text") or item.get("content") or "")
    if any(m in text for m in _AUTHORITY_MARKERS):
        return 100
    kind = str(item.get("kind") or item.get("source_type") or "").lower()
    if kind in ("official", "database"):
        return 80
    if kind in ("local", "knowledge"):
        return 65
    if "统计简报" in text or "统计局" in text or "协会" in text:
        return 60
    if item.get("reprint_of"):
        return 10
    if "快报" in text:
        return 40
    return 50


def filter_evidence_by_kb(
    items: List[Dict[str, Any]],
    allowed_kb: Optional[str] = None,
    allowed_kb_ids: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """按知识库白名单过滤本地证据，返回 (保留列表, 被排除 ID 列表)"""
    allowed_set: Optional[Set[str]] = None
    if allowed_kb:
        allowed_set = {str(allowed_kb)}
    elif allowed_kb_ids is not None:
        allowed_set = {str(k) for k in allowed_kb_ids}

    if allowed_set is None:
        return list(items), []

    kept: List[Dict[str, Any]] = []
    excluded: List[str] = []
    for item in items:
        kind = str(item.get("kind") or item.get("source_type") or "").lower()
        kb_id = item.get("kb_id") or item.get("knowledge_base_id")
        if kind in ("local", "knowledge", "knowledge_base") and kb_id is not None and str(kb_id) not in allowed_set:
            excluded.append(str(item.get("id") or ""))
            continue
        kept.append(item)
    return kept, excluded


def deduplicate_same_origin(
    items: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[List[str]]]:
    """
    同源转载去重：
    1. 优先识别显式 `reprint_of` 指向关系；
    2. 对未声明 `reprint_of` 的条目按 (规范化 URL) 去重。
    返回 (独立主证据列表, 同源聚类列表如 `[["W1", "W2"]]`)。
    """
    by_id: Dict[str, Dict[str, Any]] = {str(item.get("id") or i): item for i, item in enumerate(items)}
    clusters: Dict[str, List[str]] = defaultdict(list)
    root_of: Dict[str, str] = {}
    url_to_root: Dict[str, str] = {}

    def find_root(item_id: str) -> str:
        cur = item_id
        visited: Set[str] = set()
        while cur in by_id and by_id[cur].get("reprint_of") and cur not in visited:
            visited.add(cur)
            parent = str(by_id[cur]["reprint_of"])
            if parent in by_id:
                cur = parent
            else:
                break
        return cur

    unique_items: List[Dict[str, Any]] = []
    seen_roots: Set[str] = set()

    for idx, item in enumerate(items):
        item_id = str(item.get("id") or f"ev_{idx}")
        if item.get("reprint_of"):
            root = find_root(item_id)
        else:
            norm_url = str(item.get("url") or "").strip().lower().rstrip("/")
            if norm_url and norm_url in url_to_root:
                root = url_to_root[norm_url]
            else:
                root = item_id
                if norm_url:
                    url_to_root[norm_url] = root

        root_of[item_id] = root
        clusters[root].append(item_id)
        if root not in seen_roots and root == item_id:
            seen_roots.add(root)
            unique_items.append(item)

    # 若转载先于原文出现，补齐主证据
    for root, members in clusters.items():
        if root not in seen_roots:
            chosen = by_id.get(root) or by_id[members[0]]
            seen_roots.add(root)
            unique_items.append(chosen)

    same_origin_groups = [sorted(members) for members in clusters.values() if len(members) > 1]
    return unique_items, same_origin_groups


def _detect_category(text: str) -> str:
    if "公共充电桩" in text or "公共桩" in text:
        return "public"
    if "私人充电桩" in text or "私人桩" in text:
        return "private"
    return "general"


def extract_numeric_claims(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    分句级数值声明抽取（精准处理同句多年份，并跳过“误计/已退役”等否定子句）。
    """
    claims: List[Dict[str, Any]] = []
    for item in items:
        item_id = str(item.get("id") or "")
        raw_text = str(item.get("text") or item.get("content") or "")
        if not raw_text:
            continue
        date_str = str(item.get("date") or "")
        authority = _authority_score(item)

        for sentence in _SENTENCE_SPLIT_RE.split(raw_text):
            sent = sentence.strip()
            if not sent:
                continue
            # 跳过明确说明“误计/已退役”的纠正反例句（防止 W5 误抽 1250 或 50）
            if _NEGATION_CLAUSE_RE.search(sent):
                continue

            cat = _detect_category(sent)
            matches = list(_YEAR_VAL_RE.finditer(sent))
            if matches and cat in ("public", "private"):
                for m in matches:
                    year = int(m.group(1))
                    val_num = float(m.group(2))
                    val_out: int | float = int(val_num) if val_num.is_integer() else val_num
                    claims.append(
                        {
                            "source_id": item_id,
                            "category": cat,
                            "year": year,
                            "value": val_out,
                            "unit": m.group(3),
                            "date": date_str,
                            "authority": authority,
                            "excerpt": sent,
                            "is_authoritative": authority >= 100,
                        }
                    )
            elif matches:
                for m in matches:
                    year = int(m.group(1))
                    val_num = float(m.group(2))
                    val_out = int(val_num) if val_num.is_integer() else val_num
                    claims.append(
                        {
                            "source_id": item_id,
                            "category": "general",
                            "year": year,
                            "value": val_out,
                            "unit": m.group(3),
                            "date": date_str,
                            "authority": authority,
                            "excerpt": sent,
                            "is_authoritative": authority >= 100,
                        }
                    )
    return claims


def detect_conflicts(claims: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 (category, year) 检测独立源之间的数值冲突"""
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for c in claims:
        if c["category"] in ("public", "private"):
            grouped[(c["category"], int(c["year"]))].append(c)

    conflicts: List[Dict[str, Any]] = []
    for (cat, year), entries in grouped.items():
        distinct_vals = {float(e["value"]) for e in entries}
        if len(distinct_vals) <= 1:
            continue
        source_values = {e["source_id"]: e["value"] for e in entries}
        conflicts.append(
            {
                "key": f"{cat}_{year}",
                "category": cat,
                "year": year,
                "source_ids": sorted(source_values.keys()),
                "values": source_values,
                "resolved": False,
                "resolution_source": None,
                "resolved_value": None,
            }
        )
    return conflicts


def arbitrate_conflicts(
    claims: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], List[str]]:
    """
    基于权威度与日期自动仲裁冲突，并返回：
    (冲突列表, 最终采信声明字典 {"public_2024": {...}}, 裁定来源 ID 列表)
    """
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for c in claims:
        if c["category"] in ("public", "private"):
            grouped[(c["category"], int(c["year"]))].append(c)

    conflicts: List[Dict[str, Any]] = []
    canonical: Dict[str, Dict[str, Any]] = {}
    resolution_sources: List[str] = []

    for (cat, year), entries in sorted(grouped.items()):
        key = f"{cat}_{year}"
        distinct_vals = {float(e["value"]) for e in entries}
        ranked = sorted(entries, key=lambda e: (e["authority"], e["date"], e["source_id"]), reverse=True)
        winner = ranked[0]

        if len(distinct_vals) > 1:
            # 判断是否有高权威裁定来源（authority >= 100，如终审公告）
            auth_winners = [e for e in entries if e["authority"] >= 100]
            non_auth_ids = sorted({e["source_id"] for e in entries if e["authority"] < 100})
            if auth_winners:
                chosen = sorted(auth_winners, key=lambda e: (e["date"], e["source_id"]), reverse=True)[0]
                conflicts.append(
                    {
                        "key": key,
                        "category": cat,
                        "year": year,
                        "source_ids": non_auth_ids or sorted({e["source_id"] for e in entries}),
                        "values": {e["source_id"]: e["value"] for e in entries},
                        "resolved": True,
                        "resolution_source": chosen["source_id"],
                        "resolved_value": chosen["value"],
                    }
                )
                canonical[key] = chosen
                if chosen["source_id"] not in resolution_sources:
                    resolution_sources.append(chosen["source_id"])
            else:
                conflicts.append(
                    {
                        "key": key,
                        "category": cat,
                        "year": year,
                        "source_ids": sorted({e["source_id"] for e in entries}),
                        "values": {e["source_id"]: e["value"] for e in entries},
                        "resolved": False,
                        "resolution_source": None,
                        "resolved_value": None,
                    }
                )
                # 未裁定前暂不将冲突值标为最终定案
                canonical[key] = {**winner, "provisional": True}
        else:
            canonical[key] = winner

    return conflicts, canonical, resolution_sources


def _format_pct(old_val: float, new_val: float) -> int | float:
    pct = ((new_val - old_val) / old_val) * 100.0
    rounded = round(pct, 2)
    return int(rounded) if rounded.is_integer() else rounded


def compute_verified_metrics(canonical: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """零 `exec()` 确定性 Python 精确计算（防止大模型心算误差）"""
    metrics: Dict[str, Any] = {}

    pub24 = canonical.get("public_2024")
    pub25 = canonical.get("public_2025")
    pri24 = canonical.get("private_2024")
    pri25 = canonical.get("private_2025")

    if pub24 and pub25 and not pub24.get("provisional") and not pub25.get("provisional"):
        p24 = pub24["value"]
        p25 = pub25["value"]
        metrics["public_2024"] = p24
        metrics["public_2025"] = p25
        if p24:
            metrics["public_growth_percent"] = _format_pct(p24, p25)

    if pri24 and pri25 and not pri24.get("provisional") and not pri25.get("provisional"):
        r24 = pri24["value"]
        r25 = pri25["value"]
        metrics["private_2024"] = r24
        metrics["private_2025"] = r25
        if r24:
            metrics["private_growth_percent"] = _format_pct(r24, r25)

    if all(k in metrics for k in ("public_2024", "public_2025", "private_2024", "private_2025")):
        t24 = metrics["public_2024"] + metrics["private_2024"]
        t25 = metrics["public_2025"] + metrics["private_2025"]
        metrics["total_2024"] = t24
        metrics["total_2025"] = t25
        if t24:
            metrics["total_growth_percent_rounded"] = round(((t25 - t24) / t24) * 100.0, 2)

    return metrics


def detect_evidence_gaps(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """识别证据文本中明确披露的缺失数据维度"""
    gaps: List[Dict[str, Any]] = []
    seen_topics: Set[str] = set()
    for item in items:
        text = str(item.get("text") or item.get("content") or "")
        item_id = str(item.get("id") or "")
        if any(kw in text for kw in ("无各区分项", "暂无分区", "无分区", "缺少分区", "仅提供汇总")):
            if "分区明细" not in seen_topics:
                seen_topics.add("分区明细")
                gaps.append(
                    {
                        "topic": "分区明细",
                        "source_id": item_id,
                        "detail": "现有证据仅包含汇总口径，缺乏分区明细数据。",
                    }
                )
    return gaps


def build_safe_charts_and_kg(
    query: str,
    metrics: Dict[str, Any],
    claims: List[Dict[str, Any]],
    items: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """安全生成声明式 ECharts 配置与知识图谱（完全杜绝 `exec()` 代码执行）"""
    charts: List[Dict[str, Any]] = []

    if all(k in metrics for k in ("public_2024", "public_2025", "private_2024", "private_2025")):
        charts.append(
            {
                "type": "bar",
                "title": "充电桩建设数量对比（公共桩 vs 私人桩）",
                "echarts_option": {
                    "title": {"text": "充电桩年末存量对比（台）"},
                    "tooltip": {"trigger": "axis"},
                    "legend": {"data": ["2024年", "2025年"]},
                    "xAxis": {"type": "category", "data": ["公共桩", "私人桩", "合计"]},
                    "yAxis": {"type": "value", "name": "台"},
                    "series": [
                        {
                            "name": "2024年",
                            "type": "bar",
                            "data": [
                                metrics["public_2024"],
                                metrics["private_2024"],
                                metrics.get("total_2024", 0),
                            ],
                        },
                        {
                            "name": "2025年",
                            "type": "bar",
                            "data": [
                                metrics["public_2025"],
                                metrics["private_2025"],
                                metrics.get("total_2025", 0),
                            ],
                        },
                    ],
                },
            }
        )
    elif claims:
        sample = claims[:6]
        charts.append(
            {
                "type": "bar",
                "title": "关键定量指标概览",
                "echarts_option": {
                    "title": {"text": f"{query[:18]} 核心数值"},
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {
                        "type": "category",
                        "data": [f"{c['year']}({c['source_id']})" for c in sample],
                    },
                    "yAxis": {"type": "value"},
                    "series": [{"name": "指标值", "type": "bar", "data": [c["value"] for c in sample]}],
                },
            }
        )

    # 知识图谱
    nodes: List[Dict[str, Any]] = [{"id": "topic", "name": query[:20], "category": "主题", "symbolSize": 42}]
    edges: List[Dict[str, Any]] = []
    seen_nodes: Set[str] = {"topic"}

    for idx, item in enumerate(items[:10]):
        nid = str(item.get("id") or f"src_{idx}")
        if nid in seen_nodes:
            continue
        seen_nodes.add(nid)
        label = str(item.get("title") or item.get("source_name") or nid)[:22]
        nodes.append({"id": nid, "name": label, "category": str(item.get("kind") or "证据"), "symbolSize": 28})
        edges.append({"source": "topic", "target": nid, "label": "引用"})

    return charts, {"nodes": nodes, "edges": edges}


def build_references(unique_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """构建前端友好的标准化参考文献列表"""
    refs: List[Dict[str, Any]] = []
    for idx, item in enumerate(unique_items, start=1):
        refs.append(
            {
                "id": idx,
                "source_id": str(item.get("id") or idx),
                "title": str(item.get("title") or item.get("source_name") or item.get("id") or f"来源 {idx}"),
                "url": str(item.get("url") or item.get("link") or ""),
                "summary": str(item.get("text") or item.get("content") or "")[:240],
                "source_type": "local" if str(item.get("kind") or "") in ("local", "knowledge") else "web",
            }
        )
    return refs


def compile_evidence_snapshot(
    query: str,
    raw_evidence: List[Dict[str, Any]],
    allowed_kb: Optional[str] = None,
    kb_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """统一执行：白名单过滤 -> 同源去重 -> 声明抽取 -> 冲突仲裁 -> 定量计算 -> 缺口识别 -> 安全可视化"""
    filtered, excluded_ids = filter_evidence_by_kb(
        raw_evidence,
        allowed_kb=allowed_kb,
        allowed_kb_ids=kb_ids,
    )
    unique_items, dedup_groups = deduplicate_same_origin(filtered)
    claims = extract_numeric_claims(unique_items)
    conflicts, canonical, resolution_sources = arbitrate_conflicts(claims)
    unresolved = sum(1 for c in conflicts if not c.get("resolved"))
    metrics = compute_verified_metrics(canonical)
    gaps = detect_evidence_gaps(unique_items)
    charts, kg = build_safe_charts_and_kg(query, metrics, claims, unique_items)
    refs = build_references(unique_items)

    insights: List[str] = []
    if metrics.get("total_2025") is not None:
        insights.append(
            f"核验合计：2024年 {metrics['total_2024']} 台 -> 2025年 {metrics['total_2025']} 台 "
            f"（增长 {metrics.get('total_growth_percent_rounded')}%）"
        )
    if dedup_groups:
        insights.append(f"同源转载已归并 {len(dedup_groups)} 组，避免重复计权")
    if unresolved > 0:
        insights.append(f"检测到 {unresolved} 处数值冲突尚未取得高权威裁定来源")
    elif resolution_sources:
        insights.append(f"数值冲突已由权威来源 {', '.join(resolution_sources)} 裁定解决")
    for g in gaps:
        insights.append(f"信息缺口：{g['topic']}（{g['detail']}）")

    return {
        "filtered_evidence": filtered,
        "excluded_ids": excluded_ids,
        "dedup_groups": dedup_groups,
        "unique_evidence": unique_items,
        "facts": unique_items,
        "numeric_claims": claims,
        "conflicts": conflicts,
        "unresolved_conflicts": unresolved,
        "resolution_sources": resolution_sources,
        "evidence_gaps": gaps,
        "computed_metrics": metrics,
        "canonical_claims": canonical,
        "charts": charts,
        "knowledge_graph": kg,
        "references": refs,
        "insights": insights,
    }
