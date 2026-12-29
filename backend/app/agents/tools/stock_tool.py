"""
股票行情与上市公司快照查询工具

重构亮点：
1. 联动 `COMPANY_STOCK_MAP`（含智慧交通 + 主流 A 股），支持中文简称（如"比亚迪"、"茅台"）
   与多种代码格式（`"002594.SZ"` / `"600519"` / `"sh600519"`）自动标准化；
2. 集成 Redis 短期行情缓存（`rebuild:stock:{gid}`）；
3. 当未配置 `JUHE_STOCK_API_KEY` 或外部行情接口不可达时，自动平滑降级查询本地 `company_data` 表
   最新财报与市值快照，并清晰标注来源 `source="local_company_data"`。
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.agents.tools.base import BaseTool, ToolContext, ToolResult
from app.core.config import Settings, get_settings
from app.infra.redis_client import RedisCache, get_redis_cache
from app.models.industry_data import CompanyData

logger = logging.getLogger("app.agents.tools.stock")

# 公司简称/全称 -> A股代码（港美股/未上市标记 None 以便给出清晰提示）
COMPANY_STOCK_MAP: Dict[str, Optional[str]] = {
    # 智慧交通重点企业
    "海康威视": "sz002415",
    "大华股份": "sz002236",
    "千方科技": "sz002373",
    "易华录": "sz300212",
    "银江技术": "sz300020",
    "金溢科技": "sz002869",
    "万集科技": "sz300552",
    "皖通科技": "sz002331",
    "中远海科": "sz002401",
    "四维图新": "sz002405",
    "蘑菇车联": None,
    "希迪智驾": None,
    # 新能源汽车与电池
    "比亚迪": "sz002594",
    "宁德时代": "sz300750",
    "长城汽车": "sh601633",
    "广汽集团": "sh601238",
    "上汽集团": "sh600104",
    "特斯拉": None,
    "蔚来": None,
    "蔚来汽车": None,
    "小鹏": None,
    "理想": None,
    "理想汽车": None,
    # 白酒
    "茅台": "sh600519",
    "贵州茅台": "sh600519",
    "五粮液": "sz000858",
    "泸州老窖": "sz000568",
    "洋河股份": "sz002304",
    # 金融
    "工商银行": "sh601398",
    "建设银行": "sh601939",
    "农业银行": "sh601288",
    "中国银行": "sh601988",
    "招商银行": "sh600036",
    "平安银行": "sz000001",
    "兴业银行": "sh601166",
    "中国平安": "sh601318",
    "中国人寿": "sh601628",
    "中国太保": "sh601601",
    # 科技与半导体
    "中兴通讯": "sz000063",
    "科大讯飞": "sz002230",
    "中芯国际": "sh688981",
    "北方华创": "sz002371",
    "寒武纪": "sh688256",
    "腾讯": None,
    "阿里巴巴": None,
    "美团": None,
    "小米": None,
    "华为": None,
    # 光伏与能源
    "隆基绿能": "sh601012",
    "通威股份": "sh600438",
    "阳光电源": "sz300274",
    "中国石油": "sh601857",
    "中国石化": "sh600028",
    "中国海油": "sh600938",
    # 医药与消费
    "恒瑞医药": "sh600276",
    "迈瑞医疗": "sz300760",
    "美的集团": "sz000333",
    "格力电器": "sz000651",
    "伊利股份": "sh600887",
    "中国移动": "sh600941",
    "中国电信": "sh601728",
    "中国联通": "sh600050",
}

_CODE_WITH_SUFFIX_RE = re.compile(r"^(\d{6})\.(sh|sz|SH|SZ)$")
_CODE_WITH_PREFIX_RE = re.compile(r"^(sh|sz|SH|SZ)(\d{6})$")


def normalize_stock_code(raw: str) -> Optional[str]:
    """将公司名或各种格式的代码统一标准化为聚合数据 A 股 gid（如 sz002594）"""
    text_val = (raw or "").strip()
    if not text_val:
        return None

    # 1. 公司名称精确匹配
    if text_val in COMPANY_STOCK_MAP:
        return COMPANY_STOCK_MAP[text_val]

    # 2. 前缀形式 sh600519 / sz002594
    m_prefix = _CODE_WITH_PREFIX_RE.match(text_val)
    if m_prefix:
        return f"{m_prefix.group(1).lower()}{m_prefix.group(2)}"

    # 3. 后缀形式 002594.SZ / 600519.SH
    m_suffix = _CODE_WITH_SUFFIX_RE.match(text_val)
    if m_suffix:
        return f"{m_suffix.group(2).lower()}{m_suffix.group(1)}"

    # 4. 纯 6 位数字代码
    if text_val.isdigit() and len(text_val) == 6:
        if text_val.startswith("6"):
            return f"sh{text_val}"
        if text_val.startswith(("0", "3")):
            return f"sz{text_val}"

    # 5. 文本中包含的公司名模糊匹配（长名优先）
    for name in sorted(COMPANY_STOCK_MAP.keys(), key=len, reverse=True):
        if name in text_val and COMPANY_STOCK_MAP[name] is not None:
            return COMPANY_STOCK_MAP[name]

    return None


def find_companies_in_query(query: str) -> List[Tuple[str, Optional[str]]]:
    """从自然语言查询中识别出现过的公司及对应 A 股代码"""
    if not query:
        return []
    found: List[Tuple[str, Optional[str]]] = []
    seen_codes: set[str] = set()
    for name in sorted(COMPANY_STOCK_MAP.keys(), key=len, reverse=True):
        if name in query:
            code = COMPANY_STOCK_MAP[name]
            key = code or name
            if key not in seen_codes:
                seen_codes.add(key)
                found.append((name, code))
    return found


def _format_live_display(data: Dict[str, Any]) -> str:
    return (
        f"{data.get('name', '')} ({data.get('gid', '')}) | "
        f"现价: ¥{data.get('nowPri', '-')} | "
        f"涨跌: {data.get('increase', '-')} ({data.get('increPer', '-')}%) | "
        f"今开: ¥{data.get('todayStartPri', '-')} / 昨收: ¥{data.get('yestodEndPri', '-')}"
    )


def _format_snapshot_display(row: CompanyData) -> str:
    period = f"{row.year}Q{row.quarter}" if row.quarter else f"{row.year}"
    return (
        f"{row.company_name} ({row.stock_code or '未上市'}) [{period} 财报快照] | "
        f"营收: {row.revenue}亿元 | 净利润: {row.net_profit}亿元 | "
        f"毛利率: {row.gross_margin}% | 市值: {row.market_cap}亿元 | "
        f"市占率: {row.market_share}%"
    )


class StockService:
    """股票实时行情 + Redis 缓存 + 本地企业数据库平滑降级服务"""

    BASE_URL = "http://web.juhe.cn/finance/stock/hs"

    def __init__(
        self,
        settings: Optional[Settings] = None,
        redis_cache: Optional[RedisCache] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.redis_cache = redis_cache or get_redis_cache()
        self._http_client = http_client

    async def _fetch_juhe_stock(self, gid: str) -> Dict[str, Any]:
        params = {"gid": gid, "key": self.settings.juhe_stock_api_key.strip()}
        if self._http_client is not None:
            resp = await self._http_client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            return resp.json()

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(self.BASE_URL, params=params)
            resp.raise_for_status()
            return resp.json()

    def _query_local_company_snapshot(
        self,
        db: Session,
        raw_query: str,
        resolved_code: Optional[str],
    ) -> Optional[CompanyData]:
        q = raw_query.strip()
        # 优先按公司名匹配
        stmt = (
            select(CompanyData)
            .where(CompanyData.company_name.contains(q))
            .order_by(desc(CompanyData.year), desc(CompanyData.quarter))
            .limit(1)
        )
        row = db.execute(stmt).scalar_one_or_none()
        if row is not None:
            return row

        # 再按股票代码（如 002594）匹配
        if resolved_code:
            digits = resolved_code[2:]
            stmt_code = (
                select(CompanyData)
                .where(CompanyData.stock_code.contains(digits))
                .order_by(desc(CompanyData.year), desc(CompanyData.quarter))
                .limit(1)
            )
            return db.execute(stmt_code).scalar_one_or_none()

        # 若为简称（如 "茅台"、"海康"），按映射反查或部分匹配
        for name, code in COMPANY_STOCK_MAP.items():
            if code and code == resolved_code:
                stmt_alias = (
                    select(CompanyData)
                    .where(CompanyData.company_name == name)
                    .order_by(desc(CompanyData.year), desc(CompanyData.quarter))
                    .limit(1)
                )
                hit = db.execute(stmt_alias).scalar_one_or_none()
                if hit is not None:
                    return hit
        return None

    async def query(self, raw_query: str, db: Optional[Session] = None) -> Dict[str, Any]:
        q_clean = (raw_query or "").strip()
        if not q_clean:
            return {
                "success": False,
                "query": raw_query,
                "resolved_code": None,
                "source": "none",
                "cached": False,
                "data": None,
                "display": "",
                "error": "请提供股票代码或公司名称",
            }

        resolved_code = normalize_stock_code(q_clean)

        # 1. 若解析出 A 股代码，先查 Redis 缓存
        if resolved_code:
            cache_key = f"stock:{resolved_code}"
            cached_data = self.redis_cache.get(cache_key)
            if isinstance(cached_data, dict):
                return {
                    "success": True,
                    "query": q_clean,
                    "resolved_code": resolved_code,
                    "source": cached_data.get("_source", "juhe_api"),
                    "cached": True,
                    "data": {k: v for k, v in cached_data.items() if k != "_source"},
                    "display": _format_live_display(cached_data),
                    "error": None,
                }

            # 2. 若配置了聚合数据 API Key，调用实时行情接口
            if self.settings.juhe_stock_api_key:
                try:
                    raw = await self._fetch_juhe_stock(resolved_code)
                    if str(raw.get("resultcode")) == "200" and raw.get("result"):
                        stock_data = raw["result"][0].get("data", {})
                        payload = {
                            "gid": stock_data.get("gid", resolved_code),
                            "name": stock_data.get("name", ""),
                            "nowPri": stock_data.get("nowPri", ""),
                            "increase": stock_data.get("increase", ""),
                            "increPer": stock_data.get("increPer", ""),
                            "todayStartPri": stock_data.get("todayStartPri", ""),
                            "yestodEndPri": stock_data.get("yestodEndPri", ""),
                            "todayMax": stock_data.get("todayMax", ""),
                            "todayMin": stock_data.get("todayMin", ""),
                            "traAmount": stock_data.get("traAmount", ""),
                            "traNumber": stock_data.get("traNumber", ""),
                        }
                        self.redis_cache.set(
                            cache_key,
                            {**payload, "_source": "juhe_api"},
                            expire=max(10, int(self.settings.stock_cache_ttl)),
                        )
                        return {
                            "success": True,
                            "query": q_clean,
                            "resolved_code": resolved_code,
                            "source": "juhe_api",
                            "cached": False,
                            "data": payload,
                            "display": _format_live_display(payload),
                            "error": None,
                        }
                    logger.warning("聚合股票 API 返回非成功状态: %s", raw.get("reason"))
                except Exception as exc:
                    logger.warning("聚合股票 API 请求失败，尝试降级本地快照: %s", exc)

        # 3. 降级：从本地 `company_data` 查询最新企业财报与市值快照
        if db is not None:
            snapshot = self._query_local_company_snapshot(db, q_clean, resolved_code)
            if snapshot is not None:
                return {
                    "success": True,
                    "query": q_clean,
                    "resolved_code": resolved_code,
                    "source": "local_company_data",
                    "cached": False,
                    "data": snapshot.to_dict(),
                    "display": _format_snapshot_display(snapshot),
                    "error": None,
                }

        # 4. 明确提示未支持或未找到
        if q_clean in COMPANY_STOCK_MAP and COMPANY_STOCK_MAP[q_clean] is None:
            err_msg = f"{q_clean} 为非 A 股或未上市公司，暂不支持实时沪深行情查询"
        elif not resolved_code:
            err_msg = f"未能将 '{q_clean}' 识别为有效的 A 股代码或已知公司名称"
        else:
            err_msg = "未配置 JUHE_STOCK_API_KEY 且本地企业库无对应快照记录"

        return {
            "success": False,
            "query": q_clean,
            "resolved_code": resolved_code,
            "source": "none",
            "cached": False,
            "data": None,
            "display": "",
            "error": err_msg,
        }


class StockQueryTool(BaseTool):
    """上市公司股票行情与财报快照查询工具"""

    name = "stock_query"
    description = (
        "查询 A 股上市公司实时行情（支持中文公司名如'比亚迪'、'海康威视'及代码如'sz002594'、'002594.SZ'）；"
        "未配置实时行情 Key 时自动降级查询本地企业财报快照。"
    )
    parameters_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "公司名称或股票代码（如 比亚迪 / sh600519 / 002415.SZ）"},
        },
        "required": ["query"],
    }

    def __init__(self, stock_service: Optional[StockService] = None) -> None:
        self.stock_service = stock_service or StockService()

    async def execute(self, params: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(params.get("query") or params.get("stock_code") or "").strip()
        res = await self.stock_service.query(query, db=ctx.db)
        return ToolResult(
            tool_name=self.name,
            success=bool(res.get("success")),
            data=res,
            summary=res.get("display") or str(res.get("error") or ""),
            sources=(
                [
                    {
                        "url": f"stock://{res.get('resolved_code') or query}",
                        "title": f"股票/企业数据: {query}",
                        "snippet": res.get("display", ""),
                        "source": res.get("source", "stock"),
                    }
                ]
                if res.get("success")
                else []
            ),
            error=res.get("error"),
            cached=bool(res.get("cached")),
        )
