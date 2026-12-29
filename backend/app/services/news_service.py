"""
行业资讯与招投标采集服务（复用 WebSearchService + BiddingService + 批次内去重 + 并发锁 + 离线种子）

解决原项目痛点：
1. 消除重复手写的 `_bocha_search()` 与散落的 `os.getenv`，直接复用第 5 关双引擎 `WebSearchService`（自带 Bocha/Serper 切换与 Redis 缓存）；
2. 修复 `autoflush=False` 下同批次重复 URL / `bid_id` 触发 `IntegrityError` 的隐患（维护内存 `seen_urls`/`seen_bid_ids`）；
3. 增加模块级 `asyncio.Lock` 防止前端连续点击或定时任务并发撞车；
4. 遇到 81API `403 quota_exhausted` 立即熔断终止招投标循环，防止无效刷爆配额；
5. 内置覆盖 4 大行业的精选种子数据，无外部 API Key 时也能开箱即用演示前端资讯与招投标页面。
"""

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
import uuid

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.agents.tools.web_search_tool import WebSearchService
from app.core.config import Settings, get_settings
from app.core.industry_config import get_industry_config
from app.infra.database import get_session_factory
from app.models.base import utc_now
from app.models.news import BiddingInfo, IndustryNews, NewsCollectionTask
from app.services.bidding_service import BiddingService

logger = logging.getLogger("app.services.news")

_COLLECTION_LOCK = asyncio.Lock()


def _is_usable_api_key(value: str) -> bool:
    cleaned = (value or "").strip()
    return bool(cleaned) and not cleaned.startswith("your-")


# 4 大行业内置精选种子资讯（每个行业含：政策 / 研报 / 新闻）
SEED_NEWS_ITEMS: List[Dict[str, Any]] = [
    # ---------- 智慧交通 ----------
    {
        "industry_id": "smart_transportation",
        "title": "交通运输部印发《关于加快推进智慧交通与车路协同示范应用的通知》",
        "content": "通知明确在重点城市群推广车路云一体化试点，鼓励新建高速公路与城市主干道同步部署路侧感知、边缘计算及高精地图服务，2025年重点路段覆盖率持续提升。",
        "source": "交通运输部",
        "source_url": "https://example.org/news/smart-transport-policy-2025",
        "category": "政策",
        "department": "交通运输部",
        "publish_time": "2026-12-20T09:30:00+00:00",
        "keywords": "智慧交通 政策",
    },
    {
        "industry_id": "smart_transportation",
        "title": "2025年中国智能网联汽车与车路云一体化行业深度研究报告",
        "content": "研报指出，随着城市级试点名单落地，智能交通感知设备、V2X路侧单元与云控平台进入规模化放量周期，头部安防与交通信息化厂商订单显著增长。",
        "source": "行业研究中心",
        "source_url": "https://example.org/news/smart-transport-report-2025",
        "category": "研报",
        "department": "",
        "publish_time": "2026-12-22T14:00:00+00:00",
        "keywords": "车路协同",
    },
    {
        "industry_id": "smart_transportation",
        "title": "多地自动驾驶示范区开放高速场景测试，商业化运营里程突破新高",
        "content": "近期北京、上海、深圳等多地陆续扩展自动驾驶高速与机场接驳测试范围，车企与出行平台加速验证无人配送及 Robotaxi 的单位经济模型。",
        "source": "新华网",
        "source_url": "https://example.org/news/smart-transport-news-2025",
        "category": "新闻",
        "department": "",
        "publish_time": "2026-12-28T08:15:00+00:00",
        "keywords": "自动驾驶 政策",
    },
    # ---------- 金融科技 ----------
    {
        "industry_id": "finance",
        "title": "金融监管部门发布《银行业保险业数字金融高质量发展指导意见》",
        "content": "政策要求商业银行深化数据要素治理与智能风控模型应用，强化核心系统自主可控与业务连续性保障，规范人工智能在信贷审批与客服场景的合规边界。",
        "source": "政府网站",
        "source_url": "https://example.org/news/finance-policy-2025",
        "category": "政策",
        "department": "国务院",
        "publish_time": "2026-12-19T10:00:00+00:00",
        "keywords": "金融科技 政策",
    },
    {
        "industry_id": "finance",
        "title": "2025年数字人民币多边央行桥与银行数字化转型白皮书",
        "content": "研究报告汇总了国有大行及股份行核心系统分布式改造投入结构，智能风控与反欺诈中台已成为金融机构 IT 预算增长最快的细分赛道。",
        "source": "金融科技研究院",
        "source_url": "https://example.org/news/finance-report-2025",
        "category": "研报",
        "department": "",
        "publish_time": "2026-12-23T11:20:00+00:00",
        "keywords": "数字人民币",
    },
    {
        "industry_id": "finance",
        "title": "多家头部券商上线大模型投研助手，研报检索与合规校对效率显著提升",
        "content": "行业内多家证券机构在内部私有化环境中完成知识库问答与多智能体研报核验系统试点，辅助分析师完成财报交叉比对与风险条款审查。",
        "source": "财经资讯",
        "source_url": "https://example.org/news/finance-news-2025",
        "category": "新闻",
        "department": "",
        "publish_time": "2026-12-27T16:40:00+00:00",
        "keywords": "证券 金融科技",
    },
    # ---------- 医疗健康 ----------
    {
        "industry_id": "healthcare",
        "title": "国家卫健委与医保局联合印发《智慧医院分级评估与医保结算优化通知》",
        "content": "文件提出进一步推进电子病历数据互联互通与 DRG/DIP 精细化控费，鼓励三甲医院建设临床辅助决策与影像 AI 质控平台。",
        "source": "政府网站",
        "source_url": "https://example.org/news/healthcare-policy-2025",
        "category": "政策",
        "department": "财政部",
        "publish_time": "2026-12-18T09:00:00+00:00",
        "keywords": "医疗信息化 政策",
    },
    {
        "industry_id": "healthcare",
        "title": "2025年中国智慧医院信息化与 AI 辅助诊断市场分析报告",
        "content": "报告显示，医院云原生 HIS/LIS 升级与医学影像大模型渗透率同步攀升，区域医共体数据中台采购需求在县域市场持续释放。",
        "source": "医疗研究智库",
        "source_url": "https://example.org/news/healthcare-report-2025",
        "category": "研报",
        "department": "",
        "publish_time": "2026-12-24T13:30:00+00:00",
        "keywords": "智慧医院",
    },
    {
        "industry_id": "healthcare",
        "title": "多省市试点跨院检查检验结果互认平台，患者平均候诊时间缩短",
        "content": "依托省级医疗大数据中心，影像与化验报告实现线上调阅与防重复检查提示，进一步提升医保基金使用效率与就医体验。",
        "source": "人民网",
        "source_url": "https://example.org/news/healthcare-news-2025",
        "category": "新闻",
        "department": "",
        "publish_time": "2026-12-28T07:50:00+00:00",
        "keywords": "医疗大数据",
    },
    # ---------- 能源电力 ----------
    {
        "industry_id": "energy",
        "title": "国家发改委发布《新型储能规模化建设与电力市场化交易实施意见》",
        "content": "意见明确完善储能参与调峰调频辅助服务价格机制，支持风光大基地配建构网型储能，加快全国统一电力市场现货交易规则落地。",
        "source": "国家发改委",
        "source_url": "https://example.org/news/energy-policy-2025",
        "category": "政策",
        "department": "国家发展改革委",
        "publish_time": "2026-12-21T08:45:00+00:00",
        "keywords": "新能源 政策",
    },
    {
        "industry_id": "energy",
        "title": "2025年新型电力系统、光伏储能及超充网络行业研报",
        "content": "研报测算随着组件与电芯成本企稳，工商业储能与高速服务区超充站投资回报周期缩短，源网荷储一体化成为电力信息化建设重点。",
        "source": "能源产业研究院",
        "source_url": "https://example.org/news/energy-report-2025",
        "category": "研报",
        "department": "",
        "publish_time": "2026-12-25T15:10:00+00:00",
        "keywords": "储能 市场",
    },
    {
        "industry_id": "energy",
        "title": "多条高速服务区投运液冷超充示范站，电网柔性互动能力显著增强",
        "content": "新建超充站集成光伏车棚与储能柜，通过智能电网调度平台实现峰谷套利与大功率充电负荷削峰填谷。",
        "source": "新华网",
        "source_url": "https://example.org/news/energy-news-2025",
        "category": "新闻",
        "department": "",
        "publish_time": "2026-12-28T12:00:00+00:00",
        "keywords": "充电桩",
    },
]

# 4 大行业内置精选招投标数据（每个行业含：招标公告 + 中标结果公告）
SEED_BIDDING_ITEMS: List[Dict[str, Any]] = [
    # ---------- 智慧交通 ----------
    {
        "industry_id": "smart_transportation",
        "bid_id": "SEED-BID-TRANS-001",
        "title": "某市智慧交通车路协同云控平台建设项目（一期）招标公告",
        "notice_type": "招标公告",
        "province": "广东省",
        "city": "深圳市",
        "content": "采购内容包括路口全息感知设备部署、V2X 路侧通信单元及市级车路云协同管理平台研发与集成。",
        "publish_time": "2026-12-26T09:00:00+00:00",
        "source": "seed_demo",
    },
    {
        "industry_id": "smart_transportation",
        "bid_id": "SEED-BID-TRANS-002",
        "title": "浙江省智能网联测试示范区高速路侧感知设备采购中标结果公告",
        "notice_type": "中标结果公告",
        "province": "浙江省",
        "city": "杭州市",
        "content": "涵盖毫米波雷达、高清摄像机、边缘计算节点与高精定位基站部署调试服务。",
        "publish_time": "2026-12-27T14:30:00+00:00",
        "source": "seed_demo",
    },
    # ---------- 金融科技 ----------
    {
        "industry_id": "finance",
        "bid_id": "SEED-BID-FIN-001",
        "title": "某城市商业银行新一代智能风控与反欺诈中台建设项目招标公告",
        "notice_type": "招标公告",
        "province": "上海市",
        "city": "上海市",
        "content": "拟建设实时规则引擎、图计算关系网络分析与信贷全流程风险预警平台。",
        "publish_time": "2026-12-25T10:00:00+00:00",
        "source": "seed_demo",
    },
    {
        "industry_id": "finance",
        "bid_id": "SEED-BID-FIN-002",
        "title": "某全国性股份制银行核心账务分布式升级改造项目中标结果公告",
        "notice_type": "中标结果公告",
        "province": "北京市",
        "city": "北京市",
        "content": "涉及国产分布式数据库迁移、双活容灾切换演练及自动化运维监控系统交付。",
        "publish_time": "2026-12-27T16:00:00+00:00",
        "source": "seed_demo",
    },
    # ---------- 医疗健康 ----------
    {
        "industry_id": "healthcare",
        "bid_id": "SEED-BID-HC-001",
        "title": "某省级三甲医院智慧医院信息集成平台与电子病历升级招标公告",
        "notice_type": "招标公告",
        "province": "江苏省",
        "city": "南京市",
        "content": "覆盖院内数据中心改造、临床辅助决策系统及门诊移动医保结算对接。",
        "publish_time": "2026-12-24T08:30:00+00:00",
        "source": "seed_demo",
    },
    {
        "industry_id": "healthcare",
        "bid_id": "SEED-BID-HC-002",
        "title": "四川省区域医共体远程影像诊断中心设备与平台采购中标结果公告",
        "notice_type": "中标结果公告",
        "province": "四川省",
        "city": "成都市",
        "content": "包括医学影像云存储、AI 病灶辅助筛查模块及基层医院联网调试。",
        "publish_time": "2026-12-28T06:45:00+00:00",
        "source": "seed_demo",
    },
    # ---------- 能源电力 ----------
    {
        "industry_id": "energy",
        "bid_id": "SEED-BID-EN-001",
        "title": "某新能源集团 200MWh 共享储能电站 EPC 总承包项目招标公告",
        "notice_type": "招标公告",
        "province": "山东省",
        "city": "济南市",
        "content": "含磷酸铁锂电池舱、变流升压一体机、能量管理系统（EMS）及并网调试服务。",
        "publish_time": "2026-12-26T11:15:00+00:00",
        "source": "seed_demo",
    },
    {
        "industry_id": "energy",
        "bid_id": "SEED-BID-EN-002",
        "title": "广东省高速公路服务区光储充一体化超充站建设中标结果公告",
        "notice_type": "中标结果公告",
        "province": "广东省",
        "city": "广州市",
        "content": "涉及光伏车棚、液冷超充终端、储能调节柜及能源调度监控大屏建设。",
        "publish_time": "2026-12-28T09:10:00+00:00",
        "source": "seed_demo",
    },
]


def _parse_datetime(date_str: str) -> Optional[datetime]:
    """解析多种 ISO/中文日期格式并统一返回带 UTC 时区的 datetime"""
    if not date_str:
        return None
    cleaned = date_str.strip()
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        pass

    base = cleaned.split(".")[0].split("+")[0]
    formats = (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%Y年%m月%d日",
    )
    for fmt in formats:
        try:
            return datetime.strptime(base, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _extract_date_from_snippet(snippet: str) -> Optional[datetime]:
    if not snippet:
        return None
    patterns = (
        r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})[日号]?",
        r"(\d{4})\.(\d{1,2})\.(\d{1,2})",
    )
    for pattern in patterns:
        match = re.search(pattern, snippet)
        if not match:
            continue
        try:
            year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
            if 2020 <= year <= 2035 and 1 <= month <= 12 and 1 <= day <= 31:
                return datetime(year, month, day, tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _categorize_news(title: str, content: str) -> str:
    text = f"{title} {content}".lower()
    if any(kw in text for kw in ("政策", "通知", "意见", "办法", "规定", "条例", "规划", "法规")):
        return "政策"
    if any(kw in text for kw in ("纪要", "会议", "座谈", "研讨")):
        return "纪要"
    if any(kw in text for kw in ("研报", "研究报告", "分析报告", "白皮书", "行业报告")):
        return "研报"
    return "新闻"


def _extract_source_from_link(link: str) -> str:
    if not link:
        return "未知来源"
    try:
        domain = urlparse(link).netloc.lower()
        source_map = {
            "gov.cn": "政府网站",
            "xinhuanet.com": "新华网",
            "people.com.cn": "人民网",
            "mot.gov.cn": "交通运输部",
            "ndrc.gov.cn": "国家发改委",
            "miit.gov.cn": "工信部",
            "163.com": "网易",
            "sohu.com": "搜狐",
            "sina.com": "新浪",
            "qq.com": "腾讯",
            "baidu.com": "百度",
        }
        for key, name in source_map.items():
            if key in domain:
                return name
        parts = domain.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else (domain or "未知来源")
    except Exception:
        return "未知来源"


def _extract_department(title: str, content: str) -> str:
    text = f"{title} {content}"
    departments = (
        "国务院",
        "交通运输部",
        "工信部",
        "工业和信息化部",
        "国家发展改革委",
        "发改委",
        "科技部",
        "住建部",
        "公安部",
        "财政部",
        "自然资源部",
        "交通运输厅",
    )
    for dept in departments:
        if dept in text:
            return dept
    return ""


def _seed_news_rows(
    db: Session,
    industry_id: Optional[str] = None,
    max_items: Optional[int] = None,
) -> int:
    candidates = [
        item for item in SEED_NEWS_ITEMS
        if not industry_id or item["industry_id"] == industry_id
    ]
    existing_urls: Set[str] = {
        row[0] for row in db.query(IndustryNews.source_url).filter(IndustryNews.source_url.isnot(None)).all()
    }
    inserted = 0
    for item in candidates:
        if max_items is not None and inserted >= max_items:
            break
        url = item["source_url"]
        if url in existing_urls:
            continue
        db.add(
            IndustryNews(
                industry_id=item["industry_id"],
                title=item["title"],
                content=item["content"],
                source=item["source"],
                source_url=url,
                category=item["category"],
                department=item["department"],
                publish_time=_parse_datetime(item["publish_time"]),
                collected_at=utc_now(),
                keywords=item["keywords"],
                is_read=False,
            )
        )
        existing_urls.add(url)
        inserted += 1
    if inserted:
        db.commit()
    return inserted


def _seed_bidding_rows(
    db: Session,
    industry_id: Optional[str] = None,
    max_items: Optional[int] = None,
) -> int:
    candidates = [
        item for item in SEED_BIDDING_ITEMS
        if not industry_id or item["industry_id"] == industry_id
    ]
    existing_ids: Set[str] = {row[0] for row in db.query(BiddingInfo.bid_id).all()}
    inserted = 0
    for item in candidates:
        if max_items is not None and inserted >= max_items:
            break
        bid_id = item["bid_id"]
        if bid_id in existing_ids:
            continue
        db.add(
            BiddingInfo(
                industry_id=item["industry_id"],
                bid_id=bid_id,
                title=item["title"],
                notice_type=item["notice_type"],
                province=item["province"],
                city=item["city"],
                content=item["content"],
                publish_time=_parse_datetime(item["publish_time"]),
                source=item["source"],
                collected_at=utc_now(),
                is_read=False,
            )
        )
        existing_ids.add(bid_id)
        inserted += 1
    if inserted:
        db.commit()
    return inserted


def seed_news_and_bidding(
    db: Session,
    industry_id: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """幂等初始化 4 大行业资讯与招投标种子数据"""
    news_total = db.query(func.count(IndustryNews.id)).scalar() or 0
    bidding_total = db.query(func.count(BiddingInfo.id)).scalar() or 0

    news_inserted = 0
    bidding_inserted = 0
    if force or news_total == 0:
        news_inserted = _seed_news_rows(db, industry_id=industry_id)
    if force or bidding_total == 0:
        bidding_inserted = _seed_bidding_rows(db, industry_id=industry_id)

    return {
        "seeded": bool(news_inserted or bidding_inserted),
        "news_inserted": news_inserted,
        "bidding_inserted": bidding_inserted,
        "news_total": db.query(func.count(IndustryNews.id)).scalar() or 0,
        "bidding_total": db.query(func.count(BiddingInfo.id)).scalar() or 0,
    }


def seed_news_and_bidding_if_empty() -> Dict[str, Any]:
    """应用启动生命周期调用：若表为空则幂等播种"""
    factory = get_session_factory()
    with factory() as db:
        return seed_news_and_bidding(db, force=False)


class NewsCollectionService:
    """行业资讯与招投标采集/查询/统计服务"""

    def __init__(
        self,
        db: Session,
        settings: Optional[Settings] = None,
        web_search_service: Optional[WebSearchService] = None,
        bidding_service: Optional[BiddingService] = None,
    ) -> None:
        self.db = db
        self.settings = settings or get_settings()
        self._custom_web_search = web_search_service is not None
        self.web_search_service = web_search_service or WebSearchService(settings=self.settings)
        self.bidding_service = bidding_service or BiddingService(settings=self.settings)

    def _has_online_web_search(self) -> bool:
        if self._custom_web_search:
            return True
        return _is_usable_api_key(self.settings.bocha_api_key) or _is_usable_api_key(self.settings.serper_api_key)

    async def collect_news(self, max_items: int = 20, industry_id: Optional[str] = None) -> Dict[str, Any]:
        """采集指定行业资讯（在线复用 WebSearchService；离线回退精选种子）"""
        cfg = get_industry_config(industry_id)
        task = NewsCollectionTask(
            task_type="news",
            industry_id=cfg.id,
            status="running",
            started_at=utc_now(),
        )
        self.db.add(task)
        self.db.commit()

        errors: List[str] = []
        collected = 0
        try:
            if not self._has_online_web_search():
                collected = _seed_news_rows(self.db, industry_id=cfg.id, max_items=max_items)
                task.status = "completed"
                task.total_collected = collected
                task.completed_at = utc_now()
                self.db.commit()
                return {"success": True, "collected": collected, "errors": [], "mode": "offline_seed"}

            # 预加载已有 source_url，避免同批次重复或逐条查库开销
            seen_urls: Set[str] = {
                row[0]
                for row in self.db.query(IndustryNews.source_url).filter(IndustryNews.source_url.isnot(None)).all()
            }
            items_per_kw = max(2, max_items // max(1, len(cfg.news_keywords)))

            for keyword in cfg.news_keywords:
                if collected >= max_items:
                    break
                try:
                    search_res = await self.web_search_service.search(query=keyword, count=items_per_kw + 2)
                    if not search_res.get("success"):
                        errors.append(f"搜索 '{keyword}' 失败: {search_res.get('message', '无结果')}")
                        continue

                    results = search_res.get("results") or []
                    if not results:
                        errors.append(f"搜索 '{keyword}' 无结果")
                        continue

                    added_for_kw = 0
                    for item in results:
                        if added_for_kw >= items_per_kw or collected >= max_items:
                            break
                        url = str(item.get("link") or item.get("url") or "").strip()
                        if not url or url in seen_urls:
                            continue

                        title = str(item.get("title") or item.get("name") or "无标题")[:500]
                        content = str(item.get("summary") or item.get("snippet") or "")
                        pub_dt = _parse_datetime(str(item.get("datePublished") or item.get("date") or ""))
                        if pub_dt is None:
                            pub_dt = _extract_date_from_snippet(str(item.get("snippet") or content))

                        self.db.add(
                            IndustryNews(
                                industry_id=cfg.id,
                                title=title,
                                content=content,
                                source=str(item.get("site_name") or item.get("siteName") or _extract_source_from_link(url)),
                                source_url=url,
                                category=_categorize_news(title, content),
                                department=_extract_department(title, content),
                                publish_time=pub_dt,
                                keywords=keyword,
                                collected_at=utc_now(),
                            )
                        )
                        seen_urls.add(url)
                        collected += 1
                        added_for_kw += 1
                except Exception as exc:
                    logger.warning("采集资讯关键词失败 (keyword=%s): %s", keyword, exc)
                    errors.append(f"处理关键词 '{keyword}' 时出错: {exc}")

            self.db.commit()
            task.status = "completed"
            task.total_collected = collected
            task.completed_at = utc_now()
            if errors:
                task.error_message = "; ".join(errors[:5])
            self.db.commit()
            return {"success": True, "collected": collected, "errors": errors, "mode": "online"}
        except Exception as exc:
            self.db.rollback()
            task.status = "failed"
            task.error_message = str(exc)
            task.completed_at = utc_now()
            self.db.add(task)
            self.db.commit()
            logger.exception("资讯采集任务失败: %s", exc)
            return {"success": False, "collected": collected, "errors": [str(exc)]}

    async def collect_bidding(self, max_items: int = 20, industry_id: Optional[str] = None) -> Dict[str, Any]:
        """采集指定行业招投标信息（支持 403 配额熔断、批次内去重与离线种子回退）"""
        cfg = get_industry_config(industry_id)
        task = NewsCollectionTask(
            task_type="bidding",
            industry_id=cfg.id,
            status="running",
            started_at=utc_now(),
        )
        self.db.add(task)
        self.db.commit()

        errors: List[str] = []
        collected = 0
        quota_exhausted = False
        try:
            if not self.bidding_service.has_api_key():
                collected = _seed_bidding_rows(self.db, industry_id=cfg.id, max_items=max_items)
                task.status = "completed"
                task.total_collected = collected
                task.completed_at = utc_now()
                self.db.commit()
                return {"success": True, "collected": collected, "errors": [], "mode": "offline_seed"}

            seen_bid_ids: Set[str] = {row[0] for row in self.db.query(BiddingInfo.bid_id).all()}
            items_per_kw = max(3, max_items // max(1, len(cfg.bidding_keywords)))

            for keyword in cfg.bidding_keywords:
                if collected >= max_items or quota_exhausted:
                    break
                for notice_label, fn in (
                    ("招标", self.bidding_service.search_bid_notices),
                    ("中标", self.bidding_service.search_win_bids),
                ):
                    if collected >= max_items or quota_exhausted:
                        break
                    try:
                        res = await fn(keyword=keyword, page=1)
                        if res.get("quota_exhausted"):
                            errors.append("招投标 API 配额已用尽，请续费或等待配额重置")
                            quota_exhausted = True
                            break
                        if not res.get("success"):
                            errors.append(f"查询{notice_label} '{keyword}' 失败: {res.get('error', '未知错误')}")
                            continue

                        for item in (res.get("results") or [])[:items_per_kw]:
                            if collected >= max_items:
                                break
                            bid_id = str(item.get("id") or "").strip()
                            if not bid_id or bid_id in seen_bid_ids:
                                continue
                            self.db.add(
                                BiddingInfo(
                                    industry_id=cfg.id,
                                    bid_id=bid_id,
                                    title=str(item.get("title") or "无标题")[:500],
                                    notice_type=str(item.get("notice_type") or notice_label),
                                    province=str(item.get("province") or ""),
                                    city=str(item.get("city") or ""),
                                    content=str(item.get("content") or ""),
                                    publish_time=_parse_datetime(str(item.get("publish_time") or "")),
                                    source=str(item.get("source") or "81api"),
                                    collected_at=utc_now(),
                                )
                            )
                            seen_bid_ids.add(bid_id)
                            collected += 1
                    except Exception as exc:
                        logger.warning("采集招投标关键词失败 (keyword=%s, type=%s): %s", keyword, notice_label, exc)
                        errors.append(f"处理招投标 '{keyword}'({notice_label}) 出错: {exc}")

            self.db.commit()
            task.status = "completed"
            task.total_collected = collected
            task.completed_at = utc_now()
            if errors:
                task.error_message = "; ".join(errors[:5])
            self.db.commit()
            return {
                "success": True,
                "collected": collected,
                "errors": errors,
                "quota_exhausted": quota_exhausted,
                "mode": "online",
            }
        except Exception as exc:
            self.db.rollback()
            task.status = "failed"
            task.error_message = str(exc)
            task.completed_at = utc_now()
            self.db.add(task)
            self.db.commit()
            logger.exception("招投标采集任务失败: %s", exc)
            return {"success": False, "collected": collected, "errors": [str(exc)]}

    async def collect_all(
        self,
        max_news: int = 20,
        max_bidding: int = 20,
        industry_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """受并发锁保护的全量采集入口"""
        cfg = get_industry_config(industry_id)
        async with _COLLECTION_LOCK:
            news_result = await self.collect_news(max_items=max_news, industry_id=cfg.id)
            bidding_result = await self.collect_bidding(max_items=max_bidding, industry_id=cfg.id)
            return {
                "success": bool(news_result.get("success") or bidding_result.get("success")),
                "news": news_result,
                "bidding": bidding_result,
                "industry": cfg.name,
            }

    def get_news_list(
        self,
        category: Optional[str] = None,
        industry_id: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        query = self.db.query(IndustryNews).order_by(IndustryNews.collected_at.desc())
        if industry_id:
            query = query.filter(IndustryNews.industry_id == industry_id)
        if category:
            query = query.filter(IndustryNews.category == category)
        total = query.count()
        rows = query.offset(offset).limit(limit).all()
        return [row.to_dict() for row in rows], total

    def get_bidding_list(
        self,
        notice_type: Optional[str] = None,
        province: Optional[str] = None,
        industry_id: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Tuple[List[Dict[str, Any]], int]:
        query = self.db.query(BiddingInfo).order_by(BiddingInfo.collected_at.desc())
        if industry_id:
            query = query.filter(BiddingInfo.industry_id == industry_id)
        if notice_type:
            if notice_type == "招标":
                query = query.filter(
                    or_(
                        BiddingInfo.notice_type.like("%招标%"),
                        BiddingInfo.notice_type.like("%采购%"),
                        BiddingInfo.notice_type.like("%询价%"),
                    )
                )
            elif notice_type == "中标":
                query = query.filter(
                    or_(
                        BiddingInfo.notice_type.like("%中标%"),
                        BiddingInfo.notice_type.like("%结果%"),
                    )
                )
            else:
                query = query.filter(BiddingInfo.notice_type == notice_type)
        if province:
            query = query.filter(BiddingInfo.province == province)

        total = query.count()
        rows = query.offset(offset).limit(limit).all()
        return [row.to_dict() for row in rows], total

    def get_news_stats(self, industry_id: Optional[str] = None) -> Dict[str, Any]:
        base_query = self.db.query(IndustryNews)
        if industry_id:
            base_query = base_query.filter(IndustryNews.industry_id == industry_id)
        total = base_query.count()

        cat_query = self.db.query(IndustryNews.category, func.count(IndustryNews.id))
        if industry_id:
            cat_query = cat_query.filter(IndustryNews.industry_id == industry_id)
        by_category = {cat: cnt for cat, cnt in cat_query.group_by(IndustryNews.category).all() if cat}

        cutoff = utc_now() - timedelta(hours=24)
        recent_query = self.db.query(IndustryNews).filter(IndustryNews.collected_at >= cutoff)
        if industry_id:
            recent_query = recent_query.filter(IndustryNews.industry_id == industry_id)
        recent_24h = recent_query.count()

        return {
            "total": total,
            "recent_24h": recent_24h,
            "by_category": by_category,
        }

    def get_bidding_stats(self, industry_id: Optional[str] = None) -> Dict[str, Any]:
        base_query = self.db.query(BiddingInfo)
        if industry_id:
            base_query = base_query.filter(BiddingInfo.industry_id == industry_id)
        total = base_query.count()

        type_query = self.db.query(BiddingInfo.notice_type, func.count(BiddingInfo.id))
        if industry_id:
            type_query = type_query.filter(BiddingInfo.industry_id == industry_id)

        bid_count = 0
        win_count = 0
        raw_by_type: Dict[str, int] = {}
        for notice_type, count in type_query.group_by(BiddingInfo.notice_type).all():
            if not notice_type:
                continue
            raw_by_type[notice_type] = count
            if "中标" in notice_type or "结果" in notice_type:
                win_count += count
            elif "招标" in notice_type or "采购" in notice_type or "询价" in notice_type:
                bid_count += count

        province_query = self.db.query(BiddingInfo.province, func.count(BiddingInfo.id))
        if industry_id:
            province_query = province_query.filter(BiddingInfo.industry_id == industry_id)
        province_rows = (
            province_query.group_by(BiddingInfo.province)
            .order_by(func.count(BiddingInfo.id).desc())
            .limit(10)
            .all()
        )
        by_province = {p: c for p, c in province_rows if p}

        return {
            "total": total,
            "by_type": {
                "招标": bid_count,
                "中标": win_count,
                **raw_by_type,
            },
            "by_province": by_province,
        }

    def has_data(self) -> bool:
        news_cnt = self.db.query(func.count(IndustryNews.id)).scalar() or 0
        bid_cnt = self.db.query(func.count(BiddingInfo.id)).scalar() or 0
        return (news_cnt > 0) or (bid_cnt > 0)

    def mark_news_read(self, news_id: uuid.UUID) -> Optional[IndustryNews]:
        item = self.db.query(IndustryNews).filter(IndustryNews.id == news_id).first()
        if item is None:
            return None
        item.is_read = True
        self.db.commit()
        self.db.refresh(item)
        return item

    def mark_bidding_read(self, bidding_id: uuid.UUID) -> Optional[BiddingInfo]:
        item = self.db.query(BiddingInfo).filter(BiddingInfo.id == bidding_id).first()
        if item is None:
            return None
        item.is_read = True
        self.db.commit()
        self.db.refresh(item)
        return item


def get_news_collection_service(db: Session) -> NewsCollectionService:
    """工厂函数（便于 FastAPI Depends 覆盖测试替身）"""
    return NewsCollectionService(db)
