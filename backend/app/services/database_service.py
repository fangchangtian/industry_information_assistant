"""
行业数据库服务：幂等示例数据自举、安全元数据探索、只读 SQL 沙箱与 Text2SQL 引擎

核心工程化重构：
1. **表级白名单防越权**：`DatabaseExplorerService` 与 SQL 沙箱仅允许访问
   `industry_stats`、`company_data`、`policy_data` 三张业务表，彻底封堵查 `users` 等敏感表漏洞；
2. **精准词法级只读 SQL 护栏**：采用字符串字面量脱敏 + 单词边界正则 (`\\b...\\b`) + CTE 写操作拦截 +
   多语句拦截 + 表名白名单解析，既防注入又修复原项目误杀 `created_at`/`updated_at` 的 Bug；
3. **跨方言兼容**：元数据探测统一基于 SQLAlchemy `inspect()`，仅 PG 方言启用表体积统计与
   `SET LOCAL statement_timeout`，本地 SQLite 单测无需外部库即可毫秒级验证；
4. **复用连接池 + 智能降级 Text2SQL**：不再每次请求新建 Engine；未配置 `DASHSCOPE_API_KEY` 时
   平滑降级为规则引擎生成 SQL，并同样经过双层安全校验后执行。
"""

import asyncio
from datetime import date, datetime
from decimal import Decimal
import json
import logging
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid

from openai import OpenAI
from sqlalchemy import func, inspect, select, text
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.infra.database import get_session_factory
from app.models.industry_data import CompanyData, IndustryStats, PolicyData

logger = logging.getLogger("app.database_service")

# ==================== 白名单与黑名单常量 ====================

ALLOWED_INDUSTRY_TABLES: Tuple[str, ...] = (
    "industry_stats",
    "company_data",
    "policy_data",
)
ALLOWED_INDUSTRY_TABLE_SET: Set[str] = set(ALLOWED_INDUSTRY_TABLES)

FORBIDDEN_TABLES_AND_SCHEMAS: Set[str] = {
    "information_schema",
    "pg_catalog",
    "pg_class",
    "pg_tables",
    "pg_user",
    "pg_shadow",
    "sqlite_master",
    "sqlite_schema",
    "users",
    "chat_sessions",
    "chat_messages",
    "chat_attachments",
    "long_term_memories",
    "knowledge_bases",
    "documents",
    "document_chunks",
}

_FORBIDDEN_KEYWORD_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|GRANT|REVOKE|"
    r"MERGE|REPLACE|EXEC|EXECUTE|CALL|DO|COPY|SET|SHOW|PRAGMA|"
    r"ATTACH|DETACH|VACUUM|REINDEX|LOCK|INTO|"
    r"PG_SLEEP|PG_READ_FILE|PG_LS_DIR|LO_IMPORT|LO_EXPORT|"
    r"WAITFOR|BENCHMARK|SLEEP"
    r")\b",
    re.IGNORECASE,
)

_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_STRING_LITERAL_RE = re.compile(r"'(?:''|[^'])*'")
_CTE_NAME_RE = re.compile(
    r"(?:\bWITH\s+(?:RECURSIVE\s+)?|,\s*)([\"`]?[a-zA-Z_][a-zA-Z0-9_]*[\"`]?)\s+AS\s*\(",
    re.IGNORECASE,
)
_EXTRACT_TRIM_RE = re.compile(r"\b(?:EXTRACT|TRIM|SUBSTRING)\s*\([^()]*\)", re.IGNORECASE)
_FROM_JOIN_TABLE_RE = re.compile(r"\b(?:FROM|JOIN)\s+(?!\()([\"`a-zA-Z0-9_\.]+)", re.IGNORECASE)
_LIMIT_CLAUSE_RE = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)


def _serialize_cell(value: Any) -> Any:
    """将数据库返回值安全转换为 JSON 可序列化类型"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bytes):
        return f"<binary {len(value)} bytes>"
    if isinstance(value, (list, dict)):
        return value
    return str(value)


def _sanitize_sql_for_scan(sql: str) -> str:
    """将单引号字符串字面量替换为占位空串，避免 `WHERE notes = 'update'` 误触发关键字拦截"""
    return _STRING_LITERAL_RE.sub("''", sql)


def validate_readonly_sql(sql: str) -> str:
    """
    严格校验只读 SQL 安全性，返回去除末尾单分号后的干净 SQL 字符串。
    校验失败抛出 ValueError（由服务层/路由层映射为 HTTP 400）。
    """
    if not sql or not sql.strip():
        raise ValueError("SQL 语句不能为空")

    raw_sql = sql.strip()

    # 1. 拦截 SQL 注释（防绕过与注入）
    if "--" in raw_sql or "/*" in raw_sql or "*/" in raw_sql:
        raise ValueError("SQL 中不允许包含注释符号")

    # 2. 仅允许剥离末尾一个分号，禁止多语句堆叠
    cleaned_sql = raw_sql[:-1].strip() if raw_sql.endswith(";") else raw_sql
    if not cleaned_sql:
        raise ValueError("SQL 语句不能为空")

    sanitized_sql = _sanitize_sql_for_scan(cleaned_sql)
    if ";" in sanitized_sql:
        raise ValueError("不允许多条 SQL 语句同时执行")

    # 3. 必须以 SELECT 或 WITH 开头
    upper_sanitized = sanitized_sql.upper().lstrip()
    if not (upper_sanitized.startswith("SELECT") or upper_sanitized.startswith("WITH")):
        raise ValueError("仅允许执行只读 SELECT / WITH 查询语句")

    # 4. 单词边界拦截写操作与危险函数（不误杀 created_at / updated_at 等列名）
    bad_kw = _FORBIDDEN_KEYWORD_RE.search(sanitized_sql)
    if bad_kw:
        raise ValueError(f"SQL 包含禁止的危险关键字或函数: {bad_kw.group(1).upper()}")

    # 5. 拦截受保护的系统表与元数据 schema
    lower_sanitized = sanitized_sql.lower()
    for forbidden in ("information_schema", "pg_catalog", "pg_class", "pg_tables", "pg_user", "pg_shadow", "sqlite_master", "sqlite_schema"):
        if re.search(rf"\b{re.escape(forbidden)}\b", lower_sanitized):
            raise ValueError(f"禁止访问系统元数据表或模式: {forbidden}")

    # 6. 提取 CTE 别名，并强校验所有 FROM / JOIN 引用表均在白名单内
    cte_names: Set[str] = set()
    for match in _CTE_NAME_RE.finditer(sanitized_sql):
        cte_names.add(match.group(1).strip('"`').lower())

    scan_without_funcs = _EXTRACT_TRIM_RE.sub("", sanitized_sql)
    referenced_tables = _FROM_JOIN_TABLE_RE.findall(scan_without_funcs)
    for raw_table in referenced_tables:
        # 剥离可选的引号和 schema 前缀（如 "public"."industry_stats"）
        parts = [p.strip('"`') for p in raw_table.split(".") if p.strip('"`')]
        if not parts:
            continue
        if len(parts) > 2:
            raise ValueError(f"非法的表引用: {raw_table}")
        if len(parts) == 2 and parts[0].lower() != "public":
            raise ValueError(f"禁止访问非 public 模式: {raw_table}")
        table_name = parts[-1].lower()
        if table_name in cte_names:
            continue
        if table_name in FORBIDDEN_TABLES_AND_SCHEMAS or table_name not in ALLOWED_INDUSTRY_TABLE_SET:
            raise ValueError(f"不允许查询的表: {table_name}（仅允许访问: {', '.join(ALLOWED_INDUSTRY_TABLES)}）")

    return cleaned_sql


# ==================== 示例数据种子（幂等） ====================

def _build_seed_stats() -> List[Dict[str, Any]]:
    return [
        # 智慧交通 - 市场规模与预测
        {"industry_name": "智慧交通", "metric_name": "市场规模", "metric_value": 2850, "unit": "亿元", "year": 2023, "quarter": None, "region": "全国", "source": "中国智能交通协会"},
        {"industry_name": "智慧交通", "metric_name": "市场规模", "metric_value": 3200, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "中国智能交通协会"},
        {"industry_name": "智慧交通", "metric_name": "市场规模预测", "metric_value": 3680, "unit": "亿元", "year": 2025, "quarter": None, "region": "全国", "source": "中国智能交通协会"},
        # 智慧交通 - 增长率
        {"industry_name": "智慧交通", "metric_name": "同比增长率", "metric_value": 12.3, "unit": "%", "year": 2024, "quarter": None, "region": "全国", "source": "国家统计局"},
        {"industry_name": "智慧交通", "metric_name": "同比增长率", "metric_value": 15.0, "unit": "%", "year": 2025, "quarter": None, "region": "全国", "source": "国家统计局"},
        # 智慧交通 - 细分市场
        {"industry_name": "智慧交通", "metric_name": "智能公交市场规模", "metric_value": 580, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "艾瑞咨询"},
        {"industry_name": "智慧交通", "metric_name": "智慧高速市场规模", "metric_value": 720, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "艾瑞咨询"},
        {"industry_name": "智慧交通", "metric_name": "车路协同市场规模", "metric_value": 450, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "艾瑞咨询"},
        {"industry_name": "智慧交通", "metric_name": "智慧停车市场规模", "metric_value": 380, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "艾瑞咨询"},
        {"industry_name": "智慧交通", "metric_name": "交通大脑市场规模", "metric_value": 520, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "艾瑞咨询"},
        # 智慧交通 - 投资与区域
        {"industry_name": "智慧交通", "metric_name": "固定资产投资", "metric_value": 1850, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "交通运输部"},
        {"industry_name": "智慧交通", "metric_name": "研发投入", "metric_value": 320, "unit": "亿元", "year": 2024, "quarter": None, "region": "全国", "source": "工信部"},
        {"industry_name": "智慧交通", "metric_name": "市场规模", "metric_value": 680, "unit": "亿元", "year": 2024, "quarter": None, "region": "华东地区", "source": "中国智能交通协会"},
        {"industry_name": "智慧交通", "metric_name": "市场规模", "metric_value": 520, "unit": "亿元", "year": 2024, "quarter": None, "region": "华南地区", "source": "中国智能交通协会"},
        {"industry_name": "智慧交通", "metric_name": "市场规模", "metric_value": 480, "unit": "亿元", "year": 2024, "quarter": None, "region": "华北地区", "source": "中国智能交通协会"},
        # 智慧交通 - 季度营收
        {"industry_name": "智慧交通", "metric_name": "营收", "metric_value": 720, "unit": "亿元", "year": 2024, "quarter": 1, "region": "全国", "source": "行业协会"},
        {"industry_name": "智慧交通", "metric_name": "营收", "metric_value": 780, "unit": "亿元", "year": 2024, "quarter": 2, "region": "全国", "source": "行业协会"},
        {"industry_name": "智慧交通", "metric_name": "营收", "metric_value": 850, "unit": "亿元", "year": 2024, "quarter": 3, "region": "全国", "source": "行业协会"},
        {"industry_name": "智慧交通", "metric_name": "营收", "metric_value": 850, "unit": "亿元", "year": 2024, "quarter": 4, "region": "全国", "source": "行业协会"},
        # 智慧交通 - 综合指标
        {"industry_name": "智慧交通", "metric_name": "从业人员数量", "metric_value": 85, "unit": "万人", "year": 2024, "quarter": None, "region": "全国", "source": "人社部"},
        {"industry_name": "智慧交通", "metric_name": "企业数量", "metric_value": 3200, "unit": "家", "year": 2024, "quarter": None, "region": "全国", "source": "工商总局"},
        {"industry_name": "智慧交通", "metric_name": "专利申请数", "metric_value": 12500, "unit": "件", "year": 2024, "quarter": None, "region": "全国", "source": "国家知识产权局"},
        # 新能源汽车与基础设施（覆盖多行业查询演示）
        {"industry_name": "新能源汽车", "metric_name": "销量", "metric_value": 949.5, "unit": "万辆", "year": 2023, "quarter": None, "region": "全国", "source": "中国汽车工业协会"},
        {"industry_name": "新能源汽车", "metric_name": "销量", "metric_value": 1200.0, "unit": "万辆", "year": 2024, "quarter": None, "region": "全国", "source": "中国汽车工业协会", "notes": "预测数据"},
        {"industry_name": "新能源汽车", "metric_name": "市场渗透率", "metric_value": 35.8, "unit": "%", "year": 2023, "quarter": None, "region": "全国", "source": "乘联会"},
        {"industry_name": "新能源汽车", "metric_name": "市场渗透率", "metric_value": 45.0, "unit": "%", "year": 2024, "quarter": None, "region": "全国", "source": "乘联会", "notes": "预测数据"},
        {"industry_name": "动力电池", "metric_name": "装车量", "metric_value": 387.7, "unit": "GWh", "year": 2023, "quarter": None, "region": "全国", "source": "中国汽车动力电池产业创新联盟"},
        {"industry_name": "充电桩", "metric_name": "保有量", "metric_value": 859.6, "unit": "万台", "year": 2023, "quarter": None, "region": "全国", "source": "中国充电联盟"},
    ]


def _build_seed_companies() -> List[Dict[str, Any]]:
    return [
        # 智慧交通重点企业
        {"company_name": "海康威视", "stock_code": "002415.SZ", "industry": "智慧交通", "sub_industry": "智能监控", "revenue": 893.5, "net_profit": 141.2, "gross_margin": 44.3, "market_cap": 3200.0, "employees": 52000, "market_share": 15.2, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "大华股份", "stock_code": "002236.SZ", "industry": "智慧交通", "sub_industry": "智能监控", "revenue": 328.6, "net_profit": 28.5, "gross_margin": 38.6, "market_cap": 620.0, "employees": 18000, "market_share": 8.5, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "千方科技", "stock_code": "002373.SZ", "industry": "智慧交通", "sub_industry": "交通信息化", "revenue": 85.2, "net_profit": 5.8, "gross_margin": 32.1, "market_cap": 180.0, "employees": 6500, "market_share": 5.2, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "易华录", "stock_code": "300212.SZ", "industry": "智慧交通", "sub_industry": "数据存储", "revenue": 42.3, "net_profit": 2.1, "gross_margin": 28.5, "market_cap": 95.0, "employees": 3200, "market_share": 3.8, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "银江技术", "stock_code": "300020.SZ", "industry": "智慧交通", "sub_industry": "智慧城市", "revenue": 38.6, "net_profit": 1.5, "gross_margin": 25.2, "market_cap": 75.0, "employees": 2800, "market_share": 2.5, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "金溢科技", "stock_code": "002869.SZ", "industry": "智慧交通", "sub_industry": "ETC", "revenue": 28.5, "net_profit": 3.2, "gross_margin": 42.1, "market_cap": 68.0, "employees": 1800, "market_share": 4.2, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "万集科技", "stock_code": "300552.SZ", "industry": "智慧交通", "sub_industry": "ETC", "revenue": 22.1, "net_profit": 2.5, "gross_margin": 38.5, "market_cap": 52.0, "employees": 1500, "market_share": 3.5, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "皖通科技", "stock_code": "002331.SZ", "industry": "智慧交通", "sub_industry": "高速公路信息化", "revenue": 18.6, "net_profit": 1.2, "gross_margin": 28.3, "market_cap": 35.0, "employees": 1200, "market_share": 2.8, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "中远海科", "stock_code": "002401.SZ", "industry": "智慧交通", "sub_industry": "港口信息化", "revenue": 15.8, "net_profit": 1.8, "gross_margin": 35.2, "market_cap": 42.0, "employees": 980, "market_share": 2.2, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "四维图新", "stock_code": "002405.SZ", "industry": "智慧交通", "sub_industry": "高精地图", "revenue": 32.5, "net_profit": -2.1, "gross_margin": 45.6, "market_cap": 185.0, "employees": 3500, "market_share": 6.8, "year": 2024, "quarter": 3, "data_source": "公司财报"},
        {"company_name": "蘑菇车联", "stock_code": "未上市", "industry": "智慧交通", "sub_industry": "车路协同", "revenue": 8.5, "net_profit": -3.2, "gross_margin": 25.0, "market_cap": None, "employees": 1200, "market_share": 1.5, "year": 2024, "quarter": 3, "data_source": "企业公告"},
        {"company_name": "希迪智驾", "stock_code": "未上市", "industry": "智慧交通", "sub_industry": "自动驾驶", "revenue": 5.2, "net_profit": -2.8, "gross_margin": 18.5, "market_cap": None, "employees": 800, "market_share": 0.8, "year": 2024, "quarter": 3, "data_source": "企业公告"},
        {"company_name": "海康威视", "stock_code": "002415.SZ", "industry": "智慧交通", "sub_industry": "智能监控", "revenue": 831.2, "net_profit": 128.5, "gross_margin": 43.8, "market_cap": 2850.0, "employees": 48000, "market_share": 14.5, "year": 2023, "quarter": 4, "data_source": "公司财报"},
        {"company_name": "大华股份", "stock_code": "002236.SZ", "industry": "智慧交通", "sub_industry": "智能监控", "revenue": 305.2, "net_profit": 25.2, "gross_margin": 37.2, "market_cap": 550.0, "employees": 16500, "market_share": 8.0, "year": 2023, "quarter": 4, "data_source": "公司财报"},
        # 新能源汽车与电池代表企业
        {"company_name": "比亚迪", "stock_code": "002594.SZ", "industry": "新能源汽车", "sub_industry": "整车制造", "revenue": 6023.15, "net_profit": 300.41, "gross_margin": 20.2, "market_cap": 7800.0, "employees": 703000, "market_share": 35.0, "year": 2023, "quarter": 4, "data_source": "年报"},
        {"company_name": "宁德时代", "stock_code": "300750.SZ", "industry": "动力电池", "sub_industry": "电池制造", "revenue": 4009.17, "net_profit": 441.21, "gross_margin": 22.9, "market_cap": 9500.0, "employees": 124000, "market_share": 43.11, "year": 2023, "quarter": 4, "data_source": "年报"},
        {"company_name": "理想汽车", "stock_code": "LI", "industry": "新能源汽车", "sub_industry": "整车制造", "revenue": 1238.5, "net_profit": 118.1, "gross_margin": 22.2, "market_cap": 2100.0, "employees": 31591, "market_share": 5.0, "year": 2023, "quarter": 4, "data_source": "年报"},
        {"company_name": "蔚来汽车", "stock_code": "NIO", "industry": "新能源汽车", "sub_industry": "整车制造", "revenue": 556.18, "net_profit": -207.2, "gross_margin": 5.5, "market_cap": 850.0, "employees": 32000, "market_share": 3.5, "year": 2023, "quarter": 4, "data_source": "年报"},
    ]


def _build_seed_policies() -> List[Dict[str, Any]]:
    return [
        {"policy_name": "交通强国建设纲要", "policy_number": "中发〔2019〕39号", "department": "中共中央、国务院", "level": "国家级", "publish_date": date(2019, 9, 19), "effective_date": date(2019, 9, 19), "category": "发展规划", "industry": "智慧交通", "summary": "明确到2035年基本建成交通强国，推动大数据、互联网、人工智能与交通行业深度融合。", "impact_level": "重大"},
        {"policy_name": "智能汽车创新发展战略", "policy_number": "发改产业〔2020〕202号", "department": "国家发展改革委等11部门", "level": "国家级", "publish_date": date(2020, 2, 24), "effective_date": date(2020, 2, 24), "category": "发展战略", "industry": "智慧交通", "summary": "到2025年实现有条件自动驾驶的智能汽车达到规模化生产。", "impact_level": "重大"},
        {"policy_name": "数字交通发展规划纲要", "policy_number": "交规划发〔2019〕115号", "department": "交通运输部", "level": "国家级", "publish_date": date(2019, 7, 25), "effective_date": date(2019, 7, 25), "category": "发展规划", "industry": "智慧交通", "summary": "到2025年交通运输基础设施和运载装备全要素、全周期的数字化升级迈出新步伐。", "impact_level": "重大"},
        {"policy_name": "关于促进道路交通自动驾驶技术发展和应用的指导意见", "policy_number": "交公路发〔2020〕123号", "department": "交通运输部", "level": "国家级", "publish_date": date(2020, 12, 23), "effective_date": date(2020, 12, 23), "category": "技术规范", "industry": "智慧交通", "summary": "鼓励有条件的地方开展自动驾驶车辆共享、摆渡接驳、智能泊车等试运行及商业运营服务。", "impact_level": "重大"},
        {"policy_name": "十四五现代综合交通运输体系发展规划", "policy_number": "国发〔2022〕2号", "department": "国务院", "level": "国家级", "publish_date": date(2022, 1, 18), "effective_date": date(2022, 1, 18), "category": "发展规划", "industry": "智慧交通", "summary": "到2025年综合交通运输基本实现一体化融合发展，智能化、绿色化取得实质性突破。", "impact_level": "重大"},
        {"policy_name": "关于推动城市公共交通优先发展的实施意见", "policy_number": "交运发〔2023〕85号", "department": "交通运输部", "level": "国家级", "publish_date": date(2023, 6, 15), "effective_date": date(2023, 7, 1), "category": "实施意见", "industry": "智慧交通", "summary": "推进公交智能化建设，提升公交运营效率，鼓励发展需求响应式公交服务。", "impact_level": "一般"},
        {"policy_name": "智慧城市基础设施与智能网联汽车协同发展试点通知", "policy_number": "建城〔2021〕30号", "department": "住建部、工信部", "level": "国家级", "publish_date": date(2021, 5, 6), "effective_date": date(2021, 5, 6), "category": "试点通知", "industry": "智慧交通", "summary": "确定北京、上海、广州等16个城市为智慧城市基础设施与智能网联汽车协同发展试点城市。", "impact_level": "重大"},
        {"policy_name": "车联网（智能网联汽车）产业发展行动计划", "policy_number": "工信部联科〔2018〕283号", "department": "工业和信息化部", "level": "国家级", "publish_date": date(2018, 12, 27), "effective_date": date(2018, 12, 27), "category": "行动计划", "industry": "智慧交通", "summary": "到2020年车联网用户渗透率达到30%以上，新车驾驶辅助系统(L2)搭载率达到30%以上。", "impact_level": "重大"},
        {"policy_name": "关于加快推进ETC应用发展的指导意见", "policy_number": "交公路发〔2019〕68号", "department": "交通运输部", "level": "国家级", "publish_date": date(2019, 5, 16), "effective_date": date(2019, 5, 16), "category": "指导意见", "industry": "智慧交通", "summary": "加快推进高速公路电子不停车快捷收费应用服务实施方案。", "impact_level": "一般"},
        {"policy_name": "广东省智慧交通十四五发展规划", "policy_number": "粤交规〔2022〕15号", "department": "广东省交通运输厅", "level": "省级", "publish_date": date(2022, 3, 20), "effective_date": date(2022, 3, 20), "category": "发展规划", "industry": "智慧交通", "summary": "到2025年广东省智慧交通发展水平进入全国前列，建成一批智慧公路、智慧港口示范项目。", "impact_level": "一般"},
        {"policy_name": "上海市智能网联汽车创新发展工作实施方案", "policy_number": "沪府办发〔2023〕12号", "department": "上海市人民政府", "level": "省级", "publish_date": date(2023, 8, 10), "effective_date": date(2023, 8, 10), "category": "实施方案", "industry": "智慧交通", "summary": "推进智能网联汽车在浦东新区开展创新应用，探索自动驾驶出租车、无人配送等商业化运营。", "impact_level": "一般"},
        {"policy_name": "北京市自动驾驶汽车条例", "policy_number": "北京市人大常委会公告〔2024〕1号", "department": "北京市人大常委会", "level": "省级", "publish_date": date(2024, 4, 26), "effective_date": date(2024, 7, 1), "category": "地方法规", "industry": "智慧交通", "summary": "全国首部自动驾驶地方立法，明确自动驾驶汽车上路权限、事故责任划分等关键问题。", "impact_level": "重大"},
        # 新能源汽车与充电桩核心政策
        {"policy_name": "关于延续和优化新能源汽车车辆购置税减免政策的公告", "policy_number": "财政部 税务总局 工业和信息化部公告2023年第10号", "department": "财政部、税务总局、工业和信息化部", "level": "国家级", "publish_date": date(2023, 6, 21), "effective_date": date(2024, 1, 1), "category": "财税政策", "industry": "新能源汽车", "summary": "延续新能源汽车购置税减免政策至2027年底，免征或减半征收车辆购置税。", "impact_level": "重大"},
        {"policy_name": "新能源汽车产业发展规划(2021-2035年)", "policy_number": "国办发〔2020〕39号", "department": "国务院办公厅", "level": "国家级", "publish_date": date(2020, 11, 2), "effective_date": date(2020, 11, 2), "category": "产业规划", "industry": "新能源汽车", "summary": "到2025年新能源汽车新车销售量达到汽车新车销售总量的20%左右。", "impact_level": "重大"},
        {"policy_name": "关于进一步构建高质量充电基础设施体系的指导意见", "policy_number": "国办发〔2023〕19号", "department": "国务院办公厅", "level": "国家级", "publish_date": date(2023, 6, 19), "effective_date": date(2023, 6, 19), "category": "基础设施", "industry": "充电桩", "summary": "到2030年基本建成覆盖广泛、规模适度、结构合理、功能完善的高质量充电基础设施体系。", "impact_level": "重大"},
    ]


def seed_industry_database(db: Session, force: bool = False) -> Dict[str, Any]:
    """
    幂等初始化行业示例数据。
    - `force=False`: 仅在三张表均为空（或某张表为空）时补齐对应数据；若三张表均已有数据则跳过并返回 `seeded=False`。
    - `force=True`: 清空三张行业表后重新写入全量示例数据。
    """
    seeded = False
    if force:
        db.query(IndustryStats).delete()
        db.query(CompanyData).delete()
        db.query(PolicyData).delete()
        db.flush()

    stats_count = int(db.execute(select(func.count()).select_from(IndustryStats)).scalar() or 0)
    if force or stats_count == 0:
        db.add_all(IndustryStats(**row) for row in _build_seed_stats())
        seeded = True

    company_count = int(db.execute(select(func.count()).select_from(CompanyData)).scalar() or 0)
    if force or company_count == 0:
        db.add_all(CompanyData(**row) for row in _build_seed_companies())
        seeded = True

    policy_count = int(db.execute(select(func.count()).select_from(PolicyData)).scalar() or 0)
    if force or policy_count == 0:
        db.add_all(PolicyData(**row) for row in _build_seed_policies())
        seeded = True

    if seeded:
        db.commit()

    return {
        "seeded": seeded,
        "industry_stats": int(db.execute(select(func.count()).select_from(IndustryStats)).scalar() or 0),
        "company_data": int(db.execute(select(func.count()).select_from(CompanyData)).scalar() or 0),
        "policy_data": int(db.execute(select(func.count()).select_from(PolicyData)).scalar() or 0),
    }


def seed_industry_database_if_empty() -> Dict[str, Any]:
    """供 FastAPI lifespan 启动时安全调用的幂等自举入口"""
    session_local = get_session_factory()
    with session_local() as db:
        return seed_industry_database(db, force=False)


# ==================== 跨方言数据库探索与只读 SQL 执行器 ====================

class DatabaseExplorerService:
    """行业数据库安全探索服务（仅暴露白名单业务表）"""

    @staticmethod
    def _ensure_allowed_table(table_name: str) -> str:
        normalized = (table_name or "").strip().lower()
        if not normalized or not _IDENTIFIER_RE.match(normalized) or normalized not in ALLOWED_INDUSTRY_TABLE_SET:
            raise AppException(
                f"不允许访问受保护的系统表或未知表: {table_name}",
                status_code=400,
                code="TABLE_NOT_ALLOWED",
            )
        return normalized

    @staticmethod
    def _dialect_name(db: Session) -> str:
        return db.get_bind().dialect.name

    def get_tables(self, db: Session) -> List[Dict[str, Any]]:
        """获取白名单内的行业数据表概览"""
        bind = db.get_bind()
        inspector = inspect(bind)
        existing_tables = set(inspector.get_table_names())
        dialect = self._dialect_name(db)

        tables: List[Dict[str, Any]] = []
        for table_name in ALLOWED_INDUSTRY_TABLES:
            if table_name not in existing_tables:
                continue
            columns = inspector.get_columns(table_name)
            row_count = int(db.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar() or 0)
            size = "N/A"
            if dialect == "postgresql":
                try:
                    size = str(
                        db.execute(
                            text("SELECT pg_size_pretty(pg_total_relation_size(quote_ident(:t)))"),
                            {"t": table_name},
                        ).scalar()
                        or "N/A"
                    )
                except Exception:
                    db.rollback()
                    size = "N/A"

            tables.append(
                {
                    "name": table_name,
                    "size": size,
                    "column_count": len(columns),
                    "row_count": row_count,
                }
            )
        return tables

    def get_table_schema(self, db: Session, table_name: str) -> Dict[str, Any]:
        """获取白名单表的列、主键与索引元数据（跨 PG / SQLite 通用）"""
        safe_table = self._ensure_allowed_table(table_name)
        inspector = inspect(db.get_bind())
        if not inspector.has_table(safe_table):
            raise AppException(f"数据表不存在: {safe_table}", status_code=404, code="TABLE_NOT_FOUND")

        raw_cols = inspector.get_columns(safe_table)
        columns = []
        for col in raw_cols:
            col_type = col.get("type")
            max_length = getattr(col_type, "length", None)
            columns.append(
                {
                    "name": col["name"],
                    "type": str(col_type),
                    "max_length": max_length if isinstance(max_length, int) else None,
                    "nullable": bool(col.get("nullable", True)),
                    "default": str(col["default"]) if col.get("default") is not None else None,
                }
            )

        pk_info = inspector.get_pk_constraint(safe_table) or {}
        primary_keys = list(pk_info.get("constrained_columns") or [])

        indexes = []
        for idx in inspector.get_indexes(safe_table):
            idx_cols = ", ".join(idx.get("column_names") or [])
            unique_tag = "UNIQUE " if idx.get("unique") else ""
            indexes.append(
                {
                    "name": str(idx.get("name") or ""),
                    "definition": f"CREATE {unique_tag}INDEX {idx.get('name')} ON {safe_table} ({idx_cols})",
                }
            )

        return {
            "table_name": safe_table,
            "columns": columns,
            "primary_keys": primary_keys,
            "indexes": indexes,
        }

    def get_table_data(
        self,
        db: Session,
        table_name: str,
        limit: int = 100,
        offset: int = 0,
        order_by: Optional[str] = None,
        order_dir: str = "asc",
    ) -> Dict[str, Any]:
        """分页浏览白名单表数据（校验排序列归属于目标表）"""
        safe_table = self._ensure_allowed_table(table_name)
        inspector = inspect(db.get_bind())
        if not inspector.has_table(safe_table):
            raise AppException(f"数据表不存在: {safe_table}", status_code=404, code="TABLE_NOT_FOUND")

        safe_limit = max(1, min(limit, 1000))
        safe_offset = max(0, offset)
        direction = "DESC" if (order_dir or "").strip().lower() == "desc" else "ASC"

        valid_cols = {c["name"] for c in inspector.get_columns(safe_table)}
        order_clause = ""
        if order_by:
            col_candidate = order_by.strip()
            if col_candidate not in valid_cols:
                raise AppException(f"非法的排序字段: {col_candidate}", status_code=400, code="INVALID_ORDER_COLUMN")
            order_clause = f' ORDER BY "{col_candidate}" {direction}'

        total = int(db.execute(text(f'SELECT COUNT(*) FROM "{safe_table}"')).scalar() or 0)
        query_sql = text(f'SELECT * FROM "{safe_table}"{order_clause} LIMIT :limit OFFSET :offset')
        result = db.execute(query_sql, {"limit": safe_limit, "offset": safe_offset})
        columns = list(result.keys())
        rows = [
            {col: _serialize_cell(row[i]) for i, col in enumerate(columns)}
            for row in result.fetchall()
        ]

        return {
            "table_name": safe_table,
            "columns": columns,
            "rows": rows,
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def execute_readonly_query(
        self,
        db: Session,
        sql: str,
        limit: int = 100,
        settings: Optional[Settings] = None,
    ) -> Dict[str, Any]:
        """执行经过严格白名单与词法校验的只读 SQL 查询"""
        cfg = settings or get_settings()
        safe_limit = max(1, min(limit, 1000))

        try:
            clean_sql = validate_readonly_sql(sql)
        except ValueError as exc:
            raise AppException(str(exc), status_code=400, code="SQL_SECURITY_VIOLATION") from exc

        # 自动补全 LIMIT，避免无限制全表拉取打爆内存
        sql_to_run = clean_sql
        if not _LIMIT_CLAUSE_RE.search(_sanitize_sql_for_scan(clean_sql)):
            sql_to_run = f"{clean_sql} LIMIT {safe_limit}"

        try:
            if self._dialect_name(db) == "postgresql":
                timeout_ms = max(500, int(cfg.sql_query_timeout_ms))
                db.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
            result = db.execute(text(sql_to_run))
            columns = list(result.keys())
            raw_rows = result.fetchmany(safe_limit)
            rows = [
                {col: _serialize_cell(row[i]) for i, col in enumerate(columns)}
                for row in raw_rows
            ]
            return {
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
            }
        except Exception as exc:
            db.rollback()
            logger.warning("只读 SQL 执行失败: %s | sql=%s", exc, sql_to_run)
            raise AppException(f"SQL 执行失败: {exc}", status_code=400, code="SQL_EXECUTION_ERROR") from exc


# ==================== Text2SQL 智能查询引擎 ====================

SCHEMA_DEFINITION = """
仅允许查询以下三张行业业务表：

1. industry_stats (行业统计数据表)
   - industry_name: VARCHAR, 行业名称（如：智慧交通、新能源汽车、动力电池、充电桩）
   - metric_name: VARCHAR, 指标名称（如：市场规模、市场规模预测、同比增长率、智能公交市场规模、智慧高速市场规模、车路协同市场规模、智慧停车市场规模、交通大脑市场规模、固定资产投资、研发投入、营收、销量、市场渗透率、装车量、保有量）
   - metric_value: FLOAT, 指标值
   - unit: VARCHAR, 单位（如：亿元、%、万辆、GWh、万台）
   - year: INTEGER, 年份（2023-2025）
   - quarter: INTEGER, 季度（1-4，可为空表示年度数据）
   - region: VARCHAR, 地区（如：全国、华东地区、华南地区、华北地区）
   - source: VARCHAR, 数据来源

2. company_data (企业财务与运营数据表)
   - company_name: VARCHAR, 企业名称（如：海康威视、大华股份、千方科技、易华录、银江技术、金溢科技、万集科技、皖通科技、中远海科、四维图新、比亚迪、宁德时代、理想汽车、蔚来汽车）
   - stock_code: VARCHAR, 股票代码（如：002415.SZ、002594.SZ、300750.SZ）
   - industry: VARCHAR, 所属行业（智慧交通、新能源汽车、动力电池）
   - sub_industry: VARCHAR, 细分行业
   - revenue: FLOAT, 营收(亿元)
   - net_profit: FLOAT, 净利润(亿元)
   - gross_margin: FLOAT, 毛利率(%)
   - market_cap: FLOAT, 市值(亿元)
   - employees: INTEGER, 员工数
   - market_share: FLOAT, 市场份额(%)
   - year: INTEGER, 年份
   - quarter: INTEGER, 季度

3. policy_data (行业政策法规数据表)
   - policy_name: VARCHAR, 政策名称
   - policy_number: VARCHAR, 政策文号
   - department: VARCHAR, 发布部门
   - level: VARCHAR, 政策级别（国家级/省级/市级）
   - publish_date: DATE, 发布日期
   - category: VARCHAR, 政策类别
   - industry: VARCHAR, 相关行业（智慧交通、新能源汽车、充电桩）
   - summary: TEXT, 政策摘要
   - impact_level: VARCHAR, 影响程度（重大/一般/轻微）
"""

_TEXT2SQL_PROMPT = """你是一个专业的 SQL 分析专家。请根据用户的自然语言问题，生成安全的只读 SQL 查询语句。

{schema}

用户问题: {question}
查询意图: {intent}

严格要求:
1. 只允许生成单条 SELECT 查询，禁止任何写操作或访问其他表
2. 结果限制在 100 条以内（显式加上 LIMIT）
3. 严禁包含 SQL 注释 (-- 或 /* */)
4. 仅返回 JSON 对象，不要附加额外解释文本

JSON 格式:
{{
  "sql": "SELECT ...",
  "explanation": "查询逻辑说明",
  "visualization_hint": "line/bar/pie/table/none",
  "confidence": 0.9
}}
"""


def _extract_json_object(content: str) -> Dict[str, Any]:
    """健壮解析 LLM 返回的 JSON（支持纯文本与 Markdown 代码块）"""
    text_body = (content or "").strip()
    if not text_body:
        raise ValueError("LLM 返回空响应")
    try:
        return json.loads(text_body)
    except json.JSONDecodeError:
        pass
    block_match = re.search(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", text_body)
    if block_match:
        try:
            return json.loads(block_match.group(1).strip())
        except json.JSONDecodeError:
            pass
    obj_match = re.search(r"\{[\s\S]*\}", text_body)
    if obj_match:
        return json.loads(obj_match.group(0))
    raise ValueError(f"无法从响应中提取有效 JSON: {text_body[:160]}")


def _safe_sql_literal(value: str) -> str:
    """转义规则引擎拼接的字符串值（剥离潜在危险字符）"""
    return value.replace("'", "''").replace(";", "").replace("--", "").replace("/*", "").replace("*/", "")


class Text2SQLService:
    """复用 FastAPI Session 的安全 Text2SQL 服务（LLM 主路径 + 规则引擎离线降级）"""

    KNOWN_COMPANIES = (
        "海康威视", "大华股份", "千方科技", "易华录", "银江技术",
        "金溢科技", "万集科技", "皖通科技", "中远海科", "四维图新",
        "蘑菇车联", "希迪智驾", "比亚迪", "宁德时代", "理想汽车", "蔚来汽车",
    )

    def __init__(
        self,
        settings: Optional[Settings] = None,
        explorer: Optional[DatabaseExplorerService] = None,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.explorer = explorer or DatabaseExplorerService()
        self._llm_client = llm_client

    def _get_llm_client(self) -> Optional[Any]:
        if self._llm_client is not None:
            return self._llm_client
        if not self.settings.dashscope_api_key:
            return None
        self._llm_client = OpenAI(
            api_key=self.settings.dashscope_api_key,
            base_url=self.settings.dashscope_base_url,
            timeout=20.0,
        )
        return self._llm_client

    def _generate_sql_with_llm_sync(self, question: str, intent: str) -> Dict[str, Any]:
        client = self._get_llm_client()
        if client is None:
            raise RuntimeError("未配置 DASHSCOPE_API_KEY")

        prompt = _TEXT2SQL_PROMPT.format(
            schema=SCHEMA_DEFINITION,
            question=question,
            intent=intent,
        )
        resp = client.chat.completions.create(
            model=self.settings.default_llm_model,
            messages=[
                {
                    "role": "system",
                    "content": "你是严谨的企业级 SQL 专家，仅输出合法的 JSON 对象，禁止写操作。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        content = resp.choices[0].message.content if resp.choices else ""
        parsed = _extract_json_object(content or "")
        return {
            "sql": str(parsed.get("sql") or "").strip(),
            "explanation": str(parsed.get("explanation") or "").strip(),
            "visualization_hint": str(parsed.get("visualization_hint") or "table"),
            "confidence": float(parsed.get("confidence", 0.85)),
        }

    def _generate_rule_based_sql(self, question: str, intent: str) -> Dict[str, Any]:
        """离线/无 Key 降级规则生成器（确保核心业务场景随时可用）"""
        q = question.strip()
        q_lower = q.lower()

        # 1. 指定企业查询
        matched_companies = [c for c in self.KNOWN_COMPANIES if c in q]
        if matched_companies:
            in_clause = ", ".join(f"'{_safe_sql_literal(c)}'" for c in matched_companies)
            return {
                "sql": (
                    "SELECT company_name, stock_code, industry, sub_industry, revenue, "
                    "net_profit, gross_margin, market_cap, market_share, year, quarter "
                    f"FROM company_data WHERE company_name IN ({in_clause}) "
                    "ORDER BY year DESC, quarter DESC LIMIT 20"
                ),
                "explanation": f"规则引擎降级生成：查询企业 {', '.join(matched_companies)} 的财务与市场数据",
                "visualization_hint": "bar" if len(matched_companies) > 1 else "table",
                "confidence": 0.72,
            }

        # 2. 政策查询
        if any(kw in q for kw in ("政策", "法规", "条例", "通知", "规划", "国务院", "交通部", "补贴", "购置税")):
            if "自动驾驶" in q:
                sql = (
                    "SELECT policy_name, policy_number, department, level, publish_date, impact_level, summary "
                    "FROM policy_data WHERE policy_name LIKE '%自动驾驶%' OR summary LIKE '%自动驾驶%' "
                    "ORDER BY publish_date DESC LIMIT 20"
                )
            elif "新能源" in q or "购置税" in q:
                sql = (
                    "SELECT policy_name, policy_number, department, level, publish_date, impact_level, summary "
                    "FROM policy_data WHERE industry = '新能源汽车' OR industry = '充电桩' "
                    "ORDER BY publish_date DESC LIMIT 20"
                )
            else:
                sql = (
                    "SELECT policy_name, policy_number, department, level, publish_date, industry, impact_level "
                    "FROM policy_data ORDER BY publish_date DESC LIMIT 20"
                )
            return {
                "sql": sql,
                "explanation": "规则引擎降级生成：按发布时间倒序检索相关行业政策",
                "visualization_hint": "table",
                "confidence": 0.70,
            }

        # 3. 企业对比/排名
        if any(kw in q for kw in ("企业", "公司", "营收", "利润", "市值", "毛利率", "份额", "排名", "头部")):
            industry_filter = ""
            if "新能源" in q:
                industry_filter = "WHERE industry = '新能源汽车' "
            elif "动力电池" in q or "电池" in q:
                industry_filter = "WHERE industry = '动力电池' "
            elif "智慧交通" in q or "智能交通" in q:
                industry_filter = "WHERE industry = '智慧交通' "
            order_col = "market_cap" if "市值" in q else ("net_profit" if "利润" in q else "revenue")
            return {
                "sql": (
                    "SELECT company_name, stock_code, industry, revenue, net_profit, gross_margin, "
                    "market_cap, market_share, year "
                    f"FROM company_data {industry_filter}"
                    f"ORDER BY {order_col} DESC LIMIT 20"
                ),
                "explanation": f"规则引擎降级生成：按 {order_col} 降序对比企业核心财务指标",
                "visualization_hint": "bar",
                "confidence": 0.70,
            }

        # 4. 行业统计（市场规模 / 趋势 / 细分市场 / 新能源）
        if "新能源" in q or "渗透率" in q or "销量" in q or "充电桩" in q:
            return {
                "sql": (
                    "SELECT industry_name, metric_name, metric_value, unit, year, region, source "
                    "FROM industry_stats WHERE industry_name IN ('新能源汽车', '动力电池', '充电桩') "
                    "ORDER BY year ASC LIMIT 30"
                ),
                "explanation": "规则引擎降级生成：查询新能源汽车、动力电池及充电桩核心统计指标",
                "visualization_hint": "line" if intent == "trend" else "bar",
                "confidence": 0.72,
            }

        if "细分" in q or "高速" in q or "车路协同" in q or "公交" in q or "停车" in q:
            return {
                "sql": (
                    "SELECT industry_name, metric_name, metric_value, unit, year, region, source "
                    "FROM industry_stats WHERE industry_name = '智慧交通' "
                    "AND metric_name LIKE '%市场规模%' ORDER BY metric_value DESC LIMIT 20"
                ),
                "explanation": "规则引擎降级生成：查询智慧交通及各细分市场规模",
                "visualization_hint": "bar",
                "confidence": 0.74,
            }

        if "市场规模" in q or "趋势" in q or "增长" in q or "智慧交通" in q or "营收" in q or "stats" in q_lower:
            return {
                "sql": (
                    "SELECT industry_name, metric_name, metric_value, unit, year, quarter, region, source "
                    "FROM industry_stats WHERE industry_name = '智慧交通' "
                    "ORDER BY year ASC, quarter ASC LIMIT 30"
                ),
                "explanation": "规则引擎降级生成：查询智慧交通行业市场规模、增长率及分项统计",
                "visualization_hint": "line" if ("趋势" in q or intent == "trend") else "bar",
                "confidence": 0.68,
            }

        return {
            "sql": (
                "SELECT industry_name, metric_name, metric_value, unit, year, region, source "
                "FROM industry_stats ORDER BY year DESC, metric_value DESC LIMIT 20"
            ),
            "explanation": "规则引擎降级生成：返回行业统计核心指标概览",
            "visualization_hint": "table",
            "confidence": 0.55,
        }

    async def query(self, db: Session, question: str, intent: str = "stats") -> Dict[str, Any]:
        """执行 Text2SQL 全链路：生成 -> 安全校验 -> 只读执行 -> 格式化返回"""
        q_clean = (question or "").strip()
        if not q_clean:
            return {
                "success": False,
                "sql": "",
                "explanation": "",
                "data": [],
                "columns": [],
                "visualization_hint": "none",
                "confidence": 0.0,
                "row_count": 0,
                "error": "查询问题不能为空",
            }

        # 1. 生成 SQL（优先 LLM，无 Key 或调用异常时平滑降级到规则引擎）
        generated: Optional[Dict[str, Any]] = None
        if self._get_llm_client() is not None:
            try:
                generated = await asyncio.to_thread(self._generate_sql_with_llm_sync, q_clean, intent)
            except Exception as exc:
                logger.warning("LLM 生成 SQL 失败，降级使用规则引擎: %s", exc)
                generated = None

        if generated is None:
            generated = self._generate_rule_based_sql(q_clean, intent)

        sql = generated.get("sql", "")
        if not sql:
            return {
                "success": False,
                "sql": "",
                "explanation": generated.get("explanation", "无法生成有效 SQL"),
                "data": [],
                "columns": [],
                "visualization_hint": "none",
                "confidence": generated.get("confidence", 0.0),
                "row_count": 0,
                "error": "无法生成有效 SQL",
            }

        # 2. 双重安全校验与执行（复用传入的 SQLAlchemy Session）
        try:
            exec_res = self.explorer.execute_readonly_query(db, sql=sql, limit=100, settings=self.settings)
        except AppException as exc:
            return {
                "success": False,
                "sql": sql,
                "explanation": generated.get("explanation", ""),
                "data": [],
                "columns": [],
                "visualization_hint": "none",
                "confidence": generated.get("confidence", 0.0),
                "row_count": 0,
                "error": f"SQL 安全或执行失败: {exc.message}",
            }

        return {
            "success": True,
            "sql": sql,
            "explanation": generated.get("explanation", ""),
            "data": exec_res["rows"],
            "columns": exec_res["columns"],
            "visualization_hint": generated.get("visualization_hint", "table"),
            "confidence": generated.get("confidence"),
            "row_count": exec_res["row_count"],
            "error": None,
        }


_explorer_service = DatabaseExplorerService()


def get_database_explorer() -> DatabaseExplorerService:
    return _explorer_service


def get_text2sql_service() -> Text2SQLService:
    return Text2SQLService()
