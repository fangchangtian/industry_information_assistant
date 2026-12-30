"""
统一强类型配置中心 (Single Source of Truth)

解决原项目痛点：
1. 消除 service/config.py、config/llm_config.py 与散落各处的 os.getenv 碎片化读取；
2. 解决 import 顺序导致的 load_dotenv() 未生效问题；
3. 提供脱敏摘要输出，杜绝将数据库密码与 API Key 明文打印到控制台；
4. 原生支持独立库名 (industry_assistant_rebuild) 与键前缀隔离，安全复用同一套 Docker 中间件。
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote_plus

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# 定位 rebuild/backend/.env
BACKEND_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE_PATH = BACKEND_ROOT / ".env"


def _mask_secret(value: str) -> str:
    """对密钥/密码进行安全脱敏展示"""
    if not value:
        return "<empty>"
    if len(value) <= 8:
        return "***"
    return f"{value[:4]}...{value[-3:]}"


class Settings(BaseSettings):
    """全局应用配置（自动从环境变量及 .env 文件加载并做类型校验）"""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- 基础应用信息 ----
    app_name: str = "行业信息助手 (Rebuild)"
    app_env: str = "development"
    app_version: str = "2.0.0-rebuild"
    app_port: int = 8000
    log_level: str = "INFO"

    # ---- PostgreSQL 配置 ----
    database_url: Optional[str] = Field(
        default=None,
        description="显式指定数据库连接串（例如单元测试注入 sqlite:///...），为空则按 POSTGRES_* 自动拼接",
    )
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "postgres"
    postgres_password: str = "postgres123"
    postgres_db: str = "industry_assistant_rebuild"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_pool_recycle: int = 1800
    db_connect_timeout: int = 3

    # ---- Redis 配置 ----
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""
    redis_db: int = 0
    redis_key_prefix: str = "rebuild:"
    redis_socket_timeout: float = 2.0

    # ---- Milvus 向量库配置 ----
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_prefix: str = "rebuild_"

    # ---- JWT 安全认证 ----
    jwt_secret_key: str = "change-this-super-secret-key-in-production"
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 1440

    # ---- LLM & Embedding ----
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    history_compress_threshold: int = Field(4000, gt=0)
    history_retain_target: int = Field(2000, gt=0)
    summary_max_tokens: int = Field(800, gt=0)
    min_retain_turns: int = Field(2, ge=1)
    summary_max_retries: int = Field(2, ge=0, le=5)
    # 模型输入预算，部署时扣除输出预留和估算误差后配置
    chat_input_budget: int = Field(24000, gt=0)

    default_llm_model: str = "qwen-plus"
    reasoning_llm_model: str = "deepseek-v4"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024

    # ---- 文件存储与上传安全限制 ----
    upload_dir: str = str(BACKEND_ROOT / "storage" / "attachments")
    knowledge_upload_dir: str = str(BACKEND_ROOT / "storage" / "knowledge")
    max_upload_size_mb: int = 20

    # ---- RAG 分块与重排配置 ----
    rag_chunk_size: int = 500
    rag_chunk_overlap: int = 60
    rerank_model: str = "gte-rerank"

    # ---- 搜索与外部工具 ----
    sql_query_timeout_ms: int = 5000
    web_search_cache_ttl: int = 1800
    stock_cache_ttl: int = 60
    bocha_api_key: str = ""
    bocha_endpoint: str = "https://api.bochaai.com/v1/web-search"
    serper_api_key: str = ""
    juhe_stock_api_key: str = ""
    bid_app_code: str = ""
    bid_base_url: str = "https://bid.81api.com"
    bid_verify_ssl: bool = False
    bidding_cache_ttl: int = 1800
    docmind_access_key_id: str = ""
    docmind_access_key_secret: str = ""

    # ---- 资讯定时调度 ----
    enable_scheduler: bool = True
    scheduler_daily_hour: int = 12
    scheduler_daily_minute: int = 0

    @property
    def sqlalchemy_database_url(self) -> str:
        """业务数据库连接 URL（对特殊字符密码自动 URL 编码）"""
        if self.database_url:
            return self.database_url
        encoded_pwd = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{encoded_pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def sqlalchemy_admin_url(self) -> str:
        """PostgreSQL 默认维护库 URL（用于启动时自动创建隔离库 industry_assistant_rebuild）"""
        encoded_pwd = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg2://{self.postgres_user}:{encoded_pwd}"
            f"@{self.postgres_host}:{self.postgres_port}/postgres"
        )

    def masked_summary(self) -> Dict[str, Any]:
        """生成安全的脱敏配置快照，用于启动日志与诊断"""
        return {
            "app_name": self.app_name,
            "app_env": self.app_env,
            "postgres": f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db} (user={self.postgres_user})",
            "redis": f"{self.redis_host}:{self.redis_port}/{self.redis_db} (prefix={self.redis_key_prefix})",
            "milvus": f"{self.milvus_host}:{self.milvus_port} (prefix={self.milvus_collection_prefix})",
            "default_llm_model": self.default_llm_model,
            "dashscope_api_key": _mask_secret(self.dashscope_api_key),
            "bocha_api_key": _mask_secret(self.bocha_api_key),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取全局唯一 Settings 实例（带缓存）"""
    return Settings()
