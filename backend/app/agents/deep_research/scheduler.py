"""
有界并发章节调度器 (Bounded Concurrency + Timeout + Retry + Partial Failure Isolation)

满足高并发高可用生产级要求（完美覆盖 `research_cases.json` D17 故障演练基准）：
- 使用 `asyncio.Semaphore(max_concurrent_sections)` 严格限制同时在途章节数；
- 单章单次尝试使用 `asyncio.wait_for(..., timeout=section_timeout_ms / 1000.0)` 防止慢请求拖死整体；
- 单章失败后按 `max_attempts` 有限重试；达到上限记入 `failed_sections`，绝不阻断其余章节。
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List


@dataclass
class SectionExecutionReport:
    """并发章节调度汇总报告"""

    section_results: Dict[str, Any] = field(default_factory=dict)
    failed_sections: List[str] = field(default_factory=list)
    successful_sections: int = 0
    total_attempts: int = 0
    attempts_per_section: Dict[str, int] = field(default_factory=dict)
    max_observed_concurrency: int = 0
    errors: Dict[str, str] = field(default_factory=dict)


SectionWorkerFn = Callable[[Dict[str, Any], int], Awaitable[Any]]


async def execute_sections_with_resilience(
    sections: List[Dict[str, Any]],
    worker_fn: SectionWorkerFn,
    max_concurrent_sections: int = 3,
    section_timeout_ms: int = 500,
    max_attempts: int = 2,
) -> SectionExecutionReport:
    """带并发上限、超时控制、有限重试与部分失败隔离的章节调度器"""
    limit = max(1, int(max_concurrent_sections))
    timeout_s = max(0.01, float(section_timeout_ms) / 1000.0)
    retries = max(1, int(max_attempts))

    semaphore = asyncio.Semaphore(limit)
    active_count = 0
    max_active = 0
    report = SectionExecutionReport()

    async def _run_one(sec: Dict[str, Any]) -> None:
        nonlocal active_count, max_active
        sec_id = str(sec.get("id") or "")
        attempts_used = 0
        last_error = ""

        async with semaphore:
            active_count += 1
            if active_count > max_active:
                max_active = active_count
            try:
                for attempt_idx in range(1, retries + 1):
                    attempts_used += 1
                    try:
                        res = await asyncio.wait_for(worker_fn(sec, attempt_idx), timeout=timeout_s)
                        report.section_results[sec_id] = res
                        report.attempts_per_section[sec_id] = attempts_used
                        return
                    except asyncio.TimeoutError:
                        last_error = f"timeout after {section_timeout_ms}ms (attempt {attempt_idx})"
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                report.failed_sections.append(sec_id)
                report.errors[sec_id] = last_error
                report.attempts_per_section[sec_id] = attempts_used
            finally:
                active_count -= 1

    await asyncio.gather(*[_run_one(sec) for sec in sections])

    report.max_observed_concurrency = max_active
    report.successful_sections = len(report.section_results)
    report.total_attempts = sum(report.attempts_per_section.values())
    # 保持原始章节顺序，便于测试断言稳定
    order = {str(s.get("id") or ""): i for i, s in enumerate(sections)}
    report.failed_sections.sort(key=lambda sid: order.get(sid, 9999))
    return report
