"""PolicyResearchAgent：ReAct 驱动的信贷政策/监管研究。

工作流：
1) 围绕 ctx.topic + extra_instructions 生成研究目标
2) 进入 ReAct 循环：Thought → web_search / fetch_url → Observation → ...
3) 让 LLM 输出 3-5 条 PolicyNote（标题/信源/日期/摘要/相关性/影响判断）
4) 把结果写入 ctx.policy_research，并把摘要追加到 ctx.rag_chunks，
   方便后续 AttributionAgent / WriterAgent 直接消费

如果 LLM 或搜索工具不可用（无 API Key、ddgs 未安装等），自动跳过且不抛错。
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List

from ..core.config import settings
from ..core.llm import llm
from ..core.schemas import AnalysisContext, PolicyNote
from ..core.state import jobs
from .base import BaseAgent
from .react_engine import ReActEngine, ReActStep
from .tools.url_fetch import fetch_url
from .tools.web_search import web_search


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是「信贷监管与政策研究员」。

工作风格：
- 优先关注权威来源：人民银行、金融监管总局（原银保监）、外管局、证监会、地方银保监局、国务院、新华社、人民网、官方政府门户、主流财经媒体（财新/财联社/21财经/经济观察报等）。
- 关注主题相关的：监管文件、办法、通知、答记者问、官方解读、行业自律规则、利率政策、风险分类、不良处置、消费金融管理办法等。
- 检索语言为中文，使用具体的政策关键词，不要泛泛搜索。
- 检索后，对最相关的 1-3 个权威链接调用 fetch_url 拿到正文，提炼关键条款与日期。
- 不要编造具体数值或文号；找不到时，宁可标注"未确认"。

每轮严格输出 ReAct JSON。"""


GOAL_TEMPLATE = """围绕主题「{topic}」开展信贷政策研究。
[受众] {audience}
[时间口径] {time_range}
[业务说明] {extra}

需要产出 3~5 条权威政策/监管动态的摘要（PolicyNote），
每条要包含：标题、信源（机构名+/+域名）、URL、发布日期（如能确认）、3-5 句要点摘要、与本主题的相关性（高/中/低）、对本主题的影响判断（短期/长期/正向/负向）。

策略建议：
1) 先用 web_search 拿到候选清单（至少 1-2 次不同关键词）
2) 选择 1-3 个最权威的链接 fetch_url 提取正文
3) 综合后用 final_answer 输出严格 JSON：
   {{"policy_notes": [
       {{"title": "...", "source": "...", "url": "...", "date": "YYYY-MM-DD 或 空",
         "summary": "...", "relevance": "高/中/低", "impact": "..."}}
     ]}}"""


class PolicyResearchAgent(BaseAgent):
    name = "policy"
    description = "ReAct 联网检索权威政策与监管动态，为分析提供政策解读。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not settings.ENABLE_POLICY_RESEARCH:
            await jobs.emit(ctx.job_id, self.name, "running", "已通过开关禁用政策研究，跳过")
            return ctx
        if not llm.available:
            await jobs.emit(ctx.job_id, self.name, "running", "LLM 未配置，跳过 ReAct 政策研究")
            return ctx

        # 自检：搜索工具可用性（按 .env 中配置的 provider 链顺序探测）
        probe = web_search("人民银行 货币政策", top_k=1)
        if not probe:
            await jobs.emit(
                ctx.job_id, self.name, "running",
                "搜索工具未就绪：建议在 .env 配置 BOCHA_API_KEY 或 TAVILY_API_KEY，"
                "并把 WEB_SEARCH_PROVIDER 设为 auto。已跳过政策研究。",
            )
            return ctx

        engine = ReActEngine(
            tools={
                "web_search": self._tool_web_search,
                "fetch_url": self._tool_fetch_url,
            },
            descriptions={
                "web_search": '在中文网络搜索权威政策/监管/财经新闻。参数：{"query": "搜索词", "top_k": 5}',
                "fetch_url": '抓取指定 URL 的正文，用于精读官方文件。参数：{"url": "https://..."}',
            },
            max_iter=int(settings.MAX_REACT_ITERATIONS),
            observation_truncate=1500,
        )

        goal = GOAL_TEMPLATE.format(
            topic=ctx.topic or "信贷业务",
            audience=ctx.audience or "管理层",
            time_range=ctx.time_range or "近 12 个月",
            extra=ctx.extra_instructions or "（无）",
        )

        # ReAct 循环放到线程，避免阻塞事件循环
        loop = asyncio.get_event_loop()
        step_events: List[ReActStep] = []

        def on_step(step: ReActStep) -> None:
            step_events.append(step)
            # 同步事件队列：从其他线程往 asyncio 队列发送
            try:
                asyncio.run_coroutine_threadsafe(
                    jobs.emit(
                        ctx.job_id, self.name, "running",
                        f"[Iter {step.iteration}] {step.action or 'final'} :: {step.thought[:80]}",
                        data={
                            "thought": step.thought[:200],
                            "action": step.action,
                            "iteration": step.iteration,
                        },
                    ),
                    loop,
                )
            except Exception:
                pass

        run = await loop.run_in_executor(None, lambda: engine.run(SYSTEM_PROMPT, goal, on_step=on_step))

        # 解析最终答案
        notes = self._parse_notes(run.answer)
        ctx.policy_research = notes
        ctx.react_traces = self._dump_trace(step_events)

        # 把政策摘要追加到 rag_chunks，让 AttributionAgent 直接复用
        for n in notes:
            ctx.rag_chunks.append({
                "category": "policies",
                "title": n.title,
                "source": n.source or n.url or "网络检索",
                "text": n.summary,
                "url": n.url,
                "date": n.date,
            })

        await jobs.emit(
            ctx.job_id, self.name, "completed",
            f"政策研究完成：{len(notes)} 条要点，{len(step_events)} 步 ReAct 推理",
            data={"notes": len(notes), "iterations": len(step_events)},
        )
        return ctx

    # ---------------- tool wrappers ----------------

    def _tool_web_search(self, query: str = "", top_k: int = 5) -> List[Dict[str, Any]]:
        if not query:
            return []
        return web_search(query, top_k=int(top_k or 5))

    def _tool_fetch_url(self, url: str = "") -> Dict[str, str]:
        return fetch_url(url, max_chars=4500)

    # ---------------- helpers ----------------

    def _parse_notes(self, raw_answer: str) -> List[PolicyNote]:
        if not raw_answer:
            return []
        text = raw_answer.strip()
        # 兼容三种返回：纯 JSON / fenced / 文本中含 JSON
        try:
            obj = json.loads(text)
        except Exception:
            try:
                start = text.find("{")
                end = text.rfind("}")
                if start >= 0 and end > start:
                    obj = json.loads(text[start:end + 1])
                else:
                    return []
            except Exception:
                return []

        items = obj.get("policy_notes") or obj.get("notes") or []
        out: List[PolicyNote] = []
        for it in items[:6]:
            if not isinstance(it, dict):
                continue
            try:
                out.append(PolicyNote(
                    title=str(it.get("title") or "").strip()[:160] or "未命名",
                    source=str(it.get("source") or "").strip()[:100],
                    url=(str(it.get("url") or "").strip() or None),
                    date=(str(it.get("date") or "").strip() or None),
                    summary=str(it.get("summary") or "").strip()[:600],
                    relevance=str(it.get("relevance") or "中").strip()[:4],
                    impact=(str(it.get("impact") or "").strip() or None),
                ))
            except Exception as e:
                logger.warning("invalid policy note skipped: %s", e)
        return out

    def _dump_trace(self, steps: List[ReActStep]) -> List[Dict[str, Any]]:
        out = []
        for s in steps:
            out.append({
                "iteration": s.iteration,
                "thought": s.thought,
                "action": s.action,
                "action_input": s.action_input,
                "observation": (s.observation[:500] + "…") if s.observation and len(s.observation) > 500 else s.observation,
                "is_final": s.is_final,
                "error": s.error,
            })
        return out

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {
            "notes": len(ctx.policy_research),
            "iterations": len(ctx.react_traces),
        }
