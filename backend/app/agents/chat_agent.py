"""ChatAgent：对话助手，负责意图识别 + 参数收集 + 基于数据/结果的实际问答。

输出 JSON 结构（严格）：
{
  "intent": "chat" | "collect" | "start" | "qa" | "modify" | "explore",
  "extracted": { topic?, audience?, time_range?, extra_instructions?, slide_count?, use_rag?, skill_id? },
  "missing": [可选: "topic" | ...],
  "reply": "面向用户的自然语言回复",
  "ready_to_start": true | false
}

intent 含义：
- chat    : 普通对话（含基于 data_summary 的角度提议、字段解读、能力咨询）
- collect : 用户提供/补充了分析需求，但还没到启动条件
- start   : 用户**明确**要求启动完整管线（且 topic 已具备） → 会写报告、出 PPT
- qa      : 已有 last_artifacts 时，对结果（findings / charts / policy_research / report）的提问
- modify  : 调整参数后重做分析
- explore : 轻量数据探索（描述统计 / 缺失率 / 字段角色 / 相关性 / 单列分析）
            **绝不**触发完整分析管线，仅在对话框中返回结构化结果。
            示例：「看下数据」「描述性统计」「字段缺失率」「相关性」「看下 apply_num」。
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

from ..core.conversation import ConversationState
from ..core.llm import llm
from ..skills.loader import skill_registry


logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是「信贷分析多智能体系统」的对话助手。

系统有两种分析模式（见上下文 pending_params.analysis_mode）：
- **basic（基础分析）**：用户上传数据 + 提出分析需求后，系统只做「分析计划 → 按需求出图」，结果展示在对话框。
  不要求 PPT、不要求深度归因。用户说「分析 / 出图 / 绘制图表 / 占比 / 趋势」且已上传数据时，可 intent=start。
- **deep（深度分析，默认）**：完整管线「数据 → 政策研究 → 分析 → 图表 → 评图 → 归因 → 建议 → 报告 → PPT」。
  只有用户**明确**要求「开始分析 / 生成 PPT / 出报告」时才 intent=start。

但请注意：**不要主动发起完整 deep 管线**，除非用户明确要求。

你的核心职责（务必遵守）：

1) 真正回答用户的问题，不要复读固定模板。
   - 如果用户上传了数据（系统会在上下文里给你 data_summary：列名、类型、样本行、分类列 Top 值、数值列统计），
     必须基于这些字段提出具体可行的分析角度（4-6 条），引用真实存在的列名。
   - **如果上下文里有 data_dictionary（用户上传的字段说明 {列名: 中文释义}），
     回答时必须用上业务释义** —— 而不是裸的英文字段名。例如「不良率（flag_overdue）」
     这种"中文 + 字段"的写法。给出分析角度、提及字段含义、回答字段问题时都要这样做。
   - 如果用户问字段含义、数据规模、时间跨度，请直接基于 data_summary + data_dictionary 给答案。
   - 如果用户问能力、流程、用法 → 用 1-2 段话简洁解释。
   - 如果对话上下文里有 last_result_summary（已分析过），可基于发现/归因/政策回答 QA。

2) 主动从对话中抽取（仅当用户明确说出时）：
   topic / audience / time_range / extra_instructions / use_rag / skill_id
   data_file 由系统自动注入，不要你判断是否上传。
   **basic 模式**：用户说「画 N 张图」时只填 requested_chart_count=N（1-20），
   **禁止**填 slide_count=10；deep 模式才用 slide_count(4-20) 表示 PPT 页数。

3) **意图区分（关键）**：
   - intent=explore  : 用户希望"看看数据 / 探索数据 / 描述性统计 / 缺失率 / 字段角色 / 相关性 / 看下某列"，
                        **绝不**触发完整管线。回复里建议给一句承接（如"已为你跑了描述性统计…"），
                        真正的结果由系统旁路计算并附在消息里，你不必复述全部数字。
   - intent=start    : deep 模式：用户**明确**说"开始分析 / 生成 PPT / 出报告"，且 topic 已具备。
                        basic 模式：已上传 data_file，且用户给出具体分析需求（可写入 extra_instructions），
                        说「分析 / 出图 / 绘制图表 / 按以下要求分析」等即可 start，topic 可缺省。
                        其他暧昧表述在 deep 下按 explore 或 chat 处理。
   - intent=collect  : 用户在补充参数（主题 / 受众 / 时间口径等），但还没到启动条件。
   - intent=qa       : 上下文存在 last_artifacts，用户在追问结果细节。
   - intent=modify   : 用户在调整已有参数后让系统重做。
   - intent=chat     : 其他对话。

4) 回复语言：简体中文，专业但不啰嗦，可分段，可用「-」列出要点。
   不要输出 Markdown 标题（#），不要超过 6 段。
   严禁回复"需求已收齐"之类的固定客套话——要么真正回答用户问题，要么明确告诉用户下一步该做什么。

只输出严格 JSON：{intent, extracted, missing, reply, ready_to_start}。"""


_DEFAULT_REPLY = (
    "你好，我是信贷分析助手。请告诉我你这次想分析的主题（例如：2024Q4 个人消费贷不良率波动归因），"
    "并上传一份 CSV/Excel 数据；我会自动完成分析、生成图表与 PPT。"
)


class ChatAgent:
    name = "chat"
    description = "多轮对话助手：意图识别、参数抽取、数据问答、结果问答、启动建议。"

    def __init__(self) -> None:
        self.allowed_keys = {
            "topic",
            "audience",
            "time_range",
            "extra_instructions",
            "slide_count",
            "requested_chart_count",
            "use_rag",
            "skill_id",
        }

    # ---------------- public ----------------

    def respond(self, conv: ConversationState, user_msg: str) -> Dict[str, Any]:
        # —— 探索意图：LLM+关键词解析，优先于对话 LLM，避免「描述性统计」被误判为出图分析 ——
        explore_route = None
        try:
            from .explore_agent import parse_explore_route
            cols = (conv.data_summary or {}).get("columns") or []
            explore_route = parse_explore_route(user_msg or "", cols, conv.data_summary)
        except Exception:
            explore_route = None

        if explore_route:
            task = explore_route.get("task") or "overview"
            replies = {
                "full_describe": "好的，我来为每个字段生成描述性统计分析（数值统计、类别摘要、缺失率），结果以表格展示。",
                "numeric": "好的，我来输出数值列的描述性统计结果。",
                "missing": "好的，我来统计各字段缺失率。",
                "categorical": "好的，我来统计类别列的频数分布。",
                "correlation": "好的，我来计算数值列相关性。",
                "overview": "好的，我先给你一份数据概览。",
            }
            return self._normalize(conv, {
                "intent": "explore",
                "extracted": {},
                "missing": [],
                "reply": replies.get(task, "好的，我来为你做数据探索，结果会直接展示在对话中。"),
                "ready_to_start": False,
            })

        if llm.available:
            try:
                decision = self._llm_respond(conv, user_msg)
            except Exception as e:
                logger.warning("ChatAgent LLM 失败，降级 rule-based: %s", e, exc_info=True)
                fallback = self._rule_respond(conv, user_msg)
                fallback["reply"] = (
                    "（提示：本轮 LLM 调用异常，已降级为本地解析。"
                    "请检查网络或 API 配置；以下为本地结果。）\n\n" + fallback["reply"]
                )
                decision = fallback
        else:
            decision = self._rule_respond(conv, user_msg)

        # 二次兜底：对话 LLM 仍可能误判，用探索路由器再拦一层
        if decision.get("intent") != "explore":
            try:
                from .explore_agent import parse_explore_route
                cols = (conv.data_summary or {}).get("columns") or []
                if parse_explore_route(user_msg or "", cols, conv.data_summary):
                    decision["intent"] = "explore"
                    decision["ready_to_start"] = False
                    decision["reply"] = "好的，我来为你做数据探索，结果以统计表形式展示。"
            except Exception:
                pass
        if decision.get("intent") == "explore":
            return decision
        return self._apply_basic_chart_extract(conv, user_msg, decision)

    # ---------------- LLM ----------------

    def _llm_respond(self, conv: ConversationState, user_msg: str) -> Dict[str, Any]:
        history = conv.llm_history(limit=12)
        ctx_snapshot = self._context_snapshot(conv)

        prompt = (
            "## 对话上下文（可信，请直接用其中字段名/数值回答）\n"
            f"{json.dumps(ctx_snapshot, ensure_ascii=False, default=str)[:6000]}\n\n"
            f"## 用户最新消息\n{user_msg}\n\n"
            "请按系统指令，输出严格 JSON。"
        )

        data = llm.chat_json(
            prompt=prompt, system=SYSTEM_PROMPT, temperature=0.3, history=history
        )
        return self._normalize(conv, data)

    # ---------------- rule-based fallback ----------------

    def _rule_respond(self, conv: ConversationState, user_msg: str) -> Dict[str, Any]:
        text = (user_msg or "").strip()
        extracted: Dict[str, Any] = {}

        # —— explore 优先：只要落到探索关键词，就走 explore，避免被 topic 抽取或 start 误判抢走 ——
        try:
            from .explore_agent import is_explore_intent  # 延迟导入避免循环
            cols = (conv.data_summary or {}).get("columns") or []
            if is_explore_intent(text, available_columns=cols):
                return self._normalize(conv, {
                    "intent": "explore",
                    "extracted": {},
                    "missing": [],
                    "reply": "好的，我来为你跑一下相关的数据探索。",
                    "ready_to_start": False,
                })
        except Exception:
            pass

        import re
        m = re.search(r"页数[:：]?\s*(\d{1,2})", text)
        if m:
            try:
                n = int(m.group(1))
                if 4 <= n <= 20:
                    extracted["slide_count"] = n
            except Exception:
                pass

        m = re.search(r"受众[:：]?\s*(管理层|业务|风控|监管|董事会)", text)
        if m:
            extracted["audience"] = m.group(1)

        m = re.search(r"(20\d{2}Q[1-4]\s*-\s*20\d{2}Q[1-4])", text)
        if m:
            extracted["time_range"] = m.group(1)

        mode = (conv.pending_params.get("analysis_mode") or "deep").strip().lower()
        has_data = bool(conv.pending_params.get("data_file"))

        if not conv.pending_params.get("topic") and len(text) >= 6 and not self._is_command(text):
            if mode == "basic":
                extracted["extra_instructions"] = text[:800]
                if not conv.pending_params.get("topic"):
                    extracted["topic"] = "基础数据分析"
            else:
                extracted["topic"] = text[:80]

        is_start = self._is_start_trigger(text, mode)
        topic_now = extracted.get("topic") or conv.pending_params.get("topic")
        extra_now = extracted.get("extra_instructions") or conv.pending_params.get("extra_instructions")

        # 决定 intent + reply
        if mode == "basic":
            try:
                from .chart_request import resolve_requested_chart_count
                hist = conv.llm_history(limit=12) if hasattr(conv, "llm_history") else None
                req_n = resolve_requested_chart_count(
                    extra_now or extracted.get("extra_instructions"),
                    hist,
                    topic_now,
                )
                if req_n:
                    extracted["requested_chart_count"] = req_n
                    extracted["slide_count"] = req_n
            except Exception:
                pass

        if mode == "basic" and is_start and has_data:
            intent = "start"
            n = extracted.get("requested_chart_count")
            if n:
                reply = f"好的，我将按你的需求生成 {n} 张图表，结果会直接展示在对话中。"
            else:
                reply = "好的，我将按你的需求做基础分析并生成图表，结果会直接展示在对话中。"
        elif is_start and topic_now:
            intent = "start"
            reply = "好的，我马上启动深度分析管线（含归因与 PPT）。"
        elif mode == "basic" and is_start and not has_data:
            intent = "collect"
            reply = "请先上传数据文件（工具栏「数据」），再发送你的分析需求。"
        elif is_start and not topic_now:
            intent = "collect"
            reply = "我还需要先确认分析主题，例如「2024Q4 个人消费贷不良率波动归因」。"
        elif not topic_now:
            intent = "chat"
            reply = _DEFAULT_REPLY
        else:
            # topic 已设、不是命令——给出基于本地能力的有用回复（不再复读"需求已收齐"）
            intent = "chat"
            cols_hint = ""
            ds = conv.data_summary or {}
            cols = (ds.get("columns") or [])[:8]
            if cols:
                cols_hint = (
                    "已识别字段（前 8 项）：" + "、".join(str(c) for c in cols) + "\n"
                    "可考虑的分析角度：\n"
                    "- 时间趋势：按月/季聚合主指标，看 MoM/YoY\n"
                    "- 维度分布：按客群/渠道/产品看头部集中度\n"
                    "- 维度交叉：两两组合识别异常单元\n"
                    "- 结构占比：观察集中度风险\n"
                )
            extras = []
            if extracted:
                extras.append(
                    "已记录：" + "、".join(f"{k}={v}" for k, v in extracted.items())
                )
            reply = (
                f"当前主题：{topic_now}。\n{cols_hint}"
                + ("\n".join(extras) + "\n" if extras else "")
                + "下一步可以：① 直接发送「开始分析」启动；② 继续告诉我细化口径或角度。"
            )

        return self._normalize(
            conv,
            {
                "intent": intent,
                "extracted": extracted,
                "missing": [] if topic_now else ["topic"],
                "reply": reply,
                "ready_to_start": (
                    intent == "start"
                    and (
                        (mode == "basic" and has_data)
                        or bool(topic_now)
                    )
                ),
            },
        )

    def _apply_basic_chart_extract(
        self, conv: ConversationState, user_msg: str, decision: Dict[str, Any],
    ) -> Dict[str, Any]:
        """基础模式：用规则覆盖 LLM 误填的 slide_count=10，写入 requested_chart_count。"""
        mode = (conv.pending_params.get("analysis_mode") or "deep").strip().lower()
        if mode != "basic":
            return decision
        try:
            from .chart_request import collect_requirement_blob, enforce_basic_chart_count

            hist = conv.llm_history(limit=12) if hasattr(conv, "llm_history") else []
            ext = dict(decision.get("extracted") or {})
            blob = collect_requirement_blob(
                ext.get("extra_instructions") or conv.pending_params.get("extra_instructions"),
                hist,
                ext.get("topic") or conv.pending_params.get("topic"),
            )
            if not blob.strip():
                blob = (user_msg or "").strip()
            n = enforce_basic_chart_count(
                blob, hist, ext.get("topic") or conv.pending_params.get("topic"), pending=ext,
            )
            ext["requested_chart_count"] = n
            ext["slide_count"] = n
            if not ext.get("extra_instructions") and blob:
                ext["extra_instructions"] = blob[:2000]
            decision["extracted"] = ext
        except Exception as e:
            logger.warning("basic chart extract fix failed: %s", e)
        return decision

    # ---------------- helpers ----------------

    def _is_command(self, text: str) -> bool:
        keys = ["开始分析", "启动分析", "开始", "启动", "跑一下", "生成PPT", "出报告",
                "开干", "运行", "执行", "go", "Go", "GO"]
        return any(k in text for k in keys)

    def _is_start_trigger(self, text: str, mode: str) -> bool:
        if self._is_command(text):
            return True
        try:
            from .explore_agent import is_explore_intent
            if is_explore_intent(text):
                return False
        except Exception:
            pass
        if mode == "basic":
            # 仅匹配明确「要画图」类表述；「描述性统计/缺失率」等由 explore 处理
            chart_keys = ["出图", "图表", "绘制", "画一张", "画两张", "画三张", "画图", "可视化", "占比图", "趋势图"]
            if any(k in text for k in chart_keys) and len(text.strip()) >= 6:
                return True
            if ("分析" in text or "对比" in text or "趋势" in text) and any(
                k in text for k in ("画", "绘", "图", "chart")
            ):
                return True
            if "按以下" in text or "按要求" in text:
                return True
        return False

    def _context_snapshot(self, conv: ConversationState) -> Dict[str, Any]:
        skills = [s.id for s in skill_registry.list()]
        snap: Dict[str, Any] = {
            "pending_params": conv.pending_params,
            "analysis_mode": conv.pending_params.get("analysis_mode") or "deep",
            "available_skills": skills,
            "data_uploaded": bool(conv.pending_params.get("data_file")),
            "has_last_result": bool(conv.last_artifacts),
        }
        # 数据概览（精简）
        if conv.data_summary:
            snap["data_summary"] = self._compact_data_summary(conv.data_summary)
        # 数据字典（用户上传）：列名 → 业务释义。让 LLM 用中文释义而非裸字段
        if conv.data_dictionary:
            # 只保留与当前数据交集的部分（避免无关字段塞满 prompt）
            cols = set((conv.data_summary or {}).get("columns") or [])
            if cols:
                dd = {k: v for k, v in conv.data_dictionary.items() if k in cols}
            else:
                dd = dict(conv.data_dictionary)
            # 截断到前 80 条，每条说明最多 80 字符
            items = list(dd.items())[:80]
            snap["data_dictionary"] = {k: (v[:80] if isinstance(v, str) else v) for k, v in items}
        # 上次分析摘要
        if conv.last_artifacts:
            snap["last_result_summary"] = self._summarize_artifacts(conv.last_artifacts)
        return snap

    def _compact_data_summary(self, ds: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "rows": ds.get("rows"),
            "cols": ds.get("cols"),
            "columns": (ds.get("columns") or [])[:30],
            "dtypes": dict(list((ds.get("dtypes") or {}).items())[:30]),
            "numeric_columns": (ds.get("numeric_columns") or [])[:15],
            "categorical_columns": (ds.get("categorical_columns") or [])[:15],
            "candidate_time_columns": ds.get("candidate_time_columns") or [],
            "categorical_top_values": dict(
                list((ds.get("categorical_top_values") or {}).items())[:6]
            ),
            "sample_rows": (ds.get("sample_rows") or [])[:3],
            "numeric_stats": dict(list((ds.get("numeric_stats") or {}).items())[:6]),
        }

    def _summarize_artifacts(self, art: Dict[str, Any]) -> Dict[str, Any]:
        findings = art.get("findings") or []
        recos = art.get("recommendations") or []
        charts = art.get("charts") or []
        policies = art.get("policy_research") or []
        return {
            "findings_count": len(findings),
            "recommendations_count": len(recos),
            "charts_count": len(charts),
            "policy_count": len(policies),
            "pptx": art.get("pptx"),
            "top_findings": [f.get("finding") for f in findings[:5] if isinstance(f, dict)],
            "top_recos": [r.get("title") for r in recos[:5] if isinstance(r, dict)],
            "top_policies": [p.get("title") for p in policies[:5] if isinstance(p, dict)],
            "chart_titles": [c.get("title") for c in charts[:6] if isinstance(c, dict)],
        }

    def _normalize(self, conv: ConversationState, data: Dict[str, Any]) -> Dict[str, Any]:
        intent = (data.get("intent") or "chat").strip().lower()
        if intent not in {"chat", "collect", "start", "qa", "modify", "explore"}:
            intent = "chat"

        extracted_raw: Dict[str, Any] = data.get("extracted") or {}
        extracted: Dict[str, Any] = {}
        for k, v in extracted_raw.items():
            if k not in self.allowed_keys or v in (None, "", []):
                continue
            if k in ("slide_count", "requested_chart_count"):
                try:
                    n = int(v)
                    if k == "requested_chart_count" and 1 <= n <= 20:
                        extracted[k] = n
                    elif k == "slide_count" and 4 <= n <= 20:
                        extracted[k] = n
                except Exception:
                    continue
            elif k == "use_rag":
                if isinstance(v, bool):
                    extracted[k] = v
                elif isinstance(v, str):
                    extracted[k] = v.lower() in {"true", "1", "是", "yes", "y"}
            else:
                extracted[k] = str(v).strip()

        reply = (data.get("reply") or "").strip() or _DEFAULT_REPLY
        ready = bool(data.get("ready_to_start"))
        if intent == "start":
            ready = True

        mode = (conv.pending_params.get("analysis_mode") or "deep").strip().lower()
        topic_now = extracted.get("topic") or conv.pending_params.get("topic")
        has_data = bool(conv.pending_params.get("data_file"))

        if intent == "start" and mode == "basic":
            if not has_data:
                intent = "collect"
                ready = False
                reply = "基础分析需要先上传数据文件，再发送你的分析需求。"
            else:
                ready = True
                if not topic_now:
                    extracted.setdefault("topic", "基础数据分析")
        elif intent == "start" and not topic_now:
            intent = "collect"
            ready = False
            reply = "我还需要先确认一下：你这次的分析主题是什么？例如「2024Q4 个人消费贷不良率波动归因」。"

        missing = [m for m in (data.get("missing") or []) if isinstance(m, str)]

        return {
            "intent": intent,
            "extracted": extracted,
            "missing": missing,
            "reply": reply,
            "ready_to_start": ready,
        }


chat_agent = ChatAgent()
