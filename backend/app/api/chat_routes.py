"""多轮对话 API：会话创建、消息发送、文件上传（数据/知识库/Skill）、查询会话与消息。"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..agents.chat_agent import chat_agent
from ..agents.data_agent import DataAgent
from ..agents.data_utils import smart_read
from ..agents.explore_agent import explore_agent
from ..agents.orchestrator import orchestrator
from ..core.config import settings
from ..core.conversation import conversations
from ..core.schemas import AnalysisContext
from ..core.state import jobs
from .chat_utils import chunk_text, normalize_data_dictionary, sse


logger = logging.getLogger(__name__)


_data_agent = DataAgent()


router = APIRouter()


class CreateConvReq(BaseModel):
    title: Optional[str] = None
    analysis_mode: Optional[str] = "deep"  # basic | deep


class SendMessageReq(BaseModel):
    content: str
    auto_start: bool = True  # 当意图判定为 start 时自动启动分析
    analysis_mode: Optional[str] = None  # 若提供则覆盖会话当前模式


# ---------------- 会话基础 ----------------


@router.post("/conversations")
async def create_conversation(req: CreateConvReq):
    state = conversations.create(title=req.title)
    mode = (req.analysis_mode or "deep").strip().lower()
    if mode not in {"basic", "deep"}:
        mode = "deep"
    state.pending_params["analysis_mode"] = mode
    return {
        "conv_id": state.conv_id,
        "title": state.title,
        "created_at": state.created_at,
        "analysis_mode": mode,
    }


@router.patch("/conversations/{conv_id}/analysis-mode")
async def set_analysis_mode(conv_id: str, analysis_mode: str = "deep"):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    mode = (analysis_mode or "deep").strip().lower()
    if mode not in {"basic", "deep"}:
        raise HTTPException(400, "analysis_mode 必须是 basic 或 deep")
    state.pending_params["analysis_mode"] = mode
    return {"ok": True, "analysis_mode": mode, "pending_params": state.pending_params}


@router.get("/conversations")
async def list_conversations():
    return [s.to_brief() for s in conversations.list()]


@router.get("/conversations/{conv_id}")
async def get_conversation(conv_id: str):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    return {
        "conv_id": state.conv_id,
        "title": state.title,
        "created_at": state.created_at,
        "updated_at": state.updated_at,
        "pending_params": state.pending_params,
        "last_job_id": state.last_job_id,
        "messages": [m.to_dict() for m in state.messages if m.role != "system"],
    }


@router.delete("/conversations/{conv_id}")
async def delete_conversation(conv_id: str):
    ok = conversations.delete(conv_id)
    if not ok:
        raise HTTPException(404, "会话不存在")
    return {"ok": True}


# ---------------- 关联数据上传（写入会话） ----------------


@router.post("/conversations/{conv_id}/upload-data")
async def conv_upload_data(conv_id: str, file: UploadFile = File(...)):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    save = Path(settings.UPLOAD_DIR) / file.filename
    save.write_bytes(await file.read())
    state.pending_params["data_file"] = file.filename

    # 立刻读一遍数据，把 summary 写进会话，供 chat_agent 给 LLM 当上下文
    summary_meta: Dict[str, Any] = {}
    try:
        df = smart_read(save)
        if df is not None and not df.empty:
            summary = _data_agent._summarize(df)
            state.data_summary = summary
            summary_meta = {
                "rows": summary.get("rows"),
                "cols": summary.get("cols"),
                "columns_preview": (summary.get("columns") or [])[:10],
            }
    except Exception:
        pass

    msg = (
        f"已收到数据文件「{file.filename}」"
        + (f"，共 {summary_meta.get('rows')} 行 × {summary_meta.get('cols')} 列。" if summary_meta else "。")
        + "你可以让我「读数据并给出分析角度」、「描述主要字段」，或确认主题后发送「开始分析」。"
    )
    state.add(
        role="assistant",
        content=msg,
        meta={"event": "data_uploaded", "filename": file.filename, **summary_meta},
    )
    return {"ok": True, "filename": file.filename, "summary": summary_meta}


# ---------------- 数据字典上传 ----------------


@router.post("/conversations/{conv_id}/upload-dict")
async def conv_upload_dict(conv_id: str, file: UploadFile = File(...)):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    if not file.filename.lower().endswith(".json"):
        raise HTTPException(400, "请上传 JSON 文件")
    try:
        raw = (await file.read()).decode("utf-8", errors="replace")
        payload = json.loads(raw)
    except Exception as e:
        raise HTTPException(400, f"JSON 解析失败：{e}")

    mapping = normalize_data_dictionary(payload)
    if not mapping:
        raise HTTPException(400, "未从 JSON 中解析出任何「字段→说明」条目")

    state.data_dictionary = mapping

    # 若 data_summary 已经存在，把字典里能命中的字段做交叉提示
    matched: List[str] = []
    missing: List[str] = []
    if state.data_summary and state.data_summary.get("columns"):
        cols = set(state.data_summary.get("columns") or [])
        for k in mapping.keys():
            (matched if k in cols else missing).append(k)

    state.add(
        role="assistant",
        content=(
            f"已收到数据字典「{file.filename}」，共 {len(mapping)} 个字段说明。"
            + (f"\n其中 {len(matched)} 个字段匹配到了当前数据集，"
               f"{len(missing)} 个字段在当前数据中不存在（已忽略，可继续使用）。"
               if state.data_summary else "")
            + "\n后续分析、图表标题与解读将自动使用这些业务释义。"
        ),
        meta={
            "event": "dict_uploaded",
            "filename": file.filename,
            "entries": len(mapping),
            "matched": len(matched),
        },
    )
    return {
        "ok": True,
        "filename": file.filename,
        "entries": len(mapping),
        "matched": len(matched),
        "missing": len(missing),
        "sample": {k: mapping[k] for k in list(mapping.keys())[:5]},
    }


# ---------------- 设置 / 修改参数 ----------------


@router.post("/conversations/{conv_id}/params")
async def update_params(conv_id: str, params: Dict[str, Any]):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    allowed = {"topic", "audience", "time_range", "extra_instructions",
               "slide_count", "requested_chart_count", "use_rag", "skill_id", "data_file"}
    for k, v in (params or {}).items():
        if k in allowed:
            state.pending_params[k] = v
    return {"ok": True, "pending_params": state.pending_params}


# ---------------- 主对话端点 ----------------


def _apply_analysis_mode(state, mode: Optional[str]) -> str:
    """同步会话分析模式，返回规范化后的 mode。"""
    if mode:
        m = mode.strip().lower()
        if m in {"basic", "deep"}:
            state.pending_params["analysis_mode"] = m
    return (state.pending_params.get("analysis_mode") or "deep").strip().lower()


def _start_analysis(state) -> str:
    """根据会话累积参数启动一次分析，返回 job_id。

    产物会同时写入：
    - JobState.artifacts（供 /api/jobs/{id} 查询，前端结果面板使用）
    - ConversationState.last_artifacts（供下一轮对话上下文使用）
    """
    p = state.pending_params
    mode = (p.get("analysis_mode") or "deep").strip().lower()
    is_basic = mode == "basic"

    topic = p.get("topic") or ("基础数据分析" if is_basic else "信贷业务分析")
    job = jobs.create(topic, p.get("skill_id") if not is_basic else None)
    state.last_job_id = job.job_id
    state.last_artifacts = None

    convo_history = state.llm_history(limit=16) if hasattr(state, "llm_history") else []

    requested_chart_count = None
    slide_count = int(p.get("slide_count") or 10)
    if is_basic:
        from ..agents.chart_request import enforce_basic_chart_count
        requested_chart_count = enforce_basic_chart_count(
            p.get("extra_instructions"), convo_history, topic, pending=p,
        )
        slide_count = requested_chart_count
        p["requested_chart_count"] = requested_chart_count
        p["slide_count"] = slide_count

    ctx = AnalysisContext(
        job_id=job.job_id,
        topic=topic,
        analysis_mode=mode,
        skill_id=p.get("skill_id") if not is_basic else None,
        audience=p.get("audience") or "管理层",
        time_range=p.get("time_range"),
        extra_instructions=p.get("extra_instructions"),
        use_rag=False if is_basic else bool(p.get("use_rag", True)),
        slide_count=slide_count,
        requested_chart_count=requested_chart_count,
        data_path=p.get("data_file"),
        data_dictionary=dict(state.data_dictionary or {}),
        conversation_history=convo_history,
    )

    async def _run():
        try:
            final = await orchestrator.run(ctx)
            charts_dump = [c.model_dump() for c in final.charts]
            plan = final.analysis_plan

            if is_basic:
                summary = (plan or {}).get("intent_summary") or ""
                n_charts = len(final.charts)
                req_n = requested_chart_count
                if req_n:
                    done_line = (
                        f"基础分析已完成：按您的要求应出 {req_n} 张图，"
                        f"实际生成 {n_charts} 张。"
                    )
                    if n_charts > req_n:
                        done_line += "（已裁剪多余图表，若仍不符请刷新后重试。）"
                else:
                    done_line = f"基础分析已完成，共生成 {n_charts} 张图表。"
                artifacts = {
                    "analysis_mode": "basic",
                    "charts": charts_dump,
                    "analysis_plan": plan,
                    "summary_text": summary,
                    "requested_chart_count": req_n,
                }
                job.artifacts = artifacts
                state.last_artifacts = artifacts
                state.add(
                    role="assistant",
                    content=(
                        done_line
                        + (f"\n\n{summary}" if summary else "")
                        + "\n\n图表已展示在下方，可继续补充分析需求或切换到「深度分析」做归因与 PPT。"
                    ),
                    meta={
                        "event": "basic_analysis_done",
                        "job_id": job.job_id,
                        "charts": charts_dump,
                        "analysis_plan": plan,
                    },
                )
            else:
                artifacts = {
                    "analysis_mode": "deep",
                    "report_markdown": final.report_markdown,
                    "outline": final.outline.model_dump() if final.outline else None,
                    "pptx": final.pptx_path,
                    "qa_report": final.qa_report,
                    "findings": [f.model_dump() for f in final.findings],
                    "attributions": [a.model_dump() for a in final.attributions],
                    "recommendations": [r.model_dump() for r in final.recommendations],
                    "charts": charts_dump,
                    "rag_chunks": final.rag_chunks,
                    "policy_research": [p.model_dump() for p in final.policy_research],
                    "react_traces": final.react_traces,
                    "analysis_plan": plan,
                }
                job.artifacts = artifacts
                state.last_artifacts = artifacts
                state.add(
                    role="assistant",
                    content=(
                        f"深度分析已完成。共 {len(final.findings)} 条核心发现、"
                        f"{len(final.attributions)} 条归因、{len(final.charts)} 张图表，PPT 已生成。"
                        "你可以在右侧查看详情，或继续向我提问任意细节。"
                    ),
                    meta={"event": "analysis_done", "job_id": job.job_id, "pptx": final.pptx_path},
                )
        except Exception as e:
            state.add(
                role="assistant",
                content=f"分析过程中发生错误：{e}。可调整参数后再次发送「重新开始」。",
                meta={"event": "analysis_failed", "job_id": job.job_id},
            )

    asyncio.create_task(_run())
    return job.job_id


@router.post("/conversations/{conv_id}/messages")
async def send_message(conv_id: str, req: SendMessageReq):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")

    user_text = (req.content or "").strip()
    if not user_text:
        raise HTTPException(400, "消息内容为空")

    state.add(role="user", content=user_text)
    mode = _apply_analysis_mode(state, req.analysis_mode)

    decision = chat_agent.respond(state, user_text)

    # 合并参数
    if decision.get("extracted"):
        for k, v in decision["extracted"].items():
            state.pending_params[k] = v

    # ── 旁路 ①：explore 意图 —— 跑轻量数据探索，绝不触发 orchestrator ──
    if decision["intent"] == "explore":
        routed = explore_agent.maybe_route(state, user_text)
        # 若 chat_agent 已判为 explore 但路由器没匹配上，默认跑 overview
        task_name, task_args = routed if routed else ("overview", {})
        result = explore_agent.run(state, task_name, task_args)

        # 1) 先把 chat_agent 的「承接句」单独发一条（保持原有 extracted 标签展示）
        head_meta: Dict[str, Any] = {
            "intent": "explore",
            "extracted": decision.get("extracted") or {},
            "missing": decision.get("missing") or [],
        }
        head_msg = state.add(role="assistant", content=decision["reply"], meta=head_meta)

        # 2) 再把探索结果以独立消息回流，前端可识别 meta.event=explore_result 做卡片渲染
        result_meta = {
            "intent": "explore",
            **result.to_meta(),
        }
        result_msg = state.add(role="assistant", content=result.text, meta=result_meta)

        return {
            "conv_id": state.conv_id,
            "intent": "explore",
            "extracted": decision.get("extracted") or {},
            "missing": decision.get("missing") or [],
            "ready_to_start": False,
            "reply": decision["reply"],
            "pending_params": state.pending_params,
            "job_id": None,
            "message": result_msg.to_dict(),
            "messages": [head_msg.to_dict(), result_msg.to_dict()],
            "explore": result.to_meta(),
        }

    # 当意图为 start 且 auto_start 时启动分析
    triggered_job_id: Optional[str] = None
    if req.auto_start and decision["intent"] == "start" and decision.get("ready_to_start"):
        if mode == "basic" and not state.pending_params.get("data_file"):
            decision["intent"] = "collect"
            decision["ready_to_start"] = False
            decision["reply"] = "基础分析需要先上传数据文件，再发送你的分析需求（例如占比、趋势、出图）。"
        elif mode != "basic" and not state.pending_params.get("topic"):
            decision["intent"] = "collect"
            decision["ready_to_start"] = False
            decision["reply"] = "请先告诉我分析主题，例如「2024Q4 个人消费贷不良率波动归因」。"
        else:
            triggered_job_id = _start_analysis(state)

    # 助手回复
    asst_meta: Dict[str, Any] = {
        "intent": decision["intent"],
        "extracted": decision.get("extracted") or {},
        "missing": decision.get("missing") or [],
    }
    if triggered_job_id:
        asst_meta["job_id"] = triggered_job_id
        asst_meta["event"] = "analysis_started"
    asst_msg = state.add(role="assistant", content=decision["reply"], meta=asst_meta)

    return {
        "conv_id": state.conv_id,
        "intent": decision["intent"],
        "extracted": decision.get("extracted") or {},
        "missing": decision.get("missing") or [],
        "ready_to_start": decision.get("ready_to_start", False),
        "reply": decision["reply"],
        "pending_params": state.pending_params,
        "job_id": triggered_job_id,
        "message": asst_msg.to_dict(),
    }


# ---------------- 流式版主对话端点（SSE） ----------------


# 旧的 _sse / _chunk_text 已抽到 chat_utils；这里保留别名以保持原有调用点可读
_sse = sse
_chunk_text = chunk_text


@router.post("/conversations/{conv_id}/messages/stream")
async def send_message_stream(conv_id: str, req: SendMessageReq):
    """SSE 流式回答。与 send_message 等价的业务逻辑，但回复内容以 chunk 方式实时推送。

    事件序列：
      start          : decision 摘要（intent / extracted / missing）
      chunk          : 普通 reply 的文本增量
      explore_start  : explore 任务开始（task / title）
      explore_chunk  : explore 结果的文本增量
      message        : 一条完整的 assistant 消息（已落库），前端可缓存
      job_started    : 触发了完整分析管线（含 job_id）
      done           : 结束（pending_params / 最终 message）
      error          : 异常
    """
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    user_text = (req.content or "").strip()
    if not user_text:
        raise HTTPException(400, "消息内容为空")

    # 先把 user 消息落库，避免与流式生成并发
    state.add(role="user", content=user_text)
    mode = _apply_analysis_mode(state, req.analysis_mode)

    async def event_gen():
        # 1) 决策（同步耗时调用放到线程池，避免阻塞事件循环）
        try:
            decision = await asyncio.to_thread(chat_agent.respond, state, user_text)
        except Exception as e:
            logger.warning("chat_agent.respond 失败: %s", e, exc_info=True)
            yield _sse("error", {"reason": f"chat_agent 失败: {e}"})
            return

        # 合并 extracted 参数
        if decision.get("extracted"):
            for k, v in decision["extracted"].items():
                state.pending_params[k] = v
        if mode == "basic":
            from ..agents.chart_request import enforce_basic_chart_count
            n = enforce_basic_chart_count(
                state.pending_params.get("extra_instructions"),
                state.llm_history(limit=16) if hasattr(state, "llm_history") else [],
                state.pending_params.get("topic"),
                pending=state.pending_params,
            )
            state.pending_params["requested_chart_count"] = n
            state.pending_params["slide_count"] = n

        yield _sse("start", {
            "intent": decision["intent"],
            "extracted": decision.get("extracted") or {},
            "missing": decision.get("missing") or [],
            "analysis_mode": mode,
        })

        # ── explore 旁路：先吐承接句，再吐结果文本 ──
        if decision["intent"] == "explore":
            head = decision.get("reply") or "好的，我来为你做一次轻量数据探索。"

            # 1a) 流式推承接句
            for piece in _chunk_text(head, size=10):
                yield _sse("chunk", {"text": piece})
                await asyncio.sleep(0.018)

            head_msg = state.add(role="assistant", content=head, meta={
                "intent": "explore",
                "extracted": decision.get("extracted") or {},
                "missing": decision.get("missing") or [],
            })
            yield _sse("message", head_msg.to_dict())

            # 1b) 执行 explore 任务
            routed = explore_agent.maybe_route(state, user_text)
            task_name, task_args = routed if routed else ("overview", {})
            try:
                result = await asyncio.to_thread(explore_agent.run, state, task_name, task_args)
            except Exception as e:
                logger.warning("explore_agent.run 失败: %s", e, exc_info=True)
                yield _sse("error", {"reason": f"explore 失败: {e}"})
                return

            yield _sse("explore_start", {
                "task": result.task,
                "title": result.title,
                "ok": result.ok,
                "blocks": result.blocks or [],
            })

            # 1c) 推送结果摘要文本（表格由 blocks 在前端渲染，不再流式 ASCII）
            for line in (result.text or "").split("\n"):
                if not line:
                    yield _sse("explore_chunk", {"text": "\n"})
                    await asyncio.sleep(0.006)
                    continue
                for piece in _chunk_text(line, size=80):
                    yield _sse("explore_chunk", {"text": piece})
                    await asyncio.sleep(0.012)
                yield _sse("explore_chunk", {"text": "\n"})

            result_msg = state.add(role="assistant", content=result.text, meta={
                "intent": "explore", **result.to_meta(),
            })
            yield _sse("message", result_msg.to_dict())
            yield _sse("done", {
                "intent": "explore",
                "pending_params": state.pending_params,
                "explore": result.to_meta(),
            })
            return

        # ── 普通对话 / 启动 ──
        triggered_job_id: Optional[str] = None
        if req.auto_start and decision["intent"] == "start" and decision.get("ready_to_start"):
            if mode == "basic" and not state.pending_params.get("data_file"):
                decision["intent"] = "collect"
                decision["ready_to_start"] = False
                decision["reply"] = "基础分析需要先上传数据文件，再发送你的分析需求（例如占比、趋势、出图）。"
            elif mode != "basic" and not state.pending_params.get("topic"):
                decision["intent"] = "collect"
                decision["ready_to_start"] = False
                decision["reply"] = "请先告诉我分析主题，例如「2024Q4 个人消费贷不良率波动归因」。"
            else:
                triggered_job_id = _start_analysis(state)
                yield _sse("job_started", {"job_id": triggered_job_id, "analysis_mode": mode})

        reply = decision.get("reply") or ""
        for piece in _chunk_text(reply, size=10):
            yield _sse("chunk", {"text": piece})
            await asyncio.sleep(0.022)

        asst_meta: Dict[str, Any] = {
            "intent": decision["intent"],
            "extracted": decision.get("extracted") or {},
            "missing": decision.get("missing") or [],
        }
        if triggered_job_id:
            asst_meta["job_id"] = triggered_job_id
            asst_meta["event"] = "analysis_started"
        asst_msg = state.add(role="assistant", content=reply, meta=asst_meta)

        yield _sse("message", asst_msg.to_dict())
        yield _sse("done", {
            "intent": decision["intent"],
            "extracted": decision.get("extracted") or {},
            "missing": decision.get("missing") or [],
            "ready_to_start": decision.get("ready_to_start", False),
            "pending_params": state.pending_params,
            "job_id": triggered_job_id,
        })

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------- 手动启动 / 结果获取 ----------------


@router.post("/conversations/{conv_id}/start")
async def manual_start(conv_id: str):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    mode = (state.pending_params.get("analysis_mode") or "deep").strip().lower()
    if mode == "basic":
        if not state.pending_params.get("data_file"):
            raise HTTPException(400, "基础分析需要先上传数据文件")
        if not state.pending_params.get("topic"):
            state.pending_params["topic"] = "基础数据分析"
    elif not state.pending_params.get("topic"):
        raise HTTPException(400, "缺少 topic，无法启动")
    job_id = _start_analysis(state)
    label = "基础分析" if mode == "basic" else "深度分析"
    state.add(
        role="assistant",
        content=f"正在启动{label}管线…",
        meta={"event": "analysis_started", "job_id": job_id, "analysis_mode": mode},
    )
    return {"ok": True, "job_id": job_id, "analysis_mode": mode}


@router.get("/conversations/{conv_id}/result")
async def conv_result(conv_id: str):
    state = conversations.get(conv_id)
    if not state:
        raise HTTPException(404, "会话不存在")
    return {
        "conv_id": state.conv_id,
        "job_id": state.last_job_id,
        "artifacts": state.last_artifacts,
    }
