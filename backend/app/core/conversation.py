"""多轮对话状态管理。

每个会话保留：
- 完整消息列表（user / assistant / system）
- 当前累积的分析参数（topic / audience / time_range / slide_count / data_file / skill_id 等）
- 最近一次启动的 job_id 与产物快照（便于结果问答）
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ChatMessage:
    role: str  # user / assistant / system
    content: str
    ts: float = field(default_factory=time.time)
    meta: Dict[str, Any] = field(default_factory=dict)  # 可放 job_id、附件、引用图表等

    def to_dict(self) -> Dict[str, Any]:
        return {"role": self.role, "content": self.content, "ts": self.ts, "meta": self.meta}


@dataclass
class ConversationState:
    conv_id: str
    title: str = "新对话"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    messages: List[ChatMessage] = field(default_factory=list)

    # 累积的分析参数
    pending_params: Dict[str, Any] = field(default_factory=lambda: {
        "topic": None,
        "audience": "管理层",
        "time_range": None,
        "extra_instructions": None,
        "slide_count": 10,
        "requested_chart_count": None,
        "use_rag": True,
        "skill_id": None,
        "data_file": None,
        # basic：仅数据探索 + 按需求出图，对话框展示，无归因/PPT
        # deep ：完整多智能体管线（默认）
        "analysis_mode": "deep",
    })

    # 关联的最近一次任务
    last_job_id: Optional[str] = None
    last_artifacts: Optional[Dict[str, Any]] = None

    # 上传文件后由后端预计算的数据概览，供 chat_agent 给 LLM 当上下文
    data_summary: Optional[Dict[str, Any]] = None

    # 用户上传的数据字典：{column_name: 中文说明}。注入到下游各 agent 的 prompt，
    # 用于：① 让 LLM 在分析时用上业务语义；② 在 chart/insight/explore 表里展示中文名。
    data_dictionary: Optional[Dict[str, str]] = None

    def add(self, role: str, content: str, meta: Optional[Dict[str, Any]] = None) -> ChatMessage:
        msg = ChatMessage(role=role, content=content, meta=meta or {})
        self.messages.append(msg)
        self.updated_at = msg.ts
        return msg

    def llm_history(self, limit: int = 12) -> List[Dict[str, str]]:
        """转换为 LLM 可消费的历史（仅 user/assistant）。

        说明：会话创建时插入的那条 system 消息，由 chat_agent 单独提供
        SYSTEM_PROMPT，不需要在 history 里再发一遍——重复 system 消息
        在某些 OpenAI 兼容模型 + JSON 模式下会被拒绝。
        """
        out: List[Dict[str, str]] = []
        for m in self.messages[-limit * 2 :]:  # 抓多一点，过滤后再截
            if m.role not in {"user", "assistant"}:
                continue
            if not m.content:
                continue
            out.append({"role": m.role, "content": m.content})
        return out[-limit:]

    def to_brief(self) -> Dict[str, Any]:
        return {
            "conv_id": self.conv_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages_count": len(self.messages),
            "last_job_id": self.last_job_id,
        }


class ConversationStore:
    """进程内会话存储。生产可换 Redis / DB。"""

    def __init__(self) -> None:
        self._convs: Dict[str, ConversationState] = {}

    def create(self, title: Optional[str] = None) -> ConversationState:
        conv_id = uuid.uuid4().hex[:12]
        state = ConversationState(conv_id=conv_id, title=title or "新对话")
        # 系统提示词
        state.add(
            role="system",
            content=(
                "你是「信贷分析多智能体系统」的对话助手。"
                "你帮助用户完成数据分析与PPT生成需求收集与确认，"
                "并在合适的时候启动多智能体分析管线。"
            ),
        )
        self._convs[conv_id] = state
        return state

    def get(self, conv_id: str) -> Optional[ConversationState]:
        return self._convs.get(conv_id)

    def list(self) -> List[ConversationState]:
        return sorted(self._convs.values(), key=lambda s: s.updated_at, reverse=True)

    def delete(self, conv_id: str) -> bool:
        return self._convs.pop(conv_id, None) is not None


conversations = ConversationStore()
