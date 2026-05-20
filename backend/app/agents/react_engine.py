"""通用 ReAct 引擎：Thought → Action → Observation 循环。

设计要点：
- 每一步要求 LLM 输出严格 JSON：{"thought":..., "action":..., "action_input":..., "final"?: ...}
- 工具通过注册表暴露，支持任意可调用对象（同步），返回值会被转 str 作为 Observation
- 当 LLM 给出 final 字段（或 action == "final_answer"）时停止
- 触达 max_iterations 自动收敛，把已有 observations 交回 LLM 强制总结一次

用法（在 Agent 里）：
    engine = ReActEngine(tools={"web_search": ..., "fetch_url": ...})
    final = engine.run(system_prompt, user_goal, max_iter=5)
    # final.answer / final.trace
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..core.llm import llm


logger = logging.getLogger(__name__)


@dataclass
class ReActStep:
    iteration: int
    thought: str = ""
    action: str = ""
    action_input: Any = None
    observation: str = ""
    is_final: bool = False
    error: Optional[str] = None


@dataclass
class ReActRun:
    answer: str = ""
    steps: List[ReActStep] = field(default_factory=list)
    finished: bool = False
    error: Optional[str] = None


def _format_tools(tools: Dict[str, Callable[..., Any]], descriptions: Dict[str, str]) -> str:
    rows = []
    for name in tools:
        desc = descriptions.get(name, "")
        rows.append(f"- {name}: {desc}")
    return "\n".join(rows) or "（无可用工具）"


def _format_history(steps: List[ReActStep]) -> str:
    if not steps:
        return "（暂无历史）"
    lines = []
    for s in steps:
        lines.append(f"[轮次 {s.iteration}]")
        if s.thought:
            lines.append(f"Thought: {s.thought}")
        if s.action:
            ai = s.action_input if isinstance(s.action_input, str) else json.dumps(s.action_input, ensure_ascii=False)
            lines.append(f"Action: {s.action}({ai[:200]})")
        if s.observation:
            obs = s.observation if len(s.observation) <= 800 else s.observation[:800] + "…(截断)"
            lines.append(f"Observation: {obs}")
        if s.error:
            lines.append(f"Error: {s.error}")
    return "\n".join(lines)


class ReActEngine:
    def __init__(
        self,
        tools: Dict[str, Callable[..., Any]],
        descriptions: Optional[Dict[str, str]] = None,
        *,
        max_iter: int = 5,
        observation_truncate: int = 1500,
    ) -> None:
        self.tools = tools
        self.descriptions = descriptions or {}
        self.max_iter = max_iter
        self.observation_truncate = observation_truncate

    def run(self, system_prompt: str, goal: str, on_step: Optional[Callable[[ReActStep], None]] = None) -> ReActRun:
        run = ReActRun()
        if not llm.available:
            run.error = "LLM 未配置，无法执行 ReAct"
            return run

        for i in range(1, self.max_iter + 1):
            step = ReActStep(iteration=i)
            try:
                obj = self._think(system_prompt, goal, run.steps)
            except Exception as e:
                step.error = f"思考阶段异常：{e}"
                run.steps.append(step)
                if on_step:
                    on_step(step)
                break

            step.thought = str(obj.get("thought") or "").strip()
            step.action = str(obj.get("action") or "").strip()
            step.action_input = obj.get("action_input")
            final_text = obj.get("final")

            # 给出最终答案
            if final_text or step.action == "final_answer":
                step.is_final = True
                run.answer = str(final_text or step.action_input or "").strip()
                run.finished = True
                run.steps.append(step)
                if on_step:
                    on_step(step)
                return run

            # 调用工具
            tool = self.tools.get(step.action)
            if not tool:
                step.observation = f"未知工具：{step.action}（可用工具：{', '.join(self.tools)}）"
            else:
                try:
                    if isinstance(step.action_input, dict):
                        result = tool(**step.action_input)
                    elif step.action_input is None:
                        result = tool()
                    else:
                        result = tool(step.action_input)
                    step.observation = self._serialize_observation(result)
                except Exception as e:
                    step.observation = f"工具异常：{e}"
                    step.error = str(e)

            run.steps.append(step)
            if on_step:
                on_step(step)

        # 触达上限：让 LLM 强制收尾
        try:
            run.answer = self._summarize(system_prompt, goal, run.steps)
            run.finished = True
        except Exception as e:
            run.error = f"收尾阶段异常：{e}"
        return run

    # ---------------- internals ----------------

    def _think(self, system_prompt: str, goal: str, history: List[ReActStep]) -> Dict[str, Any]:
        prompt = f"""你处于 ReAct 循环中。请基于历史决定下一步。

[目标]
{goal}

[可用工具]
{_format_tools(self.tools, self.descriptions)}

[历史]
{_format_history(history)}

请只输出严格 JSON，结构二选一：
- 继续调用工具：
  {{"thought": "你的思考", "action": "工具名", "action_input": {{ ...参数 }} }}
- 直接给最终答案：
  {{"thought": "总结", "action": "final_answer", "final": "中文最终答案（如需结构化，请放在 final 字段中作为 JSON 字符串）"}}

要求：
1) 一次只能选择一个工具调用，或给出 final_answer；
2) action_input 必须严格匹配工具参数（用 JSON 对象传递命名参数）；
3) 若同样的查询/URL 已经查过且 observation 足够，请直接给 final_answer，不要重复调用；
4) 思考要简短（≤2 句）。"""
        return llm.chat_json(prompt=prompt, system=system_prompt, temperature=0.2)

    def _summarize(self, system_prompt: str, goal: str, history: List[ReActStep]) -> str:
        prompt = f"""ReAct 已达到迭代上限，请基于现有 observations 输出最终答案。

[目标]
{goal}

[历史]
{_format_history(history)}

只输出严格 JSON：{{"final": "中文最终答案（结构化时可以是 JSON 字符串）"}}"""
        obj = llm.chat_json(prompt=prompt, system=system_prompt, temperature=0.2)
        return str(obj.get("final") or "").strip()

    def _serialize_observation(self, result: Any) -> str:
        if result is None:
            return "（无返回值）"
        if isinstance(result, str):
            text = result
        else:
            try:
                text = json.dumps(result, ensure_ascii=False)
            except Exception:
                text = str(result)
        if len(text) > self.observation_truncate:
            text = text[: self.observation_truncate] + "…(截断)"
        return text
