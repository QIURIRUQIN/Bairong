import json
import logging
import re
from typing import Any, Dict, Generator, List, Optional

from openai import OpenAI

from .config import settings


logger = logging.getLogger(__name__)


class LLMClient:
    """统一封装大模型调用，默认走 OpenAI 兼容协议（DeepSeek 等）。"""

    def __init__(self) -> None:
        self.api_key = settings.OPENAI_API_KEY
        self.base_url = settings.OPENAI_BASE_URL
        self.model = settings.LLM_MODEL
        self._client: Optional[OpenAI] = (
            OpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None
        )

    @property
    def available(self) -> bool:
        return self._client is not None

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.4) -> str:
        if not self._client:
            raise RuntimeError("LLM 未配置 OPENAI_API_KEY")
        rsp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
        )
        return (rsp.choices[0].message.content or "").strip()

    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.5,
    ) -> Generator[str, None, None]:
        """流式对话：逐 token 产出文本增量。

        说明：
        - 上游若需要"伪流式"（已经有完整文本，按字符吐），无需用这个；直接切片吐即可。
        - 这个方法用于真正调用 LLM 流式生成 reply 文本（如用于"写润色后的回答"）。
        """
        if not self._client:
            raise RuntimeError("LLM 未配置 OPENAI_API_KEY")
        try:
            stream = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True,
            )
        except Exception as e:
            logger.warning("LLM chat_stream 创建失败：%s", e)
            raise

        for chunk in stream:
            try:
                delta = chunk.choices[0].delta
                # OpenAI / DeepSeek 等都把增量放在 delta.content
                piece = getattr(delta, "content", None)
                if piece:
                    yield piece
            except (IndexError, AttributeError):
                continue

    def chat_json(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: float = 0.3,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        if not self._client:
            raise RuntimeError("LLM 未配置 OPENAI_API_KEY")
        # 注意：history 中如果出现 system 角色，统一过滤掉（避免与外层 system 重复）
        messages: List[Dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        if history:
            for m in history:
                role = m.get("role")
                content = m.get("content")
                if role in {"user", "assistant"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        # 第一次：尝试 json mode
        try:
            rsp = self._client.chat.completions.create(
                **kwargs, response_format={"type": "json_object"}
            )
        except Exception as e1:
            logger.info("LLM json_object 模式失败，回退普通模式：%s", e1)
            try:
                rsp = self._client.chat.completions.create(**kwargs)
            except Exception as e2:
                logger.error("LLM 普通模式也失败：%s", e2)
                raise

        raw = (rsp.choices[0].message.content or "").strip()
        if not raw:
            logger.error("LLM 返回空内容（model=%s）", self.model)
            raise RuntimeError("LLM 返回空内容")
        try:
            return json.loads(self._strip_fence(raw))
        except Exception as je:
            # 再尝试从文本里抠出 JSON
            stripped = self._extract_json(raw)
            if stripped:
                try:
                    return json.loads(stripped)
                except Exception:
                    pass
            logger.error("LLM 输出非 JSON（model=%s）：%s | head=%s", self.model, je, raw[:300])
            raise

    @staticmethod
    def _extract_json(text: str) -> Optional[str]:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return text[start : end + 1]
        return None

    @staticmethod
    def _strip_fence(text: str) -> str:
        t = text.strip()
        if t.startswith("```"):
            m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
            if m:
                return m.group(1).strip()
        return t


llm = LLMClient()
