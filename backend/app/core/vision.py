"""多模态视觉客户端：OpenAI 兼容协议。

适用于：
- 智谱 GLM-4V（base_url=https://open.bigmodel.cn/api/paas/v4，model=glm-4v-flash 等）
- 通义千问 VL（dashscope 的 OpenAI 兼容入口）
- OpenAI gpt-4o / gpt-4o-mini

输入：本地图片路径 + 文本提示词
输出：模型纯文本（调用方负责解析 JSON）

如果未配置 VISION_API_KEY 与 VISION_MODEL，`available` 为 False，
所有调用应被上游跳过，不影响主管线。
"""
from __future__ import annotations

import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI

from .config import settings


logger = logging.getLogger(__name__)


def _b64_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }.get(ext, "image/png")


def _strip_fence(text: str) -> str:
    """剥掉 ```json ... ``` 围栏。"""
    t = (text or "").strip()
    if t.startswith("```"):
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t)
        if m:
            return m.group(1).strip()
    return t


def _extract_json_object(text: str) -> Optional[str]:
    """从任意文本中抠出第一个完整的 {...}。"""
    if not text:
        return None
    text = _strip_fence(text)
    start = text.find("{")
    if start < 0:
        return None
    # 用括号计数找匹配的右括号，避免被字符串里的 } 误判（简单近似）
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    # 没匹配到右括号——返回 start 到末尾，让上游再 try
    return text[start:]


class VisionClient:
    def __init__(self) -> None:
        # 优先使用 vision 专属配置；如果都没填，回退到通用 OPENAI_*
        self.api_key = settings.VISION_API_KEY or settings.OPENAI_API_KEY
        self.base_url = settings.VISION_BASE_URL or settings.OPENAI_BASE_URL
        self.model = settings.VISION_MODEL  # 必须显式设置才启用

        self._client: Optional[OpenAI] = None
        if self.api_key and self.model:
            try:
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=60.0,
                    max_retries=0,  # 我们自己做重试，避免 SDK 黑盒
                )
            except Exception as e:
                logger.warning("VisionClient init failed: %s", e)
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None and bool(self.model)

    def review_image(
        self,
        image_path: str,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_retries: int = 2,
        retry_base_delay: float = 1.5,
    ) -> str:
        """对单张图片做评价/识别，返回纯文本。

        429（限流）会用指数退避重试；超过 max_retries 后向上抛。
        """
        if not self._client:
            raise RuntimeError("Vision 模型未配置（VISION_API_KEY/VISION_MODEL）")

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(image_path)

        data_url = f"data:{_mime_for(path)};base64,{_b64_image(path)}"
        user_content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
        messages: list = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_content})

        attempt = 0
        last_err: Optional[Exception] = None
        while attempt <= max_retries:
            try:
                rsp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                return (rsp.choices[0].message.content or "").strip()
            except Exception as e:
                last_err = e
                msg = str(e)
                # 429 / 限流 / 拥塞 → 退避重试
                is_throttle = (
                    "429" in msg
                    or "Too Many Requests" in msg
                    or "rate" in msg.lower()
                    or "访问量过大" in msg
                    or "限流" in msg
                )
                if is_throttle and attempt < max_retries:
                    delay = retry_base_delay * (2 ** attempt)
                    logger.warning(
                        "vision 429/限流，%.1fs 后重试 (%d/%d): %s",
                        delay, attempt + 1, max_retries, msg[:120],
                    )
                    time.sleep(delay)
                    attempt += 1
                    continue
                # 其他错误直接抛
                raise
        # 走完循环还失败
        if last_err:
            raise last_err
        raise RuntimeError("vision 未知错误")

    def review_image_json(
        self,
        image_path: str,
        prompt: str,
        *,
        system: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> Dict[str, Any]:
        """JSON 解析做了三层兜底：
        1) 直接解析；
        2) 剥掉 ``` 围栏后解析；
        3) 用括号计数抠出第一个 {...} 解析。
        """
        raw = self.review_image(
            image_path, prompt, system=system, temperature=temperature, max_tokens=max_tokens
        )
        if not raw:
            raise RuntimeError("vision 返回空内容")

        # 1) 直接
        try:
            return json.loads(raw)
        except Exception:
            pass
        # 2) 剥围栏
        stripped = _strip_fence(raw)
        try:
            return json.loads(stripped)
        except Exception:
            pass
        # 3) 抠 JSON 子串
        chunk = _extract_json_object(raw)
        if chunk:
            try:
                return json.loads(chunk)
            except Exception:
                pass
        # 全失败：抛出带上原文 head，便于排查
        raise ValueError(
            f"vision 返回非 JSON：head={raw[:200]!r}"
        )


vision = VisionClient()
