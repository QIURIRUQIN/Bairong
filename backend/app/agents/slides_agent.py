import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

from ..core.config import settings
from ..core.schemas import AnalysisContext
from .base import BaseAgent


class SlidesAgent(BaseAgent):
    name = "slides"
    description = "把大纲渲染为 PPTX（朴实风格、强逻辑）。"

    async def run(self, ctx: AnalysisContext) -> AnalysisContext:
        if not ctx.outline:
            return ctx
        out_dir = Path(settings.OUTPUT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        file_name = f"deck_{uuid.uuid4().hex[:8]}.pptx"
        path = out_dir / file_name

        prs = Presentation()
        prs.slide_width = Inches(13.33)
        prs.slide_height = Inches(7.5)

        chart_map = {c.id: c for c in ctx.charts}

        for idx, slide in enumerate(ctx.outline.slides, start=1):
            t = slide.get("type", "content")
            chart_id = slide.get("chart_id")
            chart = chart_map.get(chart_id) if chart_id else None
            if t == "title":
                self._title_slide(prs, ctx.outline.title, ctx.outline.subtitle or "")
            elif t == "two_column" and not chart:
                self._two_column(prs, slide, idx)
            elif t == "summary" and not chart:
                self._content_slide(prs, slide, idx, accent=RGBColor(50, 120, 90))
            elif chart:
                self._chart_slide(prs, slide, idx, chart)
            else:
                self._content_slide(prs, slide, idx)

        prs.save(str(path))
        ctx.pptx_path = file_name
        return ctx

    def _title_slide(self, prs: Presentation, title: str, subtitle: str) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._bg(slide)
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.0), Inches(0.12), Inches(2.1))
        bar.fill.solid()
        bar.fill.fore_color.rgb = RGBColor(47, 85, 151)
        bar.line.fill.background()

        box = slide.shapes.add_textbox(Inches(1.2), Inches(1.0), Inches(11.5), Inches(2.2))
        tf = box.text_frame
        tf.text = title
        p = tf.paragraphs[0]
        p.font.size = Pt(44)
        p.font.bold = True
        p.font.color.rgb = RGBColor(31, 45, 61)

        sub = slide.shapes.add_textbox(Inches(1.2), Inches(3.4), Inches(11.0), Inches(1.0))
        tf2 = sub.text_frame
        tf2.text = subtitle or "信贷业务分析与建议"
        p2 = tf2.paragraphs[0]
        p2.font.size = Pt(20)
        p2.font.color.rgb = RGBColor(86, 101, 115)

    def _content_slide(self, prs: Presentation, data: Dict[str, Any], idx: int, accent: RGBColor = RGBColor(47, 85, 151)) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._bg(slide)
        self._header(slide, data.get("title", f"第 {idx} 页"), accent)
        if data.get("core_message"):
            self._core_msg(slide, str(data["core_message"]))
        self._bullets(slide, data.get("bullets") or [], Inches(1.0), Inches(2.4), Inches(11.3), Inches(4.3))

    def _two_column(self, prs: Presentation, data: Dict[str, Any], idx: int) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._bg(slide)
        self._header(slide, data.get("title", f"第 {idx} 页"))
        if data.get("core_message"):
            self._core_msg(slide, str(data["core_message"]))
        bullets: List[str] = data.get("bullets") or []
        mid = max(1, len(bullets) // 2)
        self._bullets(slide, bullets[:mid], Inches(1.0), Inches(2.4), Inches(5.5), Inches(4.3))
        self._bullets(slide, bullets[mid:], Inches(6.9), Inches(2.4), Inches(5.4), Inches(4.3))

    def _chart_slide(self, prs: Presentation, data: Dict[str, Any], idx: int, chart) -> None:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._bg(slide)
        self._header(slide, data.get("title", chart.title or f"第 {idx} 页"))
        if data.get("core_message"):
            self._core_msg(slide, str(data["core_message"]))

        bullets: List[str] = list(data.get("bullets") or [])
        if chart.insight and chart.insight not in bullets:
            bullets.insert(0, chart.insight)

        img_path = Path(settings.OUTPUT_DIR) / chart.image_path
        if img_path.exists():
            if bullets:
                self._bullets(slide, bullets, Inches(0.8), Inches(2.4), Inches(5.4), Inches(4.3))
                slide.shapes.add_picture(str(img_path), Inches(6.4), Inches(2.2), width=Inches(6.4), height=Inches(4.5))
            else:
                slide.shapes.add_picture(str(img_path), Inches(2.0), Inches(2.2), width=Inches(9.3), height=Inches(4.6))
            cap = slide.shapes.add_textbox(Inches(0.8), Inches(6.85), Inches(11.7), Inches(0.4))
            tf = cap.text_frame
            tf.text = f"图：{chart.title}"
            p = tf.paragraphs[0]
            p.font.size = Pt(11)
            p.font.color.rgb = RGBColor(120, 130, 145)
        else:
            self._bullets(slide, bullets or ["（图表文件缺失）"], Inches(1.0), Inches(2.4), Inches(11.3), Inches(4.3))

    def _bg(self, slide) -> None:
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.33), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = RGBColor(246, 248, 252)
        bg.line.fill.background()

    def _header(self, slide, title: str, accent: RGBColor = RGBColor(47, 85, 151)) -> None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.8), Inches(0.08), Inches(0.9))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()

        box = slide.shapes.add_textbox(Inches(1.0), Inches(0.7), Inches(11.8), Inches(0.9))
        tf = box.text_frame
        tf.text = title
        p = tf.paragraphs[0]
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = RGBColor(28, 40, 51)

    def _core_msg(self, slide, msg: str) -> None:
        box = slide.shapes.add_textbox(Inches(1.0), Inches(1.6), Inches(11.5), Inches(0.7))
        tf = box.text_frame
        tf.text = msg
        p = tf.paragraphs[0]
        p.font.size = Pt(16)
        p.font.italic = True
        p.font.color.rgb = RGBColor(80, 100, 130)

    def _bullets(self, slide, bullets: List[str], x, y, w, h) -> None:
        if not bullets:
            return
        box = slide.shapes.add_textbox(x, y, w, h)
        tf = box.text_frame
        tf.clear()
        tf.word_wrap = True
        max_len = max((len(re.sub(r"\s+", "", str(b))) for b in bullets), default=10)
        font_size = 22 if max_len <= 22 else (19 if max_len <= 32 else 17)
        for i, b in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"• {b}"
            p.font.size = Pt(font_size)
            p.font.color.rgb = RGBColor(55, 71, 79)
            p.space_after = Pt(8)

    def _artifact(self, ctx: AnalysisContext) -> Dict[str, Any]:
        return {"pptx": ctx.pptx_path}
