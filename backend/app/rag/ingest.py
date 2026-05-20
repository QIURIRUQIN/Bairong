from pathlib import Path
from typing import List


def read_file_to_text(path: Path) -> str:
    """支持 txt/md/pdf/docx 的纯文本提取。其他类型按 utf-8 文本读。"""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            return ""
    if suffix == ".docx":
        try:
            from docx import Document

            doc = Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception:
            return ""
    try:
        return path.read_text(encoding="utf-8")
    except Exception:
        return path.read_text(encoding="gbk", errors="ignore")


def chunk_text(text: str, chunk_size: int = 600, overlap: int = 80) -> List[str]:
    """字符级分块，对中英文都安全；未来可换为按句/Token 分块。"""
    text = (text or "").strip()
    if not text:
        return []
    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        end = min(i + chunk_size, n)
        chunk = text[i:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        i = end - overlap
        if i < 0:
            i = 0
    return chunks
