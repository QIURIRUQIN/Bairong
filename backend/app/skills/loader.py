import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from ..core.config import settings


@dataclass
class Skill:
    id: str
    name: str
    description: str
    body: str
    path: str
    builtin: bool = False


class SkillRegistry:
    """
    Skill 系统：扫描指定目录下的 SKILL.md 文件，按 YAML frontmatter + 正文加载。

    目录约定：
        skills_data/
            <skill-id>/
                SKILL.md

    后续如需扩展（例如：脚本、模板、示例），按 SKILL 规范新增 reference.md / examples.md / scripts/ 即可，
    本注册中心保持兼容，不需要改动接口。
    """

    FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)

    def __init__(self, skills_dir: Optional[str] = None) -> None:
        self.skills_dir = Path(skills_dir or settings.SKILLS_DIR)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self._skills: Dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        self._skills.clear()
        for skill_md in self.skills_dir.glob("*/SKILL.md"):
            try:
                self._skills[self._load_one(skill_md).id] = self._load_one(skill_md)
            except Exception:
                continue

    def _load_one(self, skill_md: Path) -> Skill:
        text = skill_md.read_text(encoding="utf-8")
        match = self.FRONTMATTER_RE.match(text)
        if not match:
            raise ValueError(f"非法 SKILL.md：{skill_md}")
        meta = yaml.safe_load(match.group(1)) or {}
        body = match.group(2).strip()
        skill_id = (meta.get("name") or skill_md.parent.name).strip()
        return Skill(
            id=skill_id,
            name=str(meta.get("name") or skill_id),
            description=str(meta.get("description") or ""),
            body=body,
            path=str(skill_md),
            builtin=bool(meta.get("builtin", False)),
        )

    def list(self) -> List[Skill]:
        return sorted(self._skills.values(), key=lambda s: s.id)

    def get(self, skill_id: Optional[str]) -> Optional[Skill]:
        if not skill_id:
            return None
        return self._skills.get(skill_id)

    def default(self) -> Optional[Skill]:
        if not self._skills:
            return None
        if "credit-analysis-ppt" in self._skills:
            return self._skills["credit-analysis-ppt"]
        return next(iter(self._skills.values()))

    def install_from_path(self, src_md: str, skill_id: Optional[str] = None) -> Skill:
        src = Path(src_md)
        if not src.exists():
            raise FileNotFoundError(src)
        skill = self._load_one(src)
        target_id = skill_id or skill.id
        target_dir = self.skills_dir / target_id
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "SKILL.md").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        self.reload()
        return self._skills[target_id]


skill_registry = SkillRegistry()
