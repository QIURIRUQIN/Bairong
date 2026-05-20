from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    OPENAI_API_KEY: str = ""
    OPENAI_BASE_URL: str = "https://api.deepseek.com"
    LLM_MODEL: str = "deepseek-chat"

    # 多模态视觉模型（用于图表审美评价）
    # 留空则使用 OPENAI_API_KEY/OPENAI_BASE_URL，但模型必须支持 vision
    VISION_API_KEY: str = ""
    VISION_BASE_URL: str = ""
    VISION_MODEL: str = ""        # 例：gpt-4o-mini / qwen-vl-max / glm-4v
    ENABLE_CHART_CRITIC: bool = True
    MAX_CHART_RETRIES: int = 1
    CRITIC_PASS_SCORE: float = 6.5  # 0-10，低于此分会触发重制

    # ReAct 政策研究
    ENABLE_POLICY_RESEARCH: bool = True
    MAX_REACT_ITERATIONS: int = 5
    # auto: 按 key 自动选择优先级（bocha > tavily > serper > ddgs > baidu）
    # 也可以指定单一 provider：bocha / tavily / serper / ddgs / none
    WEB_SEARCH_PROVIDER: str = "auto"
    BOCHA_API_KEY: str = ""             # 博查（推荐，国内中文最佳，1000次/月免费）
    TAVILY_API_KEY: str = ""            # Tavily（海外优秀，1000次/月免费）
    SERPER_API_KEY: str = ""            # Serper.dev（Google 代理）
    SEARCH_REGION: str = "cn-zh"        # ddgs 地区
    SEARCH_TIMELIMIT: str = "y"         # ddgs 时间窗：d/w/m/y

    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"
    USE_LOCAL_EMBEDDING: bool = True

    SKILLS_DIR: str = str(BASE_DIR / "skills_data")
    KNOWLEDGE_DIR: str = str(BASE_DIR / "knowledge_base")
    OUTPUT_DIR: str = str(BASE_DIR / "output")
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")
    CHROMA_DIR: str = str(BASE_DIR / "chroma_db")

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: str = "*"

    @property
    def cors_list(self) -> List[str]:
        if self.CORS_ORIGINS.strip() == "*":
            return ["*"]
        return [x.strip() for x in self.CORS_ORIGINS.split(",") if x.strip()]

    def ensure_dirs(self) -> None:
        for p in [self.SKILLS_DIR, self.KNOWLEDGE_DIR, self.OUTPUT_DIR, self.UPLOAD_DIR, self.CHROMA_DIR]:
            Path(p).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
