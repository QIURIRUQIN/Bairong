from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    topic: str = Field(..., description="分析主题/汇报标题")
    skill_id: Optional[str] = Field(None, description="使用的Skill标识，留空则使用默认信贷分析Skill")
    audience: Optional[str] = Field("管理层", description="受众，如：管理层/业务/风控")
    time_range: Optional[str] = Field(None, description="时间口径，例如：2024Q1-2024Q4")
    extra_instructions: Optional[str] = Field(None, description="额外业务说明")
    data_file: Optional[str] = Field(None, description="已上传数据文件名（uploads目录下）")
    use_rag: bool = Field(True, description="是否启用RAG（监管/业务知识检索）")
    slide_count: int = Field(10, ge=4, le=20, description="期望PPT页数")


class SkillInfo(BaseModel):
    id: str
    name: str
    description: str
    path: str
    builtin: bool = False


class KnowledgeDoc(BaseModel):
    id: str
    title: str
    source: str
    category: str
    chunks: int
    created_at: float


class JobBrief(BaseModel):
    job_id: str
    topic: str
    skill_id: Optional[str]
    status: str
    created_at: float


class Finding(BaseModel):
    id: str
    finding: str
    dimension: Optional[str] = None
    evidence: Dict[str, Any] = {}
    trend: Dict[str, Any] = {}
    confidence: str = "中"
    # 新增：深度解读（150-300 字），让分析报告/PPT 有干货
    detail: Optional[str] = None
    business_implication: Optional[str] = None  # 业务含义/影响


class AttributionItem(BaseModel):
    phenomenon: str
    factor_type: str
    factor: str
    impact_path: str
    evidence: Optional[str] = None
    impact_lag: Optional[str] = None
    # 新增：详细机制描述（80-200 字）
    mechanism: Optional[str] = None


class Recommendation(BaseModel):
    title: str
    target_metric: str
    action: str
    expected_benefit: str
    risk_or_prereq: Optional[str] = None
    priority: str = "中"
    # 新增：详细论证（100-200 字），含背景/路径/KPI
    rationale: Optional[str] = None
    timeline: Optional[str] = None  # 落地时间窗口


class ChartSpec(BaseModel):
    id: str
    title: str
    chart_type: str = "bar"  # line / bar / hbar / pie / donut / grouped_bar / area / scatter / heatmap / box / radar
    description: str = ""
    image_path: str  # 相对 OUTPUT_DIR 的路径，例如 charts/<job_id>/c1.png
    dimension: Optional[str] = None
    insight: Optional[str] = None
    related_finding_id: Optional[str] = None
    # y 轴口径（让读者不必看代码也能明白 y 是怎么算出来的）。
    # 结构示例：{
    #   "text": "月度均值 · 借贷风险勘测输出标识（flag_applyloanusury）；按机构（type）分组",
    #   "agg": "mean", "agg_label": "均值",
    #   "time_grain": "M", "time_grain_label": "月度",
    #   "metric": "flag_applyloanusury", "metric_label": "借贷风险勘测输出标识",
    #   "group": "type", "group_label": "机构",
    #   "unit": "0~1 比率"
    # }
    y_calc: Optional[Dict[str, Any]] = None
    # 计划/反思字段：让每张图绑定到「分析计划」里的某个子意图，避免出无意义图
    answers_sub_intent: Optional[str] = None  # 如 "S1"，对应 AnalysisContext.analysis_plan.sub_intents 里的 id
    purpose: Optional[str] = None             # 一句话说明：这张图回答用户的什么问题
    # 多模态评图结果
    critic_score: Optional[float] = None  # 0-10
    critic_comment: Optional[str] = None
    critic_accepted: Optional[bool] = None
    critic_retries: int = 0


class PolicyNote(BaseModel):
    """ReAct 政策研究产物：每条政策/监管/行业动态摘要。"""
    title: str
    source: str = ""        # 信源名（人民银行、银保监等，或域名）
    url: Optional[str] = None
    date: Optional[str] = None
    summary: str            # 3-5 句要点
    relevance: str = "中"   # 高/中/低
    impact: Optional[str] = None  # 对当前主题的影响判断


class Outline(BaseModel):
    title: str
    subtitle: Optional[str] = None
    slides: List[Dict[str, Any]] = []


class AnalysisContext(BaseModel):
    job_id: str
    topic: str
    # basic | deep
    analysis_mode: str = "deep"
    skill_id: Optional[str] = None
    skill_prompt: Optional[str] = None
    audience: Optional[str] = None
    time_range: Optional[str] = None
    extra_instructions: Optional[str] = None
    use_rag: bool = True
    slide_count: int = 10
    # 基础分析：用户明确要求的图表张数（由 chart_request 从对话解析）
    requested_chart_count: Optional[int] = None

    data_path: Optional[str] = None
    data_summary: Optional[Dict[str, Any]] = None
    # 用户上传的数据字典：{column_name: 中文业务释义}。
    # 各 agent 在 prompt / insight 里用它替换/补充列名，让分析结果含业务语义而非裸字段。
    data_dictionary: Dict[str, str] = {}

    # 多轮对话历史（仅 user / assistant 两类，按时间顺序）。
    # _start_analysis 启动一次分析时，从 ConversationState.llm_history() 截取最近 N 轮塞入，
    # 让 AnalysisAgent / Attribution / Insight / Outline / Writer / ChartAgent 都能感知用户
    # 在对话里说过的隐性诉求（例如"重点看 type=银行A 的同期对比"），从而不把它们当作噪声丢掉。
    conversation_history: List[Dict[str, str]] = []

    findings: List[Finding] = []
    attributions: List[AttributionItem] = []
    rag_chunks: List[Dict[str, Any]] = []
    recommendations: List[Recommendation] = []
    charts: List[ChartSpec] = []
    outline: Optional[Outline] = None
    report_markdown: Optional[str] = None
    pptx_path: Optional[str] = None
    qa_report: Optional[Dict[str, Any]] = None
    # 新增：ReAct 政策研究结果
    policy_research: List[PolicyNote] = []
    react_traces: List[Dict[str, Any]] = []  # 思考-行动-观察 轨迹（debug/审计）
    # 新增：统计算子（analytics_library）的硬计算结果，供 LLM 引用真实数字
    analytics_results: List[Dict[str, Any]] = []

    # 分析计划（PlanAgent 产物）：在 ChartAgent / Analysis / Writer 之前生成，作为强约束。
    # 结构：
    #   {
    #     "intent_summary": "一句话总结用户希望解决的问题",
    #     "field_classification": {
    #         "metrics":    ["flag_applyloanusury"],
    #         "dimensions": ["type"],
    #         "time":       ["date"],
    #         "id_blacklist":   ["cus_num"],      # 严禁分析/参与作图
    #         "other_irrelevant":["..."]
    #     },
    #     "sub_intents": [
    #         {"id":"S1","question":"...","expected_charts":[{"chart_type":"pie","x":"type","y":"flag_applyloanusury","purpose":"..."}]},
    #         ...
    #     ],
    #     "plan_markdown": "📋 分析计划：\n1. 先看占比...\n2. 再看随时间趋势..."  # 给前端展示用
    #   }
    analysis_plan: Optional[Dict[str, Any]] = None

    # ChartIntentAgent（仅 basic）：每张图的类型、字段、取数口径
    chart_intents: Optional[List[Dict[str, Any]]] = None
    chart_intent_markdown: Optional[str] = None
