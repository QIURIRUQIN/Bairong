# 信贷分析多智能体系统（前后端分离）

围绕「数据 → 分析 → 归因 → 结论 → 报告 / PPT」的完整流程，提供：

- **多智能体管线**：数据接入 / 分析 / **图表生成** / 归因 / 结论 / 大纲 / 撰写 / PPT / QA
- **Skills 系统**：可热加载的 `SKILL.md`（已内置「信贷分析PPT」），随时新增/上传
- **RAG 知识库**：政策（policies）+ 业务（business），上传即用
- **流式进度**：基于 SSE 的实时阶段事件
- **数据驱动图表**：自动从上传的 CSV/Excel 识别时间列与维度列，生成趋势 / Top-N / 交叉 / 结构占比 4 类图表（matplotlib，中文字体），并嵌入 PPT 与前端
- **PPTX 下载**：自动生成可直接使用的 .pptx

> 默认走 OpenAI 兼容协议，已预置 DeepSeek。如不可用，系统会自动降级到模板输出，不会中断。

---

## 目录结构

```
credit_agent_system/
├── backend/
│   ├── app/
│   │   ├── core/                # 配置、LLM、Job 状态、Schema
│   │   ├── skills/              # Skill 加载/注册中心
│   │   ├── rag/                 # 向量库 / 文档分块 / 检索
│   │   ├── agents/              # 多智能体（每个职责单一）
│   │   ├── api/                 # FastAPI 路由（含 SSE）
│   │   └── main.py              # FastAPI 入口
│   ├── skills_data/             # 系统注册的 Skill（每个目录一个 SKILL.md）
│   │   └── credit-analysis-ppt/SKILL.md
│   ├── knowledge_base/          # 你的知识库目录
│   │   ├── policies/
│   │   └── business/
│   ├── output/                  # 生成的 .pptx
│   ├── uploads/                 # 上传的数据文件
│   ├── requirements.txt
│   ├── .env.example
│   └── run.sh
└── frontend/
    ├── index.html
    ├── app.js
    ├── style.css
    └── run.sh
```

---

## 一键启动

### 1) 启动后端

```bash
cd credit_agent_system/backend
bash run.sh
```

第一次运行会自动：
- 创建 `.env`（从 `.env.example` 拷贝，可改 LLM/Embedding 配置）
- 建虚拟环境 `.venv` 并安装依赖
- 在 `http://localhost:8000` 启动 FastAPI（API 前缀 `/api`，文档 `/docs`）

### 2) 启动前端

```bash
cd credit_agent_system/frontend
bash run.sh
```

打开 `http://localhost:5173`。
（前端为纯静态 HTML+JS，无构建步骤）

---

## 核心 API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查（含 RAG 后端类型） |
| GET | `/api/skills` | 列出所有 Skill |
| POST | `/api/skills/upload` | 上传新 Skill (`SKILL.md`) |
| POST | `/api/skills/reload` | 重新扫描 skills_data 目录 |
| GET | `/api/knowledge/list` | 列出知识库文档 |
| POST | `/api/knowledge/upload` | 上传文档（category=policies/business） |
| POST | `/api/knowledge/search` | 直接调试检索 |
| POST | `/api/data/upload` | 上传业务数据（CSV/XLSX） |
| POST | `/api/analyze` | 启动多智能体分析（异步，返回 job_id） |
| GET | `/api/jobs/{id}` | 任务详情 + 阶段事件 + 产物 |
| GET | `/api/jobs/{id}/stream` | SSE 实时进度 |
| GET | `/api/download/{file}` | 下载生成的 PPTX |

---

## 多智能体管线

```text
DataAgent → RagAgent → AnalysisAgent → ChartAgent → AttributionAgent
                                                          ↓
QAAgent ← SlidesAgent ← WriterAgent ← OutlineAgent ← InsightAgent
```

每个 Agent 都是独立类（`backend/app/agents/`），统一基类 `BaseAgent`，
共享上下文 `AnalysisContext`（`core/schemas.py`）。
新增 Agent 时：继承 `BaseAgent`，实现 `run(ctx)`，加入 `Orchestrator.pipeline`。

### ChartAgent（自动图表）

`ChartAgent` 在 `AnalysisAgent` 之后启动，对上传数据做启发式分析并出图：

| 类别 | 触发条件 | 用途 |
| --- | --- | --- |
| 趋势线 (`line`) | 存在时间列（含 date/日期/月/期/年） + 主指标 | 自动按月/季聚合，反映 MoM/YoY 走势 |
| Top-N 柱状 (`bar`) | 存在主维度（产品/渠道/区域/风险等） + 主指标 | 头部分布与差异 |
| 交叉分组柱 (`grouped_bar`) | 存在两个维度 + 主指标 | 跨维度对比（孙总 Skill：维度交叉） |
| 结构占比 (`pie`) | 存在主维度 + 主指标 | 看结构集中度 |

- 图存到 `output/charts/<job_id>/cN.png`，前端经 `GET /api/charts/{job_id}/{file}` 拉取
- `OutlineAgent` 可引用 `chart_id`（LLM）或自动按图类匹配（兜底）
- `SlidesAgent` 把图表渲染到 PPT，半化布局：左侧要点 + 右侧图
- 中文字体自动优选 PingFang SC / Heiti SC / Microsoft YaHei / Noto CJK
- 没装 matplotlib 时自动跳过出图，不影响整条管线

---

## Skills 系统（可扩展）

- 默认扫描 `backend/skills_data/<id>/SKILL.md`
- 已内置：`credit-analysis-ppt`
- 添加新 Skill 的方式：
  1. 直接放入 `skills_data/<your-id>/SKILL.md`，调用 `POST /api/skills/reload`
  2. 通过前端「上传新 Skill」按钮（或 `POST /api/skills/upload`）
- Skill 在分析时由 `Orchestrator` 注入到 `ctx.skill_prompt`，对所有 LLM Agent 生效

---

## RAG（知识库）

- 默认使用 ChromaDB + sentence-transformers 多语言嵌入
- 嵌入模型可在 `.env` 中切换；模型加载失败会自动降级为关键词检索
- 文档支持：`.md` / `.txt` / `.pdf` / `.docx`
- 类别：`policies`（监管） / `business`（业务）
- 检索结果会作为外部归因证据进入 `AttributionAgent`

---

## 配置项（.env）

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
USE_LOCAL_EMBEDDING=true
EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
```

---

## 后续可扩展点

- 接入更多 Skill（按 `SKILL.md` 规范扩展即可，无需改代码）
- 替换 RAG 后端（保留 `add_document/list_documents/search` 接口）
- 切换 LLM 厂商（保持 OpenAI 兼容协议即可）
- 引入更细的 Agent（例如：图表生成、口径校验、人工审阅环节）
