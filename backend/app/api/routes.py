import asyncio
import json
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from sse_starlette.sse import EventSourceResponse

from ..agents.orchestrator import orchestrator
from ..core.config import settings
from ..core.schemas import AnalysisContext, AnalyzeRequest, KnowledgeDoc, SkillInfo
from ..core.state import jobs
from ..rag.store import knowledge_store
from ..skills.loader import skill_registry


router = APIRouter()


# ---------- Health ----------


@router.get("/health")
async def health():
    return {
        "ok": True,
        "skills": len(skill_registry.list()),
        "rag_backend": knowledge_store.backend,
    }


# ---------- Skills ----------


@router.get("/skills", response_model=List[SkillInfo])
async def list_skills():
    return [
        SkillInfo(
            id=s.id,
            name=s.name,
            description=s.description,
            path=s.path,
            builtin=s.builtin,
        )
        for s in skill_registry.list()
    ]


@router.post("/skills/reload")
async def reload_skills():
    skill_registry.reload()
    return {"ok": True, "count": len(skill_registry.list())}


@router.post("/skills/upload")
async def upload_skill(file: UploadFile = File(...), skill_id: Optional[str] = Form(None)):
    if not file.filename.endswith(".md"):
        raise HTTPException(400, "仅支持上传 SKILL.md 文件")
    tmp_dir = Path(settings.UPLOAD_DIR) / "skills_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / file.filename
    tmp.write_bytes(await file.read())
    skill = skill_registry.install_from_path(str(tmp), skill_id=skill_id)
    return {"ok": True, "skill_id": skill.id}


# ---------- Knowledge Base ----------


@router.get("/knowledge/list", response_model=List[KnowledgeDoc])
async def kb_list():
    docs = knowledge_store.list_documents()
    return [
        KnowledgeDoc(
            id=d.get("doc_id", ""),
            title=d.get("title", ""),
            source=d.get("source", ""),
            category=d.get("category", ""),
            chunks=int(d.get("chunks") or 0),
            created_at=float(d.get("created_at") or 0.0),
        )
        for d in docs
    ]


@router.post("/knowledge/upload")
async def kb_upload(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    category: str = Form("policies"),
):
    if category not in {"policies", "business"}:
        raise HTTPException(400, "category 必须是 policies 或 business")
    save_dir = Path(settings.KNOWLEDGE_DIR) / category
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / file.filename
    save_path.write_bytes(await file.read())
    meta = knowledge_store.add_document(str(save_path), title=title, category=category)
    return {"ok": True, "doc": meta}


@router.post("/knowledge/search")
async def kb_search(query: str = Form(...), top_k: int = Form(5), category: Optional[str] = Form(None)):
    return {"hits": knowledge_store.search(query, top_k=top_k, category=category)}


# ---------- Data upload ----------


@router.post("/data/upload")
async def upload_data(file: UploadFile = File(...)):
    save = Path(settings.UPLOAD_DIR) / file.filename
    save.write_bytes(await file.read())
    return {"ok": True, "filename": file.filename}


# ---------- Analyze ----------


@router.post("/analyze")
async def analyze(req: AnalyzeRequest):
    state = jobs.create(req.topic, req.skill_id)
    ctx = AnalysisContext(
        job_id=state.job_id,
        topic=req.topic,
        skill_id=req.skill_id,
        audience=req.audience,
        time_range=req.time_range,
        extra_instructions=req.extra_instructions,
        use_rag=req.use_rag,
        slide_count=req.slide_count,
        data_path=req.data_file,
    )

    async def _run():
        try:
            final = await orchestrator.run(ctx)
            state.artifacts = {
                "report_markdown": final.report_markdown,
                "outline": final.outline.model_dump() if final.outline else None,
                "pptx": final.pptx_path,
                "qa_report": final.qa_report,
                "findings": [f.model_dump() for f in final.findings],
                "attributions": [a.model_dump() for a in final.attributions],
                "recommendations": [r.model_dump() for r in final.recommendations],
                "charts": [c.model_dump() for c in final.charts],
                "rag_chunks": final.rag_chunks,
                "policy_research": [p.model_dump() for p in final.policy_research],
                "react_traces": final.react_traces,
                "analysis_plan": final.analysis_plan,
            }
        except Exception:
            pass

    asyncio.create_task(_run())
    return {"job_id": state.job_id}


@router.get("/jobs/{job_id}")
async def job_detail(job_id: str):
    state = jobs.get(job_id)
    if not state:
        raise HTTPException(404, "job 不存在")
    return {
        "job_id": state.job_id,
        "topic": state.topic,
        "skill_id": state.skill_id,
        "status": state.status,
        "events": [
            {"ts": e.ts, "stage": e.stage, "status": e.status, "message": e.message, "data": e.data}
            for e in state.events
        ],
        "artifacts": state.artifacts,
    }


@router.get("/jobs/{job_id}/stream")
async def job_stream(job_id: str):
    if not jobs.get(job_id):
        raise HTTPException(404, "job 不存在")

    async def gen():
        async for evt in jobs.stream(job_id):
            yield {
                "event": "message",
                "data": json.dumps(
                    {
                        "ts": evt.ts,
                        "stage": evt.stage,
                        "status": evt.status,
                        "message": evt.message,
                        "data": evt.data,
                    },
                    ensure_ascii=False,
                ),
            }

    return EventSourceResponse(gen())


@router.get("/download/{filename}")
async def download(filename: str):
    path = Path(settings.OUTPUT_DIR) / filename
    if not path.exists():
        raise HTTPException(404, "文件不存在")
    return FileResponse(str(path), filename=filename, media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation")


@router.get("/charts/{job_id}/{filename}")
async def chart_image(job_id: str, filename: str):
    if "/" in job_id or "/" in filename or ".." in job_id or ".." in filename:
        raise HTTPException(400, "非法路径")
    path = Path(settings.OUTPUT_DIR) / "charts" / job_id / filename
    if not path.exists():
        raise HTTPException(404, "图表不存在")
    return FileResponse(str(path), media_type="image/png")
