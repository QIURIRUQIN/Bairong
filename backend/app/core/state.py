import asyncio
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional


@dataclass
class JobEvent:
    ts: float
    stage: str
    status: str
    message: str
    data: Optional[Dict[str, Any]] = None


@dataclass
class JobState:
    job_id: str
    topic: str
    skill_id: Optional[str]
    created_at: float = field(default_factory=time.time)
    status: str = "pending"
    events: List[JobEvent] = field(default_factory=list)
    artifacts: Dict[str, Any] = field(default_factory=dict)


class JobStore:
    """进程内任务存储。生产可换 Redis；接口保持一致即可。"""

    def __init__(self) -> None:
        self._jobs: Dict[str, JobState] = {}
        self._queues: Dict[str, asyncio.Queue] = {}

    def create(self, topic: str, skill_id: Optional[str]) -> JobState:
        job_id = uuid.uuid4().hex[:12]
        state = JobState(job_id=job_id, topic=topic, skill_id=skill_id)
        self._jobs[job_id] = state
        self._queues[job_id] = asyncio.Queue()
        return state

    def get(self, job_id: str) -> Optional[JobState]:
        return self._jobs.get(job_id)

    async def emit(self, job_id: str, stage: str, status: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        state = self._jobs.get(job_id)
        if not state:
            return
        evt = JobEvent(ts=time.time(), stage=stage, status=status, message=message, data=data)
        state.events.append(evt)
        if status in {"running", "completed", "failed"}:
            state.status = status if status != "running" else "running"
        q = self._queues.get(job_id)
        if q:
            await q.put(evt)

    async def stream(self, job_id: str):
        q = self._queues.get(job_id)
        if not q:
            return
        while True:
            evt: JobEvent = await q.get()
            yield evt
            if evt.status in {"completed", "failed"} and evt.stage == "pipeline":
                break


jobs = JobStore()
