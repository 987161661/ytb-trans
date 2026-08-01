from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
import threading
import uuid

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .bilibili_auth import BilibiliAuthManager
from .composition import TransferHubCompositionRoot
from .config import load_settings
from .presets import creator_presets
from .readiness import RuntimeReadiness
from .pipeline_monitor import pipeline_snapshot
from .service import TransferService
from .tasks import TaskQueue, Worker


_worker_stop = threading.Event()
_worker_thread: threading.Thread | None = None


def _worker_forever() -> None:
    while not _worker_stop.is_set():
        try:
            result = worker().run_once()
            if not result.get("claimed"):
                _worker_stop.wait(1.0)
        except Exception:
            _worker_stop.wait(2.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _worker_thread
    _worker_stop.clear()
    if service().settings.embedded_worker:
        _worker_thread = threading.Thread(
            target=_worker_forever, name="transfer-hub-worker", daemon=True
        )
        _worker_thread.start()
    try:
        yield
    finally:
        _worker_stop.set()
        if _worker_thread:
            _worker_thread.join(timeout=5)
            _worker_thread = None


app = FastAPI(
    title="YouTube → Bilibili Transfer Hub", version="0.2.0", lifespan=lifespan
)
STATIC_DIR = Path(__file__).with_name("static")
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


@lru_cache
def composition() -> TransferHubCompositionRoot:
    return TransferHubCompositionRoot(load_settings())


@lru_cache
def service() -> TransferService:
    return composition().service


@lru_cache
def radar():
    return composition().radar


@lru_cache
def task_queue() -> TaskQueue:
    return composition().queue


@lru_cache
def bilibili_auth() -> BilibiliAuthManager:
    return BilibiliAuthManager(service().settings)


def worker() -> Worker:
    return composition().worker()


class CreatorInput(BaseModel):
    name: str
    source_url: str
    channel_id: str = ""
    topics: list[str] = Field(default_factory=list)
    license_status: str = "authorized"
    authorization_ref: str = ""
    subscriber_count: int | None = Field(default=None, ge=0)
    subscriber_count_hidden: bool = False


class CreatorEnabledInput(BaseModel):
    enabled: bool


class CreatorAuthorizationInput(BaseModel):
    authorized: bool


class PrepareInput(BaseModel):
    short_intro: str | None = None
    cover_prompt: str | None = Field(default=None, max_length=4000)
    cover_reference: str | None = Field(default=None, max_length=2000)


class CoverInput(BaseModel):
    prompt: str | None = Field(default=None, max_length=4000)
    reference_image: str | None = Field(default=None, max_length=2000)


class PublishInput(BaseModel):
    execute: bool = False
    schedule: str | None = None


class OutcomeInput(BaseModel):
    views: int
    likes: int
    comments: int


class PublicationInput(BaseModel):
    bvid: str
    published_at: str | None = None


class RadarScanInput(BaseModel):
    topics: list[str] = Field(default_factory=list)
    limit: int = Field(default=100, ge=1, le=500)


class YouTubeRadarInput(BaseModel):
    categories: list[str] = Field(default_factory=list)
    include_followed: bool = True
    dedupe: bool = True


class TopicDiscoveryInput(BaseModel):
    topic: str = Field(min_length=1, max_length=200)


class PreprocessJobInput(BaseModel):
    require_dedupe: bool = True


class LocalizationJobInput(BaseModel):
    execute: bool = True
    engine_id: str | None = Field(
        default=None, pattern=r"^(native|youdub)$"
    )
    profile: str | None = Field(default=None, min_length=1, max_length=120)


class ProductionCampaignInput(BaseModel):
    campaign_id: str | None = Field(default=None, max_length=120)
    target_count: int = Field(default=10, ge=1, le=100)


@app.get("/", include_in_schema=False)
def dashboard_page():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/status")
def status() -> dict:
    return service().status()


@app.get("/readiness")
def readiness() -> dict:
    return RuntimeReadiness(service().settings).inspect(
        radar().provider.status(), service().audio_tts_status()
    )


@app.get("/dashboard")
def dashboard() -> dict:
    candidates = service().store.list_candidates()
    dedupe_checks = service().store.list_dedupe_checks("candidate")
    latest_dedupe = {}
    for check in dedupe_checks:
        latest_dedupe.setdefault(check["entity_id"], check)
    for candidate in candidates:
        candidate["prediction"] = service().store.latest_prediction(candidate["id"])
        candidate["artifacts"] = service().store.artifacts(candidate["id"])
        candidate["dedupe"] = latest_dedupe.get(candidate["id"])
    app_status = service().status()
    radar_status = radar().provider.status()
    return {
        "status": app_status,
        "creators": service().store.list_creators(enabled_only=False),
        "candidates": candidates,
        "jobs": service().store.list_jobs(limit=100),
        "job_metrics": service().store.job_metrics(),
        "radar": {
            "status": radar_status,
            "items": service().store.list_radar_items(limit=100),
        },
        "youtube_radar": {
            "categories": service().settings.youtube_radar_categories,
        },
        "publisher": service().publisher_status(),
        "readiness": RuntimeReadiness(service().settings).inspect(
            radar_status, app_status["audio_tts"]
        ),
    }


@app.get("/pipeline/monitor")
def pipeline_monitor() -> dict:
    app_service = service()
    app_status = app_service.status()
    runtime_readiness = RuntimeReadiness(app_service.settings).inspect(
        radar().provider.status(), app_status["audio_tts"]
    )
    return pipeline_snapshot(
        app_service.store, app_service.settings, runtime_readiness
    )


@app.get("/jobs")
def jobs(status: str | None = None, limit: int = 100) -> list[dict]:
    return service().store.list_jobs(status, limit)


@app.get("/jobs/metrics")
def job_metrics() -> dict:
    return service().store.job_metrics()


@app.get("/jobs/{job_id}")
def job(job_id: str) -> dict:
    return _call(service().store.job_receipt, job_id)


@app.post("/jobs/{job_id}/retry")
def retry_job(job_id: str, delay_seconds: int = 0) -> dict:
    return _call(service().store.retry_job, job_id, delay_seconds)


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    return _call(service().store.cancel_job, job_id)


@app.post("/jobs/run-once")
def run_job_once() -> dict:
    return worker().run_once()


@app.post("/jobs/radar")
def enqueue_radar(body: RadarScanInput) -> dict:
    from datetime import date

    topics = body.topics or service().settings.radar_default_topics
    return task_queue().enqueue(
        "radar.scan",
        {"topics": topics, "limit": body.limit},
        idempotency_key=f"radar:{','.join(topics)}:{body.limit}:{date.today()}",
        priority=20,
    )


@app.post("/jobs/youtube-radar")
def enqueue_youtube_radar(
    body: YouTubeRadarInput, background_tasks: BackgroundTasks
) -> dict:
    from datetime import datetime, timezone

    categories = body.categories or service().settings.youtube_radar_categories
    normalized = [item.strip() for item in categories if item.strip()]
    if not normalized and not body.include_followed:
        raise HTTPException(
            status_code=400, detail="至少选择关注博主或填写一个 YouTube 热门品类"
        )
    time_bucket = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
    job = task_queue().enqueue(
        "youtube.radar",
        {
            "categories": normalized,
            "include_followed": body.include_followed,
            "dedupe": body.dedupe,
        },
        idempotency_key=(
            f"youtube-radar:{','.join(item.casefold() for item in normalized)}:"
            f"{body.include_followed}:{body.dedupe}:{time_bucket}"
        ),
        priority=15,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return job


@app.get("/settings/bilibili-auth")
def bilibili_auth_status() -> dict:
    return bilibili_auth().status()


@app.get("/bilibili/publisher/status")
def bilibili_publisher_status() -> dict:
    return service().publisher_status()


@app.post("/bilibili/publisher/probe")
def probe_bilibili_publisher() -> dict:
    return _call(service().probe_publisher)


@app.post("/settings/bilibili-auth/start")
def start_bilibili_auth() -> dict:
    return _call(bilibili_auth().start)


@app.get("/settings/bilibili-auth/qr", include_in_schema=False)
def bilibili_auth_qr():
    manager = bilibili_auth()
    status = manager.status()
    if not status["qr_ready"] or not manager.qr_file.exists():
        raise HTTPException(status_code=404, detail="登录二维码尚未就绪或已经失效")
    return FileResponse(
        manager.qr_file,
        media_type="image/png",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/jobs/discover-followed")
def enqueue_discover_followed() -> dict:
    from datetime import date

    return task_queue().enqueue(
        "discovery.followed",
        {},
        idempotency_key=f"discover-followed:{date.today()}",
        priority=15,
    )


@app.post("/jobs/discover-topic")
def enqueue_discover_topic(body: TopicDiscoveryInput) -> dict:
    from datetime import date

    return task_queue().enqueue(
        "discovery.topic",
        {"topic": body.topic},
        idempotency_key=f"discover-topic:{body.topic.casefold()}:{date.today()}",
        priority=15,
    )


@app.post("/jobs/dedupe")
def enqueue_dedupe() -> dict:
    from datetime import date

    return task_queue().enqueue(
        "dedupe.all",
        {},
        idempotency_key=f"dedupe:{date.today()}",
        priority=25,
    )


@app.post("/candidates/{candidate_id}/queue")
def add_candidate_to_queue(candidate_id: str) -> dict:
    return _call(
        service().add_candidate_to_queue,
        candidate_id,
        source="youtube_radar",
    )


@app.post("/candidates/{candidate_id}/follow-and-authorize")
def follow_candidate_creator(candidate_id: str) -> dict:
    return _call(
        service().follow_candidate_creator,
        candidate_id,
        authorize=True,
        source="youtube_radar",
    )


@app.post("/jobs/candidates/{candidate_id}/preprocess")
def enqueue_preprocess(candidate_id: str, body: PreprocessJobInput) -> dict:
    candidate = _call(service().store.get_candidate, candidate_id)
    return task_queue().enqueue(
        "candidate.preprocess",
        {"candidate_id": candidate_id, "require_dedupe": body.require_dedupe},
        idempotency_key=f"preprocess:v1:{candidate_id}:{candidate.get('source_id')}",
        priority=10,
    )


@app.post("/jobs/candidates/{candidate_id}/localize")
def enqueue_localize(
    candidate_id: str,
    body: LocalizationJobInput,
    background_tasks: BackgroundTasks,
) -> dict:
    app_service = service()
    candidate = _call(app_service.store.get_candidate, candidate_id)
    selected_engine = (
        body.engine_id or app_service.settings.localization_default_engine
    )
    job = task_queue().enqueue(
        "candidate.localize",
        {
            "candidate_id": candidate_id,
            "execute": body.execute,
            "engine_id": selected_engine,
            "profile": body.profile,
        },
        idempotency_key=(
            f"localize:v6:{candidate_id}:{candidate.get('source_id')}:"
            f"{body.execute}:{selected_engine}:"
            f"{body.profile or 'default'}"
        ),
        priority=8,
        max_attempts=2,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return job


@app.post("/jobs/candidates/{candidate_id}/production")
def enqueue_production(
    candidate_id: str,
    background_tasks: BackgroundTasks,
) -> dict:
    candidate = _call(service().store.get_candidate, candidate_id)
    job = task_queue().enqueue(
        "candidate.production",
        {
            "candidate_id": candidate_id,
            "execute_publish": None,
        },
        idempotency_key=(
            f"production:unattended-v14:{candidate_id}:"
            f"{candidate.get('source_id')}"
        ),
        priority=12,
        max_attempts=2,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return job


@app.post("/jobs/production-campaigns")
def enqueue_production_campaign(
    body: ProductionCampaignInput,
    background_tasks: BackgroundTasks,
) -> dict:
    requested_campaign_id = (body.campaign_id or "").strip()
    if not requested_campaign_id:
        active = next(
            (
                job
                for job in service().store.list_jobs(limit=500)
                if job.get("kind") == "production.campaign"
                and job.get("status") in {"queued", "running"}
            ),
            None,
        )
        if active is not None:
            return {**active, "already_active": True}
    campaign_id = requested_campaign_id or (
        f"bilibili-{uuid.uuid4().hex[:12]}"
    )
    job = task_queue().enqueue(
        "production.campaign",
        {
            "campaign_id": campaign_id,
            "target_count": body.target_count,
            "feedback_skipped": True,
        },
        idempotency_key=(
            f"production-campaign:v1:{campaign_id}:{body.target_count}"
        ),
        priority=100,
        max_attempts=2,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return {
        **job,
        "campaign_id": campaign_id,
        "already_active": False,
    }


@app.post("/jobs/candidates/{candidate_id}/audio-separation")
def enqueue_audio_separation(
    candidate_id: str,
    background_tasks: BackgroundTasks,
) -> dict:
    candidate = _call(service().store.get_candidate, candidate_id)
    job = task_queue().enqueue(
        "candidate.audio_separate",
        {"candidate_id": candidate_id},
        idempotency_key=(
            f"audio-separation:bs-roformer-v1:"
            f"{candidate_id}:{candidate.get('source_id')}"
        ),
        priority=9,
        max_attempts=2,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return job


@app.post("/jobs/candidates/{candidate_id}/subtitle-comparison")
def enqueue_subtitle_comparison(
    candidate_id: str,
    background_tasks: BackgroundTasks,
) -> dict:
    candidate = _call(service().store.get_candidate, candidate_id)
    job = task_queue().enqueue(
        "candidate.subtitle_compare",
        {"candidate_id": candidate_id},
        idempotency_key=(
            f"subtitle-comparison:full-context-once-v3:"
            f"{candidate_id}:{candidate.get('source_id')}:"
            f"{service().settings.minimax_model}"
        ),
        priority=9,
        max_attempts=3,
    )
    if job["status"] == "queued":
        background_tasks.add_task(worker().run_once)
    return job


@app.get("/creators")
def creators() -> list[dict]:
    return service().store.list_creators(enabled_only=False)


@app.get("/youtube/creators/search")
def search_youtube_creators(q: str, limit: int = 8) -> list[dict]:
    return _call(service().search_creators, q, limit)


@app.post("/creators")
def add_creator(body: CreatorInput) -> dict:
    return service().add_creator(
        body.name,
        body.source_url,
        body.channel_id,
        body.topics,
        body.license_status,
        body.authorization_ref,
        body.subscriber_count,
        body.subscriber_count_hidden,
    )


@app.post("/creators/{creator_id}/enabled")
def set_creator_enabled(creator_id: str, body: CreatorEnabledInput) -> dict:
    return _call(
        service().store.update_creator, creator_id, enabled=body.enabled
    )


@app.post("/creators/{creator_id}/authorization")
def set_creator_authorization(
    creator_id: str, body: CreatorAuthorizationInput
) -> dict:
    return _call(
        service().set_creator_authorization,
        creator_id,
        authorized=body.authorized,
    )


@app.post("/creators/{creator_id}/statistics/refresh")
def refresh_creator_statistics(creator_id: str) -> dict:
    return _call(service().refresh_creator_statistics, creator_id)


@app.get("/presets/creators")
def presets() -> list[dict]:
    return creator_presets()


@app.post("/presets/creators/install")
def install_presets() -> dict:
    return service().seed_creator_presets()


@app.get("/candidates")
def candidates(state: str | None = None) -> list[dict]:
    return service().store.list_candidates(state)


@app.post("/discovery/followed")
def discover_followed() -> dict:
    return service().discover_followed()


@app.post("/selection/batches")
def create_selection_batch() -> dict:
    return _call(service().create_topic_selection_batch)


@app.get("/selection/batches")
def selection_batches(limit: int = 50) -> list[dict]:
    return service().store.list_selection_batches(limit)


@app.get("/selection/scores")
def selection_scores(
    scoring_version: str | None = None,
    pool_status: str | None = None,
) -> list[dict]:
    return service().store.list_selection_scores(
        scoring_version=scoring_version,
        pool_status=pool_status,
    )


@app.post("/discovery/topics/{topic}")
def discover_topic(topic: str) -> dict:
    return service().discover_topic(topic)


@app.post("/dedupe/run")
def dedupe_all() -> dict:
    return _call(service().dedupe_all)


@app.post("/dedupe/creators/{creator_id}")
def dedupe_creator(creator_id: str) -> dict:
    return _call(service().check_creator_duplicate, creator_id)


@app.post("/dedupe/candidates/{candidate_id}")
def dedupe_candidate(candidate_id: str) -> dict:
    return _call(service().check_candidate_duplicate, candidate_id)


@app.get("/dedupe/checks")
def dedupe_checks(
    entity_type: str | None = None, entity_id: str | None = None
) -> list[dict]:
    return service().store.list_dedupe_checks(entity_type, entity_id)


def _call(action, *args, **kwargs):
    try:
        return action(*args, **kwargs)
    except (KeyError, ValueError, PermissionError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/candidates/{candidate_id}/prepare")
def prepare(candidate_id: str, body: PrepareInput) -> dict:
    return _call(
        service().prepare,
        candidate_id,
        body.short_intro,
        body.cover_prompt,
        body.cover_reference,
    )


@app.post("/candidates/{candidate_id}/cover")
def generate_cover(candidate_id: str, body: CoverInput) -> dict:
    return _call(
        service().generate_cover,
        candidate_id,
        prompt=body.prompt,
        reference_image=body.reference_image,
    )


@app.post("/candidates/{candidate_id}/enrich")
def enrich(candidate_id: str) -> dict:
    return _call(service().enrich_candidate, candidate_id)


@app.post("/candidates/{candidate_id}/approve")
def approve(candidate_id: str) -> dict:
    return _call(service().approve, candidate_id)


@app.post("/candidates/{candidate_id}/localize")
def localize(candidate_id: str, execute: bool = False) -> dict:
    return _call(service().localize, candidate_id, dry_run=not execute)


@app.post("/candidates/{candidate_id}/subtitle")
def prepare_contextual_subtitle(candidate_id: str) -> dict:
    return _call(service().translate_subtitles_once, candidate_id)


@app.post("/candidates/{candidate_id}/publish")
def publish(candidate_id: str, body: PublishInput) -> dict:
    return _call(
        service().publish, candidate_id, execute=body.execute, schedule=body.schedule
    )


@app.post("/candidates/{candidate_id}/outcome")
def outcome(candidate_id: str, body: OutcomeInput) -> dict:
    return _call(
        service().record_outcome,
        candidate_id,
        body.views,
        body.likes,
        body.comments,
    )


@app.post("/model/train")
def train() -> dict:
    return service().train()


@app.post("/candidates/{candidate_id}/publication")
def bind_publication(candidate_id: str, body: PublicationInput) -> dict:
    result = _call(
        service().bind_publication, candidate_id, body.bvid, body.published_at
    )
    published_at = str(
        (result.get("metadata") or {}).get("bilibili_published_at") or ""
    )
    published = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    task_queue().enqueue(
        "monitor.once",
        {"candidate_id": candidate_id},
        idempotency_key=f"feedback-12h:v1:{candidate_id}",
        priority=5,
        max_attempts=5,
        available_at=(published + timedelta(hours=12)).isoformat(),
    )
    return result


@app.post("/monitor/run-once")
def monitor_once() -> dict:
    return service().monitor_once()


@app.get("/minimax/status")
def minimax_status() -> dict:
    return service().minimax_status()


@app.post("/minimax/probe")
def minimax_probe() -> dict:
    return _call(service().probe_minimax)


@app.get("/youtube/status")
def youtube_status() -> dict:
    return service().youtube_status()


@app.get("/audio-tts/status")
def audio_tts_status() -> dict:
    return service().audio_tts_status()


@app.post("/audio-tts/probe")
def audio_tts_probe() -> dict:
    return _call(service().probe_audio_tts)


@app.post("/youtube/probe")
def youtube_probe() -> dict:
    return _call(service().probe_youtube)
