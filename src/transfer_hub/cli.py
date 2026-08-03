from __future__ import annotations

import argparse
import json
import time
import uuid

from .config import load_settings
from .composition import TransferHubCompositionRoot
from .credentials import (
    delete_minimax_key,
    delete_youtube_key,
    save_minimax_key,
    save_youtube_key,
)
from .models import Candidate, LicenseStatus
from .presets import creator_presets
from .readiness import RuntimeReadiness
from .tasks import WorkerPool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transfer-hub")
    parser.add_argument("--config", default="config.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("status")
    commands.add_parser("readiness")
    commands.add_parser("list-creators")
    commands.add_parser("list-creator-presets")
    commands.add_parser("seed-creator-presets")
    candidates = commands.add_parser("list-candidates")
    candidates.add_argument("--state")

    creator = commands.add_parser("add-creator")
    creator.add_argument("--name", required=True)
    creator.add_argument("--url", required=True)
    creator.add_argument("--channel-id", default="")
    creator.add_argument("--topics", default="")
    creator.add_argument(
        "--license-status",
        choices=[status.value for status in LicenseStatus],
        default=LicenseStatus.AUTHORIZED.value,
    )
    creator.add_argument("--authorization-ref", default="")

    commands.add_parser("discover-followed")
    selection = commands.add_parser("select-topic-batch")
    selection.add_argument("--seed")
    commands.add_parser("list-selection-batches")
    commands.add_parser("list-selection-scores")
    commands.add_parser("dedupe-all")
    creator_dedupe = commands.add_parser("dedupe-creator")
    creator_dedupe.add_argument("creator_id")
    candidate_dedupe = commands.add_parser("dedupe-candidate")
    candidate_dedupe.add_argument("candidate_id")
    commands.add_parser("list-dedupe-checks")
    topic = commands.add_parser("discover-topic")
    topic.add_argument("topic")

    ingest = commands.add_parser("ingest")
    ingest.add_argument("--source-id", required=True)
    ingest.add_argument("--url", required=True)
    ingest.add_argument("--creator-name", required=True)
    ingest.add_argument("--creator-id", default="")
    ingest.add_argument("--title", required=True)
    ingest.add_argument("--topic", required=True)
    ingest.add_argument("--published-at", required=True)
    ingest.add_argument("--duration", type=int, default=0)
    ingest.add_argument("--views", type=int, default=0)
    ingest.add_argument("--likes", type=int, default=0)
    ingest.add_argument("--comments", type=int, default=0)
    ingest.add_argument("--thumbnail-url", default="")
    ingest.add_argument(
        "--license-status",
        choices=[status.value for status in LicenseStatus],
        default=LicenseStatus.UNKNOWN.value,
    )
    ingest.add_argument("--authorization-ref", default="")

    for name in ("prepare", "approve"):
        action = commands.add_parser(name)
        action.add_argument("candidate_id")
        if name == "prepare":
            action.add_argument("--intro")
            action.add_argument("--cover-prompt")
            action.add_argument("--cover-reference")
    cover = commands.add_parser("generate-cover")
    cover.add_argument("candidate_id")
    cover.add_argument("--prompt")
    cover.add_argument("--reference")
    enrich = commands.add_parser("enrich")
    enrich.add_argument("candidate_id")
    commands.add_parser("minimax-status")
    commands.add_parser("minimax-probe")
    commands.add_parser("minimax-save-key")
    commands.add_parser("minimax-delete-key")
    commands.add_parser("youtube-status")
    commands.add_parser("youtube-probe")
    commands.add_parser("youtube-save-key")
    commands.add_parser("youtube-delete-key")
    localize = commands.add_parser("localize")
    localize.add_argument("candidate_id")
    localize.add_argument("--execute", action="store_true")
    localize.add_argument(
        "--engine", choices=("youtome", "youdub")
    )
    localize.add_argument("--profile")
    acceptance = commands.add_parser("accept-localization-engines")
    acceptance.add_argument(
        "--report",
        default="work/acceptance/localization-acceptance.json",
    )
    publish = commands.add_parser("publish")
    publish.add_argument("candidate_id")
    publish.add_argument("--execute", action="store_true")
    publish.add_argument("--schedule")
    outcome = commands.add_parser("record-outcome")
    outcome.add_argument("candidate_id")
    outcome.add_argument("--views", type=int, required=True)
    outcome.add_argument("--likes", type=int, required=True)
    outcome.add_argument("--comments", type=int, required=True)
    bind = commands.add_parser("bind-publication")
    bind.add_argument("candidate_id")
    bind.add_argument("--bvid", required=True)
    bind.add_argument("--published-at")
    commands.add_parser("monitor-once")
    commands.add_parser("train")
    jobs = commands.add_parser("list-jobs")
    jobs.add_argument("--status")
    module_test_list = commands.add_parser("module-test-list")
    module_test_list.add_argument("--module")
    module_test_list.add_argument("--status")
    module_test_build = commands.add_parser("module-test-build")
    module_test_build.add_argument("--module", required=True)
    module_test_build.add_argument("--fault", action="append", required=True)
    module_test_build.add_argument("--name", default="")
    module_test_build.add_argument(
        "--profile",
        choices=("standard", "preflight", "full-audio"),
        default="standard",
    )
    module_test_suite = commands.add_parser("module-test-suite")
    module_test_suite.add_argument("suite_id")
    module_test_run = commands.add_parser("module-test-run")
    module_test_run.add_argument("suite_id")
    module_test_run.add_argument("--execute", action="store_true")
    module_test_show = commands.add_parser("module-test-show")
    module_test_show.add_argument("run_id")
    module_test_resume = commands.add_parser("module-test-resume")
    module_test_resume.add_argument("run_id")
    radar_job = commands.add_parser("enqueue-radar")
    radar_job.add_argument("--topics", default="")
    radar_job.add_argument("--limit", type=int, default=100)
    preprocess_job = commands.add_parser("enqueue-preprocess")
    preprocess_job.add_argument("candidate_id")
    preprocess_job.add_argument("--skip-dedupe", action="store_true")
    commands.add_parser("enqueue-discover-followed")
    discover_job = commands.add_parser("enqueue-discover-topic")
    discover_job.add_argument("topic")
    commands.add_parser("enqueue-dedupe")
    worker_parser = commands.add_parser("worker")
    worker_parser.add_argument("--once", action="store_true")
    worker_parser.add_argument("--poll-seconds", type=float, default=2)
    worker_parser.add_argument("--concurrency", type=int)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    composition = TransferHubCompositionRoot(load_settings(args.config))
    service = composition.service
    radar = composition.radar
    queue = composition.queue
    command = args.command
    if command == "init":
        result = {"ok": True, "database": str(service.settings.database)}
    elif command == "status":
        result = service.status()
    elif command == "readiness":
        result = RuntimeReadiness(service.settings).inspect(
            radar.provider.status(), service.audio_tts_status()
        )
    elif command == "list-creators":
        result = service.store.list_creators(enabled_only=False)
    elif command == "list-creator-presets":
        result = creator_presets()
    elif command == "seed-creator-presets":
        result = service.discovery_application.seed_creator_presets()
    elif command == "list-candidates":
        result = service.store.list_candidates(args.state)
    elif command == "add-creator":
        result = service.creator_watchlist.add(
            args.name,
            args.url,
            args.channel_id,
            [item.strip() for item in args.topics.split(",") if item.strip()],
            args.license_status,
            args.authorization_ref,
        )
    elif command == "discover-followed":
        result = service.discovery_application.discover_followed()
    elif command == "select-topic-batch":
        result = service.create_topic_selection_batch(seed=args.seed)
    elif command == "list-selection-batches":
        result = service.store.list_selection_batches()
    elif command == "list-selection-scores":
        result = service.store.list_selection_scores()
    elif command == "dedupe-all":
        result = service.duplicate_screening.dedupe_all()
    elif command == "dedupe-creator":
        result = service.duplicate_screening.check_creator_duplicate(args.creator_id)
    elif command == "dedupe-candidate":
        result = service.duplicate_screening.check_candidate_duplicate(
            args.candidate_id
        )
    elif command == "list-dedupe-checks":
        result = service.store.list_dedupe_checks()
    elif command == "discover-topic":
        result = service.discovery_application.discover_topic(args.topic)
    elif command == "ingest":
        candidate = Candidate(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"youtube:{args.source_id}")),
            source_id=args.source_id,
            source_url=args.url,
            creator_id=args.creator_id or args.creator_name,
            creator_name=args.creator_name,
            title=args.title,
            topic=args.topic,
            published_at=args.published_at,
            duration_seconds=args.duration,
            views=args.views,
            likes=args.likes,
            comments=args.comments,
            thumbnail_url=args.thumbnail_url,
            license_status=LicenseStatus(args.license_status),
            authorization_ref=args.authorization_ref,
        )
        result = {"candidate": candidate.to_dict(), "prediction": service.ingest(candidate)}
    elif command == "prepare":
        result = service.candidate_packaging.prepare(
            args.candidate_id,
            args.intro,
            args.cover_prompt,
            args.cover_reference,
        )
    elif command == "generate-cover":
        result = service.generate_cover(
            args.candidate_id,
            prompt=args.prompt,
            reference_image=args.reference,
        )
    elif command == "enrich":
        result = service.enrich_candidate(args.candidate_id)
    elif command == "minimax-status":
        result = service.minimax_status()
    elif command == "minimax-probe":
        result = service.probe_minimax()
    elif command == "minimax-save-key":
        result = save_minimax_key(
            service.settings.minimax_region,
            service.settings.minimax_credential_product,
        )
    elif command == "minimax-delete-key":
        result = delete_minimax_key(
            service.settings.minimax_region,
            service.settings.minimax_credential_product,
        )
    elif command == "youtube-status":
        result = service.youtube_status()
    elif command == "youtube-probe":
        result = service.probe_youtube()
    elif command == "youtube-save-key":
        result = save_youtube_key()
    elif command == "youtube-delete-key":
        result = delete_youtube_key()
    elif command == "approve":
        result = service.candidate_approval.approve(args.candidate_id)
    elif command == "localize":
        if args.execute:
            result = service.localization_workflow.localize_with_engine(
                args.candidate_id,
                engine_id=args.engine,
                profile=args.profile,
            )
        else:
            result = service.localization_workflow.localize(
                args.candidate_id, dry_run=not args.execute
            )
    elif command == "accept-localization-engines":
        result = service.localization_workflow.run_localization_acceptance(
            report_path=args.report,
        )
    elif command == "publish":
        result = service.publish(
            args.candidate_id, execute=args.execute, schedule=args.schedule
        )
    elif command == "record-outcome":
        result = service.record_outcome(
            args.candidate_id, args.views, args.likes, args.comments
        )
    elif command == "bind-publication":
        result = service.bind_publication(
            args.candidate_id, args.bvid, args.published_at
        )
    elif command == "monitor-once":
        result = service.monitor_once()
    elif command == "train":
        result = service.train()
    elif command == "list-jobs":
        result = service.store.list_jobs(args.status)
    elif command == "module-test-list":
        result = service.module_regression.dashboard(
            module_id=args.module,
            status=args.status,
        )
    elif command == "module-test-build":
        result = service.module_regression.create_suite(
            name=args.name,
            module_id=args.module,
            fault_ids=args.fault,
            profile=args.profile,
        )
    elif command == "module-test-suite":
        result = service.module_regression.suite(args.suite_id)
    elif command == "module-test-run":
        run = service.module_regression.create_run(args.suite_id)
        if args.execute:
            result = service.module_regression.run(run["id"])
        else:
            job = queue.enqueue(
                "module.regression.run",
                {"run_id": run["id"], "suite_id": args.suite_id},
                idempotency_key=f"module-regression:{run['id']}",
                priority=30,
                max_attempts=1,
            )
            service.store.bind_module_test_run_job(run["id"], job["id"])
            result = {**run, "job_id": job["id"]}
    elif command == "module-test-show":
        result = service.module_regression.run_receipt(args.run_id)
    elif command == "module-test-resume":
        result = service.module_regression.run(args.run_id)
    elif command == "enqueue-radar":
        topics = [item.strip() for item in args.topics.split(",") if item.strip()]
        result = queue.enqueue(
            "radar.scan",
            {
                "topics": topics or service.settings.radar_default_topics,
                "limit": args.limit,
            },
        )
    elif command == "enqueue-preprocess":
        result = queue.enqueue(
            "candidate.preprocess",
            {
                "candidate_id": args.candidate_id,
                "require_dedupe": not args.skip_dedupe,
            },
        )
    elif command == "enqueue-discover-followed":
        result = queue.enqueue("discovery.followed", {})
    elif command == "enqueue-discover-topic":
        result = queue.enqueue("discovery.topic", {"topic": args.topic})
    elif command == "enqueue-dedupe":
        result = queue.enqueue("dedupe.all", {})
    elif command == "worker":
        runner = composition.worker()
        if args.once:
            result = runner.run_once()
        else:
            concurrency = (
                args.concurrency
                if args.concurrency is not None
                else service.settings.worker_concurrency
            )
            pool = WorkerPool(
                lambda worker_id: composition.worker(worker_id=worker_id),
                concurrency=concurrency,
                poll_seconds=args.poll_seconds,
            )
            pool.start()
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pool.stop(timeout=5)
                result = {
                    "stopped": True,
                    "worker_ids": list(pool.worker_ids),
                    "concurrency": pool.concurrency,
                }
    else:
        raise AssertionError(command)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    failed_synchronous_module_test = (
        command == "module-test-run" and args.execute
    ) or command == "module-test-resume"
    if failed_synchronous_module_test and result.get("status") != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
