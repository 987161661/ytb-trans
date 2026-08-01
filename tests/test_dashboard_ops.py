from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
STATIC = ROOT / "src" / "transfer_hub" / "static"


class DashboardOpsContractTest(unittest.TestCase):
    def test_dashboard_exposes_readiness_and_job_detail_surfaces(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="readiness-grid"', html)
        self.assertIn('id="job-drawer"', html)
        self.assertIn('id="page-alert"', html)
        self.assertIn('data-job-filter="failed"', html)

    def test_frontend_uses_existing_job_control_contracts(self) -> None:
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('request(`/jobs/${encodeURIComponent(jobId)}`)', javascript)
        self.assertIn("receipt.job", javascript)
        self.assertIn("state.data?.job_metrics", javascript)
        self.assertIn('/retry`', javascript)
        self.assertIn('/cancel`', javascript)
        self.assertIn('optionalRequest("/readiness")', javascript)

    def test_overview_button_starts_the_complete_production_pipeline(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-start-button"', html)
        self.assertIn('data-action="pipeline-start"', html)
        self.assertIn("启动产出循环", html)
        self.assertIn('request("/jobs/production-campaigns"', javascript)
        self.assertIn("JSON.stringify({ target_count: 10 })", javascript)
        self.assertIn("产出循环运行中", javascript)
        self.assertNotIn('if (action === "worker")', javascript)

    def test_dynamic_content_is_escaped_and_external_urls_are_restricted(self) -> None:
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn("function escapeHtml", javascript)
        self.assertIn("/^https?:\\/\\//i.test", javascript)
        self.assertIn("escapeHtml(safeJson(job.payload))", javascript)

    def test_creator_watchlist_shows_subscribers_and_authorization_controls(self) -> None:
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")
        stylesheet = (STATIC / "app.css").read_text(encoding="utf-8")

        self.assertIn("function formatSubscriberCount", javascript)
        self.assertIn("subscriber_count_hidden", javascript)
        self.assertIn("data-toggle-authorization", javascript)
        self.assertIn("设为未授权", javascript)
        self.assertIn("/authorization`", javascript)
        self.assertIn(".subscriber-signal", stylesheet)
        self.assertIn(".authorization-chip.unauthorized", stylesheet)

    def test_video_radar_is_a_shuffled_unfollowed_creator_discovery_surface(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")
        stylesheet = (STATIC / "app.css").read_text(encoding="utf-8")

        self.assertIn('id="radar-shuffle"', html)
        self.assertIn('id="include-followed" type="checkbox">', html)
        self.assertIn("function radarDiscoveryCandidates", javascript)
        self.assertIn("state.radarShuffleSeed", javascript)
        self.assertIn("data-radar-queue", javascript)
        self.assertIn("data-radar-follow", javascript)
        self.assertIn("metadata.radar_title_translation", javascript)
        service_source = (
            ROOT / "src" / "transfer_hub" / "service.py"
        ).read_text(encoding="utf-8")
        self.assertIn("youtube_radar_only", service_source)
        self.assertIn("hasPublishedDate", javascript)
        self.assertIn("发布日期：", javascript)
        self.assertIn("/follow-and-authorize`", javascript)
        self.assertIn("/queue`", javascript)
        self.assertIn("grid-template-columns: repeat(4", stylesheet)
        self.assertIn("aspect-ratio: 16 / 9", stylesheet)
        self.assertIn("flex: 0 0 auto", stylesheet)

    def test_dashboard_modules_are_routed_as_single_view_pages(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")
        stylesheet = (STATIC / "app.css").read_text(encoding="utf-8")

        for page in (
            "overview",
            "pipeline-monitor",
            "radar",
            "creators",
            "candidates",
            "jobs",
            "readiness",
            "settings",
        ):
            self.assertIn(f'data-page="{page}"', html)
            self.assertIn(f'data-page-link="{page}"', html)
        self.assertIn("function activatePage(", javascript)
        self.assertIn('window.addEventListener("hashchange"', javascript)
        self.assertIn(".module-page.active", stylesheet)
        self.assertIn("overflow: hidden", stylesheet)

    def test_pipeline_monitor_uses_signal_topology_and_stage_inspector(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")
        stylesheet = (STATIC / "app.css").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-live-id"', html)
        self.assertIn('id="pipeline-project-legend"', html)
        self.assertIn('class="pipeline-workbench"', html)
        self.assertIn('class="pipeline-inspector"', html)
        self.assertIn("const pipelineTopology", javascript)
        self.assertIn("const pipelineColumns", javascript)
        self.assertEqual(javascript.count("parallel: true"), 2)
        self.assertIn(
            '{ key: "packaging", stages: ["cover", "description"], parallel: true, parallelLabel: "并行生成" }',
            javascript,
        )
        self.assertIn(
            '{ key: "localization-inputs", stages: ["subtitle", "separation"], parallel: true, parallelLabel: "并行处理" }',
            javascript,
        )
        self.assertIn('["approval", "subtitle"]', javascript)
        self.assertIn('["approval", "separation"]', javascript)
        self.assertIn('["subtitle", "dubbing"]', javascript)
        self.assertIn('["separation", "dubbing"]', javascript)
        self.assertIn('["dubbing", "mix"]', javascript)
        self.assertIn('["mix", "render"]', javascript)
        self.assertIn('["render", "preprocess"]', javascript)
        self.assertIn('["cover", "quality"]', javascript)
        self.assertIn('["description", "quality"]', javascript)
        self.assertNotIn('\n  ["subtitle", "separation"],\n', javascript)
        self.assertIn('["feedback", "screen"]', javascript)
        self.assertNotIn('{ key: "loop", stages: ["loop"] }', javascript)
        self.assertIn('cover: "09A"', javascript)
        self.assertIn('description: "09B"', javascript)
        self.assertIn('subtitle: "04A"', javascript)
        self.assertIn('separation: "04B"', javascript)
        self.assertIn('reused: "本次复用"', javascript)
        self.assertIn("const sourceReady", javascript)
        self.assertIn("下一轮搜索", javascript)
        self.assertIn("is-return", stylesheet)
        self.assertIn("const pipelineEdges", javascript)
        self.assertIn("function pipelineProjectFill", javascript)
        self.assertIn("--project-fill:", javascript)
        self.assertIn("function renderPipelineEdges", javascript)
        self.assertIn("function renderPipelineInspector", javascript)
        self.assertIn("pipelineStageDescriptions", javascript)
        self.assertIn(".pipeline-node-edge.is-live", stylesheet)
        self.assertIn("horizontal means sequence", stylesheet)
        self.assertIn(".topology-column.is-parallel", stylesheet)
        self.assertIn(".topology-node.running", stylesheet)
        self.assertIn(".pipeline-project-legend", stylesheet)
        self.assertIn("background: var(--project-fill, transparent)", stylesheet)
        self.assertIn(".topology-node.unwired", stylesheet)

    def test_pipeline_focus_header_and_event_scope_are_explicit(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-focus-title"', html)
        self.assertIn('id="pipeline-live-id"', html)
        self.assertIn('data-pipeline-events-scope="all"', html)
        self.assertIn('pipelineEventScope: "focus"', javascript)
        self.assertIn("pipeline.focus_title", javascript)
        self.assertIn("pipeline.focus_run_id", javascript)
        self.assertIn("pipeline.all_events", javascript)


if __name__ == "__main__":
    unittest.main()
