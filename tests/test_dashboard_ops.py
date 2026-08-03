from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]
STATIC = ROOT / "src" / "transfer_hub" / "static"


class DashboardOpsContractTest(unittest.TestCase):
    def test_dashboard_exposes_readiness_and_module_test_surfaces(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="readiness-grid"', html)
        self.assertIn('id="module-tests"', html)
        self.assertIn('id="module-test-faults"', html)
        self.assertIn('id="module-test-create-suite"', html)
        self.assertIn('id="page-alert"', html)
        self.assertNotIn('id="job-drawer"', html)

    def test_frontend_uses_agent_facing_module_test_contracts(self) -> None:
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('optionalRequest("/module-tests")', javascript)
        self.assertIn('request("/module-tests/suites"', javascript)
        self.assertIn('/runs`, { method: "POST" }', javascript)
        self.assertIn("agent_contract", javascript)
        self.assertIn('optionalRequest("/readiness")', javascript)

    def test_overview_button_starts_the_complete_production_pipeline(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-start-button"', html)
        self.assertIn('data-action="pipeline-start"', html)
        self.assertIn("启动持续产出", html)
        self.assertIn('request("/jobs/production-campaigns"', javascript)
        self.assertIn("JSON.stringify({})", javascript)
        self.assertIn("持续产出运行中", javascript)
        self.assertNotIn('if (action === "worker")', javascript)

    def test_dynamic_content_is_escaped_and_external_urls_are_restricted(self) -> None:
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn("function escapeHtml", javascript)
        self.assertIn("/^https?:\\/\\//i.test", javascript)
        self.assertIn("function safeJson", javascript)
        self.assertIn("escapeHtml(fault.error)", javascript)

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
        discovery_source = (
            ROOT
            / "src"
            / "transfer_hub"
            / "application"
            / "discovery.py"
        ).read_text(encoding="utf-8")
        self.assertIn("youtube_radar_only", discovery_source)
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
            "modules",
            "module-tests",
            "readiness",
            "settings",
        ):
            self.assertIn(f'data-page="{page}"', html)
            self.assertIn(f'data-page-link="{page}"', html)
        self.assertIn("function activatePage(", javascript)
        self.assertIn('window.addEventListener("hashchange"', javascript)
        self.assertIn(".module-page.active", stylesheet)
        self.assertIn("overflow: hidden", stylesheet)

    def test_pipeline_monitor_uses_video_queue_topology_and_information_panel(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")
        stylesheet = (STATIC / "app.css").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-live-id"', html)
        self.assertIn('class="pipeline-workbench"', html)
        self.assertIn('class="pipeline-video-queue"', html)
        self.assertIn('id="pipeline-video-queue-list"', html)
        self.assertIn('class="pipeline-information-panel"', html)
        self.assertIn('id="pipeline-information-content"', html)
        self.assertIn('id="console-version"', html)
        self.assertIn('id="console-api-version"', html)
        self.assertIn('/assets/app.js?v=38', html)
        self.assertIn('id="pipeline-pause-button"', html)
        self.assertIn('id="pipeline-clear-button"', html)
        self.assertNotIn("STAGE INSPECTOR", html)
        self.assertNotIn("最近事件", html)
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
        self.assertIn("function pipelineStageForCandidate", javascript)
        self.assertIn("function pipelineQueueData", javascript)
        self.assertIn("正在获取并筛选下一条视频", javascript)
        self.assertIn('job.kind === "production.campaign"', javascript)
        self.assertIn("--project-fill:", javascript)
        self.assertIn("function renderPipelineEdges", javascript)
        self.assertIn("function renderPipelineInformation", javascript)
        self.assertIn("function loadPipelineInformation", javascript)
        self.assertIn("pipelineDetailPending", javascript)
        self.assertIn("refreshPending", javascript)
        self.assertNotIn("/assets/runtime/subtitle-progress.json", javascript)
        self.assertIn("function renderConsoleVersion", javascript)
        self.assertIn('EXPECTED_PIPELINE_API_VERSION = "pipeline-monitor-v3"', javascript)
        self.assertIn('"/production/pause"', javascript)
        self.assertIn('"/production/resume"', javascript)
        self.assertIn('"/production/clear"', javascript)
        self.assertIn("data-pipeline-candidate", javascript)
        self.assertIn("<audio controls", javascript)
        self.assertIn("<video controls", javascript)
        self.assertIn("pipelineStageDescriptions", javascript)
        self.assertIn(".pipeline-node-edge.is-live", stylesheet)
        self.assertIn("horizontal means sequence", stylesheet)
        self.assertIn(".topology-column.is-parallel", stylesheet)
        self.assertIn(".topology-node.running", stylesheet)
        self.assertIn(".pipeline-video-card", stylesheet)
        self.assertIn(".pipeline-subtitle-list", stylesheet)
        self.assertIn(".pipeline-dubbing-segments", stylesheet)
        self.assertIn(".pipeline-information-meta", stylesheet)
        self.assertIn("background: var(--project-fill, transparent)", stylesheet)
        self.assertIn(".topology-node.unwired", stylesheet)

    def test_pipeline_focus_header_and_timing_are_explicit(self) -> None:
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        javascript = (STATIC / "app.js").read_text(encoding="utf-8")

        self.assertIn('id="pipeline-focus-title"', html)
        self.assertIn('id="pipeline-live-id"', html)
        self.assertIn('id="pipeline-information-duration"', html)
        self.assertIn('id="pipeline-information-updated"', html)
        self.assertIn("project.elapsed_ms", javascript)
        self.assertIn("project.updated_at", javascript)


if __name__ == "__main__":
    unittest.main()
