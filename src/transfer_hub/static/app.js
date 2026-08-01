const state = {
  data: null,
  busy: false,
  jobFilter: "all",
  selectedJobId: null,
  lastFocused: null,
  pipelineStageFilter: "all",
  pipelineEventScope: "focus",
  creatorSearchResults: [],
  activePage: "overview",
  radarShuffleSeed: `${Date.now()}-${Math.random()}`,
};
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const pageMeta = {
  overview: ["CONTROL ROOM", "运行总览", "从热点到成片，掌握当前系统脉搏。"],
  "pipeline-monitor": ["END-TO-END TRACE", "链路监控", "沿生产顺序定位阻断，并检查每一步运行证据。"],
  radar: ["YOUTUBE VIDEO RADAR", "视频雷达", "每次换一批未关注频道，挑选值得制作的新视频。"],
  creators: ["CREATOR WATCHLIST", "博主管理", "维护固定观察频道和授权状态。"],
  candidates: ["SELECTION & PREPROCESS", "候选预加工", "完成去重、预测、文案与生产前检查。"],
  jobs: ["LEASED EXECUTION", "任务控制", "查看队列、重试失败任务并追踪执行收据。"],
  readiness: ["LAUNCH CLEARANCE", "运行依赖", "核对凭据、组件和发布链路的就绪状态。"],
  settings: ["LOCAL ACCOUNT VAULT", "账号配置", "管理本机 B 站登录会话和投稿运行时。"],
};

function activatePage(pageId, updateHash = false) {
  const nextPage = pageMeta[pageId] ? pageId : "overview";
  state.activePage = nextPage;
  $$("[data-page]").forEach(page => {
    const active = page.dataset.page === nextPage;
    page.classList.toggle("active", active);
    page.setAttribute("aria-hidden", String(!active));
  });
  $$("[data-page-link]").forEach(link => {
    const active = link.dataset.pageLink === nextPage;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  const [kicker, title, description] = pageMeta[nextPage];
  $("#page-kicker").textContent = kicker;
  $("#page-title").textContent = title;
  $("#page-description").textContent = description;
  document.title = `${title} · 译界观测台`;
  if (updateHash && location.hash !== `#${nextPage}`) history.pushState(null, "", `#${nextPage}`);
}

function activatePageFromLocation() {
  activatePage(decodeURIComponent(location.hash.slice(1)) || "overview");
}

function escapeHtml(value = "") {
  return String(value).replace(/[&<>"']/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#039;" })[c]);
}
function safeJson(value) {
  try { return JSON.stringify(value ?? {}, null, 2); } catch (_) { return String(value ?? ""); }
}
function fmt(value) { return new Intl.NumberFormat("zh-CN").format(Number(value) || 0); }
function fmtTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? String(value) : date.toLocaleString("zh-CN", { hour12: false });
}
function fmtPublishedDate(value) {
  if (!value) return "发布日期未知";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return `发布日期：${String(value)}`;
  return `发布日期：${date.toLocaleDateString("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit" })}`;
}
function shortId(value) { return value ? String(value).slice(0, 8) : "—"; }
function externalUrl(value) {
  return /^https?:\/\//i.test(String(value || "")) ? String(value) : "#";
}
function toast(message, error = false) {
  const node = $("#toast");
  node.textContent = message;
  node.className = `toast show${error ? " error" : ""}`;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => node.className = "toast", 3600);
}
function showPageError(message) {
  $("#page-alert-copy").textContent = `${message}。检查后台服务后可重新连接，现有页面数据不会被清空。`;
  $("#page-alert").hidden = false;
}
function clearPageError() { $("#page-alert").hidden = true; }
async function request(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `请求失败：${response.status}`);
  return payload;
}
async function optionalRequest(url) {
  try { return await request(url); } catch (_) { return null; }
}
async function refresh() {
  try {
    const [dashboard, pipeline, bilibiliAuth] = await Promise.all([
      request("/dashboard"),
      optionalRequest("/pipeline/monitor"),
      optionalRequest("/settings/bilibili-auth"),
    ]);
    dashboard.pipeline = pipeline;
    dashboard.bilibiliAuth = bilibiliAuth;
    if (!dashboard.readiness) dashboard.readiness = await optionalRequest("/readiness");
    state.data = dashboard;
    render();
    clearPageError();
    $("#system-dot").className = "status-dot ok";
    $("#system-copy").textContent = "主控在线";
    const lastUpdated = $("#last-updated");
    if (lastUpdated) lastUpdated.textContent = `SYNC ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
    if (state.selectedJobId) await refreshJobDetail(state.selectedJobId, true);
  } catch (error) {
    $("#system-dot").className = "status-dot";
    $("#system-copy").textContent = "主控连接失败";
    showPageError(error.message);
  }
}
function render() {
  const status = state.data?.status || {};
  const creators = Array.isArray(state.data?.creators) ? state.data.creators : [];
  const candidates = Array.isArray(state.data?.candidates) ? state.data.candidates : [];
  const jobs = Array.isArray(state.data?.jobs) ? state.data.jobs : [];
  const jobMetrics = state.data?.job_metrics || {};
  const byStatus = jobMetrics.by_status || {};
  const youtubeRadar = state.data?.youtube_radar || {};
  const accuracy = status.prediction_accuracy || {};
  const running = byStatus.running ?? jobs.filter(j => j.status === "running").length;
  const dead = byStatus.dead ?? jobs.filter(j => j.status === "dead").length;
  const activeCampaign = jobs.find(job => job.kind === "production.campaign" && ["queued", "running"].includes(job.status));
  const pipelineStart = $("#pipeline-start-button");
  if (pipelineStart) {
    pipelineStart.disabled = Boolean(activeCampaign);
    pipelineStart.textContent = activeCampaign ? "产出循环运行中" : "启动产出循环";
    pipelineStart.title = activeCampaign
      ? `生产活动 #${shortId(activeCampaign.id)} 正在${activeCampaign.status === "running" ? "执行" : "排队"}`
      : "连续运行选题、翻译、配音、渲染、质检和发布循环，目标产出 10 条视频";
  }
  const queuedCandidates = candidates.filter(isCandidateQueued);
  const prepared = queuedCandidates.filter(c => ["prepared", "approved"].includes(c.state)).length;
  $("#metrics").innerHTML = [
    ["观察博主", `${creators.filter(c => c.enabled).length} / ${creators.length}`, "启用 / 全部"],
    ["制作候选", fmt(queuedCandidates.length), `${prepared} 条已完成预加工`],
    ["运行任务", fmt(running), `${dead} 条死信`],
    ["预测样本", fmt(accuracy.evaluated), accuracy.success_rate == null ? "尚未形成闭环" : `成功率 ${Math.round(accuracy.success_rate * 100)}%`],
  ].map(([label, value, note], index) => `<article class="metric"><small>${label}</small><strong class="${index === 1 ? "good" : ""}">${value}</strong><small>${note}</small></article>`).join("");
  renderReadiness(state.data.readiness);
  renderPipeline(state.data.pipeline);
  renderYouTubeRadar(candidates, creators, youtubeRadar, jobs);
  renderCreators(creators);
  renderCandidates(queuedCandidates);
  renderJobs(jobs);
  renderBilibiliAuth(state.data?.bilibiliAuth);
  renderPublisher(state.data?.publisher);
}
function pipelineTone(status = "") {
  if (["succeeded", "ready"].includes(status)) return "ready";
  if (status === "reused") return "reused";
  if (status === "running") return "running";
  if (["failed", "blocked"].includes(status)) return "blocked";
  return "waiting";
}
function durationLabel(value) {
  if (value == null) return "—";
  if (value < 1000) return `${value} ms`;
  if (value < 60000) return `${(value / 1000).toFixed(1)} s`;
  return `${(value / 60000).toFixed(1)} min`;
}
function pipelineStatusLabel(status = "") {
  return {
    succeeded: "已完成",
    ready: "就绪",
    running: "正在执行",
    failed: "失败",
    blocked: "阻断",
    waiting: "等待",
    reused: "本次复用",
    not_wired: "未接通",
  }[status] || status;
}
const pipelineTopology = [
  { key: "ingest", label: "获取与筛选", stages: ["acquire", "screen"] },
  { key: "gate", label: "授权门禁", stages: ["approval"] },
  { key: "localize", label: "中文本地化", stages: ["subtitle", "separation", "dubbing", "mix", "render"] },
  { key: "prepare", label: "发布物料制作", stages: ["preprocess", "cover", "description"] },
  { key: "deliver", label: "质检与发布", stages: ["quality", "publish"] },
  { key: "feedback", label: "下一轮选题", stages: ["feedback"] },
];
const pipelineColumns = [
  { key: "acquire", stages: ["acquire"] },
  { key: "screen", stages: ["screen"] },
  { key: "approval", stages: ["approval"] },
  { key: "localization-inputs", stages: ["subtitle", "separation"], parallel: true, parallelLabel: "并行处理" },
  { key: "dubbing", stages: ["dubbing"] },
  { key: "mix", stages: ["mix"] },
  { key: "render", stages: ["render"] },
  { key: "preprocess", stages: ["preprocess"] },
  { key: "packaging", stages: ["cover", "description"], parallel: true, parallelLabel: "并行生成" },
  { key: "quality", stages: ["quality"] },
  { key: "publish", stages: ["publish"] },
  { key: "feedback", stages: ["feedback"] },
];
const pipelineEdges = [
  ["acquire", "screen"],
  ["screen", "approval"],
  ["approval", "separation"],
  ["approval", "subtitle"],
  ["subtitle", "dubbing"],
  ["separation", "dubbing"],
  ["dubbing", "mix"],
  ["mix", "render"],
  ["render", "preprocess"],
  ["preprocess", "cover"],
  ["preprocess", "description"],
  ["cover", "quality"],
  ["description", "quality"],
  ["quality", "publish"],
  ["publish", "feedback"],
  ["feedback", "screen"],
];
const pipelineStageOrder = {
  acquire: "01",
  screen: "02",
  approval: "03",
  subtitle: "04A",
  separation: "04B",
  dubbing: "05",
  mix: "06",
  render: "07",
  preprocess: "08",
  cover: "09A",
  description: "09B",
  quality: "10",
  publish: "11",
  feedback: "12",
};
const pipelineStageLabels = {
  preprocess: "标题制作",
  feedback: "下一轮搜索选题",
};
const pipelineStageDescriptions = {
  acquire: "接收关注博主与主题雷达产生的视频候选",
  screen: "执行 B 站去重与 12 小时表现预测",
  preprocess: "正片渲染后通读完整原字幕，生成面向 B 站点击的最终中文标题",
  cover: "理解原始封面并生成中文封面",
  description: "生成中文简介、标签与原作来源声明",
  approval: "在制作前核验授权与去重结果",
  subtitle: "获取字幕并执行全文上下文翻译",
  separation: "下载原视频并分离人声与背景音轨",
  dubbing: "等待字幕与背景音轨两路完成，再按语义段落生成中文配音",
  mix: "保留分离出的背景声，将中文配音按时间轴混入音轨",
  render: "烧录中文字幕并封装最终视频文件",
  quality: "检查成片、封面、字幕与音轨完整性",
  publish: "提交 B 站并等待投稿回执",
  feedback: "投稿成功后跳过数据验证，立即搜索并选择下一条不同视频",
};
function pipelineProjectFill(projects = []) {
  const colors = projects
    .filter(project => project.status !== "waiting")
    .map(project => String(project.color || ""))
    .filter(color => /^#[0-9a-f]{6}$/i.test(color));
  if (!colors.length) return "";
  const width = 100 / colors.length;
  const stops = colors.flatMap((color, index) => [
    `${color} ${(index * width).toFixed(2)}%`,
    `${color} ${((index + 1) * width).toFixed(2)}%`,
  ]);
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}
function pipelineStageCard(stage) {
  const tone = pipelineTone(stage.status);
  const selected = state.pipelineStageFilter === stage.key;
  const running = stage.status === "running";
  const longRunning = running && Number(stage.last_duration_ms) > 15 * 60 * 1000;
  const projects = Array.isArray(stage.projects)
    ? stage.projects.filter(project => project.status !== "waiting")
    : [];
  const evidence = running
    ? stage.active_detail || "正在处理"
    : stage.status === "reused"
      ? "沿用本候选已有产物"
    : stage.status === "not_wired"
      ? "尚未接入运行遥测"
      : projects.length > 1
        ? `${fmt(projects.length)} 个视频 · ${fmt(stage.trace_count)} 证据`
        : `${fmt(stage.count)} 产物 · ${fmt(stage.trace_count)} 证据`;
  const projectFill = pipelineProjectFill(projects);
  const projectNames = projects.map(project => project.title).join("、");
  return `<button class="topology-node ${tone}${stage.status === "not_wired" ? " unwired" : ""}${selected ? " selected" : ""}${longRunning ? " long-running" : ""}" type="button"
      data-pipeline-stage="${escapeHtml(stage.key)}" aria-pressed="${selected}"${running ? ' aria-current="step"' : ""}
      ${projectFill ? `style="--project-fill:${escapeHtml(projectFill)}"` : ""}
      ${projectNames ? `title="${escapeHtml(projectNames)}"` : ""}>
    <i class="topology-node-port" aria-hidden="true"></i>
    <span class="topology-node-order">${escapeHtml(pipelineStageOrder[stage.key] || String(stage.order).padStart(2, "0"))}</span>
    <strong>${escapeHtml(pipelineStageLabels[stage.key] || stage.label)}</strong>
    <small>${escapeHtml(pipelineStatusLabel(stage.status))}${longRunning ? " · 运行较久" : ""}</small>
    <em>${escapeHtml(evidence)}</em>
  </button>`;
}
function topologyPath(sourceRect, targetRect, frameRect, isBranch = false, isReturn = false) {
  const source = {
    left: sourceRect.left - frameRect.left,
    right: sourceRect.right - frameRect.left,
    top: sourceRect.top - frameRect.top,
    bottom: sourceRect.bottom - frameRect.top,
    centerX: sourceRect.left - frameRect.left + sourceRect.width / 2,
    centerY: sourceRect.top - frameRect.top + sourceRect.height / 2,
  };
  const target = {
    left: targetRect.left - frameRect.left,
    right: targetRect.right - frameRect.left,
    top: targetRect.top - frameRect.top,
    bottom: targetRect.bottom - frameRect.top,
    centerX: targetRect.left - frameRect.left + targetRect.width / 2,
    centerY: targetRect.top - frameRect.top + targetRect.height / 2,
  };
  const sameColumn = Math.abs(source.centerX - target.centerX) < 16;
  if (isReturn) {
    const railY = Math.min(frameRect.height - 19, Math.max(source.bottom, target.bottom) + 43);
    return `M ${source.centerX} ${source.bottom} C ${source.centerX} ${railY}, ${target.centerX} ${railY}, ${target.centerX} ${target.bottom}`;
  }
  if (sameColumn && isBranch) {
    const railX = Math.max(source.right, target.right) + 10;
    return `M ${source.right} ${source.centerY} C ${railX} ${source.centerY}, ${railX} ${target.centerY}, ${target.right} ${target.centerY}`;
  }
  if (sameColumn) {
    const middleY = source.bottom + (target.top - source.bottom) / 2;
    return `M ${source.centerX} ${source.bottom} C ${source.centerX + 9} ${middleY}, ${target.centerX + 9} ${middleY}, ${target.centerX} ${target.top}`;
  }
  const middleX = source.right + (target.left - source.right) / 2;
  return `M ${source.right} ${source.centerY} C ${middleX} ${source.centerY}, ${middleX} ${target.centerY}, ${target.left} ${target.centerY}`;
}
function renderPipelineEdges(stageByKey) {
  const frame = $(".pipeline-topology-frame");
  const svg = $("#pipeline-edge-layer");
  const paths = $("#pipeline-edge-paths");
  if (!frame || !svg || !paths) return;
  const frameRect = frame.getBoundingClientRect();
  svg.setAttribute("viewBox", `0 0 ${Math.max(1, frameRect.width)} ${Math.max(1, frameRect.height)}`);
  paths.innerHTML = pipelineEdges.map(([sourceKey, targetKey]) => {
    const sourceNode = document.querySelector(`.topology-node[data-pipeline-stage="${sourceKey}"]`);
    const targetNode = document.querySelector(`.topology-node[data-pipeline-stage="${targetKey}"]`);
    if (!sourceNode || !targetNode) return "";
    const sourceStage = stageByKey[sourceKey] || {};
    const targetStage = stageByKey[targetKey] || {};
    const isReturn = sourceKey === "feedback" && targetKey === "screen";
    const sourceReady = ["succeeded", "reused"].includes(sourceStage.status);
    const live = isReturn
      ? sourceStage.status === "running"
      : sourceReady && targetStage.status === "running";
    const broken = ["failed", "blocked"].includes(targetStage.status);
    const complete = sourceReady && ["succeeded", "reused"].includes(targetStage.status);
    const branch = sourceKey === "preprocess" && targetKey === "description";
    const tone = broken ? "is-broken" : live ? "is-live" : complete ? "is-complete" : "";
    const marker = broken ? "topology-arrow-fault" : live ? "topology-arrow-live" : "topology-arrow";
    const sourceRect = sourceNode.getBoundingClientRect();
    const targetRect = targetNode.getBoundingClientRect();
    const returnLabel = isReturn
      ? `<text class="pipeline-return-label" x="${((sourceRect.left + sourceRect.width / 2 + targetRect.left + targetRect.width / 2) / 2) - frameRect.left}" y="${Math.min(frameRect.height - 23, Math.max(sourceRect.bottom, targetRect.bottom) - frameRect.top + 39)}">下一轮搜索</text>`
      : "";
    return `<path class="pipeline-node-edge ${tone}${isReturn ? " is-return" : ""}" data-edge="${sourceKey}-${targetKey}"
      d="${topologyPath(sourceRect, targetRect, frameRect, branch, isReturn)}"
      marker-end="url(#${marker})"></path>${returnLabel}`;
  }).join("");
}
function renderPipelineInspector(pipeline, stages, events) {
  const fault = pipeline.first_failure;
  const selected = state.pipelineStageFilter === "all"
    ? null
    : stages.find(stage => stage.key === state.pipelineStageFilter);
  const active = stages.filter(stage => stage.status === "running");
  const focus = selected || active[0] || null;
  const panel = $("#fault-panel");
  if (focus) {
    const blockers = Array.isArray(focus.blockers) ? focus.blockers : [];
    const projects = Array.isArray(focus.projects)
      ? focus.projects.filter(project => project.status !== "waiting")
      : [];
    panel.className = `fault-panel stage-inspector ${["failed", "blocked"].includes(focus.status) ? "active" : ""}`;
    panel.innerHTML = `
      <div class="inspector-heading">
        <p class="eyebrow">${focus.status === "running" ? "CURRENT NODE" : "STAGE INSPECTOR"}</p>
        <span class="pill ${escapeHtml(focus.status)}">${escapeHtml(pipelineStatusLabel(focus.status))}</span>
      </div>
      <h3>${escapeHtml(focus.label)}</h3>
      <p>${escapeHtml(pipelineStageDescriptions[focus.key] || "该阶段暂无说明。")}</p>
      ${projects.length ? `<div class="inspector-projects">${projects.map(project =>
        `<span><i style="--project-color:${escapeHtml(project.color)}"></i>${escapeHtml(project.title)} · ${escapeHtml(pipelineStatusLabel(project.status))}</span>`
      ).join("")}</div>` : ""}
      ${focus.active_detail ? `<div class="inspector-live"><i></i>${escapeHtml(focus.active_detail)}</div>` : ""}
      <dl>
        <div><dt>产物</dt><dd>${fmt(focus.count)}</dd></div>
        <div><dt>证据</dt><dd>${fmt(focus.trace_count)}</dd></div>
        <div><dt>最近耗时</dt><dd>${durationLabel(focus.last_duration_ms)}</dd></div>
        <div><dt>最近更新</dt><dd>${escapeHtml(fmtTime(focus.latest_at))}</dd></div>
        <div><dt>追踪编号</dt><dd class="mono">${escapeHtml(focus.last_trace_id || "—")}</dd></div>
      </dl>
      ${blockers.length ? `<div class="inspector-blockers">${blockers.map(item =>
        `<p><b>${escapeHtml(item.detail || item.name)}</b><span>${escapeHtml(item.remediation || "检查对应运行依赖。")}</span></p>`
      ).join("")}</div>` : ""}`;
    return;
  }
  if (fault) {
    panel.className = "fault-panel active";
    panel.innerHTML = `<div class="inspector-heading"><p class="eyebrow">FIRST FAULT · ${escapeHtml(fault.stage_label)}</p><span class="pill dead">优先处理</span></div>
      <h3>${escapeHtml(fault.error || "该阶段被运行依赖阻断")}</h3>
      <dl>
        <div><dt>阶段</dt><dd>${escapeHtml(fault.stage)}</dd></div>
        <div><dt>证据</dt><dd class="mono">${escapeHtml(fault.trace_id || "依赖快照")}</dd></div>
      </dl>
      <p class="fault-action">${escapeHtml(fault.remediation || "打开对应任务收据检查。")}</p>`;
    return;
  }
  const latest = events[0];
  panel.className = "fault-panel";
  panel.innerHTML = `<div class="inspector-heading"><p class="eyebrow">SYSTEM CLEAR</p><span class="pill succeeded">无阻断</span></div>
    <h3>链路处于可用状态</h3>
    <p>${latest ? `最近一次信号来自“${escapeHtml(latest.label)}”，没有留下失败证据。` : "下一项任务进入队列后，可在拓扑中观察它的移动路径。"}</p>`;
}
function renderPipeline(pipeline) {
  const stages = Array.isArray(pipeline?.stages) ? pipeline.stages : [];
  const focusEvents = Array.isArray(pipeline?.events) ? pipeline.events : [];
  const allEvents = Array.isArray(pipeline?.all_events)
    ? pipeline.all_events
    : focusEvents;
  const events = state.pipelineEventScope === "all"
    ? allEvents
    : focusEvents;
  const mark = $("#pipeline-mark");
  const copy = $("#pipeline-copy");
  const allStageButton = document.querySelector('.trace-console [data-pipeline-stage="all"]');
  const allEventsButton = document.querySelector('[data-pipeline-events-scope="all"]');
  allStageButton?.classList.toggle("active", state.pipelineStageFilter === "all");
  if (allEventsButton) {
    const showingAllEvents = state.pipelineEventScope === "all";
    allEventsButton.classList.toggle("active", showingAllEvents);
    allEventsButton.textContent = showingAllEvents ? "仅看当前任务" : "查看全部历史";
  }
  if (!stages.length) {
    mark.className = "clearance-mark";
    mark.textContent = "离线";
    copy.textContent = "链路监控接口暂不可用";
    $("#pipeline-stages").innerHTML = `<div class="empty-state">无法读取链路快照；其他后台功能不受影响。</div>`;
    $("#pipeline-events").innerHTML = `<div class="empty-state">等待监控服务恢复。</div>`;
    $("#pipeline-focus-title").textContent = "监控接口离线";
    $("#pipeline-live-id").textContent = "Candidate — · Run —";
    $("#pipeline-live-stage").textContent = "OFFLINE";
    $("#pipeline-live-copy").textContent = "等待后台恢复链路快照。";
    $("#pipeline-live-time").textContent = "—";
    renderPipelineInspector({}, [], []);
    return;
  }
  const overall = pipeline.overall || "ready";
  mark.className = `clearance-mark ${["failed", "blocked"].includes(overall) ? "blocked" : overall === "ready" ? "ready" : ""}`;
  mark.textContent = overall.toUpperCase();
  const failed = stages.filter(stage => ["failed", "blocked"].includes(stage.status)).length;
  const complete = stages.filter(stage => stage.status === "succeeded").length;
  const active = stages.filter(stage => stage.status === "running");
  mark.classList.toggle("running", active.length > 0);
  mark.textContent = active.length ? "运行中" : pipelineStatusLabel(overall);
  copy.textContent = active.length
    ? `正在并行执行：${active.map(stage => stage.label).join("、")}`
    : failed
      ? `${failed} 个环节需要处理`
      : `${complete} / ${stages.length} 个环节已有运行证据`;
  const stageByKey = Object.fromEntries(stages.map(stage => [stage.key, stage]));
  const projects = Array.isArray(pipeline.projects) ? pipeline.projects : [];
  const projectLegend = $("#pipeline-project-legend");
  projectLegend.hidden = !projects.length;
  projectLegend.innerHTML = projects.map(project => `
    <span title="${escapeHtml(project.title)}">
      <i style="--project-color:${escapeHtml(project.color)}"></i>
      <b>${escapeHtml(project.title)}</b>
      <small class="mono">Candidate #${escapeHtml(shortId(project.candidate_id))} · Run ${escapeHtml(project.run_id || project.trace_id || "—")}</small>
    </span>`).join("");
  $("#pipeline-stages").innerHTML = pipelineColumns.map(column => {
    const rows = column.stages.map(key => stageByKey[key]).filter(Boolean);
    const blocked = rows.some(stage => ["failed", "blocked"].includes(stage.status));
    const running = rows.some(stage => stage.status === "running");
    return `<section class="topology-column${column.parallel ? " is-parallel" : ""}${running ? " is-live" : ""}${blocked ? " is-broken" : ""}" data-topology-column="${column.key}">
      ${column.parallel ? `<span class="parallel-label">${escapeHtml(column.parallelLabel || "并行")}</span>` : ""}
      <div class="topology-node-stack">${rows.map(pipelineStageCard).join("")}</div>
    </section>`;
  }).join("");
  renderPipelineEdges(stageByKey);
  const liveEvents = focusEvents.filter(event => event.status === "running");
  const focusEvent = liveEvents[0] || focusEvents[0];
  const focusStage = active[0] || (focusEvent && stageByKey[focusEvent.stage]);
  const liveStrip = $(".pipeline-live-strip");
  liveStrip.classList.toggle("is-live", liveEvents.length > 0);
  liveStrip.classList.toggle("is-fault", Boolean(focusEvent && ["failed", "dead", "blocked"].includes(String(focusEvent.status))));
  $("#pipeline-focus-title").textContent = pipeline.focus_title
    || projects.find(project => project.candidate_id === pipeline.focus_candidate_id)?.title
    || "等待生产事件";
  const focusCandidateId = pipeline.focus_candidate_id || focusEvent?.candidate_id;
  const focusRunId = pipeline.focus_run_id || focusEvent?.run_id || pipeline.focus_trace_id;
  $("#pipeline-live-id").textContent = (
    `Candidate ${focusCandidateId ? `#${shortId(focusCandidateId)}` : "—"}`
    + ` · Run ${focusRunId || "—"}`
  );
  $("#pipeline-live-stage").textContent = focusStage
    ? `${focusStage.label} · ${pipelineStatusLabel(focusStage.status)}`
    : "IDLE";
  $("#pipeline-live-copy").textContent = focusEvent
    ? focusEvent.error || focusEvent.detail || focusEvent.label || "已有运行证据"
    : "下一项任务进入队列后，信号会在拓扑中开始流动。";
  $("#pipeline-live-time").textContent = focusEvent ? fmtTime(focusEvent.at) : "—";
  renderPipelineInspector(pipeline, stages, focusEvents);
  const visible = state.pipelineStageFilter === "all"
    ? events
    : events.filter(event => event.stage === state.pipelineStageFilter);
  $("#pipeline-events").innerHTML = visible.length ? visible.slice(0, 24).map(event => `
    <article class="pipeline-event ${pipelineTone(event.status)}">
      <i aria-hidden="true"></i>
      <div>
        <b>${escapeHtml(event.label)}</b>
        <span>${escapeHtml(event.stage)} · ${durationLabel(event.duration_ms)} · Candidate ${escapeHtml(event.candidate_id ? `#${shortId(event.candidate_id)}` : "—")} · Run ${escapeHtml(event.run_id || event.trace_id || "—")}</span>
        ${event.error ? `<p>${escapeHtml(event.error)}</p>` : ""}
      </div>
      <time class="mono">${escapeHtml(fmtTime(event.at))}</time>
    </article>`).join("") : `<div class="empty-state">该阶段尚无任务或运行收据。</div>`;
}
function normalizeReadiness(raw) {
  if (!raw) return [];
  const source = raw.components || raw.checks || raw.dependencies || raw;
  if (Array.isArray(source)) return source;
  if (source && typeof source === "object") {
    return Object.entries(source)
      .filter(([, value]) => value && typeof value === "object")
      .map(([name, value]) => ({ name, ...value }));
  }
  return [];
}
function readinessState(item) {
  const raw = String(item.status || item.state || "").toLowerCase();
  if (item.ready === true || ["ready", "ok", "healthy", "configured", "available"].includes(raw)) return "ready";
  if (item.ready === false || ["blocked", "error", "missing", "unavailable"].includes(raw)) return "blocked";
  return "degraded";
}
function renderReadiness(raw) {
  const grid = $("#readiness-grid");
  const items = normalizeReadiness(raw);
  const labels = {
    youtube_api: "YouTube 数据接口",
    minimax_m3: "MiniMax-M3 智能体",
    krillinai: "KrillinAI 本地化",
    social_auto_upload: "B站发布组件",
    bilibili_account: "B站账号会话",
    trend_radar: "TrendRadar 信号源",
    task_storage: "任务持久化",
    audio_cpp_index_tts2: "IndexTTS2 整视频备用",
    indextts2_fallback: "IndexTTS2 整视频备用",
    dubbing_analysis_v2: "配音 V2 本地分析与回验",
    voxcpm: "VoxCPM 本地配音",
    minimax_tts: "MiniMax Speech 2.8 语音",
    "tool_yt-dlp": "yt-dlp 下载器",
    "tool_ffmpeg": "FFmpeg 渲染器",
  };
  const mark = $("#readiness-mark");
  const copy = $("#readiness-copy");
  if (!items.length) {
    mark.className = "clearance-mark";
    mark.textContent = "待接入";
    copy.textContent = "后台尚未提供依赖清单";
    grid.innerHTML = `<div class="empty-state">依赖检查接口暂不可用；任务、雷达和候选区仍可正常操作。部署新版后台后此处会自动接入。</div>`;
    return;
  }
  const blocked = items.filter(item => readinessState(item) === "blocked").length;
  const degraded = items.filter(item => readinessState(item) === "degraded").length;
  mark.className = `clearance-mark ${blocked ? "blocked" : degraded ? "" : "ready"}`;
  mark.textContent = blocked ? "BLOCKED" : degraded ? "DEGRADED" : "READY";
  copy.textContent = blocked ? `${blocked} 项阻断生产运行` : degraded ? `${degraded} 项需注意` : "生产依赖已就绪";
  grid.innerHTML = items.map(item => {
    const status = readinessState(item);
    const rawName = item.name || item.component || "";
    const name = item.label || labels[rawName] || rawName || "未命名依赖";
    const detail = item.detail || item.message || item.description || (status === "ready" ? "已检测到并可用。" : "需要检查配置。");
    const remedy = item.remediation || item.remedy || item.hint || "";
    return `<article class="readiness-card ${status}">
      <header><h3>${escapeHtml(name)}</h3><span class="readiness-state">${escapeHtml(status)}</span></header>
      <p>${escapeHtml(detail)}</p>
      ${remedy ? `<p class="remedy">${escapeHtml(remedy)}</p>` : ""}
    </article>`;
  }).join("");
}
function isCandidateQueued(candidate) {
  const metadata = candidate?.metadata || {};
  const artifacts = candidate?.artifacts || {};
  return Boolean(
    metadata.candidate_queue?.added_at ||
    metadata.topic_selection ||
    metadata.production_campaign ||
    Object.keys(artifacts).length ||
    ["prepared", "approved", "published", "failed"].includes(candidate?.state)
  );
}
function stableRadarRank(seed, value) {
  let hash = 2166136261;
  const input = `${seed}:${value}`;
  for (let index = 0; index < input.length; index += 1) {
    hash ^= input.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

function radarDiscoveryCandidates(candidates, creators) {
  const followedIds = new Set(creators.map(creator => String(creator.id || "")));
  const followedChannels = new Set(
    creators.map(creator => String(creator.channel_id || "")).filter(Boolean),
  );
  const priorityOf = item => Number(item.dedupe?.priority ?? item.metadata?.selection_priority ?? 0);
  const qualityPool = candidates
    .filter(item => {
      const metadata = item.metadata || {};
      const channelId = String(metadata.channel_id || "");
      const followed = followedIds.has(String(item.creator_id || "")) || followedChannels.has(channelId);
      const followedSource = item.topic === "followed" || metadata.discovery === "yt-dlp-flat-playlist";
      const unsafeDedupe = ["duplicate", "error"].includes(item.dedupe?.status);
      const terminal = ["rejected", "published", "failed"].includes(item.state);
      const titleTranslation = metadata.radar_title_translation || {};
      const translatedForRadar = titleTranslation.status === "complete" && Boolean(titleTranslation.title_zh);
      const hasPublishedDate = Boolean(item.published_at);
      return !followed && !followedSource && !unsafeDedupe && !terminal && !isCandidateQueued(item) && translatedForRadar && hasPublishedDate;
    })
    .sort((a, b) => priorityOf(b) - priorityOf(a) || (Number(b.views) || 0) - (Number(a.views) || 0))
    .slice(0, 48);
  return qualityPool.sort(
    (a, b) => stableRadarRank(state.radarShuffleSeed, a.id) - stableRadarRank(state.radarShuffleSeed, b.id),
  );
}

function renderYouTubeRadar(candidates, creators, config, jobs) {
  const items = radarDiscoveryCandidates(candidates, creators);
  const categories = Array.isArray(config.categories) ? config.categories : [];
  if (!$("#youtube-categories").dataset.initialized && categories.length) {
    $("#youtube-categories").value = categories.join(",");
    $("#youtube-categories").dataset.initialized = "true";
  }
  const clear = items.filter(item => item.dedupe?.status === "clear").length;
  const localizationOpportunities = items.filter(item => item.dedupe?.status === "localization_opportunity").length;
  const activeJob = jobs.find(job => job.kind === "youtube.radar" && ["queued", "running"].includes(job.status));
  const scanButton = $("#youtube-radar-form button[type=submit]");
  scanButton.disabled = Boolean(activeJob);
  scanButton.textContent = activeJob
    ? activeJob.status === "running" ? "正在扫描与去重…" : "等待扫描启动…"
    : "扫描 YouTube 视频";
  $("#radar-status").className = "provider-banner connected";
  $("#radar-status").innerHTML = activeJob
    ? activeJob.last_error
      ? `扫描任务 <span class="mono">#${escapeHtml(shortId(activeJob.id))}</span> 请求失败后正在自动重试（${fmt(activeJob.attempts)} / ${fmt(activeJob.max_attempts)}）：${escapeHtml(activeJob.last_error)}`
      : `扫描任务 <span class="mono">#${escapeHtml(shortId(activeJob.id))}</span> 正在${activeJob.status === "running" ? "执行" : "排队"}；结果会自动刷新到下方。`
    : `本次为你洗牌了 <strong>${items.length} 条未关注频道视频</strong> · 可直接加入制作候选，或关注频道并授权 · 第一优先 ${clear} 条 · 第二优先 ${localizationOpportunities} 条`;
  const grid = $("#radar-grid");
  if (!items.length) {
    grid.className = "radar-grid empty-state";
    grid.textContent = "还没有可探索的新频道视频。调整主题并扫描，或点击“换一批”。";
    return;
  }
  grid.className = "radar-grid";
  grid.innerHTML = items.slice(0, 12).map(item => {
    const sourceUrl = externalUrl(item.source_url);
    const thumbnailUrl = externalUrl(item.thumbnail_url);
    const topic = item.topic && item.topic !== "followed" ? item.topic : "新频道";
    const radarTitle = String(item.metadata?.radar_title_translation?.title_zh || "").trim();
    return `
    <article class="radar-card video-card" data-radar-card="${escapeHtml(item.id)}">
      ${thumbnailUrl !== "#" ? `<a class="video-thumb" href="${escapeHtml(sourceUrl)}" target="_blank" rel="noreferrer"><img src="${escapeHtml(thumbnailUrl)}" alt="${escapeHtml(radarTitle)}" loading="lazy"></a>` : `<div class="video-thumb video-thumb-missing"><span>暂无封面</span></div>`}
      <div class="video-card-body">
        <div class="radar-card-kicker"><span class="rank">${escapeHtml(topic)}</span><span>${fmt(item.views)} 播放</span></div>
        <h3 title="原始标题：${escapeHtml(item.title)}">${escapeHtml(radarTitle)}</h3>
        <div class="video-signals">
          <span>${escapeHtml(item.creator_name)}</span>
          <span>12h 预测 ${fmt(item.prediction?.predicted_views_12h)}</span>
          <span class="dedupe-${escapeHtml(item.dedupe?.status || "pending")}">B站去重：${escapeHtml(dedupeLabel(item.dedupe?.status))}</span>
        </div>
        <div class="radar-card-meta"><span>${escapeHtml(fmtPublishedDate(item.published_at))}</span>${sourceUrl !== "#" ? `<a href="${escapeHtml(sourceUrl)}" target="_blank" rel="noreferrer">查看原片 ↗</a>` : ""}</div>
        <footer class="radar-card-actions">
          <button class="button small radar-queue" type="button" data-radar-queue="${escapeHtml(item.id)}">加入制作候选</button>
          <button class="button small radar-follow" type="button" data-radar-follow="${escapeHtml(item.id)}">关注并授权</button>
        </footer>
      </div>
    </article>`;
  }).join("");
}

function dedupeLabel(status) {
  return ({
    clear: "第一优先 · 未发现搬运",
    localization_opportunity: "第二优先 · 已搬运未中配",
    duplicate: "已存在中文配音",
    review: "需要人工复核",
    error: "检查失败",
  })[status] || "待检查";
}

function renderBilibiliAuth(auth) {
  const mark = $("#bilibili-auth-mark");
  const button = $("#bilibili-auth-start");
  const card = $("#bilibili-qr-card");
  if (!auth) {
    mark.className = "clearance-mark blocked";
    mark.textContent = "OFFLINE";
    $("#bilibili-auth-copy").textContent = "鉴权服务暂不可用。";
    card.hidden = true;
    return;
  }
  $("#bilibili-account").textContent = auth.account || "creator";
  $("#bilibili-auth-copy").textContent = auth.message || "等待操作";
  mark.className = `clearance-mark ${auth.authenticated ? "ready" : ["failed", "expired"].includes(auth.state) ? "blocked" : ""}`;
  mark.textContent = auth.authenticated ? "LOGGED IN" : String(auth.state || "LOGGED OUT").toUpperCase();
  button.textContent = auth.authenticated ? "重新扫码登录" : ["starting", "waiting_scan", "scanned"].includes(auth.state) ? "二维码会话进行中" : "生成登录二维码";
  button.disabled = ["starting", "waiting_scan", "scanned"].includes(auth.state);
  card.hidden = !auth.qr_ready;
  if (auth.qr_ready) $("#bilibili-qr").src = `/settings/bilibili-auth/qr?t=${Date.now()}`;
}

function renderPublisher(publisher) {
  if (!publisher) return;
  $("#publisher-runtime").textContent = publisher.runtime_ready ? "biliup READY" : "biliup MISSING";
  $("#publisher-runtime").className = publisher.runtime_ready ? "ready-text" : "error";
  $("#publisher-tid").textContent = `${publisher.tid || "—"} · ${(publisher.tags || []).join(" / ") || "无标签"}`;
  $("#publisher-switch").textContent = publisher.publish_enabled ? "已开启" : "关闭（仅可预检）";
  $("#publisher-switch").className = publisher.publish_enabled ? "ready-text" : "";
  $("#unattended-switch").textContent = publisher.unattended_mode
    ? (publisher.embedded_worker ? "无人值守 · Worker 在线" : "无人值守 · Worker 外置")
    : "人工门禁";
  $("#unattended-switch").className = publisher.unattended_mode ? "ready-text" : "";
}

function formatSubscriberCount(value, hidden = false) {
  if (hidden) return "订阅数已隐藏";
  const count = Number(value);
  if (!Number.isFinite(count) || count <= 0) return "订阅数待同步";
  if (count >= 100000000) return `${(count / 100000000).toFixed(count >= 1000000000 ? 0 : 1)}亿订阅`;
  if (count >= 10000) return `${(count / 10000).toFixed(count >= 100000 ? 0 : 1)}万订阅`;
  return `${Math.round(count).toLocaleString("zh-CN")}订阅`;
}

function renderCreators(creators) {
  const enabled = creators.filter(creator => creator.enabled);
  $("#creator-count").textContent = `${enabled.length} ENABLED`;
  const list = $("#creator-list");
  if (!creators.length) {
    list.className = "creator-list empty-state";
    list.textContent = "清单为空。搜索一个 YouTube 博主并加入关注。";
    return;
  }
  list.className = "creator-list";
  list.innerHTML = creators.map(creator => {
    const sourceUrl = externalUrl(creator.source_url);
    const dedupe = creator.metadata?.dedupe;
    const subscriberCount = Number(creator.metadata?.subscriber_count || 0);
    const subscriberHidden = Boolean(creator.metadata?.subscriber_count_hidden);
    const authorized = ["owned", "authorized", "cc_allowed"].includes(creator.license_status) && Boolean(creator.authorization_ref);
    const subscriberTitle = subscriberHidden
      ? "该频道已隐藏订阅数"
      : subscriberCount > 0
        ? `精确订阅数：${subscriberCount.toLocaleString("zh-CN")}`
        : "尚未同步到订阅数";
    return `<article class="creator-row ${creator.enabled ? "" : "disabled"}">
      <div class="creator-avatar">${escapeHtml((creator.name || "?").slice(0, 2).toUpperCase())}</div>
      <div class="creator-identity">
        <div class="creator-title-line">
          <h3>${escapeHtml(creator.name)}</h3>
          <span class="subscriber-signal" title="${escapeHtml(subscriberTitle)}">${escapeHtml(formatSubscriberCount(subscriberCount, subscriberHidden))}</span>
          <span class="authorization-chip ${authorized ? "authorized" : "unauthorized"}">${authorized ? "已授权" : "未授权"}</span>
        </div>
        <p>${(creator.topics || []).map(topic => `<span>${escapeHtml(topic)}</span>`).join("") || "<span>未设置主题</span>"}</p>
      </div>
      <div class="creator-channel">
        <small>CHANNEL ID</small>
        <code>${escapeHtml(creator.channel_id || "由 yt-dlp 解析")}</code>
      </div>
      <div class="creator-dedupe">
        <small>B站账号去重</small>
        <strong class="dedupe-${escapeHtml(dedupe?.status || "pending")}">${escapeHtml(dedupe?.status || "待扫描")}</strong>
      </div>
      <div class="creator-actions">
        ${sourceUrl !== "#" ? `<a class="button small" href="${escapeHtml(sourceUrl)}" target="_blank" rel="noreferrer">打开频道</a>` : ""}
        <button class="button small ${authorized ? "warning" : "primary"}" type="button" data-toggle-authorization="${escapeHtml(creator.id)}" data-authorized="${authorized ? "false" : "true"}">${authorized ? "设为未授权" : "恢复授权"}</button>
        <button class="button small" type="button" data-toggle-creator="${escapeHtml(creator.id)}" data-enabled="${creator.enabled ? "false" : "true"}">${creator.enabled ? "暂停关注" : "恢复关注"}</button>
      </div>
    </article>`;
  }).join("");
}

function renderCreatorSearchResults(results) {
  const container = $("#creator-search-results");
  if (!results.length) {
    container.className = "creator-search-results empty-state";
    container.textContent = "没有找到频道。可以换一个名称，或在右侧直接粘贴频道链接添加。";
    return;
  }
  container.className = "creator-search-results";
  container.innerHTML = results.map((creator, index) => `
    <article class="creator-search-item">
      ${externalUrl(creator.thumbnail_url) !== "#" ? `<img src="${escapeHtml(externalUrl(creator.thumbnail_url))}" alt="" loading="lazy">` : `<span class="creator-avatar">${escapeHtml((creator.name || "?").slice(0, 2).toUpperCase())}</span>`}
      <div><strong>${escapeHtml(creator.name)}</strong><small>${escapeHtml(formatSubscriberCount(creator.subscriber_count, creator.subscriber_count_hidden))} · ${escapeHtml(creator.channel_id || creator.provider || "YouTube")}</small></div>
      <button class="button small primary" type="button" data-add-creator-index="${index}">加入关注</button>
    </article>`).join("");
}

async function searchCreators(query) {
  const button = $("#creator-search-form button[type=submit]");
  button.disabled = true;
  button.textContent = "搜索中…";
  try {
    const results = await request(`/youtube/creators/search?q=${encodeURIComponent(query)}&limit=8`);
    state.creatorSearchResults = Array.isArray(results) ? results : [];
    renderCreatorSearchResults(state.creatorSearchResults);
  } catch (error) {
    state.creatorSearchResults = [];
    renderCreatorSearchResults([]);
    toast(`搜索失败：${error.message}`, true);
  } finally {
    button.disabled = false;
    button.textContent = "搜索 YouTube";
  }
}

async function addCreator(creator, topics = []) {
  try {
    await request("/creators", {
      method: "POST",
      body: JSON.stringify({
        name: creator.name,
        source_url: creator.source_url,
        channel_id: creator.channel_id || "",
        topics,
        license_status: "authorized",
        authorization_ref: "",
        subscriber_count: creator.subscriber_count ?? null,
        subscriber_count_hidden: Boolean(creator.subscriber_count_hidden),
      }),
    });
    toast(`已关注：${creator.name}`);
    await refresh();
  } catch (error) {
    toast(`添加失败：${error.message}`, true);
  }
}

function renderCandidates(candidates) {
  const body = $("#candidate-body");
  if (!candidates.length) {
    body.innerHTML = `<tr><td colspan="6" class="empty-state">候选制作队列为空。去视频雷达挑一条感兴趣的视频加入。</td></tr>`;
    return;
  }
  body.innerHTML = candidates.map(candidate => {
    const prediction = candidate.prediction;
    const artifacts = Object.keys(candidate.artifacts || {});
    const canPreprocess = !["rejected", "published", "failed"].includes(candidate.state);
    const canProduce = canPreprocess && ["owned", "authorized", "cc_allowed"].includes(candidate.license_status) && Boolean(candidate.authorization_ref);
    const canPublishPlan = candidate.state === "approved" && ["final_video", "cover", "description"].every(kind => artifacts.includes(kind));
    return `<tr>
      <td><div class="candidate-title">${escapeHtml(candidate.title)}<small>${escapeHtml(candidate.topic || "未分类")}</small></div></td>
      <td>${escapeHtml(candidate.creator_name)}</td>
      <td><span class="pill ${escapeHtml(candidate.state)}">${escapeHtml(candidate.state)}</span></td>
      <td>${prediction ? `${fmt(prediction.predicted_views_12h)} 播放${prediction.is_baseline ? " · baseline" : ""}` : "未预测"}</td>
      <td>${artifacts.length ? artifacts.map(x => `<span class="pill">${escapeHtml(x)}</span>`).join(" ") : "—"}</td>
      <td><div class="candidate-actions"><button class="button small" type="button" data-production="${escapeHtml(candidate.id)}" ${canProduce ? "" : "disabled"}>无人值守生产</button><button class="button small" type="button" data-preprocess="${escapeHtml(candidate.id)}" ${canPreprocess ? "" : "disabled"}>智能预加工</button>${canPublishPlan ? `<button class="button small" type="button" data-publish-plan="${escapeHtml(candidate.id)}">发布预检</button>` : ""}</div></td>
    </tr>`;
  }).join("");
}
function filteredJobs(jobs) {
  if (state.jobFilter === "active") return jobs.filter(job => ["queued", "running"].includes(job.status));
  if (state.jobFilter === "failed") return jobs.filter(job => ["dead", "cancelled"].includes(job.status));
  return jobs;
}
function renderJobs(jobs) {
  const list = $("#job-list");
  const visible = filteredJobs(jobs);
  if (!jobs.length) {
    list.className = "job-list empty-state";
    list.textContent = "任务队列为空。先从雷达、抓取或去重操作发起任务。";
    return;
  }
  if (!visible.length) {
    list.className = "job-list empty-state";
    list.textContent = "当前筛选下没有任务。切换到“全部”查看完整队列。";
    return;
  }
  list.className = "job-list";
  list.innerHTML = visible.slice(0, 30).map(job => {
    const failed = job.last_error;
    const summary = failed || safeJson(job.payload);
    const canRetry = ["dead", "cancelled"].includes(job.status);
    const canCancel = ["queued", "dead"].includes(job.status);
    return `<article class="job">
      <button class="job-open" type="button" data-job-open="${escapeHtml(job.id)}" aria-label="查看 ${escapeHtml(job.kind)} 任务详情">
        <strong class="mono">${escapeHtml(job.kind)}</strong>
        <small class="mono">#${escapeHtml(shortId(job.id))}</small>
      </button>
      <span class="pill ${escapeHtml(job.status)}">${escapeHtml(job.status)}</span>
      <span class="${failed ? "error" : "job-summary"}" title="${escapeHtml(summary)}">${escapeHtml(summary)}</span>
      <span class="mono">${fmt(job.attempts)} / ${fmt(job.max_attempts)} 次</span>
      <span class="job-actions">
        ${canRetry ? `<button class="button small" type="button" data-retry="${escapeHtml(job.id)}">重试</button>` : ""}
        ${canCancel ? `<button class="button small" type="button" data-cancel="${escapeHtml(job.id)}">取消</button>` : ""}
      </span>
    </article>`;
  }).join("");
}
function openDrawer() {
  state.lastFocused = document.activeElement;
  $("#drawer-scrim").hidden = false;
  $("#job-drawer").classList.add("open");
  $("#job-drawer").setAttribute("aria-hidden", "false");
  document.body.style.overflow = "hidden";
  $("#drawer-close").focus();
}
function closeDrawer() {
  state.selectedJobId = null;
  $("#drawer-scrim").hidden = true;
  $("#job-drawer").classList.remove("open");
  $("#job-drawer").setAttribute("aria-hidden", "true");
  document.body.style.overflow = "";
  state.lastFocused?.focus?.();
}
async function openJob(jobId) {
  state.selectedJobId = jobId;
  $("#drawer-content").innerHTML = `<div class="empty-state">正在读取执行证据…</div>`;
  openDrawer();
  await refreshJobDetail(jobId);
}
async function refreshJobDetail(jobId, silent = false) {
  try {
    const receipt = await request(`/jobs/${encodeURIComponent(jobId)}`);
    const job = receipt.job
      ? { ...receipt.job, summary: receipt.summary || {}, events: receipt.events || [] }
      : receipt;
    if (state.selectedJobId !== jobId) return;
    renderJobDetail(job);
  } catch (error) {
    if (state.selectedJobId !== jobId) return;
    const fallback = (state.data?.jobs || []).find(job => job.id === jobId);
    if (fallback) renderJobDetail({ ...fallback, events: [], detail_error: error.message });
    else if (!silent) $("#drawer-content").innerHTML = `<div class="empty-state">无法读取任务：${escapeHtml(error.message)}</div>`;
  }
}
function renderJobDetail(job) {
  const events = Array.isArray(job.events) ? job.events : [];
  const summary = job.summary || {};
  const canRetry = ["dead", "cancelled"].includes(job.status);
  const canCancel = ["queued", "dead"].includes(job.status);
  $("#drawer-title").textContent = job.kind || "任务详情";
  $("#drawer-content").innerHTML = `
    ${job.detail_error ? `<div class="provider-banner">事件接口暂不可用：${escapeHtml(job.detail_error)}。下方仍展示队列快照。</div>` : ""}
    <div class="drawer-status">
      <span class="pill ${escapeHtml(job.status)}">${escapeHtml(job.status)}</span>
      <div class="drawer-actions">
        ${canRetry ? `<button class="button small" type="button" data-retry="${escapeHtml(job.id)}">重新入队</button>` : ""}
        ${canCancel ? `<button class="button small" type="button" data-cancel="${escapeHtml(job.id)}">取消任务</button>` : ""}
      </div>
    </div>
    <div class="receipt-grid">
      <div class="receipt-field"><small>任务 ID</small><strong class="mono">${escapeHtml(job.id)}</strong></div>
      <div class="receipt-field"><small>优先级</small><strong>${fmt(job.priority)}</strong></div>
      <div class="receipt-field"><small>尝试次数</small><strong>${fmt(job.attempts)} / ${fmt(job.max_attempts)}</strong></div>
      <div class="receipt-field"><small>更新时间</small><strong>${escapeHtml(fmtTime(job.updated_at))}</strong></div>
      <div class="receipt-field"><small>租约心跳</small><strong>${fmt(summary.heartbeats)}</strong></div>
      <div class="receipt-field"><small>经过时间</small><strong>${summary.elapsed_seconds == null ? "—" : `${Number(summary.elapsed_seconds).toFixed(1)} 秒`}</strong></div>
    </div>
    ${job.last_error ? `<div class="provider-banner"><strong>最近错误</strong><br>${escapeHtml(job.last_error)}</div>` : ""}
    <section class="receipt-block"><h3>输入载荷</h3><pre class="code-block">${escapeHtml(safeJson(job.payload))}</pre></section>
    ${job.result && Object.keys(job.result).length ? `<section class="receipt-block"><h3>执行结果</h3><pre class="code-block">${escapeHtml(safeJson(job.result))}</pre></section>` : ""}
    <section class="receipt-block">
      <h3>事件时间线 · ${events.length}</h3>
      ${events.length ? `<div class="event-list">${events.map(event => `
        <article class="event">
          <b>${escapeHtml(event.event || "event")}</b>
          <time>${escapeHtml(fmtTime(event.created_at))}</time>
          ${event.payload && Object.keys(event.payload).length ? `<p>${escapeHtml(safeJson(event.payload))}</p>` : ""}
        </article>`).join("")}</div>` : `<div class="empty-state">尚无事件记录。</div>`}
    </section>`;
}
async function act(url, body = null, success = "操作完成") {
  if (state.busy) return;
  state.busy = true;
  try {
    const result = await request(url, { method: "POST", body: body == null ? undefined : JSON.stringify(body) });
    toast(result.kind ? `任务已入队：${result.kind}` : success);
    await refresh();
  } catch (error) {
    toast(`操作失败：${error.message}`, true);
  } finally {
    state.busy = false;
  }
}

async function startFullPipeline() {
  if (state.busy) return;
  state.busy = true;
  try {
    const result = await request("/jobs/production-campaigns", {
      method: "POST",
      body: JSON.stringify({ target_count: 10 }),
    });
    toast(result.already_active ? "产出循环已经在运行" : "产出循环已启动，目标产出 10 条视频");
    await refresh();
  } catch (error) {
    toast(`流水线启动失败：${error.message}`, true);
  } finally {
    state.busy = false;
  }
}

$("#refresh-button").addEventListener("click", refresh);
$("#alert-retry").addEventListener("click", refresh);
$("#drawer-close").addEventListener("click", closeDrawer);
$("#drawer-scrim").addEventListener("click", closeDrawer);
$("#youtube-radar-form").addEventListener("submit", event => {
  event.preventDefault();
  const categories = $("#youtube-categories").value.split(",").map(x => x.trim()).filter(Boolean);
  act("/jobs/youtube-radar", {
    categories,
    include_followed: $("#include-followed").checked,
    dedupe: $("#radar-dedupe").checked,
  });
});
$("#radar-shuffle").addEventListener("click", () => {
  state.radarShuffleSeed = `${Date.now()}-${Math.random()}`;
  renderYouTubeRadar(
    Array.isArray(state.data?.candidates) ? state.data.candidates : [],
    Array.isArray(state.data?.creators) ? state.data.creators : [],
    state.data?.youtube_radar || {},
    Array.isArray(state.data?.jobs) ? state.data.jobs : [],
  );
  toast("已换一批未关注频道视频");
});
$("#bilibili-auth-start").addEventListener("click", () => act("/settings/bilibili-auth/start", null, "登录二维码正在生成"));
$("#publisher-probe").addEventListener("click", () => act("/bilibili/publisher/probe", null, "B 站发布组件检测通过"));
$("#creator-search-form").addEventListener("submit", event => {
  event.preventDefault();
  const query = $("#creator-search-query").value.trim();
  if (query) searchCreators(query);
});
$("#creator-add-form").addEventListener("submit", event => {
  event.preventDefault();
  const creator = {
    name: $("#creator-add-name").value.trim(),
    source_url: $("#creator-add-url").value.trim(),
    channel_id: $("#creator-add-channel-id").value.trim(),
  };
  const topics = $("#creator-add-topics").value.split(",").map(value => value.trim()).filter(Boolean);
  addCreator(creator, topics).then(() => event.target.reset());
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && state.selectedJobId) closeDrawer();
});
document.addEventListener("click", event => {
  const action = event.target.closest("[data-action]")?.dataset.action;
  if (action === "pipeline-start") startFullPipeline();
  if (action === "discover") act("/jobs/discover-followed");
  if (action === "dedupe") act("/jobs/dedupe");
  const addCreatorIndex = event.target.closest("[data-add-creator-index]")?.dataset.addCreatorIndex;
  if (addCreatorIndex != null) {
    const creator = state.creatorSearchResults[Number(addCreatorIndex)];
    if (creator) addCreator(creator);
  }
  const toggleCreator = event.target.closest("[data-toggle-creator]");
  if (toggleCreator) {
    request(`/creators/${encodeURIComponent(toggleCreator.dataset.toggleCreator)}/enabled`, {
      method: "POST",
      body: JSON.stringify({ enabled: toggleCreator.dataset.enabled === "true" }),
    }).then(refresh).catch(error => toast(`更新失败：${error.message}`, true));
  }
  const toggleAuthorization = event.target.closest("[data-toggle-authorization]");
  if (toggleAuthorization) {
    const authorized = toggleAuthorization.dataset.authorized === "true";
    if (!authorized && !window.confirm("设为未授权后，该 UP 的稿件将不能进入生产。确定继续吗？")) return;
    request(`/creators/${encodeURIComponent(toggleAuthorization.dataset.toggleAuthorization)}/authorization`, {
      method: "POST",
      body: JSON.stringify({ authorized }),
    })
      .then(() => {
        toast(authorized ? "已恢复授权" : "已设为未授权");
        return refresh();
      })
      .catch(error => toast(`授权状态更新失败：${error.message}`, true));
  }
  const radarQueue = event.target.closest("[data-radar-queue]")?.dataset.radarQueue;
  if (radarQueue) {
    act(
      `/candidates/${encodeURIComponent(radarQueue)}/queue`,
      null,
      "已加入候选制作队列",
    );
  }
  const radarFollow = event.target.closest("[data-radar-follow]")?.dataset.radarFollow;
  if (radarFollow) {
    act(
      `/candidates/${encodeURIComponent(radarFollow)}/follow-and-authorize`,
      null,
      "已关注该频道并授予制作权限",
    );
  }
  const candidate = event.target.closest("[data-preprocess]")?.dataset.preprocess;
  if (candidate) act(`/jobs/candidates/${encodeURIComponent(candidate)}/preprocess`, { require_dedupe: true });
  const productionCandidate = event.target.closest("[data-production]")?.dataset.production;
  if (productionCandidate) act(`/jobs/candidates/${encodeURIComponent(productionCandidate)}/production`);
  const publishPlan = event.target.closest("[data-publish-plan]")?.dataset.publishPlan;
  if (publishPlan) act(`/candidates/${encodeURIComponent(publishPlan)}/publish`, { execute: false });
  const retry = event.target.closest("[data-retry]")?.dataset.retry;
  if (retry) act(`/jobs/${encodeURIComponent(retry)}/retry`, null, "任务已重新入队");
  const cancel = event.target.closest("[data-cancel]")?.dataset.cancel;
  if (cancel) act(`/jobs/${encodeURIComponent(cancel)}/cancel`, null, "任务已取消");
  const jobId = event.target.closest("[data-job-open]")?.dataset.jobOpen;
  if (jobId) openJob(jobId);
  const filter = event.target.closest("[data-job-filter]")?.dataset.jobFilter;
  if (filter) {
    state.jobFilter = filter;
    $$("[data-job-filter]").forEach(button => button.classList.toggle("active", button.dataset.jobFilter === filter));
    renderJobs(Array.isArray(state.data?.jobs) ? state.data.jobs : []);
  }
  const pipelineStage = event.target.closest("[data-pipeline-stage]")?.dataset.pipelineStage;
  if (pipelineStage) {
    state.pipelineStageFilter = state.pipelineStageFilter === pipelineStage && pipelineStage !== "all" ? "all" : pipelineStage;
    renderPipeline(state.data?.pipeline);
  }
  const pipelineEventsScope = event.target.closest("[data-pipeline-events-scope]")?.dataset.pipelineEventsScope;
  if (pipelineEventsScope) {
    state.pipelineEventScope = state.pipelineEventScope === "all" ? "focus" : "all";
    renderPipeline(state.data?.pipeline);
  }
});
document.addEventListener("click", event => {
  const destination = event.target.closest("[data-page-link], [data-page-jump]")?.getAttribute("href")?.slice(1);
  if (destination && pageMeta[destination]) activatePage(destination);
});
window.addEventListener("hashchange", activatePageFromLocation);
window.addEventListener("resize", () => {
  if (state.activePage !== "pipeline-monitor") return;
  const stages = Array.isArray(state.data?.pipeline?.stages) ? state.data.pipeline.stages : [];
  const stageByKey = Object.fromEntries(stages.map(stage => [stage.key, stage]));
  window.requestAnimationFrame(() => renderPipelineEdges(stageByKey));
});
activatePageFromLocation();
refresh();
setInterval(refresh, 5000);
