const CONSOLE_UI_VERSION = "v38";
const EXPECTED_PIPELINE_API_VERSION = "pipeline-monitor-v3";

const state = {
  data: null,
  playback: null,
  playbackAnalysis: null,
  playbackAnalysisBusy: false,
  playbackFilter: "all",
  playbackMetric: "views",
  playbackQuery: "",
  playbackSort: "published",
  playbackPage: 1,
  playbackPageSize: 8,
  moduleReport: null,
  moduleTests: null,
  moduleTestFilter: "all",
  selectedModuleTestFaultIds: new Set(),
  busy: false,
  selectedModuleId: null,
  renderedModuleId: null,
  pipelineStageFilter: null,
  pipelineCandidateId: null,
  pipelineDetailRequest: 0,
  pipelineDetailKey: null,
  pipelineDetail: null,
  pipelineDetailPending: null,
  refreshPending: null,
  creatorSearchResults: [],
  activePage: "overview",
  radarShuffleSeed: `${Date.now()}-${Math.random()}`,
};
const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const pageMeta = {
  overview: ["CONTROL ROOM", "运行总览", "从热点到成片，掌握当前系统脉搏。"],
  "pipeline-monitor": ["END-TO-END TRACE", "链路监控", "沿生产顺序定位阻断，并检查每一步运行证据。"],
  playback: ["PLAYBACK FEEDBACK LAB", "播放数据", "观察发布后的增长、互动和采样覆盖，给后续选题与包装优化提供证据。"],
  radar: ["YOUTUBE VIDEO RADAR", "视频雷达", "每次换一批未关注频道，挑选值得制作的新视频。"],
  creators: ["CREATOR WATCHLIST", "博主管理", "维护固定观察频道和授权状态。"],
  modules: ["INTERNAL MODULE PATCHBAY", "模块插件", "检查内部模块接口、版本与精确依赖，冲突时阻断相关链路。"],
  "module-tests": ["FAULT-DRIVEN REGRESSION LAB", "模块测试", "从故障库冻结黄金样例，隔离回放升级后的单个模块。"],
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
  if (state.refreshPending) return state.refreshPending;
  optionalRequest("/modules").then(moduleReport => {
    if (!moduleReport) return;
    state.moduleReport = moduleReport;
    renderModules(moduleReport);
  });
  optionalRequest("/module-tests").then(moduleTests => {
    if (!moduleTests) return;
    state.moduleTests = moduleTests;
    renderModuleTests(moduleTests);
  });
  optionalRequest("/playback").then(playback => {
    if (!playback) return;
    state.playback = playback;
    renderPlayback(playback);
  });
  optionalRequest("/playback/analysis").then(analysis => {
    if (!analysis) return;
    state.playbackAnalysis = analysis;
    renderPlaybackAnalysis(analysis);
  });
  const pending = (async () => {
  try {
    const [dashboard, pipeline, bilibiliAuth] = await Promise.all([
      request("/dashboard"),
      optionalRequest("/pipeline/monitor"),
      optionalRequest("/settings/bilibili-auth"),
    ]);
    dashboard.pipeline = pipeline;
    dashboard.bilibiliAuth = bilibiliAuth;
    dashboard.playback = state.playback || dashboard.playback;
    if (!dashboard.readiness) dashboard.readiness = await optionalRequest("/readiness");
    state.data = dashboard;
    render();
    clearPageError();
    $("#system-dot").className = "status-dot ok";
    $("#system-copy").textContent = "主控在线";
    const lastUpdated = $("#last-updated");
    if (lastUpdated) lastUpdated.textContent = `SYNC ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
  } catch (error) {
    $("#system-dot").className = "status-dot";
    $("#system-copy").textContent = "主控连接失败";
    showPageError(error.message);
  }
  })();
  state.refreshPending = pending;
  try {
    return await pending;
  } finally {
    if (state.refreshPending === pending) state.refreshPending = null;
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
  const dead = (byStatus.dead ?? jobs.filter(j => j.status === "dead").length)
    + (byStatus.blocked ?? jobs.filter(j => j.status === "blocked").length);
  const activeCampaign = jobs.find(job => job.kind === "production.campaign" && ["queued", "running"].includes(job.status));
  const productionPaused = Boolean(state.data?.production_control?.paused);
  const activeProduction = jobs.some(job =>
    (String(job.kind || "").startsWith("production.campaign") || String(job.kind || "").startsWith("candidate.production"))
    && ["queued", "running", "blocked"].includes(job.status)
  );
  const pipelineStart = $("#pipeline-start-button");
  if (pipelineStart) {
    pipelineStart.disabled = Boolean(activeCampaign) || productionPaused;
    pipelineStart.textContent = productionPaused ? "生产已暂停" : activeCampaign ? "持续产出运行中" : "启动持续产出";
    pipelineStart.title = productionPaused
      ? "先点击继续生产运作，再启动持续产出循环"
      : activeCampaign
      ? `生产活动 #${shortId(activeCampaign.id)} 正在${activeCampaign.status === "running" ? "执行" : "排队"}`
      : "持续运行选题、翻译、配音、渲染、质检和发布循环，直到取消或遇到必须人工处理的阻断";
  }
  const pipelinePause = $("#pipeline-pause-button");
  if (pipelinePause) {
    pipelinePause.textContent = productionPaused ? "继续生产运作" : "暂停生产运作";
    pipelinePause.classList.toggle("primary", productionPaused);
    pipelinePause.classList.toggle("ghost", !productionPaused);
    pipelinePause.setAttribute("aria-pressed", String(productionPaused));
    pipelinePause.title = productionPaused
      ? "恢复 Worker 对生产任务的领取"
      : "停止领取新的生产阶段；当前执行中的阶段会安全结束";
  }
  const pipelineClear = $("#pipeline-clear-button");
  if (pipelineClear) pipelineClear.disabled = !activeProduction;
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
  renderPlayback(state.playback || state.data?.playback || {});
  renderYouTubeRadar(candidates, creators, youtubeRadar, jobs);
  renderCreators(creators);
  renderModules(state.moduleReport || state.data?.modules || {});
  renderModuleTests(state.moduleTests || {});
  renderBilibiliAuth(state.data?.bilibiliAuth);
  renderPublisher(state.data?.publisher);
}

function playbackStatus(status = "") {
  return {
    visible: ["公开可见", "visible"],
    not_visible: ["审核中 / 不可见", "unavailable"],
    scheduled: ["等待采集", "scheduled"],
    not_collected: ["尚未排程", "missing"],
    error: ["采集异常", "error"],
  }[status] || [status || "未知", "missing"];
}

function playbackVideoStats(video = {}) {
  const latest = video.latest || {};
  const views = Number(latest.views) || 0;
  const interactions = ["likes", "comments", "coins", "favorites", "danmaku", "shares"]
    .reduce((total, key) => total + (Number(latest[key]) || 0), 0);
  return {
    views,
    interactions,
    engagement: views > 0 ? interactions / views : 0,
    growth: Number(video.view_growth) || 0,
  };
}

function playbackPolyline(points, metric = "views", width = 760, height = 238) {
  if (!points.length) return { path: "", area: "", dots: "", labels: "", ticks: "" };
  const values = points.map(point => metric === "samples" ? Number(point.samples) || 0 : Number(point.average_views) || 0);
  const rawMax = Math.max(...values, 1);
  const max = Math.max(1, Math.ceil(rawMax * 1.12));
  const left = 58;
  const right = 728;
  const top = 28;
  const bottom = 196;
  const plotWidth = right - left;
  const plotHeight = bottom - top;
  const coordinates = points.map((point, index) => {
    const x = points.length === 1 ? (left + right) / 2 : left + plotWidth * index / (points.length - 1);
    const y = bottom - (values[index] / max) * plotHeight;
    return { ...point, value: values[index], x, y };
  });
  const path = coordinates.map((point, index) => `${index ? "L" : "M"}${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" ");
  const unit = metric === "samples" ? "个样本" : "平均播放";
  const ticks = [1, .66, .33, 0].map(ratio => {
    const y = bottom - ratio * plotHeight;
    const value = Math.round(max * ratio);
    return `<line x1="${left}" y1="${y.toFixed(1)}" x2="${right}" y2="${y.toFixed(1)}"></line><text x="48" y="${(y + 3).toFixed(1)}" text-anchor="end">${fmt(value)}</text>`;
  }).join("");
  return {
    path,
    area: `${path} L${coordinates.at(-1).x.toFixed(1)},${bottom} L${coordinates[0].x.toFixed(1)},${bottom} Z`,
    dots: coordinates.map(point => `<circle cx="${point.x.toFixed(1)}" cy="${point.y.toFixed(1)}" r="4"><title>${escapeHtml(point.window)}：${fmt(point.value)} ${unit}；${fmt(point.samples)} 个样本</title></circle>`).join(""),
    labels: coordinates.map(point => `<text x="${point.x.toFixed(1)}" y="224" text-anchor="middle">${escapeHtml(point.window)}</text>`).join(""),
    ticks,
  };
}

function playbackSparkline(series = []) {
  const points = series.filter(item => item.views != null);
  if (!points.length) return `<span class="playback-spark-empty">等待曲线</span>`;
  const width = 150;
  const height = 42;
  const max = Math.max(...points.map(item => Number(item.views) || 0), 1);
  const coords = points.map((point, index) => {
    const x = points.length === 1 ? width / 2 : 4 + (width - 8) * index / (points.length - 1);
    const y = height - 5 - ((Number(point.views) || 0) / max) * (height - 10);
    return { x, y };
  });
  const path = coords.map((point, index) => `${index ? "L" : "M"}${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" ");
  return `<svg class="playback-spark" viewBox="0 0 ${width} ${height}" role="img" aria-label="播放增长微型曲线"><path d="${path}"></path>${coords.map(point => `<circle cx="${point.x.toFixed(1)}" cy="${point.y.toFixed(1)}" r="2"></circle>`).join("")}</svg>`;
}

function renderPlaybackLedger(playback = {}) {
  const videos = Array.isArray(playback.videos) ? playback.videos : [];
  const query = state.playbackQuery.trim().toLocaleLowerCase("zh-CN");
  const filtered = videos.filter(video => {
    if (query && !`${video.title || ""} ${video.source_title || ""} ${video.bvid || ""}`.toLocaleLowerCase("zh-CN").includes(query)) return false;
    if (state.playbackFilter === "visible") return video.status === "visible";
    if (state.playbackFilter === "attention") return ["not_visible", "error"].includes(video.status);
    if (state.playbackFilter === "pending") return ["scheduled", "not_collected"].includes(video.status);
    return true;
  });
  const timestamp = value => {
    const parsed = new Date(value || 0).getTime();
    return Number.isFinite(parsed) ? parsed : 0;
  };
  const sorters = {
    published: (a, b) => timestamp(b.published_at) - timestamp(a.published_at),
    views: (a, b) => playbackVideoStats(b).views - playbackVideoStats(a).views,
    growth: (a, b) => playbackVideoStats(b).growth - playbackVideoStats(a).growth,
    engagement: (a, b) => playbackVideoStats(b).engagement - playbackVideoStats(a).engagement,
    sampled: (a, b) => timestamp(b.latest_observation?.observed_at) - timestamp(a.latest_observation?.observed_at),
  };
  filtered.sort(sorters[state.playbackSort] || sorters.published);
  const pages = Math.max(1, Math.ceil(filtered.length / state.playbackPageSize));
  state.playbackPage = Math.min(Math.max(1, state.playbackPage), pages);
  const start = (state.playbackPage - 1) * state.playbackPageSize;
  const pageVideos = filtered.slice(start, start + state.playbackPageSize);
  $("#playback-list-count").textContent = `${fmt(filtered.length)} / ${fmt(videos.length)} 条`;
  $$("[data-playback-filter]").forEach(button => button.classList.toggle("active", button.dataset.playbackFilter === state.playbackFilter));
  const pagination = $("#playback-pagination");
  pagination.hidden = filtered.length <= state.playbackPageSize;
  $("#playback-page-copy").textContent = `第 ${state.playbackPage} / ${pages} 页`;
  const previous = pagination.querySelector('[data-playback-page="previous"]');
  const next = pagination.querySelector('[data-playback-page="next"]');
  previous.disabled = state.playbackPage <= 1;
  next.disabled = state.playbackPage >= pages;
  const list = $("#playback-video-list");
  if (!videos.length) {
    list.className = "playback-video-list empty-state";
    list.textContent = "尚无带 BVID 的已发布视频。";
    return;
  }
  if (!pageVideos.length) {
    list.className = "playback-video-list empty-state";
    list.textContent = "没有符合当前筛选条件的视频。调整关键词或状态后重试。";
    return;
  }
  list.className = "playback-video-list";
  list.innerHTML = pageVideos.map((video, index) => {
    const latest = video.latest || {};
    const observation = video.latest_observation || {};
    const stats = playbackVideoStats(video);
    const [statusLabel, statusTone] = playbackStatus(video.status);
    const interactionRate = stats.views ? `${(stats.engagement * 100).toFixed(2)}%` : "—";
    const nextPlan = video.plan?.available_at ? `${video.plan.window} · ${fmtTime(video.plan.available_at)}` : "无后续采样节点";
    const planOverdue = video.plan?.available_at && timestamp(video.plan.available_at) <= Date.now() && video.plan?.status === "queued";
    const bilibiliUrl = /^BV[0-9A-Za-z]{10}$/.test(String(video.bvid || "")) ? `https://www.bilibili.com/video/${video.bvid}` : "#";
    const thumbnail = externalUrl(video.thumbnail_url);
    const growth = video.view_growth == null ? "首个样本" : `${video.view_growth >= 0 ? "+" : ""}${fmt(video.view_growth)}`;
    return `<article class="playback-video-row">
      <div class="playback-rank mono">${String(start + index + 1).padStart(2, "0")}</div>
      <a class="playback-video-thumb" href="${escapeHtml(bilibiliUrl)}" target="_blank" rel="noreferrer">${thumbnail !== "#" ? `<img src="${escapeHtml(thumbnail)}" alt="" loading="lazy">` : `<span>BV</span>`}</a>
      <div class="playback-video-identity"><span class="playback-status ${statusTone}"><i></i>${escapeHtml(statusLabel)}</span><h4 title="${escapeHtml(video.title)}">${escapeHtml(video.title)}</h4><p>${escapeHtml(video.bvid)} · 发布 ${escapeHtml(fmtTime(video.published_at))}</p><small>最近采样 ${escapeHtml(observation.window || "—")} · ${escapeHtml(fmtTime(observation.observed_at))}</small></div>
      <div class="playback-video-metrics"><span class="primary"><small>播放</small><b>${latest.views == null ? "—" : fmt(latest.views)}</b></span><span><small>较上次</small><b>${growth}</b></span><span><small>总互动</small><b>${latest.views == null ? "—" : fmt(stats.interactions)}</b></span><span><small>互动率</small><b>${interactionRate}</b></span><span><small>赞 / 评</small><b>${latest.likes == null ? "—" : `${fmt(latest.likes)} / ${fmt(latest.comments)}`}</b></span><span><small>币 / 藏</small><b>${latest.coins == null ? "—" : `${fmt(latest.coins)} / ${fmt(latest.favorites)}`}</b></span><span><small>弹幕</small><b>${latest.danmaku == null ? "—" : fmt(latest.danmaku)}</b></span><span><small>分享</small><b>${latest.shares == null ? "—" : fmt(latest.shares)}</b></span></div>
      <div class="playback-video-trend">${playbackSparkline(video.series)}<span>${escapeHtml(growth === "首个样本" ? growth : `播放增长 ${growth}`)}</span><small class="${planOverdue ? "overdue" : ""}">${planOverdue ? "采集待执行：" : "下一节点："}${escapeHtml(nextPlan)}</small></div>
    </article>`;
  }).join("");
}

function renderPlayback(playback = {}) {
  const summary = playback.summary || {};
  const videos = Array.isArray(playback.videos) ? playback.videos : [];
  const lifecycle = Array.isArray(playback.lifecycle) ? playback.lifecycle : [];
  const windows = Array.isArray(playback.windows) ? playback.windows : [];
  const summaryNode = $("#playback-summary");
  if (!summaryNode) return;
  const sampledVideos = videos.filter(video => video.latest);
  const totalInteractions = sampledVideos.reduce((total, video) => total + playbackVideoStats(video).interactions, 0);
  const latestObservedAt = videos.reduce((latest, video) => {
    const value = video.latest_observation?.observed_at || "";
    return value > latest ? value : latest;
  }, "");
  summaryNode.innerHTML = [
    ["当前累计播放", fmt(summary.total_views), "每条稿件取最新公开快照", "primary"],
    ["累计互动", fmt(totalInteractions), "点赞、评论、币、藏、弹幕与分享", ""],
    ["采集覆盖", `${Math.round((Number(summary.coverage_rate) || 0) * 100)}%`, `${fmt(summary.covered)} / ${fmt(summary.published)} 条已有快照`, ""],
    ["最近同步", latestObservedAt ? fmtTime(latestObservedAt).split(" ").at(-1) : "—", latestObservedAt ? fmtTime(latestObservedAt) : "等待首个快照", ""],
  ].map(([label, value, note, tone]) => `<article class="playback-kpi ${tone}"><small>${label}</small><strong>${value}</strong><span>${note}</span></article>`).join("");

  const sampled = lifecycle.filter(item => item.samples && item.average_views != null);
  const chartNode = $("#playback-lifecycle-chart");
  if (sampled.length) {
    const curve = playbackPolyline(sampled, state.playbackMetric);
    const chartLabel = state.playbackMetric === "samples" ? "各时间窗样本量" : "发布后平均播放轨迹";
    $("#playback-chart-title").textContent = chartLabel;
    $$("[data-playback-metric]").forEach(button => button.classList.toggle("active", button.dataset.playbackMetric === state.playbackMetric));
    chartNode.innerHTML = `<svg viewBox="0 0 760 238" role="img" aria-label="${chartLabel}">
      <defs><linearGradient id="playback-area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#56e3d3" stop-opacity=".28"></stop><stop offset="1" stop-color="#56e3d3" stop-opacity="0"></stop></linearGradient></defs>
      <g class="playback-grid">${curve.ticks}</g>
      <path class="playback-area" d="${curve.area}"></path>
      <path class="playback-line" d="${curve.path}"></path>
      <g class="playback-dots">${curve.dots}</g><g class="playback-labels">${curve.labels}</g>
    </svg>`;
  } else {
    chartNode.innerHTML = `<div class="playback-chart-empty"><i></i><b>增长曲线尚未形成</b><span>首个公开快照写入后，这里会按发布后时间窗汇总平均播放。</span></div>`;
  }

  const lifecycleByWindow = Object.fromEntries(lifecycle.map(item => [item.window, item]));
  const sampledWindowCount = windows.filter(window => Number(lifecycleByWindow[window]?.samples) > 0).length;
  $("#playback-window-rail").innerHTML = windows.map(window => {
    const point = lifecycleByWindow[window] || {};
    const active = Number(point.samples) > 0;
    return `<span class="${active ? "sampled" : ""}"><i></i><b>${escapeHtml(window)}</b><small>${active ? `${fmt(point.samples)} 样本` : "待采"}</small></span>`;
  }).join("");
  $("#playback-window-copy").textContent = `${sampledWindowCount} / ${windows.length}`;
  const coveragePercent = Math.round((Number(summary.coverage_rate) || 0) * 100);
  $("#playback-health-score").textContent = `${coveragePercent}%`;
  $("#playback-health-fill").style.width = `${Math.min(100, coveragePercent)}%`;
  const overdue = videos.filter(video => video.plan?.status === "queued" && new Date(video.plan.available_at || 0).getTime() <= Date.now()).length;
  const notCollected = videos.filter(video => video.status === "not_collected").length;
  const errors = videos.filter(video => video.status === "error").length;
  $("#playback-health-facts").innerHTML = [
    ["公开可见", fmt(summary.visible), "ok"],
    ["暂不可见", fmt(summary.not_visible), summary.not_visible ? "warn" : "ok"],
    ["逾期 / 未排程", `${fmt(overdue)} / ${fmt(notCollected)}`, overdue || notCollected ? "warn" : "ok"],
    ["采集异常", fmt(errors), errors ? "bad" : "ok"],
  ].map(([label, value, tone]) => `<span class="${tone}"><small>${label}</small><b>${value}</b></span>`).join("");

  const visible = videos.filter(video => video.latest);
  const topViews = [...visible].sort((a, b) => playbackVideoStats(b).views - playbackVideoStats(a).views)[0];
  const topGrowth = [...visible].filter(video => playbackVideoStats(video).growth > 0).sort((a, b) => playbackVideoStats(b).growth - playbackVideoStats(a).growth)[0];
  const topEngagement = [...visible].filter(video => playbackVideoStats(video).views >= 5).sort((a, b) => playbackVideoStats(b).engagement - playbackVideoStats(a).engagement)[0];
  const signals = [
    ["播放领先", topViews, topViews ? `${fmt(playbackVideoStats(topViews).views)} 播放` : "等待样本"],
    ["增长信号", topGrowth, topGrowth ? `较上次 +${fmt(playbackVideoStats(topGrowth).growth)}` : "暂无正增长"],
    ["互动效率", topEngagement, topEngagement ? `${(playbackVideoStats(topEngagement).engagement * 100).toFixed(2)}%` : "样本不足"],
  ];
  $("#playback-signal-strip").innerHTML = signals.map(([label, video, value]) => `<article><small>${label}</small><strong>${escapeHtml(value)}</strong><p title="${escapeHtml(video?.title || "")}">${escapeHtml(video?.title || "尚未形成可比较信号")}</p></article>`).join("");
  renderPlaybackLedger(playback);
}

function renderPlaybackAnalysis(analysis = {}) {
  const meta = $("#playback-analysis-meta");
  if (!meta) return;
  const result = analysis.result || {};
  const findings = Array.isArray(result.findings) ? result.findings : [];
  const recommendations = Array.isArray(result.recommendations) ? result.recommendations : [];
  const limitations = Array.isArray(result.sample_assessment?.limitations) ? result.sample_assessment.limitations : [];
  const button = $('[data-action="playback-analysis"]');
  if (button) {
    button.disabled = state.playbackAnalysisBusy;
    button.textContent = state.playbackAnalysisBusy ? "MiniMax 分析中…" : "运行 MiniMax 分析";
  }
  if (analysis.status === "not_run") {
    meta.textContent = "尚未运行分析 · 不会自动改变策略";
    return;
  }
  if (analysis.status === "failed") {
    meta.textContent = `最近运行失败 · ${fmtTime(analysis.finished_at)}`;
    $("#playback-analysis-summary").textContent = analysis.error || "MiniMax 分析未生成有效回执。";
    $("#playback-analysis-findings").innerHTML = "<p>没有可审阅的观察信号。</p>";
    $("#playback-analysis-recommendations").innerHTML = "<p>策略保持不变。</p>";
    return;
  }
  meta.textContent = `${fmt(result.case_count)} 条样本 · ${result.model || analysis.model || "MiniMax"} · ${fmtTime(analysis.finished_at)} · 策略未改变`;
  $("#playback-analysis-summary").textContent = result.summary || "分析已经完成，等待操作员审阅。";
  const findingLabels = { selection: "选题", title: "标题", cover: "封面", data_quality: "数据质量" };
  $("#playback-analysis-findings").innerHTML = findings.length ? findings.map(item => `
    <article class="playback-analysis-item ${escapeHtml(item.area)}"><b>${escapeHtml(findingLabels[item.area] || item.area)} · 置信度 ${Math.round((Number(item.confidence) || 0) * 100)}%</b><p>${escapeHtml(item.signal)}</p><small>${escapeHtml((item.evidence_refs || []).join(" · "))}</small></article>
  `).join("") : "<p>当前证据不足以形成观察信号。</p>";
  $("#playback-analysis-recommendations").innerHTML = recommendations.length ? recommendations.map(item => `
    <article class="playback-analysis-item ${escapeHtml(item.lever)}"><b>${escapeHtml(findingLabels[item.lever] || item.lever)} · 仅建议实验</b><p>${escapeHtml(item.action)}</p><small>${escapeHtml(item.reason)} · 置信度 ${Math.round((Number(item.confidence) || 0) * 100)}%</small></article>
  `).join("") : "<p>MiniMax没有提出可验证方向，策略保持不变。</p>";
  $("#playback-analysis-limitations").textContent = limitations.length ? `局限：${limitations.join("；")}` : "所有结论均为只读观察，必须经过实验才能影响策略。";
}

async function runPlaybackAnalysis() {
  if (state.playbackAnalysisBusy) return;
  state.playbackAnalysisBusy = true;
  renderPlaybackAnalysis(state.playbackAnalysis || { status: "not_run", result: {} });
  try {
    const analysis = await request("/playback/analysis", {
      method: "POST",
      body: JSON.stringify({ force: false }),
    });
    state.playbackAnalysis = analysis;
    toast("MiniMax只读策略分析已完成，未改变任何策略");
  } catch (error) {
    toast(`MiniMax分析失败：${error.message}`, true);
  } finally {
    state.playbackAnalysisBusy = false;
    renderPlaybackAnalysis(state.playbackAnalysis || { status: "not_run", result: {} });
  }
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
    queued: "排队中",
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
function pipelineStageForCandidate(stage, candidateId) {
  if (!candidateId) return stage;
  const project = (Array.isArray(stage.projects) ? stage.projects : [])
    .find(item => item.candidate_id === candidateId);
  if (!project) {
    return { ...stage, status: "waiting", latest_at: null, last_duration_ms: null, active_detail: "等待该视频进入此节点", project: null };
  }
  return {
    ...stage,
    status: project.status || "waiting",
    latest_at: project.at || null,
    last_duration_ms: project.duration_ms ?? null,
    active_detail: project.detail || "",
    last_trace_id: project.trace_id || stage.last_trace_id,
    project,
  };
}
function pipelineProjectColor(candidateId) {
  const palette = ["#4d9fff", "#ff6577", "#a879ff", "#24c8a5", "#f2a84b", "#e968c4", "#4fc3e8", "#91be55"];
  const hash = [...String(candidateId || "")].reduce((value, character) => ((value * 31) + character.charCodeAt(0)) >>> 0, 7);
  return palette[hash % palette.length];
}
function pipelineJobStage(job, pipeline) {
  const stageId = String(job?.payload?.stage_id || "");
  const mapped = {
    approval: "approval", localization: "dubbing", intelligence: "preprocess",
    cover: "cover", description: "description", final_approval: "approval",
    quality: "quality", publish: "publish",
  }[stageId];
  if (mapped) return mapped;
  const project = (pipeline?.projects || []).find(item => item.candidate_id === job?.payload?.candidate_id);
  const running = (pipeline?.stages || []).find(stage => (stage.projects || []).some(item => item.candidate_id === project?.candidate_id && item.status === "running"));
  return running?.key || "approval";
}
function pipelineQueueData(pipeline) {
  const nativeQueue = Array.isArray(pipeline?.video_queue) ? pipeline.video_queue : [];
  if (nativeQueue.length) return nativeQueue;
  const jobs = Array.isArray(state.data?.jobs) ? state.data.jobs : [];
  const candidates = Array.isArray(state.data?.candidates) ? state.data.candidates : [];
  const active = jobs.filter(job => String(job.kind || "").startsWith("candidate.production") && ["queued", "running"].includes(job.status));
  const candidateIds = [...new Set(active.map(job => job.payload?.candidate_id).filter(Boolean))];
  const queue = candidateIds.map(candidateId => {
    const candidate = candidates.find(item => item.id === candidateId) || {};
    const activeJobs = active.filter(job => job.payload?.candidate_id === candidateId);
    const allJobs = jobs.filter(job => String(job.kind || "").startsWith("candidate.production") && job.payload?.candidate_id === candidateId);
    const currentJob = activeJobs.find(job => job.status === "running") || activeJobs.find(job => job.status === "blocked") || activeJobs[0];
    const currentStage = pipelineJobStage(currentJob, pipeline);
    const project = (pipeline?.projects || []).find(item => item.candidate_id === candidateId) || {};
    const startedAt = allJobs.map(job => job.created_at).filter(Boolean).sort()[0] || currentJob?.created_at;
    const updatedAt = activeJobs.map(job => job.updated_at).filter(Boolean).sort().at(-1) || currentJob?.updated_at;
    const statuses = new Set(activeJobs.map(job => job.status));
    return {
      candidate_id: candidateId,
      run_id: project.run_id || currentJob?.payload?.dag_job_id || currentJob?.id || "",
      title: candidate.title || project.title || `候选 ${shortId(candidateId)}`,
      creator: candidate.creator_name || "作者未知",
      thumbnail_url: candidate.thumbnail_url || "",
      views: Number(candidate.views) || 0,
      color: project.color || pipelineProjectColor(candidateId),
      status: statuses.has("running") ? "running" : statuses.has("blocked") ? "blocked" : "queued",
      current_stage: currentStage,
      current_stage_label: pipelineStageLabels[currentStage] || (pipeline?.stages || []).find(stage => stage.key === currentStage)?.label || "等待调度",
      progress: Math.min(100, Math.round(((pipelineColumns.findIndex(column => column.stages.includes(currentStage)) + 1) / pipelineColumns.length) * 100)),
      started_at: startedAt,
      updated_at: updatedAt,
      elapsed_ms: startedAt ? Math.max(0, Date.now() - new Date(startedAt).getTime()) : null,
    };
  });
  if (queue.length) return queue;
  const campaign = jobs.find(job => job.kind === "production.campaign" && ["queued", "running", "blocked"].includes(job.status));
  if (!campaign) return [];
  return [{
    candidate_id: `campaign:${campaign.id}`,
    run_id: campaign.id,
    title: "正在获取并筛选下一条视频",
    creator: `持续产出活动 · ${campaign.payload?.campaign_id || shortId(campaign.id)}`,
    thumbnail_url: "",
    views: 0,
    color: "#56e3d3",
    status: campaign.status,
    current_stage: "acquire",
    current_stage_label: "自动获取与本轮选片",
    progress: 4,
    started_at: campaign.created_at,
    updated_at: campaign.updated_at,
    elapsed_ms: campaign.created_at ? Math.max(0, Date.now() - new Date(campaign.created_at).getTime()) : null,
    is_campaign: true,
  }];
}
function pipelineStageCard(stage) {
  const tone = pipelineTone(stage.status);
  const selected = state.pipelineStageFilter === stage.key;
  const running = stage.status === "running";
  const longRunning = running && Number(stage.last_duration_ms) > 15 * 60 * 1000;
  const evidence = running
    ? stage.active_detail || "正在处理"
    : stage.status === "reused"
      ? "已由该视频前序产物确认"
    : stage.status === "not_wired"
      ? "尚未接入运行遥测"
      : stage.status === "waiting"
        ? "等待上游信号"
        : `${fmt(stage.trace_count)} 条运行证据`;
  const projectColor = String(stage.project?.color || "");
  const projectFill = /^#[0-9a-f]{6}$/i.test(projectColor) ? projectColor : "";
  return `<button class="topology-node ${tone}${stage.status === "not_wired" ? " unwired" : ""}${selected ? " selected" : ""}${longRunning ? " long-running" : ""}" type="button"
      data-pipeline-stage="${escapeHtml(stage.key)}" aria-pressed="${selected}"${running ? ' aria-current="step"' : ""}
      ${projectFill ? `style="--project-fill:${escapeHtml(projectFill)}"` : ""}
      title="${escapeHtml(pipelineStageDescriptions[stage.key] || stage.label)}">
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
function renderPipelineQueue(queue) {
  const faultCount = Array.isArray(state.data?.pipeline?.fault_library)
    ? state.data.pipeline.fault_library.length
    : 0;
  $("#pipeline-queue-count").textContent = `${fmt(queue.length)} ACTIVE · ${fmt(faultCount)} FAULTS`;
  $("#pipeline-video-queue-list").innerHTML = queue.length ? queue.map(project => {
    const selected = project.candidate_id === state.pipelineCandidateId;
    return `<button class="pipeline-video-card${selected ? " selected" : ""}" type="button"
      data-pipeline-candidate="${escapeHtml(project.candidate_id)}" aria-pressed="${selected}"
      style="--project-color:${escapeHtml(project.color || "#56e3d3")}">
      ${project.thumbnail_url
        ? `<img src="${escapeHtml(externalUrl(project.thumbnail_url))}" alt="" loading="lazy">`
        : `<span class="pipeline-video-placeholder" aria-hidden="true">${project.is_campaign ? "SCAN" : "VIDEO"}</span>`}
      <span class="pipeline-video-copy">
        <strong>${escapeHtml(project.title)}</strong>
        <small>${escapeHtml(project.creator || "作者未知")} · ${fmt(project.views)} 播放</small>
        <span><b>${escapeHtml(project.current_stage_label || "等待调度")}</b><i>${escapeHtml(pipelineStatusLabel(project.status))}</i></span>
        <span class="pipeline-video-progress"><i style="width:${Math.max(2, Number(project.progress) || 0)}%"></i></span>
        <time>已生产 ${durationLabel(project.elapsed_ms)} · ${escapeHtml(fmtTime(project.updated_at))} 更新</time>
      </span>
    </button>`;
  }).join("") : `<div class="pipeline-queue-empty"><b>当前队列空闲</b><span>持续产出启动后，正在加工的视频会出现在这里。</span></div>`;
}

function segmentTime(ms) {
  const value = Math.max(0, Number(ms) || 0);
  const minutes = Math.floor(value / 60000);
  const seconds = Math.floor((value % 60000) / 1000);
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function pipelineSourcePreview(source = {}) {
  return `<article class="pipeline-source-preview">
    <img src="${escapeHtml(externalUrl(source.thumbnail_url))}" alt="视频封面">
    <div>
      <p class="eyebrow">SOURCE VIDEO</p>
      <h4>${escapeHtml(source.title || "标题尚未获取")}</h4>
      <p>${escapeHtml(source.creator || "作者未知")}</p>
      <dl>
        <div><dt>当前播放量</dt><dd>${fmt(source.views)}</dd></div>
        <div><dt>发布日期</dt><dd>${escapeHtml(fmtTime(source.published_at))}</dd></div>
        <div><dt>视频时长</dt><dd>${durationLabel((Number(source.duration_seconds) || 0) * 1000)}</dd></div>
      </dl>
      ${source.source_url ? `<a href="${escapeHtml(externalUrl(source.source_url))}" target="_blank" rel="noopener">打开原视频 ↗</a>` : ""}
    </div>
  </article>`;
}

function renderPipelineInformation(detail, project, stage) {
  const content = $("#pipeline-information-content");
  const liveDetail = detail.kind === "subtitles" && Number(detail.progress?.total_batches) > 0
    ? `正在并行翻译语义批次 · ${fmt(detail.progress?.completed_batches)}/${fmt(detail.progress?.total_batches)} 批已落盘`
    : stage.active_detail;
  const issue = ["failed", "blocked"].includes(stage.status)
    ? `<div class="pipeline-evidence-alert"><b>${escapeHtml(stage.last_error || "该节点被阻断")}</b><span>保留已完成产物，修复后只需重试这个节点。</span></div>`
    : liveDetail
      ? `<div class="pipeline-evidence-live"><i></i>${escapeHtml(liveDetail)}</div>`
      : "";
  const metrics = `<div class="pipeline-evidence-metrics">
    <span><small>节点状态</small><b>${escapeHtml(pipelineStatusLabel(stage.status))}</b></span>
    <span><small>节点耗时</small><b>${durationLabel(stage.last_duration_ms)}</b></span>
    <span><small>生产总耗时</small><b>${durationLabel(project.elapsed_ms)}</b></span>
    <span><small>最近更新</small><b>${escapeHtml(fmtTime(stage.latest_at || project.updated_at))}</b></span>
  </div>`;
  let body = "";
  if (detail.kind === "campaign") {
    body = `<article class="pipeline-campaign-bootstrap">
      <span class="campaign-radar" aria-hidden="true"><i></i></span>
      <div><p class="eyebrow">ROUND SELECTION</p><h4>正在获取并筛选下一条制作视频</h4>
      <p>系统正在扫描关注来源和同主题扩展视频，完成去重、授权与评分后，入选视频会自动替换这张启动卡，并显示自己的彩色生产拓扑。</p>
      <span class="mono">Campaign ${escapeHtml(project.run_id || "—")}</span></div>
    </article>`;
  } else if (detail.kind === "source") {
    body = pipelineSourcePreview(detail.source);
  } else if (detail.kind === "subtitles") {
    const cues = Array.isArray(detail.cues) ? detail.cues : [];
    const batches = Number(detail.progress?.total_batches) > 0
      ? ` · 批次 ${fmt(detail.progress?.completed_batches)}/${fmt(detail.progress?.total_batches)}`
      : "";
    const totalCues = Number(detail.progress?.total_cues) || Number(detail.cue_count) || 0;
    body = `<div class="pipeline-preview-head"><div><b>${detail.completed ? "中文字幕已完成" : "中文字幕分批生成中"}</b><span>已翻译 ${fmt(detail.progress?.translated_cues)} / ${fmt(totalCues)} 条${batches}</span></div></div>
      <div class="pipeline-subtitle-list">${cues.length ? cues.map(cue => `<article><time>${escapeHtml(cue.start)} → ${escapeHtml(cue.end)}</time><p>${escapeHtml(cue.text)}</p></article>`).join("") : `<div class="empty-state">字幕文件尚未写出；这里会随生产刷新显示已完成内容。</div>`}</div>`;
  } else if (detail.kind === "dubbing") {
    const segments = Array.isArray(detail.segments) ? detail.segments : [];
    const fullAudio = detail.full_audio_url ? `<div class="pipeline-master-audio"><b>完整中文配音</b><audio controls preload="metadata" src="${escapeHtml(detail.full_audio_url)}"></audio></div>` : "";
    const phaseLabel = detail.phase_label || (detail.completed ? "中文配音已完成" : "中文配音分段生成中");
    body = `${fullAudio}<div class="pipeline-preview-head"><div><b>${escapeHtml(phaseLabel)}</b><span>${fmt(detail.progress?.completed)} / ${fmt(detail.progress?.total)} 段可试听 · ${fmt(detail.progress?.validated)} 段已校验</span></div></div>
      <div class="pipeline-dubbing-segments">${segments.length ? segments.map(segment => `<article class="${["completed", "validated"].includes(segment.status) ? "completed" : "waiting"}">
        <header><b>第 ${fmt(segment.chunk)} 段</b><time>${segmentTime(segment.start_ms)} — ${segmentTime(segment.end_ms)}</time></header>
        <p>${escapeHtml(segment.text)}</p>
        ${segment.audio_url ? `<audio controls preload="none" src="${escapeHtml(segment.audio_url)}"></audio><span class="segment-waiting">${segment.validated ? "已通过发音与时间轴校验" : "录音已写出，等待校验"}</span>` : `<span class="segment-waiting">等待录音写出</span>`}
      </article>`).join("") : `<div class="empty-state">${escapeHtml(phaseLabel)}</div>`}</div>`;
  } else if (detail.kind === "media") {
    const media = Array.isArray(detail.media) ? detail.media : [];
    body = `<div class="pipeline-media-grid">${media.length ? media.map(item => `<article><header><b>${escapeHtml(item.label)}</b><span>${item.type === "video" ? "VIDEO PREVIEW" : "AUDIO PREVIEW"}</span></header>${item.type === "video" ? `<video controls preload="metadata" src="${escapeHtml(item.url)}"></video>` : `<audio controls preload="metadata" src="${escapeHtml(item.url)}"></audio>`}</article>`).join("") : `<div class="empty-state">可预览媒体尚未写出；节点运行时会自动显示最新中间产物。</div>`}</div>`;
  } else if (detail.kind === "title") {
    body = `<div class="pipeline-copy-preview"><small>原生标题</small><p>${escapeHtml(detail.original_title || "—")}</p><small>制作标题</small><h4>${escapeHtml(detail.chinese_title || "标题正在生成")}</h4>${detail.selection_reason ? `<blockquote>${escapeHtml(detail.selection_reason)}</blockquote>` : ""}${(detail.tags || []).length ? `<div>${detail.tags.map(tag => `<span class="pill">${escapeHtml(tag)}</span>`).join("")}</div>` : ""}</div>`;
  } else if (detail.kind === "cover") {
    body = detail.image_url ? `<figure class="pipeline-cover-preview"><img src="${escapeHtml(detail.image_url)}" alt="中文封面预览"><figcaption>${escapeHtml(detail.cover_text || "最终封面")}</figcaption></figure>` : `<div class="empty-state">封面尚未生成。</div>`;
  } else if (detail.kind === "description") {
    body = detail.text ? `<pre class="pipeline-description-preview">${escapeHtml(detail.text)}</pre>` : `<div class="empty-state">简介尚未写出。</div>`;
  } else {
    body = pipelineSourcePreview(detail.source);
  }
  content.innerHTML = `${issue}${metrics}${body}`;
}

async function loadPipelineInformation(project, stage) {
  if (!project || !stage) return;
  const key = `${project.candidate_id}:${stage.key}`;
  if (project.is_campaign) {
    state.pipelineDetailKey = key;
    state.pipelineDetail = { kind: "campaign" };
    state.pipelineDetailPending = null;
    renderPipelineInformation(state.pipelineDetail, project, stage);
    return;
  }
  if (state.pipelineDetailKey !== key) {
    state.pipelineDetailKey = key;
    state.pipelineDetail = null;
    $("#pipeline-information-content").innerHTML = `<div class="pipeline-evidence-loading"><i></i><span>正在读取该节点的生产证据</span></div>`;
  } else if (state.pipelineDetail) {
    renderPipelineInformation(state.pipelineDetail, project, stage);
  }
  if (state.pipelineDetailPending?.key === key) return;

  const requestId = ++state.pipelineDetailRequest;
  const pending = { key, requestId };
  state.pipelineDetailPending = pending;
  try {
    const detail = await request(`/pipeline/candidates/${encodeURIComponent(project.candidate_id)}/stages/${encodeURIComponent(stage.key)}`);
    if (requestId !== state.pipelineDetailRequest || state.pipelineDetailKey !== key) return;
    state.pipelineDetail = detail;
    renderPipelineInformation(detail, project, stage);
  } catch (error) {
    if (requestId !== state.pipelineDetailRequest || state.pipelineDetailKey !== key) return;
    $("#pipeline-information-content").innerHTML = `<div class="empty-state">无法读取节点证据：${escapeHtml(error.message)}</div>`;
  } finally {
    if (state.pipelineDetailPending === pending) state.pipelineDetailPending = null;
  }
}

function renderPipeline(pipeline) {
  renderConsoleVersion(pipeline);
  const stages = Array.isArray(pipeline?.stages) ? pipeline.stages : [];
  const queue = pipelineQueueData(pipeline);
  const mark = $("#pipeline-mark");
  const copy = $("#pipeline-copy");
  if (!queue.some(project => project.candidate_id === state.pipelineCandidateId)) {
    state.pipelineCandidateId = queue[0]?.candidate_id || null;
    state.pipelineStageFilter = queue[0]?.current_stage || null;
    state.pipelineDetailKey = null;
    state.pipelineDetail = null;
  }
  renderPipelineQueue(queue);
  const project = queue.find(item => item.candidate_id === state.pipelineCandidateId) || null;
  if (!stages.length) {
    mark.className = "clearance-mark blocked";
    mark.textContent = "离线";
    copy.textContent = "链路监控接口暂不可用";
    $("#pipeline-stages").innerHTML = `<div class="empty-state">无法读取链路快照；其他后台功能不受影响。</div>`;
    $("#pipeline-information-content").innerHTML = `<div class="empty-state">等待监控服务恢复。</div>`;
    return;
  }
  if (!project) {
    mark.className = "clearance-mark ready";
    mark.textContent = "空闲";
    copy.textContent = "当前没有正在加工的视频";
    $("#pipeline-focus-title").textContent = "等待下一条视频进入生产队列";
    $("#pipeline-live-id").textContent = "Candidate — · Run —";
    $("#pipeline-live-stage").textContent = "IDLE";
    $("#pipeline-live-copy").textContent = "启动持续产出后，可在左侧选择视频查看独立拓扑。";
    $("#pipeline-live-time").textContent = "—";
    $("#pipeline-information-status").className = "pill";
    $("#pipeline-information-status").textContent = "等待视频";
    $("#pipeline-information-duration").textContent = "—";
    $("#pipeline-information-updated").textContent = "—";
    $("#pipeline-information-content").innerHTML = `<div class="empty-state">当前没有正在加工的视频。</div>`;
  }
  const visibleStages = stages.map(stage => {
    const scoped = project?.is_campaign
      ? {
          ...stage,
          status: stage.key === "acquire" ? project.status : "waiting",
          latest_at: stage.key === "acquire" ? project.updated_at : null,
          last_duration_ms: stage.key === "acquire" ? project.elapsed_ms : null,
          active_detail: stage.key === "acquire" ? "正在扫描来源、去重并执行本轮评分" : "等待本轮选片完成",
          project,
        }
      : project
        ? pipelineStageForCandidate(stage, project.candidate_id)
        : { ...stage, status: "waiting", project: null };
    return { ...scoped, project: scoped.project || project };
  });
  const stageByKey = Object.fromEntries(visibleStages.map(stage => [stage.key, stage]));
  if (project && !stageByKey[state.pipelineStageFilter]) state.pipelineStageFilter = project.current_stage || "acquire";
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
  if (!project) return;
  const focusStage = stageByKey[state.pipelineStageFilter] || stageByKey[project.current_stage];
  const liveStrip = $(".pipeline-live-strip");
  liveStrip.classList.toggle("is-live", project.status === "running");
  liveStrip.classList.toggle("is-fault", project.status === "blocked");
  $("#pipeline-focus-title").textContent = project.title;
  $("#pipeline-live-id").textContent = `Candidate #${shortId(project.candidate_id)} · Run ${project.run_id || "—"}`;
  $("#pipeline-live-stage").textContent = `${project.current_stage_label || focusStage?.label || "等待调度"} · ${pipelineStatusLabel(project.status)}`;
  $("#pipeline-live-copy").textContent = focusStage?.key === "subtitle"
    ? "正在并行生成并校验中文字幕批次"
    : focusStage?.active_detail || pipelineStageDescriptions[project.current_stage] || "正在等待生产信号";
  $("#pipeline-live-time").textContent = fmtTime(project.updated_at);
  mark.className = `clearance-mark ${project.status === "blocked" ? "blocked" : project.status === "running" ? "running" : "ready"}`;
  mark.textContent = pipelineStatusLabel(project.status);
  copy.textContent = `${queue.length} 条视频在制 · 当前查看 ${project.current_stage_label || "生产队列"}`;
  $("#pipeline-information-title").textContent = `${pipelineStageOrder[focusStage.key]} · ${pipelineStageLabels[focusStage.key] || focusStage.label}`;
  $("#pipeline-information-status").className = `pill ${escapeHtml(focusStage.status)}`;
  $("#pipeline-information-status").textContent = pipelineStatusLabel(focusStage.status);
  $("#pipeline-information-duration").textContent = durationLabel(project.elapsed_ms);
  $("#pipeline-information-updated").textContent = fmtTime(focusStage.latest_at || project.updated_at);
  loadPipelineInformation(project, focusStage);
}

function renderConsoleVersion(pipeline) {
  const badge = $("#console-version");
  const api = $("#console-api-version");
  if (!badge || !api) return;
  const apiVersion = String(pipeline?.version || "offline");
  const matches = apiVersion === EXPECTED_PIPELINE_API_VERSION;
  badge.classList.toggle("version-mismatch", !matches);
  badge.classList.toggle("version-current", matches);
  badge.querySelector("span").textContent = `UI ${CONSOLE_UI_VERSION}`;
  api.textContent = matches
    ? `API ${apiVersion.replace("pipeline-monitor-", "")}`
    : apiVersion === "offline"
      ? "API 离线"
      : `API ${apiVersion.replace("pipeline-monitor-", "")} · 旧服务`;
  badge.title = matches
    ? `页面 ${CONSOLE_UI_VERSION}，监控接口 ${apiVersion}，版本一致`
    : `页面 ${CONSOLE_UI_VERSION}，监控接口 ${apiVersion}；当前后台仍是旧版本，待生产空闲后重启`;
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
    dubbing_analysis_v2: "配音 V2 本地分析与回验",
    voxcpm: "VoxCPM 本地配音",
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

function renderModules(report = {}) {
  const modules = Array.isArray(report.modules) ? report.modules : [];
  const conflicts = Array.isArray(report.conflicts) ? report.conflicts : [];
  const moduleById = new Map(modules.map(module => [module.module_id, module]));
  const clearance = $("#module-clearance");
  if (clearance) {
    const ready = Boolean(report.runnable) && modules.length > 0;
    clearance.className = `module-clearance ${ready ? "ready" : "blocked"}`;
    clearance.querySelector("strong").textContent = ready
      ? "全部依赖匹配 · 可运行"
      : modules.length
      ? `${conflicts.length} 个依赖冲突 · 已阻断`
      : "模块目录不可用";
  }

  const summary = $("#module-summary");
  if (summary) {
    const runnable = modules.filter(module => module.runnable).length;
    summary.innerHTML = [
      ["已安装", fmt(report.installed_count ?? modules.length), "内部模块"],
      ["可运行", fmt(runnable), "契约匹配"],
      ["冲突", fmt(report.conflict_count ?? conflicts.length), conflicts.length ? "禁止执行" : "无阻断"],
      ["能力契约", fmt(modules.filter(module => module.agent_contract).length), "Agent 可读"],
    ].map(([label, value, note]) => `<article><small>${label}</small><strong>${value}</strong><span>${note}</span></article>`).join("");
  }

  const reportVersion = $("#module-report-version");
  if (reportVersion) reportVersion.textContent = `CATALOG v${escapeHtml(report.report_version || "—")}`;
  const list = $("#module-list");
  const detail = $("#module-detail");
  if (!list || !detail) return;
  if (!modules.length) {
    list.innerHTML = `<div class="module-list-empty">没有已安装模块。</div>`;
    detail.className = "module-detail empty-state";
    detail.textContent = "模块目录尚未加载。";
    state.selectedModuleId = null;
    return;
  }

  if (!state.selectedModuleId || !modules.some(module => module.module_id === state.selectedModuleId)) {
    state.selectedModuleId = (modules.find(module => !module.runnable) || modules[0]).module_id;
  }
  const categoryLabels = {
    orchestration: "生产编排",
    "localization-engine": "本地化引擎",
    localization: "本地化模块",
    quality: "质量门禁",
    selection: "候选与选题",
    production: "生产能力",
    publication: "发布",
    intelligence: "内容智能",
    feedback: "反馈调权",
    runtime: "运行时",
  };
  const categoryOrder = [
    "orchestration", "localization-engine", "localization", "quality",
    "selection", "production", "publication", "intelligence", "feedback", "runtime",
  ];
  const orderOf = module => {
    const position = categoryOrder.indexOf(module.category);
    return position < 0 ? categoryOrder.length : position;
  };
  const roots = modules
    .filter(module => !module.parent_module_id || !moduleById.has(module.parent_module_id))
    .sort((a, b) => orderOf(a) - orderOf(b) || a.display_name.localeCompare(b.display_name, "zh-CN"));
  const childrenOf = parentId => modules
    .filter(module => module.parent_module_id === parentId)
    .sort((a, b) => a.display_name.localeCompare(b.display_name, "zh-CN"));
  const moduleButton = (module, depth = 0) => {
    const active = module.module_id === state.selectedModuleId;
    const warning = module.runnable
      ? ""
      : `<span class="module-list-warning" aria-label="存在依赖冲突" title="存在依赖冲突">!</span>`;
    const selectedEngine = Boolean(module.runtime?.selected);
    return `<button class="module-list-item ${depth ? "nested" : ""} ${active ? "active" : ""} ${selectedEngine ? "selected-engine" : ""} ${module.runnable ? "" : "conflicted"}"
      type="button"
      role="option"
      aria-selected="${active}"
      aria-label="${escapeHtml(module.display_name)}，版本 ${escapeHtml(module.version)}${selectedEngine ? "，当前默认引擎" : ""}"
      data-module-select="${escapeHtml(module.module_id)}">
      <strong>${escapeHtml(module.display_name)}</strong>
      <span>v${escapeHtml(module.version)}</span>
      ${warning}
    </button>`;
  };
  let activeCategory = "";
  list.innerHTML = roots.map(module => {
    const group = module.category !== activeCategory
      ? `<div class="module-list-group">${escapeHtml(categoryLabels[module.category] || module.category || "其他模块")}</div>`
      : "";
    activeCategory = module.category;
    const children = childrenOf(module.module_id).map(child => moduleButton(child, 1)).join("");
    return `${group}${moduleButton(module)}${children}`;
  }).join("");

  const module = modules.find(item => item.module_id === state.selectedModuleId);
  if (!module) return;
  const selectionChanged = state.renderedModuleId !== module.module_id;
  const capability = module.capability || {};
  const responsibilities = Array.isArray(capability.responsibilities) ? capability.responsibilities : [];
  const exclusions = Array.isArray(capability.non_responsibilities) ? capability.non_responsibilities : [];
  const verification = Array.isArray(capability.verification) ? capability.verification : [];
  const agentContract = module.agent_contract || {};
  const relations = Array.isArray(module.relations) ? module.relations : [];
  const relationLabels = {
    contains: "包含",
    implements: "实现",
    orchestrates: "调度",
    selects: "可选择",
  };

  const bulletList = (items, emptyText) => items.length
    ? `<ul>${items.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
    : `<p class="module-empty-copy">${emptyText}</p>`;
  const contractEntries = values => {
    const entries = Object.entries(values || {});
    return entries.length
      ? entries.map(([id, version]) => `<span><code>${escapeHtml(id)}</code><b>v${escapeHtml(version)}</b></span>`).join("")
      : `<span class="module-empty-copy">无</span>`;
  };
  const dependencyRows = (module.dependencies || []).map(dependency => {
    const conflict = (module.conflicts || []).find(item => item.dependency_id === dependency.module_id);
    const installed = modules.find(item => item.module_id === dependency.module_id);
    const matched = !conflict && installed?.version === dependency.version;
    return `<li class="${matched ? "matched" : "conflicted"}">
      <i aria-hidden="true"></i>
      <span><b>${escapeHtml(dependency.module_id)}</b><small>${escapeHtml(dependency.reason)}</small></span>
      <code>要求 v${escapeHtml(dependency.version)}</code>
      <em>${installed ? `已装 v${escapeHtml(installed.version)}` : "未安装"}</em>
    </li>`;
  }).join("");
  const relationRows = relations.map(relation => {
    const target = moduleById.get(relation.module_id);
    return `<li data-relation="${escapeHtml(relation.type)}">
      <b>${escapeHtml(relationLabels[relation.type] || relation.type)}</b>
      <span><strong>${escapeHtml(target?.display_name || relation.module_id)}</strong><small>${escapeHtml(relation.reason)}</small></span>
      <code>${escapeHtml(relation.module_id)}</code>
    </li>`;
  }).join("");
  const verificationCards = verification.map(check => `<article class="module-verification-card">
    <header><span>VERIFY</span><code>${escapeHtml(check.check_id || "check")}</code></header>
    <dl>
      <div><dt>怎么验证</dt><dd>${escapeHtml(check.method)}</dd></div>
      <div><dt>通过标准</dt><dd>${escapeHtml(check.success_criteria)}</dd></div>
      <div><dt>查看证据</dt><dd><code>${escapeHtml(check.evidence)}</code></dd></div>
    </dl>
  </article>`).join("");

  detail.className = `module-detail ${module.runnable ? "ready" : "blocked"}`;
  detail.innerHTML = `
    <article class="module-capability-card">
      <header class="module-detail-head">
        <div>
          <span class="module-detail-category">${escapeHtml(categoryLabels[module.category] || module.category || "内部模块")} · ${escapeHtml(module.module_kind || "processor")}</span>
          <h3>${escapeHtml(module.display_name)}</h3>
          <code>${escapeHtml(module.module_id)}</code>
        </div>
        <div class="module-detail-status">
          <b>v${escapeHtml(module.version)}</b>
          <span class="${module.runnable ? "ready" : "blocked"}">${module.runtime?.selected ? "当前默认引擎" : module.runnable ? "可运行" : "已阻断"}</span>
        </div>
      </header>
      <p class="module-capability-summary">${escapeHtml(module.description || responsibilities[0] || "内部生产模块")}</p>
      <div class="module-capability-columns">
        <section class="module-capability-do">
          <header><span>CAN</span><h4>模块负责什么</h4></header>
          ${bulletList(responsibilities, "尚未声明职责。")}
        </section>
        <section class="module-capability-dont">
          <header><span>BOUNDARY</span><h4>模块不能做什么</h4></header>
          ${bulletList(exclusions, "尚未声明职责边界。")}
        </section>
      </div>
      <section class="module-verification">
        <div class="module-subhead"><span>PROOF</span><h4>如何确认它工作正常</h4></div>
        <div class="module-verification-grid">${verificationCards || '<p class="module-empty-copy">尚未声明验证方法。</p>'}</div>
      </section>
    </article>

    <aside class="module-technical-card">
      <div class="module-subhead"><span>CONTRACT</span><h4>接口与装配</h4></div>
      <div class="module-interface">
        <span>INTERFACE</span>
        <code>${escapeHtml(module.interface?.id || "—")} · v${escapeHtml(module.interface?.version || "—")}</code>
      </div>
      <div class="module-contracts">
        <div class="module-contract-group"><small>INPUT</small>${contractEntries(module.inputs)}</div>
        <div class="module-contract-group"><small>OUTPUT</small>${contractEntries(module.outputs)}</div>
      </div>
      <div class="module-relations">
        <small>ARCHITECTURE RELATIONS · ${relations.length}</small>
        ${relationRows ? `<ul>${relationRows}</ul>` : "<p>无架构关系，作为独立模块显示。</p>"}
      </div>
      <div class="module-dependencies">
        <small>EXACT DEPENDENCIES · ${(module.dependencies || []).length}</small>
        ${dependencyRows ? `<ul>${dependencyRows}</ul>` : "<p>无内部依赖，可独立装载。</p>"}
      </div>
      ${(module.conflicts || []).map(conflict => `<div class="module-conflict"><b>${escapeHtml(conflict.type)}</b><span>${escapeHtml(conflict.message)}</span></div>`).join("")}
      <footer class="module-agent-contract">
        <div><span>AGENT CONTRACT</span><b>schema v${escapeHtml(agentContract.schema_version || "—")}</b></div>
        <p>智能体应读取结构化的 <code>can</code>、<code>cannot</code>、<code>verify</code> 和 <code>dependencies</code> 字段；依赖冲突时执行策略固定为 <code>${escapeHtml(agentContract.conflict_policy || "block_execution")}</code>。</p>
      </footer>
    </aside>
  `;
  if (selectionChanged) detail.scrollTop = 0;
  state.renderedModuleId = module.module_id;
}
function moduleTestSelection(data) {
  const faults = Array.isArray(data?.faults) ? data.faults : [];
  return faults.filter(fault => state.selectedModuleTestFaultIds.has(String(fault.id)));
}

function renderModuleTests(data = {}) {
  const agentContract = data.agent_contract || {};
  const faults = Array.isArray(data.faults) ? data.faults : [];
  const suites = Array.isArray(data.suites) ? data.suites : [];
  const runs = Array.isArray(data.runs) ? data.runs : [];
  const modules = Array.isArray(data.modules) ? data.modules : [];
  const validFaultIds = new Set(faults.map(item => String(item.id)));
  [...state.selectedModuleTestFaultIds].forEach(id => {
    if (!validFaultIds.has(id)) state.selectedModuleTestFaultIds.delete(id);
  });
  const supported = modules.filter(module => module.regression_supported);
  const completedRuns = runs.filter(run => ["passed", "failed"].includes(run.status));
  const latest = completedRuns[0];
  $("#module-test-summary").innerHTML = [
    ["故障样本", fmt(faults.length), "生产故障库"],
    ["黄金样例", fmt(suites.reduce((total, suite) => total + Number(suite.case_count || 0), 0)), `${suites.length} 个测试集`],
    ["可隔离模块", `${supported.length} / ${modules.length}`, "真实回放适配器"],
    ["最近回归", latest ? `${Math.round(Number(latest.summary?.pass_rate || 0) * 100)}%` : "—", latest ? `#${shortId(latest.id)}` : "尚未运行"],
  ].map(([label, value, note]) => `<article><small>${escapeHtml(label)}</small><strong>${escapeHtml(value)}</strong><span>${escapeHtml(note)}</span></article>`).join("");

  const clearance = $("#module-test-clearance");
  clearance.classList.toggle("ready", supported.length > 0);
  clearance.innerHTML = `<i></i><span><small>ISOLATION GATE</small><strong>${supported.length ? `${supported.length} 个模块可安全回放` : "没有可用适配器"}</strong></span>`;

  const moduleIdsWithFaults = [...new Set(faults.map(fault => fault.module_id))];
  const filter = $("#module-test-filter");
  filter.innerHTML = `<option value="all">全部模块 · ${faults.length}</option>${moduleIdsWithFaults.map(moduleId => {
    const module = modules.find(item => item.module_id === moduleId);
    const count = faults.filter(item => item.module_id === moduleId).length;
    return `<option value="${escapeHtml(moduleId)}">${escapeHtml(module?.display_name || moduleId)} · ${count}</option>`;
  }).join("")}`;
  filter.value = moduleIdsWithFaults.includes(state.moduleTestFilter) ? state.moduleTestFilter : "all";
  state.moduleTestFilter = filter.value;

  const visibleFaults = faults.filter(fault => state.moduleTestFilter === "all" || fault.module_id === state.moduleTestFilter);
  const selected = moduleTestSelection(data);
  const selectedModules = [...new Set(selected.map(item => item.module_id))];
  $("#fault-selection-count").textContent = `${selected.length} SELECTED`;
  const createButton = $("#module-test-create-suite");
  createButton.disabled = !selected.length || selectedModules.length !== 1;
  createButton.title = selectedModules.length > 1 ? "一个黄金测试集只能绑定一个模块" : "冻结所选故障的输入和历史失败证据";

  const faultList = $("#module-test-faults");
  if (!visibleFaults.length) {
    faultList.className = "fault-filmstrip empty-state";
    faultList.textContent = "当前模块没有故障样本。";
  } else {
    faultList.className = "fault-filmstrip";
    faultList.innerHTML = visibleFaults.map((fault, index) => {
      const module = modules.find(item => item.module_id === fault.module_id);
      const checked = state.selectedModuleTestFaultIds.has(String(fault.id));
      return `<label class="fault-frame${checked ? " selected" : ""}">
        <input type="checkbox" data-module-test-fault="${escapeHtml(fault.id)}" ${checked ? "checked" : ""}>
        <span class="fault-frame-index">${String(index + 1).padStart(2, "0")}</span>
        <span class="fault-frame-copy"><small>${escapeHtml(module?.display_name || fault.module_id)} · ${escapeHtml(fault.failed_stage || "unknown")} · ${fault.fixture_ready ? "FIXTURE READY" : `MISSING ${escapeHtml((fault.fixture_missing || []).join(", "))}`}</small><strong>${escapeHtml(fault.candidate_title || fault.candidate_id)}</strong><em title="${escapeHtml(fault.error)}">${escapeHtml(fault.error)}</em></span>
        <span class="pill ${escapeHtml(fault.status)}">${escapeHtml(fault.status)}</span>
      </label>`;
    }).join("");
  }

  const activeModuleId = selectedModules.length === 1 ? selectedModules[0] : state.moduleTestFilter;
  const activeModule = modules.find(module => module.module_id === activeModuleId);
  const agentCommands = agentContract.cli || {};
  const machineEntrypoints = [
    agentCommands.inspect,
    agentCommands.create_suite,
    agentCommands.run_suite,
    agentCommands.show_run,
  ].filter(Boolean).join("\n");
  $("#module-test-adapter").innerHTML = activeModule ? `
    <div><span>MODULE</span><code>${escapeHtml(activeModule.module_id)}@${escapeHtml(activeModule.version)}</code></div>
    <p>${escapeHtml(activeModule.regression_mode)}</p>
    <small>${activeModule.regression_supported ? "隔离目录 · 不写生产候选 · 不触发发布" : "可以先构建样本；运行按钮会保持禁用，直到该模块接入回放适配器。"}</small>
    <div><span>AGENT SCHEMA</span><code>v${escapeHtml(agentContract.schema_version || "—")}</code></div>
    <pre>${escapeHtml(machineEntrypoints || "GET /module-tests")}</pre>
  ` : `<p>选择一个模块的故障样本，查看可供编码智能体调用的稳定测试入口。</p>`;

  $("#module-test-suite-count").textContent = String(suites.length);
  const suiteList = $("#module-test-suites");
  if (!suites.length) {
    suiteList.className = "module-test-suites empty-state";
    suiteList.textContent = "尚未构建黄金测试集。";
  } else {
    suiteList.className = "module-test-suites";
    suiteList.innerHTML = suites.map(suite => {
      const module = modules.find(item => item.module_id === suite.module_id);
      const versionDrift = module && module.version !== suite.module_version;
      return `<article class="golden-suite"><div><small>${escapeHtml(suite.module_id)}@${escapeHtml(suite.module_version)}${versionDrift ? ` → CURRENT ${escapeHtml(module.version)}` : ""}</small><strong>${escapeHtml(suite.name)}</strong><span>${fmt(suite.case_count)} 个黄金样例 · #${escapeHtml(shortId(suite.id))}</span><code>${escapeHtml(suite.agent_commands?.run || `transfer-hub module-test-run ${suite.id} --execute`)}</code></div><button class="button small" type="button" data-module-test-run="${escapeHtml(suite.id)}" ${module?.regression_supported ? "" : "disabled"}>运行模块回归</button></article>`;
    }).join("");
  }

  $("#module-test-run-count").textContent = String(runs.length);
  const runList = $("#module-test-runs");
  if (!runs.length) {
    runList.className = "module-test-runs empty-state";
    runList.textContent = "尚未运行模块回归。";
  } else {
    runList.className = "module-test-runs";
    runList.innerHTML = runs.slice(0, 12).map(run => `<article class="module-test-run"><i class="${escapeHtml(run.status)}"></i><div><small>${escapeHtml(run.module_id)}@${escapeHtml(run.module_version)}</small><strong>${escapeHtml(run.status)}</strong><span>${run.summary?.total ? `${fmt(run.summary.passed)} / ${fmt(run.summary.total)} 通过` : `Job #${escapeHtml(shortId(run.job_id))}`}</span><code>${escapeHtml(run.agent_commands?.show || `transfer-hub module-test-show ${run.id}`)}</code></div><time>${escapeHtml(fmtTime(run.finished_at || run.created_at))}</time></article>`).join("");
  }
}

async function createModuleTestSuite() {
  const selected = moduleTestSelection(state.moduleTests || {});
  const moduleIds = [...new Set(selected.map(item => item.module_id))];
  if (moduleIds.length !== 1) return toast("请选择同一个模块的故障样例", true);
  const name = $("#module-test-suite-name").value.trim();
  try {
    await request("/module-tests/suites", {
      method: "POST",
      body: JSON.stringify({ name, module_id: moduleIds[0], fault_ids: selected.map(item => item.id) }),
    });
    state.selectedModuleTestFaultIds.clear();
    $("#module-test-suite-name").value = "";
    toast("黄金测试集已冻结");
    await refresh();
  } catch (error) {
    toast(`构建测试集失败：${error.message}`, true);
  }
}

async function runModuleTestSuite(suiteId) {
  try {
    const result = await request(`/module-tests/suites/${encodeURIComponent(suiteId)}/runs`, { method: "POST" });
    toast(`模块回归已入队：#${shortId(result.id)}`);
    await refresh();
  } catch (error) {
    toast(`启动回归失败：${error.message}`, true);
  }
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
      body: JSON.stringify({}),
    });
    toast(result.already_active ? "持续产出循环已经在运行" : "持续产出循环已启动");
    await refresh();
  } catch (error) {
    toast(`流水线启动失败：${error.message}`, true);
  } finally {
    state.busy = false;
  }
}

async function toggleProductionPause() {
  const paused = Boolean(state.data?.production_control?.paused);
  await act(paused ? "/production/resume" : "/production/pause", null, paused ? "生产运作已继续" : "生产运作已暂停");
}

async function clearProductionPipeline() {
  if (!window.confirm("这会暂停调度并取消所有正在运行、排队和阻塞的生产任务。候选视频、成品文件和历史记录不会删除。确定清空吗？")) return;
  await act("/production/clear", null, "生产管线已清空并暂停");
}

$("#refresh-button").addEventListener("click", refresh);
$("#alert-retry").addEventListener("click", refresh);
$("#module-test-create-suite").addEventListener("click", createModuleTestSuite);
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
  const moduleOption = event.target.closest?.("[data-module-select]");
  if (moduleOption && ["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) {
    const options = $$('[data-module-select]');
    const current = options.indexOf(moduleOption);
    const nextIndex = event.key === "Home"
      ? 0
      : event.key === "End"
      ? options.length - 1
      : event.key === "ArrowDown"
      ? Math.min(options.length - 1, current + 1)
      : Math.max(0, current - 1);
    event.preventDefault();
    options[nextIndex]?.focus();
    options[nextIndex]?.click();
  }
});
document.addEventListener("input", event => {
  if (event.target.id !== "playback-search") return;
  state.playbackQuery = event.target.value;
  state.playbackPage = 1;
  renderPlaybackLedger(state.playback || state.data?.playback || {});
});
document.addEventListener("change", event => {
  if (event.target.id === "playback-sort") {
    state.playbackSort = event.target.value;
    state.playbackPage = 1;
    renderPlaybackLedger(state.playback || state.data?.playback || {});
  }
  if (event.target.id === "module-test-filter") {
    state.moduleTestFilter = event.target.value;
    renderModuleTests(state.moduleTests || {});
  }
  const faultId = event.target.dataset?.moduleTestFault;
  if (faultId) {
    if (event.target.checked) state.selectedModuleTestFaultIds.add(faultId);
    else state.selectedModuleTestFaultIds.delete(faultId);
    renderModuleTests(state.moduleTests || {});
  }
});
document.addEventListener("click", event => {
  const action = event.target.closest("[data-action]")?.dataset.action;
  if (action === "pipeline-start") startFullPipeline();
  if (action === "pipeline-pause") toggleProductionPause();
  if (action === "pipeline-clear") clearProductionPipeline();
  if (action === "playback-backfill") act("/playback/collection/backfill?limit=25", null, "已为历史投稿建立分批采集计划");
  if (action === "playback-analysis") runPlaybackAnalysis();
  if (action === "discover") act("/jobs/discover-followed");
  if (action === "dedupe") act("/jobs/dedupe");
  const moduleSelect = event.target.closest("[data-module-select]")?.dataset.moduleSelect;
  if (moduleSelect) {
    state.selectedModuleId = moduleSelect;
    renderModules(state.moduleReport || state.data?.modules || {});
  }
  const playbackMetric = event.target.closest("[data-playback-metric]")?.dataset.playbackMetric;
  if (playbackMetric) {
    state.playbackMetric = playbackMetric;
    renderPlayback(state.playback || state.data?.playback || {});
  }
  const playbackFilter = event.target.closest("[data-playback-filter]")?.dataset.playbackFilter;
  if (playbackFilter) {
    state.playbackFilter = playbackFilter;
    state.playbackPage = 1;
    renderPlaybackLedger(state.playback || state.data?.playback || {});
  }
  const playbackPage = event.target.closest("[data-playback-page]")?.dataset.playbackPage;
  if (playbackPage) {
    state.playbackPage += playbackPage === "next" ? 1 : -1;
    renderPlaybackLedger(state.playback || state.data?.playback || {});
    $("#playback-video-list")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }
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
  const moduleTestSuite = event.target.closest("[data-module-test-run]")?.dataset.moduleTestRun;
  if (moduleTestSuite) runModuleTestSuite(moduleTestSuite);
  const pipelineStage = event.target.closest("[data-pipeline-stage]")?.dataset.pipelineStage;
  if (pipelineStage) {
    state.pipelineStageFilter = pipelineStage;
    state.pipelineDetailKey = null;
    state.pipelineDetail = null;
    renderPipeline(state.data?.pipeline);
  }
  const pipelineCandidate = event.target.closest("[data-pipeline-candidate]")?.dataset.pipelineCandidate;
  if (pipelineCandidate) {
    state.pipelineCandidateId = pipelineCandidate;
    const project = pipelineQueueData(state.data?.pipeline).find(item => item.candidate_id === pipelineCandidate);
    state.pipelineStageFilter = project?.current_stage || "acquire";
    state.pipelineDetailKey = null;
    state.pipelineDetail = null;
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
  const queue = pipelineQueueData(state.data?.pipeline);
  const project = queue.find(item => item.candidate_id === state.pipelineCandidateId) || null;
  const scoped = stages.map(stage => {
    const row = project ? pipelineStageForCandidate(stage, project.candidate_id) : stage;
    return { ...row, project: row.project || project };
  });
  const stageByKey = Object.fromEntries(scoped.map(stage => [stage.key, stage]));
  window.requestAnimationFrame(() => renderPipelineEdges(stageByKey));
});
activatePageFromLocation();
refresh();
setInterval(refresh, 5000);
