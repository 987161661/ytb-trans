import { Agent } from "@earendil-works/pi-agent-core";
import { createModels } from "@earendil-works/pi-ai";
import { minimaxProvider } from "@earendil-works/pi-ai/providers/minimax";
import { minimaxCnProvider } from "@earendil-works/pi-ai/providers/minimax-cn";
import { Type } from "typebox";
import { installCurlFetch } from "./curl-fetch.mjs";

if (process.env.TRANSFER_HUB_USE_CURL_FETCH === "1") installCurlFetch();

const PROTOCOL = "pi-minimax-feedback-analyst-v3";
const BRIEF_PROTOCOL = "bilibili-distribution-screen-v2";
const MAX_TOOL_CALLS = 8;
const MAX_TURNS = 3;
const ALLOWED_TOOLS = new Set([
  "inspect_case",
  "compare_cases",
  "inspect_segment",
  "submit_analysis",
]);
const AREAS = [
  "cold_start",
  "continuation",
  "breakout",
  "exposure",
  "negative",
  "creator",
  "title",
  "cover",
  "selection",
  "data_quality",
];
const LEVERS = [
  "selection_weight",
  "creator_weight",
  "topic_weight",
  "title_guidance",
  "cover_guidance",
];

function cleanText(value, limit = 1600) {
  return String(value ?? "").replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim().slice(0, limit);
}

function textResult(value, details = {}) {
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return { content: [{ type: "text", text: text.slice(0, 24000) }], details };
}

function assertInput(input) {
  if (!input || typeof input !== "object") throw new Error("input must be an object");
  if (input.protocol !== PROTOCOL) throw new Error("protocol mismatch");
  if (input.analysis_mode !== "proposal_only") throw new Error("analysis must be proposal-only");
  if (!Array.isArray(input.cases) || input.cases.length < 1 || input.cases.length > 100) {
    throw new Error("feedback analysis requires 1-100 cases");
  }
  if (input.analysis_brief?.protocol !== BRIEF_PROTOCOL) {
    throw new Error("deterministic distribution brief is required");
  }
  const refs = input.cases.map((item) => String(item?.evidence_ref ?? ""));
  if (refs.some((value) => !value) || new Set(refs).size !== refs.length) {
    throw new Error("case evidence refs must be present and unique");
  }
  return refs;
}

function normalizeSubmission(value) {
  return {
    protocol: PROTOCOL,
    advisory_only: value.advisory_only === true,
    automatic_apply: false,
    strategy_change_requested: value.strategy_change_requested === true,
    summary: cleanText(value.summary, 3000),
    confidence: Math.max(0, Math.min(1, Number(value.confidence) || 0)),
    sample_assessment: {
      maturity: cleanText(value.sample_assessment?.maturity, 80),
      limitations: (value.sample_assessment?.limitations ?? []).map((item) => cleanText(item, 500)).slice(0, 10),
    },
    findings: (value.findings ?? []).map((item) => ({
      area: String(item.area ?? ""),
      signal: cleanText(item.signal, 1200),
      direction: String(item.direction ?? "insufficient"),
      confidence: Math.max(0, Math.min(1, Number(item.confidence) || 0)),
      evidence_refs: (item.evidence_refs ?? []).map((ref) => cleanText(ref, 240)).slice(0, 20),
    })),
    recommendations: (value.recommendations ?? []).map((item) => ({
      lever: String(item.lever ?? ""),
      target: cleanText(item.target, 200),
      delta: Number(item.delta) || 0,
      guidance: cleanText(item.guidance, 400),
      action: cleanText(item.action, 1200),
      reason: cleanText(item.reason, 1600),
      expected_effect: cleanText(item.expected_effect, 800),
      confidence: Math.max(0, Math.min(1, Number(item.confidence) || 0)),
      evidence_refs: (item.evidence_refs ?? []).map((ref) => cleanText(ref, 240)).slice(0, 20),
      requires_experiment: Boolean(item.requires_experiment),
    })),
    abstentions: (value.abstentions ?? []).map((item) => cleanText(item, 500)).slice(0, 10),
  };
}

function createTools(input, state) {
  const cases = new Map(input.cases.map((item) => [String(item.evidence_ref), item]));
  const segments = new Map((input.segments ?? []).map((item) => [String(item.evidence_ref), item]));
  const caseRef = Type.String({ minLength: 6, maxLength: 240 });
  const evidenceRefs = Type.Array(Type.String({ minLength: 4, maxLength: 240 }), {
    minItems: 1,
    maxItems: 20,
  });
  return [
    {
      name: "inspect_case",
      label: "Inspect one distribution case",
      description: "Inspect one frozen case containing stage outcomes, title identity, cover receipt, creator and topic. Full video content is deliberately excluded because the source content is immutable.",
      parameters: Type.Object({ evidence_ref: caseRef }),
      execute: async (_callId, params) => {
        const item = cases.get(params.evidence_ref);
        if (!item) throw new Error("publication case not found");
        return textResult(item, { evidence_ref: params.evidence_ref });
      },
    },
    {
      name: "compare_cases",
      label: "Compare distribution cases",
      description: "Compare 2-8 cases across the same Bilibili distribution stages. Never compare raw views from different observation stages as if they were equivalent.",
      parameters: Type.Object({ evidence_refs: Type.Array(caseRef, { minItems: 2, maxItems: 8 }) }),
      execute: async (_callId, params) => {
        const rows = params.evidence_refs.map((ref) => {
          const item = cases.get(ref);
          if (!item) throw new Error(`publication case not found: ${ref}`);
          return item;
        });
        return textResult(rows, { evidence_refs: params.evidence_refs });
      },
    },
    {
      name: "inspect_segment",
      label: "Inspect a creator, topic or selection segment",
      description: "Inspect a deterministic aggregate. Segments are correlation evidence and cannot establish causality by themselves.",
      parameters: Type.Object({ evidence_ref: caseRef }),
      execute: async (_callId, params) => {
        const item = segments.get(params.evidence_ref);
        if (!item) throw new Error("segment not found");
        return textResult(item, { evidence_ref: params.evidence_ref });
      },
    },
    {
      name: "submit_analysis",
      label: "Submit analysis and bounded challenger proposals",
      description: "Submit findings and optional challenger proposals. Proposals require operator review and can never change publishing time or density.",
      executionMode: "sequential",
      parameters: Type.Object({
        advisory_only: Type.Literal(true),
        automatic_apply: Type.Literal(false),
        strategy_change_requested: Type.Boolean(),
        summary: Type.String({ minLength: 20, maxLength: 3000 }),
        confidence: Type.Number({ minimum: 0, maximum: 1 }),
        sample_assessment: Type.Object({
          maturity: Type.Union([
            Type.Literal("insufficient"),
            Type.Literal("preliminary"),
            Type.Literal("usable"),
          ]),
          limitations: Type.Array(Type.String({ minLength: 1, maxLength: 500 }), { maxItems: 10 }),
        }),
        findings: Type.Array(Type.Object({
          area: Type.Union(AREAS.map((value) => Type.Literal(value))),
          signal: Type.String({ minLength: 8, maxLength: 1200 }),
          direction: Type.Union([
            Type.Literal("positive"),
            Type.Literal("negative"),
            Type.Literal("mixed"),
            Type.Literal("insufficient"),
          ]),
          confidence: Type.Number({ minimum: 0, maximum: 1 }),
          evidence_refs: evidenceRefs,
        }), { minItems: 1, maxItems: 16 }),
        recommendations: Type.Array(Type.Object({
          lever: Type.Union(LEVERS.map((value) => Type.Literal(value))),
          target: Type.Optional(Type.String({ maxLength: 200 })),
          delta: Type.Optional(Type.Number({ minimum: -0.1, maximum: 0.1 })),
          guidance: Type.Optional(Type.String({ maxLength: 400 })),
          action: Type.String({ minLength: 8, maxLength: 1200 }),
          reason: Type.String({ minLength: 8, maxLength: 1600 }),
          expected_effect: Type.String({ minLength: 4, maxLength: 800 }),
          confidence: Type.Number({ minimum: 0, maximum: 1 }),
          evidence_refs: evidenceRefs,
          requires_experiment: Type.Literal(true),
        }), { maxItems: 10 }),
        abstentions: Type.Array(Type.String({ minLength: 1, maxLength: 500 }), { maxItems: 10 }),
      }),
      execute: async (_callId, params) => {
        state.analysis = normalizeSubmission(params);
        return { ...textResult("Analysis proposal accepted."), terminate: true };
      },
    },
  ];
}

function systemPrompt() {
  return `你是批量 YouTube→B站本地化项目内部的分发反馈分析智能体。你的任务不是分析或改变视频正文，而是根据已经冻结的数据，提出“选什么视频、给哪些来源博主更高权重、各选题占比如何调整、标题和封面提示词应学习什么”的可验证 challenger 提案。

必须遵守：
- 视频正文、叙事、字幕、配音和渲染不可调整，不要花 token 分析内容质量。
- 视频制作完成即可发布；发布时间、发布密度和投稿间隔不是可调杠杆。
- 中文标题必须根据视频实际内容判断，不得使用标题长度、疑问句、数字、标点等代理特征。
- 按B站分发阶段分析：0-3h冷启动；3-7h持续增长；7h后二次爆量。
- 冷启动主要影响 selection、title、cover；曝光与后续增长主要影响 selection、topic、creator。
- 曝光基础指数严格使用输入中的公式结果。封面点击和转粉是特殊项，不能擅自合并成未经定义的新公式。
- 粉丝正向权重低、负向跳出风险高；游客正向价值高。必须分别查看粉丝/游客指标。
- 点踩数据不可用时，负面指数是不完整的，不得把缺失当作0。
- 相关性不是因果。样本不足时应明确 abstain，不得为了输出建议而制造结论。
- recommendations 只是最多20%范围的 challenger 提案；automatic_apply 必须为 false，所有建议 requires_experiment=true。
- selection_weight 的 target 必须是已有评分分量；creator_weight 的 target 是 creator_id 或准确博主名；topic_weight 的 target 是准确主题名。
- 每个 finding 和 recommendation 必须引用真实 evidence_ref。
- 最后必须单独调用 submit_analysis。`;
}

async function run(input) {
  assertInput(input);
  const state = { analysis: null, toolCalls: 0, turns: 0, finalizationOnly: false, auditEvents: [] };
  const models = createModels();
  const provider = input.region === "cn" ? minimaxCnProvider() : minimaxProvider();
  models.setProvider(provider);
  const model = models.getModel(provider.id, input.model || "MiniMax-M3") ?? models.getModels(provider.id)[0];
  if (!model) throw new Error(`No MiniMax model is available for provider ${provider.id}`);
  const tools = createTools(input, state);
  const agent = new Agent({
    initialState: { systemPrompt: systemPrompt(), model, thinkingLevel: "medium", messages: [], tools },
    streamFn: models.streamSimple.bind(models),
    toolExecution: "parallel",
    beforeToolCall: async ({ assistantMessage, toolCall, args }) => {
      state.toolCalls += 1;
      const sameTurnCalls = assistantMessage.content.filter((item) => item.type === "toolCall");
      if (!ALLOWED_TOOLS.has(toolCall.name)) return { block: true, reason: "Tool is not allowed." };
      if (state.finalizationOnly && toolCall.name !== "submit_analysis") return { block: true, reason: "Only submit_analysis is allowed." };
      if (state.toolCalls > MAX_TOOL_CALLS) return { block: true, reason: "Tool-call budget exceeded." };
      if (toolCall.name === "submit_analysis" && sameTurnCalls.length !== 1) return { block: true, reason: "submit_analysis must be the only final tool call." };
      state.auditEvents.push({ event: "tool_start", tool: toolCall.name, arguments: args, at: new Date().toISOString() });
      return undefined;
    },
    afterToolCall: async ({ toolCall, result, isError }) => {
      state.auditEvents.push({ event: "tool_end", tool: toolCall.name, is_error: isError, details: result.details ?? {}, at: new Date().toISOString() });
    },
    shouldStopAfterTurn: async () => {
      state.turns += 1;
      return state.turns >= (state.finalizationOnly ? 1 : MAX_TURNS);
    },
  });
  agent.subscribe((event) => {
    if (["agent_start", "agent_end", "turn_start", "turn_end"].includes(event.type)) {
      state.auditEvents.push({ event: event.type, at: new Date().toISOString() });
    }
  });

  await agent.prompt(
    `本地确定性阶段分析：${JSON.stringify(input.analysis_brief)}\n` +
    "先检查数据成熟度，再核查最多4个最有信息量的案例或分组。证据不足时不要提交调权建议。最后单独调用 submit_analysis。",
  );
  if (!state.analysis && !agent.state.errorMessage) {
    state.finalizationOnly = true;
    state.turns = 0;
    state.auditEvents.push({ event: "contract_repair_started", reason: "missing_submit_analysis", at: new Date().toISOString() });
    await agent.prompt("停止调查。请根据已有证据单独调用 submit_analysis；automatic_apply=false。证据不足时提交空 recommendations。 ");
  }
  if (!state.analysis) {
    throw new Error(agent.state.errorMessage ? `Pi agent ended without analysis: ${agent.state.errorMessage}` : "Pi agent ended without submit_analysis");
  }
  const finalMessage = [...agent.state.messages].reverse().find((message) => message.role === "assistant");
  return {
    ...state.analysis,
    model: `${provider.id}/${model.id}`,
    audit_events: state.auditEvents,
    usage: finalMessage?.usage ?? {},
  };
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

if (process.argv.includes("--self-test")) {
  assertInput({
    protocol: PROTOCOL,
    analysis_mode: "proposal_only",
    analysis_brief: { protocol: BRIEF_PROTOCOL },
    cases: [{ evidence_ref: "case:test" }],
  });
  const normalized = normalizeSubmission({
    advisory_only: true,
    automatic_apply: false,
    strategy_change_requested: false,
    summary: "This is a sufficiently long distribution self-test summary.",
    confidence: 0.5,
    sample_assessment: { maturity: "insufficient", limitations: ["fixture"] },
    findings: [{ area: "data_quality", signal: "fixture evidence is intentionally limited", direction: "insufficient", confidence: 0.5, evidence_refs: ["case:test"] }],
    recommendations: [],
    abstentions: ["fixture"],
  });
  process.stdout.write(JSON.stringify({ ok: true, protocol: normalized.protocol }));
} else {
  try {
    const input = JSON.parse(await readStdin());
    process.stdout.write(JSON.stringify(await run(input)));
  } catch (error) {
    process.stderr.write(`${error?.stack ?? error}\n`);
    process.exitCode = 1;
  }
}
