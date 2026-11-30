const LABELS = {
  down: { cn: "下跌", className: "down" },
  neutral: { cn: "中性", className: "neutral" },
  up: { cn: "上涨", className: "up" },
};

const MAX_VISIBLE_SAMPLES = 900;

let state = {
  index: [],
  cache: new Map(),
  selectedId: "",
  selectedReport: null,
  filter: "all",
  query: "",
  cascadeDate: "",
  cascadeDirection: "",
  cascadeStock: "",
  loading: false,
  error: "",
};

const el = (id) => document.getElementById(id);

function esc(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function fmt(value, digits = 4) {
  const num = Number(value);
  return Number.isFinite(num) ? num.toFixed(digits) : "--";
}

function labelCn(label) {
  return (LABELS[label] || LABELS.neutral).cn;
}

function labelClass(label) {
  return (LABELS[label] || LABELS.neutral).className;
}

function reportIdFromPayload(report, index) {
  const q = report?.structured_evidence?.query || {};
  return `${q.stock_id || "sample"}_${q.trade_date || index}`.replaceAll(".", "_");
}

function indexFromFullReport(report, index) {
  const evidence = report.structured_evidence || {};
  const q = evidence.query || {};
  const p = evidence.prediction || {};
  const judge = report.agents?.judge_agent || {};
  const text = evidence.text_evidence || {};
  const memory = evidence.memory || {};
  const id = report.id || reportIdFromPayload(report, index);
  return {
    id,
    report_inline: report,
    stock_id: q.stock_id || "",
    stock_name: q.stock_name || "",
    trade_date: q.trade_date || "",
    industry_group: q.industry_group || "",
    has_text: Boolean(q.has_text),
    label: p.label || "",
    confidence: p.confidence,
    margin: p.margin,
    entropy: p.entropy,
    review_priority: judge.human_review_priority || "",
    reliability_score: judge.reliability_score,
    llm_source: report.agents?.source || report.llm?.model || "",
    text_used: Boolean(text.used),
    text_gate_passed: Boolean(text.gate_passed),
    memory_case_count: Array.isArray(memory.cases) ? memory.cases.length : 0,
  };
}

async function fetchIndexFallback() {
  const candidates = [
    "./data/reports-index.js?v=20260514-full7291",
    "./data/reports-index.js",
  ];
  for (const url of candidates) {
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) continue;
      const text = await response.text();
      const match = text.match(/window\.MAE_AGENT_REPORT_INDEX\s*=\s*(\[[\s\S]*?\]);\s*window\.MAE_AGENT_SUMMARY\s*=\s*({[\s\S]*?});/);
      if (!match) continue;
      window.MAE_AGENT_REPORT_INDEX = JSON.parse(match[1]);
      window.MAE_AGENT_SUMMARY = JSON.parse(match[2]);
      return true;
    } catch (error) {
      console.warn("fallback index load failed", url, error);
    }
  }
  return false;
}

async function initIndex() {
  if (Array.isArray(window.MAE_AGENT_REPORT_INDEX)) {
    state.index = window.MAE_AGENT_REPORT_INDEX;
    return;
  }
  if (Array.isArray(window.MAE_AGENT_REPORTS)) {
    state.index = window.MAE_AGENT_REPORTS.map(indexFromFullReport);
    return;
  }
  const loaded = await fetchIndexFallback();
  if (loaded && Array.isArray(window.MAE_AGENT_REPORT_INDEX)) {
    state.index = window.MAE_AGENT_REPORT_INDEX;
  }
}

function computeSummary() {
  const provided = window.MAE_AGENT_SUMMARY || {};
  if (provided.count !== undefined) return provided;
  const labels = {};
  const priorities = {};
  const stocks = new Set();
  const dates = [];
  let textCount = 0;
  let llmReadableCount = 0;
  state.index.forEach((item) => {
    labels[item.label || "unknown"] = (labels[item.label || "unknown"] || 0) + 1;
    priorities[item.review_priority || "unknown"] = (priorities[item.review_priority || "unknown"] || 0) + 1;
    if (item.stock_id) stocks.add(item.stock_id);
    if (item.trade_date) dates.push(item.trade_date);
    if (item.has_text) textCount += 1;
    if (item.llm_readable_ok) llmReadableCount += 1;
  });
  return {
    count: state.index.length,
    stock_count: stocks.size,
    date_min: dates.length ? dates.sort()[0] : "",
    date_max: dates.length ? dates.sort()[dates.length - 1] : "",
    label_distribution: labels,
    review_priority_distribution: priorities,
    text_sample_count: textCount,
    llm_readable_count: llmReadableCount,
  };
}

function availableDates() {
  return Array.from(new Set(state.index.map((item) => item.trade_date).filter(Boolean))).sort();
}

function directionCountsForDate(date) {
  const counts = { down: 0, neutral: 0, up: 0 };
  state.index.forEach((item) => {
    if (date && item.trade_date !== date) return;
    if (counts[item.label] !== undefined) counts[item.label] += 1;
  });
  return counts;
}

function stockOptionsForCascade() {
  if (!state.cascadeDate || !state.cascadeDirection) return [];
  return state.index
    .filter((item) => item.trade_date === state.cascadeDate && item.label === state.cascadeDirection)
    .sort((a, b) => (a.stock_id || "").localeCompare(b.stock_id || ""))
    .map((item) => ({
      id: item.id,
      value: item.stock_id,
      label: `${item.stock_id} · ${item.stock_name || item.stock_id}`,
    }));
}

function setActiveDirectionButton(value) {
  document.querySelectorAll(".seg").forEach((node) => {
    node.classList.toggle("active", (node.dataset.filter || "all") === value);
  });
}

function renderCascadeSelector() {
  const dates = availableDates();
  const dateInput = el("dateSelect");
  const directionSelect = el("directionSelect");
  const stockSelect = el("stockSelect");
  const hint = el("selectorHint");
  if (!dateInput || !directionSelect || !stockSelect || !hint) return;

  if (dates.length) {
    dateInput.min = dates[0];
    dateInput.max = dates[dates.length - 1];
  }
  if (dateInput.value !== state.cascadeDate) {
    dateInput.value = state.cascadeDate;
  }

  if (!state.cascadeDate) {
    directionSelect.disabled = true;
    directionSelect.innerHTML = `<option value="">请先选择日期</option>`;
    stockSelect.disabled = true;
    stockSelect.innerHTML = `<option value="">请先选择方向</option>`;
    hint.textContent = dates.length ? `可选日期范围：${dates[0]} 至 ${dates[dates.length - 1]}。` : "暂无可选日期。";
    return;
  }

  const counts = directionCountsForDate(state.cascadeDate);
  const dateHasReports = Object.values(counts).some((count) => count > 0);
  if (!dateHasReports) {
    directionSelect.disabled = true;
    directionSelect.innerHTML = `<option value="">该日暂无报告</option>`;
    stockSelect.disabled = true;
    stockSelect.innerHTML = `<option value="">无可选股票</option>`;
    hint.textContent = "该日期不在当前报告库中，请选择 2025-09-11 至 2025-12-30 内有报告的交易日。";
    return;
  }

  directionSelect.disabled = false;
  directionSelect.innerHTML =
    `<option value="">请选择方向</option>` +
    ["down", "neutral", "up"]
      .filter((label) => counts[label] > 0)
      .map((label) => `<option value="${label}">${labelCn(label)}（${counts[label]}）</option>`)
      .join("");
  directionSelect.value = state.cascadeDirection;

  const stocks = stockOptionsForCascade();
  if (!state.cascadeDirection) {
    stockSelect.disabled = true;
    stockSelect.innerHTML = `<option value="">请先选择方向</option>`;
    hint.textContent = `${state.cascadeDate} 共有 ${counts.down + counts.neutral + counts.up} 份报告，请继续选择方向。`;
    return;
  }

  stockSelect.disabled = stocks.length === 0;
  stockSelect.innerHTML =
    `<option value="">请选择股票</option>` +
    stocks.map((item) => `<option value="${esc(item.value)}" data-id="${esc(item.id)}">${esc(item.label)}</option>`).join("");
  stockSelect.value = state.cascadeStock;
  hint.textContent = `${state.cascadeDate} · ${labelCn(state.cascadeDirection)} 方向下共有 ${stocks.length} 支股票。`;
}

function filteredReports() {
  const text = state.query.trim().toLowerCase();
  const activeDirection = state.cascadeDirection || state.filter;
  return state.index.filter((item) => {
    if (state.cascadeDate && item.trade_date !== state.cascadeDate) return false;
    if (activeDirection !== "all" && activeDirection && item.label !== activeDirection) return false;
    if (state.cascadeStock && item.stock_id !== state.cascadeStock) return false;
    if (!text) return true;
    return [item.stock_id, item.stock_name, item.trade_date, item.industry_group, item.label, labelCn(item.label)]
      .join(" ")
      .toLowerCase()
      .includes(text);
  });
}

function getSelectedEntry() {
  return state.index.find((item) => item.id === state.selectedId) || state.index[0];
}

async function loadReport(entry) {
  if (!entry) return null;
  if (entry.report_inline) return entry.report_inline;
  if (state.cache.has(entry.id)) return state.cache.get(entry.id);
  if (!entry.report_url) throw new Error("报告索引缺少 report_url");
  const response = await fetch(entry.report_url);
  if (!response.ok) throw new Error(`无法读取报告 ${entry.report_url}: HTTP ${response.status}`);
  const report = await response.json();
  report.id = report.id || entry.id;
  state.cache.set(entry.id, report);
  return report;
}

async function setSelected(id) {
  state.selectedId = id;
  state.loading = true;
  state.error = "";
  state.selectedReport = null;
  render();
  try {
    const report = await loadReport(getSelectedEntry());
    if (state.selectedId === id) {
      state.selectedReport = report;
      state.loading = false;
      render();
    }
  } catch (error) {
    state.loading = false;
    state.error = error.message || String(error);
    render();
  }
}

function renderSummary() {
  const summary = computeSummary();
  const priorities = summary.review_priority_distribution || {};
  const labels = summary.label_distribution || {};
  const cells = [
    ["报告数量", summary.count || state.index.length],
    ["股票数量", summary.stock_count || "--"],
    ["日期范围", summary.date_min && summary.date_max ? `${summary.date_min} 至 ${summary.date_max}` : "--"],
    ["有公告样本", summary.text_sample_count || 0],
    ["LLM解释", summary.llm_readable_count || 0],
    ["高复核", priorities.high || 0],
    ["方向分布", `跌${labels.down || 0} 中${labels.neutral || 0} 涨${labels.up || 0}`],
  ];
  el("summaryStrip").innerHTML = cells
    .map(([label, value]) => `<div class="summary-cell"><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`)
    .join("");
}

function renderSampleList() {
  const reports = filteredReports();
  if (!reports.length) {
    el("sampleList").innerHTML = `<div class="sample-item"><div class="sample-title">没有匹配样本</div></div>`;
    return;
  }
  if (!reports.some((item) => item.id === state.selectedId)) {
    queueMicrotask(() => setSelected(reports[0].id));
  }
  const visible = reports.slice(0, MAX_VISIBLE_SAMPLES);
  const notice =
    reports.length > MAX_VISIBLE_SAMPLES
      ? `<div class="sample-note">当前匹配 ${reports.length} 条，先显示前 ${MAX_VISIBLE_SAMPLES} 条；可用股票代码或日期继续搜索。</div>`
      : "";
  el("sampleList").innerHTML =
    notice +
    visible
      .map((item) => {
        const priority = item.review_priority || "unknown";
        return `
          <button class="sample-item ${item.id === state.selectedId ? "active" : ""}" data-id="${esc(item.id)}">
            <div class="sample-head">
              <span class="sample-title">${esc(item.stock_name || item.stock_id)}</span>
              <span class="tag ${labelClass(item.label)}">${labelCn(item.label)}</span>
            </div>
            <div class="sample-meta">${esc(item.stock_id)} · ${esc(item.trade_date)} · 复核 ${esc(priority)} · 记忆 ${esc(item.memory_case_count || 0)}</div>
          </button>
        `;
      })
      .join("");
  document.querySelectorAll(".sample-item[data-id]").forEach((node) => {
    node.addEventListener("click", () => setSelected(node.dataset.id));
  });
}

function renderLoadingState() {
  const title = state.loading ? "正在加载报告" : "报告加载失败";
  const text = state.loading ? "正在按需读取该样本的 MAE-Agent 证据链 JSON。" : state.error;
  el("pageTitle").textContent = title;
  el("sampleMeta").textContent = "";
  el("llmSource").textContent = "loading";
  el("decisionBadge").className = "decision-badge neutral";
  el("decisionBadge").textContent = "--";
  el("confidenceValue").textContent = "--";
  el("marginValue").textContent = "--";
  el("entropyValue").textContent = "--";
  el("reviewPriority").textContent = "--";
  el("judgeText").textContent = text;
  el("reliabilityValue").textContent = "--";
  el("reliabilityBar").style.width = "0%";
  el("probBars").innerHTML = "";
  el("investorVerdict").textContent = "";
  el("investorSummary").textContent = "";
  el("investorReasons").innerHTML = "";
  el("investorRisks").innerHTML = "";
  el("modelPath").innerHTML = "";
  el("supportList").innerHTML = "";
  el("opposeList").innerHTML = "";
  el("memoryMeta").textContent = "";
  el("memoryList").innerHTML = "";
  el("counterfactualList").innerHTML = "";
  el("textEvidence").innerHTML = "";
  el("contextEvidence").innerHTML = "";
}

function renderPrediction(report) {
  const q = report.structured_evidence.query;
  const p = report.structured_evidence.prediction;
  const judge = report.agents.judge_agent || {};
  el("pageTitle").textContent = `${q.stock_name || q.stock_id} ${q.trade_date} 证据链报告`;
  el("sampleMeta").textContent = `${q.stock_id} · ${q.industry_group || "未标注行业"}`;
  el("llmSource").textContent = report.agents.source || report.llm?.model || "rule-based";
  el("decisionBadge").className = `decision-badge ${labelClass(p.label)}`;
  el("decisionBadge").textContent = labelCn(p.label);
  el("confidenceValue").textContent = fmt(p.confidence);
  el("marginValue").textContent = fmt(p.margin);
  el("entropyValue").textContent = fmt(p.entropy);
  el("reviewPriority").innerHTML = `<span class="tag ${esc(judge.human_review_priority || "unknown")}">${esc(judge.human_review_priority || "--")}</span>`;
  el("judgeText").textContent = judge.final_explanation || "";
  const reliability = Number(judge.reliability_score || 0);
  el("reliabilityValue").textContent = fmt(reliability, 2);
  el("reliabilityBar").style.width = `${Math.max(0, Math.min(100, reliability * 100))}%`;

  const probs = p.probabilities || {};
  el("probBars").innerHTML = ["down", "neutral", "up"]
    .map((label) => {
      const value = Number(probs[label] || 0);
      return `
        <div class="prob-row">
          <strong>${labelCn(label)}</strong>
          <div class="bar-track"><div class="bar-fill ${labelClass(label)}" style="width:${Math.max(0, Math.min(100, value * 100))}%"></div></div>
          <span>${fmt(value)}</span>
        </div>
      `;
    })
    .join("");
}

function cleanEvidenceText(text) {
  return String(text || "")
    .replace(/\s*\(z=[^)]+\)/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function shortEvidence(text) {
  const cleaned = cleanEvidenceText(text);
  if (!cleaned) return "";
  const parts = cleaned.split(":");
  return parts.length > 1 ? parts.slice(1).join(":").trim() : cleaned;
}

function confidencePhrase(confidence, margin, entropy) {
  if (confidence >= 0.65 && margin >= 0.25) return "信号相对清晰";
  if (confidence >= 0.5 && margin >= 0.15) return "信号有一定倾向，但不是强结论";
  if (entropy >= 0.9 || margin < 0.12) return "三类概率比较接近，结论需要谨慎看待";
  return "信号强度中等";
}

function directionTone(label) {
  if (label === "up") {
    return {
      title: "短线偏积极",
      plain: "模型认为第二个交易日更可能偏上涨，但仍应结合成交量、公告和市场环境复核。",
      watch: "如果后续量能没有继续配合，或者公告没有实质利好，上涨判断的可靠性会下降。",
    };
  }
  if (label === "down") {
    return {
      title: "短线偏谨慎",
      plain: "模型认为第二个交易日更可能承压，适合把它理解成风险提示，而不是确定性下跌判断。",
      watch: "如果价格快速收复均线、成交明显改善，或者公告出现实质利好，下跌判断可能被削弱。",
    };
  }
  return {
    title: "短线偏震荡观望",
    plain: "模型没有给出强烈的上涨或下跌倾向，更像是认为当前信息不足以支持明确方向。",
    watch: "如果后续出现放量突破、明显回撤或重大公告，原来的中性判断可能很快失效。",
  };
}

function renderInvestorBrief(report) {
  const evidence = report.structured_evidence || {};
  const q = evidence.query || {};
  const p = evidence.prediction || {};
  const price = evidence.price_evidence || {};
  const text = evidence.text_evidence || {};
  const industry = evidence.industry_evidence || {};
  const trace = evidence.model_trace || {};
  const probs = p.probabilities || {};
  const llmReadable = report.llm_readable_report || {};
  if (llmReadable.status === "ok") {
    el("investorVerdict").innerHTML = `
      <span class="tag ${labelClass(p.label)}">${labelCn(p.label)}</span>
      <strong>${esc(q.stock_name || q.stock_id)}：${esc(llmReadable.headline || "自然语言解释")}</strong>
      <span>DeepSeek 生成 · 投资者可读版</span>
    `;
    el("investorSummary").textContent = llmReadable.plain_summary || "";
    const reasons = Array.isArray(llmReadable.key_reasons) ? llmReadable.key_reasons : [];
    const risks = [
      ...(Array.isArray(llmReadable.risk_notes) ? llmReadable.risk_notes : []),
      ...(Array.isArray(llmReadable.what_to_watch) ? llmReadable.what_to_watch.map((item) => `后续关注：${item}`) : []),
      llmReadable.review_suggestion,
    ].filter(Boolean);
    el("investorReasons").innerHTML = listItems(reasons.slice(0, 6));
    el("investorRisks").innerHTML = listItems(risks.slice(0, 7));
    return;
  }
  const tone = directionTone(p.label);
  const conf = Number(p.confidence || 0);
  const margin = Number(p.margin || 0);
  const entropy = Number(p.entropy || 0);
  const probLine = `下跌 ${fmt(probs.down)}，中性 ${fmt(probs.neutral)}，上涨 ${fmt(probs.up)}`;
  const expertAgreement = price.expert_agreement === "一致" ? "三个价格专家判断比较一致" : "不同价格专家之间存在分歧";
  const thresholdText = trace.b14_threshold_reason || trace.c4_threshold_reason ? "方向阈值规则对边界样本做过修正" : "没有触发额外方向阈值修正";

  el("investorVerdict").innerHTML = `
    <span class="tag ${labelClass(p.label)}">${labelCn(p.label)}</span>
    <strong>${esc(q.stock_name || q.stock_id)}：${tone.title}</strong>
    <span>${esc(confidencePhrase(conf, margin, entropy))}</span>
  `;

  const textSentence = text.used
    ? text.gate_passed
      ? `公告文本参与了最终融合，系统认为该公告具有一定交易相关性，事件类型为 ${text.event_type || "未标注"}。`
      : `公告文本被读取过，但没有通过最终门控，说明它不足以推翻价格主干判断。`
    : text.skip_reason
      ? `公告侧信息：${text.skip_reason}`
      : "该样本没有足够公告信息参与解释。";

  el("investorSummary").textContent =
    `${q.stock_name || q.stock_id} 在 ${q.trade_date} 的最终判断是「${labelCn(p.label)}」。` +
    `${tone.plain} 当前三类概率为：${probLine}；${confidencePhrase(conf, margin, entropy)}。` +
    `这类解释更适合作为短线复盘和人工检查入口，不应理解为确定性投资建议。`;

  const reasons = [
    `${expertAgreement}，因此价格模型不是只依赖单一模型给出结论。`,
    `${thresholdText}，最终结果保留了完整的模型路径。`,
  ];
  (price.supporting_factors || []).slice(0, 3).forEach((item) => {
    const simple = shortEvidence(item);
    if (simple) reasons.push(`技术面上，${simple}。`);
  });
  if (industry.industry_group) {
    const peerRatio = Number(industry.peer_positive_ratio);
    if (Number.isFinite(peerRatio)) {
      reasons.push(`同行业当日正收益比例约为 ${(peerRatio * 100).toFixed(0)}%，可作为市场环境参考。`);
    }
  }
  reasons.push(textSentence);

  const risks = [];
  if (margin < 0.12) risks.push(`最大概率与第二大概率差距只有 ${fmt(margin)}，方向优势不明显。`);
  if (entropy > 0.9) risks.push(`概率熵为 ${fmt(entropy)}，说明模型内部仍有较高不确定性。`);
  (price.opposing_factors || []).slice(0, 2).forEach((item) => {
    const simple = shortEvidence(item);
    if (simple) risks.push(`反向信号：${simple}。`);
  });
  (price.risk_flags || []).slice(0, 2).forEach((item) => {
    const simple = shortEvidence(item);
    if (simple) risks.push(`波动/量能风险：${simple}。`);
  });
  if (!text.used && !q.has_text) risks.push("当日缺少公告文本，解释主要来自价格和行业数据。");
  risks.push(tone.watch);

  el("investorReasons").innerHTML = listItems(reasons.slice(0, 6));
  el("investorRisks").innerHTML = listItems(risks.slice(0, 6));
}

function renderPath(report) {
  const t = report.structured_evidence.model_trace;
  const nodes = [
    ["B3/B4/B7", (t.committee_members || []).map((m) => `${m.alias}:${labelCn(m.label)}`).join(" / ")],
    ["B8 集成", labelCn(t.b8_label)],
    ["B14 阈值", `${labelCn(t.b14_label)}${t.b14_threshold_reason ? " · 已触发" : " · 未触发"}`],
    ["C3 LLM", `${t.c3_used_llm ? "已使用" : "未使用"} / ${t.c3_gate_passed ? "门控通过" : "门控未通过"}`],
    ["C4 最终", `${labelCn(t.c4_label)}${t.c4_threshold_reason ? " · 已触发" : " · 未触发"}`],
  ];
  el("modelPath").innerHTML = nodes
    .map(([name, value]) => `<div class="path-node"><span>${esc(name)}</span><strong>${esc(value)}</strong></div>`)
    .join("");
}

function listItems(items, empty = "暂无") {
  const values = Array.isArray(items) && items.length ? items : [empty];
  return values.map((item) => `<li>${esc(item)}</li>`).join("");
}

function renderEvidence(report) {
  const agents = report.agents;
  el("supportList").innerHTML = listItems(agents.explainer_agent?.supporting_evidence);
  el("opposeList").innerHTML = listItems(agents.adversarial_agent?.opposing_evidence);
  el("counterfactualList").innerHTML = listItems(agents.counterfactual_agent?.conditions);
}

function renderMemory(report) {
  const memory = report.structured_evidence.memory || {};
  const cases = memory.cases || [];
  const meta = memory.meta || {};
  el("memoryMeta").textContent = `${cases.length}/${meta.candidate_count || 0} cases · skipped future ${meta.skipped_future || 0}`;
  if (!cases.length) {
    el("memoryList").innerHTML = `<div class="memory-item"><div class="memory-main"><strong>暂无可用历史案例</strong><span>较早交易日样本会自然缺少历史记忆。</span></div></div>`;
    return;
  }
  el("memoryList").innerHTML = cases
    .map((item) => {
      const reasons = (item.reasons || []).join("；");
      return `
        <div class="memory-item">
          <div class="memory-main">
            <strong>${esc(item.stock_id)} · ${esc(item.trade_date)}</strong>
            <span>${esc(item.industry_group || "未标注行业")}</span>
          </div>
          <div class="memory-reasons">
            <span class="tag ${labelClass(item.prediction_label)}">预测 ${labelCn(item.prediction_label)}</span>
            ${item.true_label ? `<span class="tag ${labelClass(item.true_label)}">历史真实 ${labelCn(item.true_label)}</span>` : ""}
            <div>${esc(reasons)}</div>
          </div>
          <div class="memory-score">
            <span>score</span>
            <strong>${fmt(item.score, 2)}</strong>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderKv(targetId, entries) {
  el(targetId).innerHTML = entries
    .map(([label, value]) => `<div class="kv"><span>${esc(label)}</span><strong>${esc(value === undefined || value === null || value === "" ? "--" : value)}</strong></div>`)
    .join("");
}

function renderDetails(report) {
  const text = report.structured_evidence.text_evidence || {};
  const industry = report.structured_evidence.industry_evidence || {};
  const online = report.structured_evidence.online_evidence || {};
  el("llmGate").textContent = text.used ? (text.gate_passed ? "gate passed" : "gate blocked") : "skipped";
  renderKv("textEvidence", [
    ["是否调用", text.used ? "是" : "否"],
    ["action", text.action],
    ["event_type", text.event_type],
    ["materiality", fmt(text.materiality, 2)],
    ["confidence", fmt(text.confidence, 2)],
    ["routine", text.routine_flag === true ? "是" : text.routine_flag === false ? "否" : "--"],
  ]);
  renderKv("contextEvidence", [
    ["行业组", industry.industry_group],
    ["同行数量", industry.peer_count],
    ["同行5日均值", fmt(industry.peer_ret_5_mean, 4)],
    ["正收益比例", fmt(industry.peer_positive_ratio, 2)],
    ["在线个股资讯", `${online.stock_news_count || 0} 条 · ${online.stock_news_bias || "--"}`],
    ["在线行业资讯", `${online.industry_news_count || 0} 条 · ${online.industry_news_bias || "--"}`],
  ]);
}

function render() {
  if (!state.index.length) {
    document.body.innerHTML = "<main class='content'><section class='panel'>没有可展示的 MAE-Agent 报告数据。</section></main>";
    return;
  }
  renderCascadeSelector();
  renderSummary();
  renderSampleList();
  if (state.loading || state.error || !state.selectedReport) {
    renderLoadingState();
    return;
  }
  renderPrediction(state.selectedReport);
  renderInvestorBrief(state.selectedReport);
  renderPath(state.selectedReport);
  renderEvidence(state.selectedReport);
  renderMemory(state.selectedReport);
  renderDetails(state.selectedReport);
}

async function init() {
  await initIndex();
  state.selectedId = state.index[0]?.id || "";
  el("searchInput").addEventListener("input", (event) => {
    state.query = event.target.value;
    render();
  });
  el("dateSelect").addEventListener("change", (event) => {
    state.cascadeDate = event.target.value;
    state.cascadeDirection = "";
    state.cascadeStock = "";
    state.filter = "all";
    setActiveDirectionButton("all");
    render();
  });
  el("directionSelect").addEventListener("change", (event) => {
    state.cascadeDirection = event.target.value;
    state.cascadeStock = "";
    state.filter = "all";
    setActiveDirectionButton("all");
    render();
  });
  el("stockSelect").addEventListener("change", (event) => {
    state.cascadeStock = event.target.value;
    const match = state.index.find(
      (item) =>
        item.trade_date === state.cascadeDate &&
        item.label === state.cascadeDirection &&
        item.stock_id === state.cascadeStock,
    );
    if (match) {
      setSelected(match.id);
    } else {
      render();
    }
  });
  el("clearSelector").addEventListener("click", () => {
    state.cascadeDate = "";
    state.cascadeDirection = "";
    state.cascadeStock = "";
    state.filter = "all";
    state.query = "";
    el("searchInput").value = "";
    setActiveDirectionButton("all");
    render();
  });
  document.querySelectorAll(".seg").forEach((button) => {
    button.addEventListener("click", () => {
      state.filter = button.dataset.filter || "all";
      state.cascadeDirection = "";
      state.cascadeStock = "";
      setActiveDirectionButton(state.filter);
      render();
    });
  });
  if (state.selectedId) {
    await setSelected(state.selectedId);
  } else {
    render();
  }
}

init();
