/* eslint-disable */
const API = (window.API_BASE || "http://localhost:8000") + "/api";
const $ = (id) => document.getElementById(id);

let currentConvId = null;
let currentJobId = null;
let currentPptx = null;
let currentEventSource = null;
let attachState = { dataFile: null, dictFile: null, dictEntries: 0, dictMatched: 0 };
let currentAnalysisMode = "deep";

function getAnalysisMode() {
  const sel = $("analysisModeSelect");
  const v = sel ? sel.value : currentAnalysisMode;
  return v === "basic" ? "basic" : "deep";
}

function syncAnalysisModeSelect(mode) {
  currentAnalysisMode = mode === "basic" ? "basic" : "deep";
  const sel = $("analysisModeSelect");
  if (sel) sel.value = currentAnalysisMode;
  updateModeUiHints();
}

function updateModeUiHints() {
  const mode = getAnalysisMode();
  const tip = $("composerModeTip");
  if (tip) {
    tip.textContent =
      mode === "basic"
        ? "基础：出图到对话，无 PPT"
        : "深度：归因 + 报告 + PPT";
  }
  document.querySelectorAll(".suggest-row-deep").forEach((el) => {
    el.style.display = mode === "basic" ? "none" : "";
  });
  document.querySelectorAll(".suggest-row-basic").forEach((el) => {
    el.style.display = mode === "basic" ? "" : "none";
  });
}

function renderChatChartsHtml(charts, jobId) {
  if (!charts || !charts.length || !jobId) return "";
  return `<div class="chat-charts">${charts
    .map((c) => {
      const file = (c.image_path || "").split("/").pop();
      if (!file) return "";
      const url = `${API}/charts/${jobId}/${file}`;
      const yc = c.y_calc && c.y_calc.text ? c.y_calc.text : "";
      const purpose = c.purpose || "";
      const sid = c.answers_sub_intent || "";
      return `<figure class="chat-chart-item">
        <img src="${url}" alt="${escapeHtml(c.title)}" loading="lazy" />
        <figcaption>
          <div class="chat-chart-title">${escapeHtml(c.title)}</div>
          ${sid || purpose ? `<div class="chat-chart-purpose">📍 ${escapeHtml(sid)} ${escapeHtml(purpose)}</div>` : ""}
          ${yc ? `<div class="chat-chart-ycalc">${escapeHtml(yc)}</div>` : ""}
        </figcaption>
      </figure>`;
    })
    .join("")}</div>`;
}

function refreshAttachInfo() {
  const parts = [];
  if (attachState.dataFile) parts.push(`📎 ${attachState.dataFile}`);
  else parts.push("未上传数据");
  if (attachState.dictFile) {
    parts.push(`📘 字典 ${attachState.dictEntries} 项（命中 ${attachState.dictMatched}）`);
  }
  const el = $("attachInfo");
  if (el) el.textContent = parts.join(" · ");
}

async function api(path, opts = {}) {
  const res = await fetch(API + path, opts);
  if (!res.ok) {
    const t = await res.text().catch(() => "");
    throw new Error(`${res.status} ${res.statusText}: ${t}`);
  }
  return res.json();
}

const escapeHtml = (s) =>
  String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

function fmtTime(ts) {
  if (!ts) return "";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" });
}

function setChatStatus(text, cls = "") {
  const pill = $("chatStatus");
  pill.textContent = text;
  pill.className = "status-pill " + cls;
}

function setProgressStatus(text, cls = "") {
  const pill = $("statusPill");
  pill.textContent = text;
  pill.className = "status-pill " + cls;
}

/* ============== Sidebar: skill / kb ============== */
async function refreshHealth() {
  try {
    const h = await api("/health");
    $("apiStatus").textContent = `已连接 · skills:${h.skills} · RAG:${h.rag_backend}`;
    $("apiStatus").className = "api-status ok";
  } catch (e) {
    $("apiStatus").textContent = "API 未连接";
    $("apiStatus").className = "api-status err";
  }
}

async function refreshSkills() {
  const list = await api("/skills");
  const sel = $("skillSelect");
  sel.innerHTML = "";
  for (const s of list) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.id;
    sel.appendChild(opt);
  }
  if (list.length) {
    sel.value = list[0].id;
    $("skillHint").textContent = list[0].description || "";
  } else {
    $("skillHint").textContent = "尚未注册任何 Skill";
  }
  sel.onchange = async () => {
    const it = list.find((x) => x.id === sel.value);
    $("skillHint").textContent = (it && it.description) || "";
    if (currentConvId) {
      await api(`/conversations/${currentConvId}/params`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ skill_id: sel.value }),
      });
    }
  };
}

async function refreshKb() {
  const list = await api("/knowledge/list");
  const box = $("kbList");
  box.innerHTML = "";
  if (!list.length) {
    box.innerHTML = '<div class="hint" style="margin-top:8px">知识库为空</div>';
    return;
  }
  for (const d of list) {
    const div = document.createElement("div");
    div.className = "kb-item";
    div.innerHTML = `<div><span class="kb-tag">${escapeHtml(d.category)}</span>${escapeHtml(d.title)}</div><div>${d.chunks} chunks</div>`;
    box.appendChild(div);
  }
}

async function uploadSkill() {
  const f = $("skillFile").files[0];
  if (!f) return alert("请选择 SKILL.md 文件");
  const fd = new FormData();
  fd.append("file", f);
  await fetch(API + "/skills/upload", { method: "POST", body: fd });
  await refreshSkills();
  alert("Skill 已上传");
}

async function uploadKb() {
  const f = $("kbFile").files[0];
  if (!f) return alert("请选择文件");
  const fd = new FormData();
  fd.append("file", f);
  fd.append("category", $("kbCategory").value);
  await fetch(API + "/knowledge/upload", { method: "POST", body: fd });
  await refreshKb();
  alert("文档已入库");
}

/* ============== Conversation list ============== */
async function refreshConvList() {
  const list = await api("/conversations");
  const box = $("convList");
  box.innerHTML = "";
  if (!list.length) {
    box.innerHTML = '<div class="hint" style="margin-top:6px">还没有历史对话</div>';
    return;
  }
  for (const c of list) {
    const div = document.createElement("div");
    div.className = "conv-item" + (c.conv_id === currentConvId ? " active" : "");
    div.innerHTML = `
      <div class="conv-title">${escapeHtml(c.title || "新对话")}</div>
      <div class="conv-meta">${c.messages_count} 条消息 · ${fmtTime(c.updated_at)}</div>
    `;
    div.onclick = () => switchConversation(c.conv_id);
    box.appendChild(div);
  }
}

/* ============== Explore blocks（结构化表格，替代 ASCII） ============== */
function renderExploreDataTable(columns, rows) {
  if (!columns?.length) return "";
  const thead = columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const tbody = (rows || [])
    .map(
      (row) =>
        `<tr>${row
          .map((cell, i) => {
            const cls = i === 0 ? "col-name" : "num";
            return `<td class="${cls}">${escapeHtml(String(cell ?? ""))}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");
  return `<div class="explore-table-scroll"><table class="explore-table"><thead><tr>${thead}</tr></thead><tbody>${tbody}</tbody></table></div>`;
}

function renderStatCards(block) {
  const items = (block.items || [])
    .map(
      (it) =>
        `<div class="stat-card"><div class="stat-card-label">${escapeHtml(it.name)}</div><div class="stat-card-value">${escapeHtml(it.value)}</div></div>`
    )
    .join("");
  return `<div class="explore-stat-cards">${items}</div>`;
}

function renderExploreBlocks(blocks) {
  if (!blocks?.length) return "";
  const parts = [];
  for (const b of blocks) {
    if (b.type === "describe_numeric" || b.type === "describe_categorical") {
      parts.push(renderExploreDataTable(b.columns, b.rows));
    } else if (b.type === "stat_cards") {
      parts.push(renderStatCards(b));
    } else if (b.type === "missing_rank" || b.type === "missing_top") {
      parts.push(renderExploreDataTable(["字段", "缺失率"], b.rows));
    } else if (b.type === "value_counts") {
      const sub = b.n_unique != null ? `<span class="explore-sub">${b.n_unique} 个唯一值</span>` : "";
      parts.push(
        `<div class="explore-section"><div class="explore-section-title">${escapeHtml(b.col)} ${sub}</div>${renderExploreDataTable(["值", "样本数", "占比"], b.rows)}</div>`
      );
    } else if (b.type === "corr_pairs" && b.rows?.length) {
      parts.push(renderExploreDataTable(["列 A", "列 B", "r"], b.rows));
    } else if (b.type === "time_buckets" && b.rows?.length) {
      const meta = `<span class="explore-sub">${escapeHtml(b.min || "")} ~ ${escapeHtml(b.max || "")}</span>`;
      parts.push(
        `<div class="explore-section"><div class="explore-section-title">${escapeHtml(b.col)} ${meta}</div>${renderExploreDataTable(["时间桶", "样本数"], b.rows)}</div>`
      );
    }
  }
  return parts.length ? `<div class="explore-blocks">${parts.join("")}</div>` : "";
}

function injectExploreBlocks(bubble, blocks) {
  if (!bubble || !blocks?.length) return;
  const host = bubble.classList?.contains("chat-bubble") ? bubble : bubble.closest(".chat-bubble");
  if (!host || host.querySelector(".explore-blocks")) return;
  const wrap = document.createElement("div");
  wrap.innerHTML = renderExploreBlocks(blocks);
  const el = wrap.firstElementChild;
  if (!el) return;
  const textEl = host.querySelector(".chat-text");
  if (textEl) textEl.after(el);
  else host.appendChild(el);
  const msgWrap = host.closest(".chat-msg");
  if (msgWrap) msgWrap.classList.add("has-explore-blocks");
}

/* ============== Render messages ============== */
function bubbleAvatar(role) {
  return role === "user" ? "🧑" : "🤖";
}

function appendMessage(msg) {
  const empty = $("chatMessages").querySelector(".chat-empty");
  if (empty) empty.remove();

  const wrap = document.createElement("div");
  wrap.className = `chat-msg ${msg.role}`;

  const avatar = `<div class="chat-avatar">${bubbleAvatar(msg.role)}</div>`;
  let bubbleExtra = "";
  const meta = msg.meta || {};

  if (meta.event === "data_uploaded" && meta.filename) {
    bubbleExtra = `<div class="chat-event">📎 ${escapeHtml(meta.filename)}</div>`;
  } else if (meta.event === "dict_uploaded" && meta.filename) {
    const tag = meta.entries ? `<span class="explore-tag">${meta.entries} 项</span>` : "";
    bubbleExtra = `<div class="chat-event chat-event-dict">📘 字典 · ${escapeHtml(meta.filename)}${tag}</div>`;
  } else if (meta.event === "analysis_started" && meta.job_id) {
    const modeTag = meta.analysis_mode === "basic" ? "基础" : "深度";
    bubbleExtra = `<div class="chat-event chat-event-job">🚀 已启动${modeTag}分析 <code>${escapeHtml(meta.job_id)}</code></div>`;
  } else if (meta.event === "basic_analysis_done") {
    const jid = meta.job_id || currentJobId;
    bubbleExtra = `<div class="chat-event chat-event-basic-done">✅ 基础分析完成 · ${(meta.charts || []).length} 张图表</div>`;
    if (meta.charts && meta.charts.length && jid) {
      bubbleExtra += renderChatChartsHtml(meta.charts, jid);
    }
  } else if (meta.event === "analysis_done" && meta.pptx) {
    bubbleExtra = `<div class="chat-event chat-event-done">✅ 深度分析完成 · <a href="${API}/download/${escapeHtml(meta.pptx)}" target="_blank">下载 PPT</a></div>`;
  } else if (meta.event === "analysis_failed") {
    bubbleExtra = `<div class="chat-event chat-event-fail">⚠ 分析失败</div>`;
  } else if (meta.event === "explore_result") {
    const title = meta.title || "数据探索";
    const tag = meta.task ? `<span class="explore-tag">${escapeHtml(meta.task)}</span>` : "";
    bubbleExtra = `<div class="chat-event chat-event-explore">🔍 ${escapeHtml(title)}${tag}</div>`;
  }

  let extracted = "";
  if (msg.role === "assistant" && meta.extracted && Object.keys(meta.extracted).length) {
    const tags = Object.entries(meta.extracted)
      .map(([k, v]) => `<span class="extract-tag"><b>${escapeHtml(k)}</b>${escapeHtml(v)}</span>`)
      .join("");
    extracted = `<div class="chat-extracted">${tags}</div>`;
  }

  const ts = `<div class="chat-ts">${fmtTime(msg.ts)}</div>`;
  const blocksHtml =
    msg.role === "assistant" && meta.event === "explore_result" && meta.blocks?.length
      ? renderExploreBlocks(meta.blocks)
      : "";
  if (blocksHtml) wrap.classList.add("has-explore-blocks");

  wrap.innerHTML = `
    ${msg.role === "user" ? "" : avatar}
    <div class="chat-bubble">
      <div class="chat-text">${escapeHtml(msg.content)}</div>
      ${blocksHtml}
      ${bubbleExtra}
      ${extracted}
      ${ts}
    </div>
    ${msg.role === "user" ? avatar : ""}
  `;
  $("chatMessages").appendChild(wrap);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
}

function renderParams(params) {
  if (!params) return;
  $("pvTopic").textContent = params.topic || "—";
  $("pvAudience").textContent = params.audience || "—";
  $("pvTime").textContent = params.time_range || "—";
  const isBasic = (params.analysis_mode || "deep") === "basic";
  const slideRow = $("pvSlide")?.closest(".params-row");
  const slideKey = slideRow?.querySelector(".param-key");
  if (slideKey) slideKey.textContent = isBasic ? "目标图表" : "PPT 页数";
  $("pvSlide").textContent = isBasic
    ? (params.requested_chart_count ?? params.slide_count ?? "按对话解析")
    : (params.slide_count || 10);
  $("pvData").textContent = params.data_file || "未上传";
  $("pvRag").textContent = params.use_rag === false ? "否" : "是";
  const pvMode = $("pvMode");
  if (pvMode) {
    pvMode.textContent = isBasic ? "基础分析" : "深度分析";
  }
  syncAnalysisModeSelect(params.analysis_mode || "deep");

  attachState.dataFile = params.data_file || null;
  refreshAttachInfo();
}

/* ============== Conversation switching ============== */
async function ensureConversation() {
  if (currentConvId) return currentConvId;
  const r = await api("/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ analysis_mode: getAnalysisMode() }),
  });
  currentConvId = r.conv_id;
  syncAnalysisModeSelect(r.analysis_mode || getAnalysisMode());
  return currentConvId;
}

async function switchConversation(convId) {
  currentConvId = convId;
  if (currentEventSource) {
    currentEventSource.close();
    currentEventSource = null;
  }
  $("chatMessages").innerHTML = "";
  $("timelineCard").hidden = true;
  $("resultCard").hidden = true;
  currentJobId = null;
  currentPptx = null;
  $("downloadBtn").disabled = true;

  const detail = await api(`/conversations/${convId}`);
  renderParams(detail.pending_params);
  for (const m of detail.messages || []) appendMessage(m);

  if (detail.last_job_id) {
    try {
      const result = await api(`/conversations/${convId}/result`);
      if (result.artifacts) renderResultArtifacts(result.artifacts, result.job_id);
    } catch (e) {
      // ignore
    }
  }

  await refreshConvList();
}

async function newConversation() {
  if (currentEventSource) {
    currentEventSource.close();
    currentEventSource = null;
  }
  $("chatMessages").innerHTML = `
    <div class="chat-empty">
      <div class="chat-empty-illu">💬</div>
      <div class="chat-empty-title">开始一段分析对话</div>
      <div class="chat-empty-desc">告诉我你想分析的主题、时间口径，并上传一份业务数据，<br/>我会调度多智能体管线为你产出图表与 PPT。</div>
    </div>`;
  $("timelineCard").hidden = true;
  $("resultCard").hidden = true;
  $("timeline").innerHTML = "";
  currentJobId = null;
  currentPptx = null;
  $("downloadBtn").disabled = true;
  setChatStatus("就绪");

  const r = await api("/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({}),
  });
  currentConvId = r.conv_id;
  renderParams({ audience: "管理层", slide_count: 10, use_rag: true });

  // 注入选择的 Skill
  if ($("skillSelect").value) {
    await api(`/conversations/${currentConvId}/params`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skill_id: $("skillSelect").value }),
    });
  }
  await refreshConvList();
}

/* ============== Send message (SSE 流式) ============== */
async function sendMessage() {
  const inp = $("chatInput");
  const text = (inp.value || "").trim();
  if (!text) return;
  inp.value = "";
  inp.style.height = "auto";

  await ensureConversation();

  appendMessage({ role: "user", content: text, ts: Date.now() / 1000 });
  setChatStatus("思考中…", "running");

  // 流式：先起一个"占位 bubble"，随后按 chunk 追加
  let pendingBubble = appendStreamingBubble();
  let pendingMeta = null;
  // explore 时会切到第二个 bubble
  let exploreBubble = null;

  try {
    const resp = await fetch(API + `/conversations/${currentConvId}/messages/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ content: text, auto_start: true, analysis_mode: getAnalysisMode() }),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`${resp.status} ${resp.statusText}`);
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalPendingParams = null;
    let triggeredJobId = null;
    let triggeredMode = "deep";
    let exploreStarted = false;

    function handleEvent(eventName, dataStr) {
      let payload = {};
      try { payload = dataStr ? JSON.parse(dataStr) : {}; } catch { payload = { raw: dataStr }; }

      if (eventName === "start") {
        pendingMeta = {
          intent: payload.intent,
          extracted: payload.extracted || {},
          missing: payload.missing || [],
        };
        attachStreamingMeta(pendingBubble, pendingMeta);
      } else if (eventName === "chunk") {
        appendStreamingText(pendingBubble, payload.text || "");
      } else if (eventName === "explore_start") {
        // 关闭承接 bubble，新开一个 bubble 用于 explore 结果
        finalizeStreamingBubble(pendingBubble, pendingMeta || { intent: "explore" });
        exploreBubble = appendStreamingBubble({ explore: true });
        attachStreamingMeta(exploreBubble, {
          intent: "explore",
          event: "explore_result",
          task: payload.task,
          title: payload.title,
          ok: payload.ok,
          blocks: payload.blocks || [],
        });
        if (payload.blocks?.length) {
          injectExploreBlocks(exploreBubble, payload.blocks);
          const msgWrap = exploreBubble.closest(".chat-msg");
          if (msgWrap) msgWrap.classList.remove("streaming-explore");
          if (msgWrap) msgWrap.classList.add("has-explore-blocks");
        }
        exploreStarted = true;
      } else if (eventName === "explore_chunk") {
        if (!exploreBubble) {
          exploreBubble = appendStreamingBubble({ explore: true });
        }
        appendStreamingText(exploreBubble, payload.text || "");
      } else if (eventName === "message") {
        const m = payload;
        if (m?.meta?.blocks?.length && exploreBubble) {
          injectExploreBlocks(exploreBubble, m.meta.blocks);
          exploreBubble._meta = { ...(exploreBubble._meta || {}), ...m.meta };
        }
      } else if (eventName === "job_started") {
        triggeredJobId = payload.job_id;
        triggeredMode = payload.analysis_mode || getAnalysisMode();
        if (pendingBubble && payload.job_id) {
          const evt = document.createElement("div");
          evt.className = "chat-event chat-event-job";
          const modeTag = triggeredMode === "basic" ? "基础" : "深度";
          evt.innerHTML = `🚀 已启动${modeTag}分析 <code>${escapeHtml(payload.job_id)}</code>`;
          pendingBubble.appendChild(evt);
        }
      } else if (eventName === "done") {
        finalPendingParams = payload.pending_params || null;
      } else if (eventName === "error") {
        appendStreamingText(pendingBubble, `\n[错误] ${payload.reason || "未知"}`);
      }
    }

    // SSE 解析：按 "\n\n" 切事件
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const raw = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        let event = "message";
        const dataParts = [];
        for (const line of raw.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataParts.push(line.slice(5).replace(/^ /, ""));
        }
        handleEvent(event, dataParts.join("\n"));
      }
    }

    // 收尾：把最后一个流式 bubble 标记完成
    if (exploreBubble) finalizeStreamingBubble(exploreBubble, exploreBubble._meta || { intent: "explore" });
    else finalizeStreamingBubble(pendingBubble, pendingMeta || {});

    if (finalPendingParams) renderParams(finalPendingParams);
    setChatStatus("就绪");
    refreshConvList();

    if (triggeredJobId) {
      currentJobId = triggeredJobId;
      await trackJob(triggeredJobId, triggeredMode);
    }
  } catch (e) {
    if (pendingBubble) appendStreamingText(pendingBubble, `\n[请求失败] ${e.message}`);
    else appendMessage({ role: "assistant", content: `调用失败：${e.message}`, ts: Date.now() / 1000, meta: {} });
    setChatStatus("失败", "failed");
  }
}

/* ============== Streaming bubble helpers ============== */
function appendStreamingBubble(opts = {}) {
  const wrap = $("chatMessages");
  // 第一条消息时移除占位
  const empty = wrap.querySelector(".chat-empty");
  if (empty) empty.remove();

  const div = document.createElement("div");
  div.className = "chat-msg assistant" + (opts.explore ? " streaming-explore" : "");
  div.innerHTML = `
    <div class="chat-avatar">✦</div>
    <div class="chat-bubble">
      <div class="chat-text"></div>
      <div class="chat-ts streaming-cursor">▍</div>
    </div>`;
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
  return div.querySelector(".chat-bubble");
}

function attachStreamingMeta(bubble, meta) {
  if (!bubble || !meta) return;
  bubble._meta = meta;
  // explore_result：在 bubble 顶部加个 title 徽章
  if (meta.event === "explore_result") {
    const head = document.createElement("div");
    head.className = "chat-event chat-event-explore";
    const tag = meta.task ? `<span class="explore-tag">${escapeHtml(meta.task)}</span>` : "";
    head.innerHTML = `🔍 ${escapeHtml(meta.title || "数据探索")}${tag}`;
    bubble.insertBefore(head, bubble.firstChild);
  }
  // 普通对话的 extracted 标签：在最后追加
  if (meta.extracted && Object.keys(meta.extracted).length) {
    const xt = document.createElement("div");
    xt.className = "chat-extracted";
    xt.innerHTML = Object.entries(meta.extracted)
      .map(([k, v]) => `<span class="extract-tag"><b>${escapeHtml(k)}:</b>${escapeHtml(v)}</span>`)
      .join("");
    bubble.appendChild(xt);
  }
}

function appendStreamingText(bubble, text) {
  if (!bubble || !text) return;
  const el = bubble.querySelector(".chat-text");
  if (el) {
    el.textContent += text;
    const wrap = $("chatMessages");
    wrap.scrollTop = wrap.scrollHeight;
  }
}

function finalizeStreamingBubble(bubble, meta) {
  if (!bubble) return;
  const cur = bubble.querySelector(".streaming-cursor");
  if (cur) cur.remove();
  // 加最终时间
  const ts = document.createElement("div");
  ts.className = "chat-ts";
  ts.textContent = fmtTime(Date.now() / 1000);
  bubble.appendChild(ts);
}

async function sendQuickPrompt(text) {
  $("chatInput").value = text;
  await sendMessage();
}

/* ============== Track job progress ============== */
function tlPush(stage, status, message) {
  const cls = status === "completed" ? "ok" : status === "failed" ? "err" : "";
  const el = document.createElement("div");
  el.className = "tl-item " + cls;
  el.innerHTML = `<div><span class="tl-stage">${escapeHtml(stage)}</span><span class="tl-msg">${escapeHtml(message)}</span></div>`;
  $("timeline").appendChild(el);
  $("timeline").scrollTop = $("timeline").scrollHeight;
}

async function trackJob(jobId, mode = "deep") {
  const isBasic = mode === "basic";
  $("timelineCard").hidden = false;
  $("timeline").innerHTML = "";
  setProgressStatus("运行中", "running");
  tlPush("pipeline", "running", `任务已创建：${jobId}`);

  if (currentEventSource) {
    currentEventSource.close();
    currentEventSource = null;
  }

  const es = new EventSource(`${API}/jobs/${jobId}/stream`);
  currentEventSource = es;

  es.onmessage = async (ev) => {
    try {
      const e = JSON.parse(ev.data);
      tlPush(e.stage, e.status, e.message);
      if (e.stage === "pipeline" && e.status === "completed") {
        es.close();
        currentEventSource = null;
        setProgressStatus("完成", "completed");
        const detail = await api(`/jobs/${jobId}`);
        const arts = detail.artifacts || {};
        if (isBasic) {
          $("resultCard").hidden = true;
        } else {
          renderResultArtifacts(arts, jobId);
        }

        if (currentConvId) {
          try {
            const conv = await api(`/conversations/${currentConvId}`);
            const msgs = conv.messages || [];
            const last = msgs[msgs.length - 1];
            const wantEvent = isBasic ? "basic_analysis_done" : "analysis_done";
            if (last && last.meta && last.meta.event === wantEvent) {
              appendMessage(last);
            } else if (isBasic && arts.charts && arts.charts.length) {
              appendMessage({
                role: "assistant",
                content: `基础分析已完成，共 ${arts.charts.length} 张图表。`,
                ts: Date.now() / 1000,
                meta: {
                  event: "basic_analysis_done",
                  job_id: jobId,
                  charts: arts.charts,
                  analysis_plan: arts.analysis_plan,
                },
              });
            }
          } catch (_) {}
        }
      }
      if (e.status === "failed" && e.stage === "pipeline") {
        es.close();
        currentEventSource = null;
        setProgressStatus("失败", "failed");
      }
    } catch {}
  };
  es.onerror = () => {
    tlPush("stream", "failed", "事件流断开");
    setProgressStatus("断开", "failed");
    es.close();
    currentEventSource = null;
  };
}

/* ============== Render results ============== */
function chartScoreBadge(c) {
  if (c.critic_score == null) return "";
  const s = Number(c.critic_score).toFixed(1);
  let cls = "score-mid";
  if (c.critic_score >= 8) cls = "score-good";
  else if (c.critic_score < 6) cls = "score-bad";
  const ok = c.critic_accepted ? "✓" : "✗";
  const retried = c.critic_retries ? ` · 重制${c.critic_retries}` : "";
  return `<span class="chart-score ${cls}" title="${escapeHtml(c.critic_comment || "")}">🔍 ${s}/10 ${ok}${retried}</span>`;
}

function renderAnalysisPlan(plan) {
  if (!plan || typeof plan !== "object") return "";
  const fc = plan.field_classification || {};
  const sis = plan.sub_intents || [];
  const intent = plan.intent_summary ? `<div class="plan-intent">🎯 <strong>总体意图：</strong>${escapeHtml(plan.intent_summary)}</div>` : "";
  const chip = (label, arr, cls) => {
    if (!arr || !arr.length) return "";
    return `<div class="plan-chip-row"><span class="plan-chip-label">${escapeHtml(label)}</span>${arr
      .map((c) => `<span class="plan-chip ${cls}">${escapeHtml(String(c))}</span>`)
      .join("")}</div>`;
  };
  const cls = [
    chip("📊 业务指标", fc.metrics, "metric"),
    chip("🧭 维度", fc.dimensions, "dim"),
    chip("⏱ 时间", fc.time, "time"),
    chip("⛔ 不参与（ID/无关）", [...(fc.id_blacklist || []), ...(fc.other_irrelevant || [])], "blacklist"),
  ].join("");
  const intentMd = plan.chart_intent_markdown
    ? `<div class="plan-chart-intent"><div class="plan-subs-header">🎯 图表意图（严格按您的条数）</div><pre class="plan-intent-pre">${escapeHtml(plan.chart_intent_markdown)}</pre></div>`
    : "";
  const subs = sis.length
    ? `<div class="plan-subs">
        <div class="plan-subs-header">用户诉求拆解（共 ${sis.length} 条）</div>
        ${sis
          .map((si) => {
            const charts = (si.expected_charts || [])
              .map((ch) => {
                const bits = [];
                if (ch.chart_type) bits.push(escapeHtml(ch.chart_type));
                if (ch.x) bits.push("x=" + escapeHtml(ch.x));
                if (ch.y) bits.push("y=" + escapeHtml(ch.y));
                if (ch.group) bits.push("group=" + escapeHtml(ch.group));
                const head = bits.join(" · ");
                const purpose = ch.purpose ? `｜${escapeHtml(ch.purpose)}` : "";
                return `<li>${head}${purpose}</li>`;
              })
              .join("");
            return `<div class="plan-sub">
              <div class="plan-sub-head"><span class="plan-sub-id">${escapeHtml(si.id || "")}</span><span class="plan-sub-q">${escapeHtml(si.question || "")}</span></div>
              ${charts ? `<ul class="plan-sub-charts">${charts}</ul>` : ""}
            </div>`;
          })
          .join("")}
      </div>`
    : "";
  return `<section class="plan-card">
    <div class="plan-head">📋 分析计划<span class="plan-sub-title">先制定 · 后执行 · 防止无意义分析</span></div>
    ${intent}
    <div class="plan-classify">${cls}</div>
    ${intentMd}
    ${subs}
  </section>`;
}

function renderCharts(charts, jobId, plan) {
  const panel = $("panelCharts");
  const planHtml = renderAnalysisPlan(plan);
  if (!charts || !charts.length) {
    panel.innerHTML = `${planHtml}<div class="chart-empty">本次未生成图表（请上传含数值列的数据）</div>`;
    return;
  }
  panel.innerHTML = `${planHtml}<div class="chart-grid">${charts
    .map((c) => {
      const file = c.image_path.split("/").pop();
      const url = `${API}/charts/${jobId}/${file}`;
      const yc = c.y_calc && c.y_calc.text ? c.y_calc.text : "";
      const ycBadge = yc
        ? `<div class="chart-ycalc" title="${escapeHtml(yc)}"><span class="chart-ycalc-tag">📊 y 轴口径</span><span class="chart-ycalc-text">${escapeHtml(yc)}</span></div>`
        : "";
      const subBadge = (c.answers_sub_intent || c.purpose)
        ? `<div class="chart-purpose"><span class="chart-purpose-tag">📍 ${escapeHtml(c.answers_sub_intent || "")}</span>${c.purpose ? `<span class="chart-purpose-text">${escapeHtml(c.purpose)}</span>` : ""}</div>`
        : "";
      return `
        <figure class="chart-card" data-url="${url}" data-title="${escapeHtml(c.title)}" data-insight="${escapeHtml(c.insight || "")}" data-ycalc="${escapeHtml(yc)}" data-purpose="${escapeHtml(c.purpose || "")}">
          <img class="chart-card-img" src="${url}" alt="${escapeHtml(c.title)}" loading="lazy" />
          <figcaption>
            <div class="chart-title">
              <span>${escapeHtml(c.title)}</span>
              <span class="chart-type ${escapeHtml(c.chart_type)}">${escapeHtml(c.chart_type)}</span>
            </div>
            ${subBadge}
            ${ycBadge}
            ${c.description ? `<div class="chart-desc">${escapeHtml(c.description)}</div>` : ""}
            ${c.insight ? `<div class="chart-insight">${escapeHtml(c.insight)}</div>` : ""}
            ${c.critic_score != null ? `<div class="chart-critic">${chartScoreBadge(c)}${c.critic_comment ? `<span class="chart-critic-text">${escapeHtml(c.critic_comment)}</span>` : ""}</div>` : ""}
          </figcaption>
        </figure>
      `;
    })
    .join("")}</div>`;
  panel.querySelectorAll(".chart-card").forEach((card) => {
    card.addEventListener("click", () => {
      $("lightboxImg").src = card.dataset.url;
      const title = card.dataset.title;
      const insight = card.dataset.insight;
      const ycalc = card.dataset.ycalc;
      const parts = [title];
      if (ycalc) parts.push(`📊 ${ycalc}`);
      if (insight) parts.push(insight);
      $("lightboxCaption").textContent = parts.join(" — ");
      $("lightbox").hidden = false;
      $("lightbox").style.display = "flex";
    });
  });
}

function renderPolicy(items) {
  const panel = $("panelPolicy");
  if (!items || !items.length) {
    panel.innerHTML = `<div class="chart-empty">未启用政策研究 / 无可用结果（请确认 ENABLE_POLICY_RESEARCH 与 ddgs 是否就绪）</div>`;
    return;
  }
  panel.innerHTML = `<div class="item-list">${items
    .map((p) => {
      const link = p.url ? `<a href="${escapeHtml(p.url)}" target="_blank" rel="noopener">原文</a>` : "";
      return `
        <div class="item">
          <span class="item-badge priority-${escapeHtml(p.relevance || "中")}">${escapeHtml(p.relevance || "中")}</span>
          <div>
            <div class="item-title">${escapeHtml(p.title)}</div>
            <div class="item-text">${escapeHtml(p.summary || "")}</div>
            <div class="item-meta">
              ${p.source ? `<span><b>信源:</b>${escapeHtml(p.source)}</span>` : ""}
              ${p.date ? `<span><b>日期:</b>${escapeHtml(p.date)}</span>` : ""}
              ${p.impact ? `<span><b>影响:</b>${escapeHtml(p.impact)}</span>` : ""}
              ${link ? `<span>${link}</span>` : ""}
            </div>
          </div>
        </div>`;
    })
    .join("")}</div>`;
}

function renderReact(traces) {
  const panel = $("panelReact");
  if (!traces || !traces.length) {
    panel.innerHTML = `<div class="chart-empty">未执行 ReAct 推理（可能 LLM 未配置或政策研究被关闭）</div>`;
    return;
  }
  panel.innerHTML = `<div class="react-trace">${traces
    .map((t) => {
      const inputStr = t.action_input == null ? "" :
        typeof t.action_input === "string" ? t.action_input :
        JSON.stringify(t.action_input);
      const isFinal = t.is_final;
      return `
        <div class="react-step ${isFinal ? "final" : ""}">
          <div class="react-step-head">
            <span class="react-step-iter">#${t.iteration}</span>
            <span class="react-step-action">${escapeHtml(t.action || "final_answer")}</span>
            ${isFinal ? `<span class="react-step-tag final">FINAL</span>` : ""}
          </div>
          ${t.thought ? `<div class="react-row"><b>💭 思考</b><div class="react-text">${escapeHtml(t.thought)}</div></div>` : ""}
          ${inputStr ? `<div class="react-row"><b>⚙ 参数</b><pre class="react-text mono">${escapeHtml(inputStr.slice(0, 400))}</pre></div>` : ""}
          ${t.observation ? `<div class="react-row"><b>👁 观察</b><div class="react-text">${escapeHtml(t.observation)}</div></div>` : ""}
          ${t.error ? `<div class="react-row react-err"><b>⚠ 异常</b><div class="react-text">${escapeHtml(t.error)}</div></div>` : ""}
        </div>`;
    })
    .join("")}</div>`;
}

function renderFindings(items) {
  const panel = $("panelFindings");
  if (!items || !items.length) {
    panel.innerHTML = `<div class="chart-empty">暂无发现</div>`;
    return;
  }
  panel.innerHTML = `<div class="item-list">${items
    .map((f) => {
      const ev = f.evidence && Object.keys(f.evidence).length
        ? Object.entries(f.evidence).slice(0, 4).map(([k, v]) => `<span><b>${escapeHtml(k)}:</b>${escapeHtml(String(v))}</span>`).join("")
        : "";
      const mom = f.trend && f.trend.mom ? `<span><b>环比:</b>${escapeHtml(f.trend.mom)}</span>` : "";
      const yoy = f.trend && f.trend.yoy ? `<span><b>同比:</b>${escapeHtml(f.trend.yoy)}</span>` : "";
      return `
      <div class="item">
        <span class="item-badge">${escapeHtml(f.id || "")}</span>
        <div>
          <div class="item-title">${escapeHtml(f.finding)}</div>
          ${f.detail ? `<div class="item-detail">${escapeHtml(f.detail)}</div>` : ""}
          ${f.business_implication ? `<div class="item-implication"><b>业务含义：</b>${escapeHtml(f.business_implication)}</div>` : ""}
          <div class="item-meta">
            ${f.dimension ? `<span><b>维度:</b>${escapeHtml(f.dimension)}</span>` : ""}
            <span><b>置信度:</b>${escapeHtml(f.confidence || "中")}</span>
            ${mom}${yoy}${ev}
          </div>
        </div>
      </div>`;
    })
    .join("")}</div>`;
}

function renderAttribution(items) {
  const panel = $("panelAttribution");
  if (!items || !items.length) {
    panel.innerHTML = `<div class="chart-empty">暂无归因</div>`;
    return;
  }
  panel.innerHTML = `<div class="item-list">${items
    .map((a) => `
      <div class="item">
        <span class="item-badge factor-${escapeHtml(a.factor_type)}">${escapeHtml(a.factor_type)}</span>
        <div>
          <div class="item-title">${escapeHtml(a.phenomenon)} → ${escapeHtml(a.factor)}</div>
          <div class="item-text"><b>影响路径：</b>${escapeHtml(a.impact_path)}</div>
          ${a.mechanism ? `<div class="item-detail"><b>机制说明：</b>${escapeHtml(a.mechanism)}</div>` : ""}
          <div class="item-meta">
            ${a.impact_lag ? `<span><b>时滞:</b>${escapeHtml(a.impact_lag)}</span>` : ""}
            ${a.evidence ? `<span><b>证据:</b>${escapeHtml(a.evidence)}</span>` : ""}
          </div>
        </div>
      </div>`)
    .join("")}</div>`;
}

function renderRecommend(items) {
  const panel = $("panelRecommend");
  if (!items || !items.length) {
    panel.innerHTML = `<div class="chart-empty">暂无建议</div>`;
    return;
  }
  panel.innerHTML = `<div class="item-list">${items
    .map((r) => `
      <div class="item">
        <span class="item-badge priority-${escapeHtml(r.priority)}">${escapeHtml(r.priority || "中")}</span>
        <div>
          <div class="item-title">${escapeHtml(r.title)}</div>
          <div class="item-text"><b>动作：</b>${escapeHtml(r.action)}</div>
          ${r.rationale ? `<div class="item-detail">${escapeHtml(r.rationale)}</div>` : ""}
          <div class="item-meta">
            <span><b>目标指标:</b>${escapeHtml(r.target_metric)}</span>
            <span><b>预期收益:</b>${escapeHtml(r.expected_benefit)}</span>
            ${r.timeline ? `<span><b>时间窗:</b>${escapeHtml(r.timeline)}</span>` : ""}
            ${r.risk_or_prereq ? `<span><b>风险/前置:</b>${escapeHtml(r.risk_or_prereq)}</span>` : ""}
          </div>
        </div>
      </div>`)
    .join("")}</div>`;
}

function renderRag(items) {
  const panel = $("panelRag");
  if (!items || !items.length) {
    panel.innerHTML = `<div class="chart-empty">未启用 RAG 或无命中</div>`;
    return;
  }
  panel.innerHTML = `<div class="item-list">${items
    .slice(0, 12)
    .map((c) => `
      <div class="item">
        <span class="item-badge">${escapeHtml(c.category)}</span>
        <div>
          <div class="item-title">${escapeHtml(c.title)}</div>
          <div class="item-meta"><span><b>来源:</b>${escapeHtml(c.source)}</span></div>
          ${c.text ? `<div class="item-text" style="margin-top:6px">${escapeHtml(c.text.slice(0, 220))}…</div>` : ""}
        </div>
      </div>`)
    .join("")}</div>`;
}

function renderReport(md) {
  const panel = $("panelReport");
  if (!md) {
    panel.innerHTML = `<div class="chart-empty">无全文报告</div>`;
    return;
  }
  const safe = escapeHtml(md);
  const html = safe
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/\*\*(.*?)\*\*/g, "<b>$1</b>")
    .replace(/\*(.*?)\*/g, "<i>$1</i>")
    .replace(/`([^`]+?)`/g, "<code>$1</code>")
    .replace(/\n/g, "<br/>");
  panel.innerHTML = `<div class="md-body">${html}</div>`;
}

function renderResultArtifacts(a, jobId) {
  $("resultCard").hidden = false;
  renderCharts(a.charts || [], jobId, a.analysis_plan);
  renderFindings(a.findings || []);
  renderAttribution(a.attributions || []);
  renderRecommend(a.recommendations || []);
  renderPolicy(a.policy_research || []);
  renderReact(a.react_traces || []);
  renderRag(a.rag_chunks || []);
  renderReport(a.report_markdown || "");
  if (a.pptx) {
    currentPptx = a.pptx;
    $("downloadBtn").disabled = false;
  }
}

/* ============== Tabs / Lightbox ============== */
function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.dataset.panel === target);
      });
    });
  });
}

function setupLightbox() {
  $("lightbox").hidden = true;
  $("lightbox").style.display = "none";
  $("lightbox").addEventListener("click", () => {
    $("lightbox").hidden = true;
    $("lightbox").style.display = "none";
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      $("lightbox").hidden = true;
      $("lightbox").style.display = "none";
    }
  });
}

/* ============== Inline data upload ============== */
async function inlineUploadData() {
  const f = $("dataFileInline").files[0];
  if (!f) return;
  await ensureConversation();
  const fd = new FormData();
  fd.append("file", f);
  $("attachInfo").textContent = "上传中…";
  try {
    const r = await fetch(API + `/conversations/${currentConvId}/upload-data`, {
      method: "POST",
      body: fd,
    }).then((r) => r.json());
    attachState.dataFile = r.filename;
    refreshAttachInfo();
    appendMessage({
      role: "assistant",
      content: `已收到数据文件：${r.filename}。如已确认主题，可以发送「开始分析」启动。`,
      ts: Date.now() / 1000,
      meta: { event: "data_uploaded", filename: r.filename },
    });
    const detail = await api(`/conversations/${currentConvId}`);
    renderParams(detail.pending_params);
  } catch (e) {
    $("attachInfo").textContent = "上传失败";
  }
}

/* ============== Inline data-dictionary upload ============== */
async function inlineUploadDict() {
  const f = $("dictFileInline").files[0];
  if (!f) return;
  if (!/\.json$/i.test(f.name)) {
    alert("请上传 JSON 格式的数据字典");
    $("dictFileInline").value = "";
    return;
  }
  await ensureConversation();
  const fd = new FormData();
  fd.append("file", f);
  const old = $("attachInfo").textContent;
  $("attachInfo").textContent = "字典上传中…";
  try {
    const resp = await fetch(API + `/conversations/${currentConvId}/upload-dict`, {
      method: "POST",
      body: fd,
    });
    if (!resp.ok) {
      const txt = await resp.text().catch(() => "");
      throw new Error(`${resp.status}: ${txt}`);
    }
    const r = await resp.json();
    attachState.dictFile = r.filename;
    attachState.dictEntries = r.entries || 0;
    attachState.dictMatched = r.matched || 0;
    refreshAttachInfo();
    const sample = r.sample || {};
    const sampleLines = Object.keys(sample).slice(0, 3).map((k) => `  · ${k}: ${sample[k]}`);
    appendMessage({
      role: "assistant",
      content:
        `📘 已加载数据字典「${r.filename}」，共 ${r.entries} 个字段说明` +
        (r.matched ? `（其中 ${r.matched} 个匹配当前数据）` : "") +
        `。\n后续探索、分析、图表的展示将自动使用业务释义。` +
        (sampleLines.length ? "\n样例：\n" + sampleLines.join("\n") : ""),
      ts: Date.now() / 1000,
      meta: { event: "dict_uploaded", filename: r.filename, entries: r.entries, matched: r.matched },
    });
  } catch (e) {
    $("attachInfo").textContent = old;
    alert("字典上传失败：" + (e.message || e));
  } finally {
    $("dictFileInline").value = "";
  }
}

async function manualStart() {
  await ensureConversation();
  try {
    const r = await api(`/conversations/${currentConvId}/start`, { method: "POST" });
    appendMessage({
      role: "assistant",
      content: "正在启动多智能体分析管线…",
      ts: Date.now() / 1000,
      meta: { event: "analysis_started", job_id: r.job_id },
    });
    currentJobId = r.job_id;
    await trackJob(r.job_id, getAnalysisMode());
  } catch (e) {
    alert(e.message || "启动失败：缺少分析主题");
  }
}

function downloadPpt() {
  if (!currentPptx) return;
  window.location.href = `${API}/download/${currentPptx}`;
}

/* ============== Init ============== */
document.addEventListener("DOMContentLoaded", async () => {
  $("uploadSkillBtn").onclick = uploadSkill;
  $("uploadKbBtn").onclick = uploadKb;
  $("sendBtn").onclick = sendMessage;
  $("newConvBtn").onclick = newConversation;
  $("dataFileInline").addEventListener("change", inlineUploadData);
  const dictInp = $("dictFileInline");
  if (dictInp) dictInp.addEventListener("change", inlineUploadDict);
  $("manualStartBtn").onclick = manualStart;
  $("downloadBtn").onclick = downloadPpt;

  // Enter 发送，Shift+Enter 换行
  const inp = $("chatInput");
  inp.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  inp.addEventListener("input", () => {
    inp.style.height = "auto";
    inp.style.height = Math.min(inp.scrollHeight, 160) + "px";
  });

  // 建议气泡
  document.querySelectorAll(".suggest-chip").forEach((b) => {
    b.addEventListener("click", () => sendQuickPrompt(b.dataset.text));
  });

  setupTabs();
  setupLightbox();
  const modeSel = $("analysisModeSelect");
  if (modeSel) {
    modeSel.addEventListener("change", async () => {
      syncAnalysisModeSelect(getAnalysisMode());
      if (currentConvId) {
        try {
          await api(
            `/conversations/${currentConvId}/analysis-mode?analysis_mode=${encodeURIComponent(getAnalysisMode())}`,
            { method: "PATCH" }
          );
        } catch (_) {}
      }
      updateModeUiHints();
    });
    updateModeUiHints();
  }
  await Promise.all([refreshHealth(), refreshSkills(), refreshKb(), refreshConvList()]);
});
