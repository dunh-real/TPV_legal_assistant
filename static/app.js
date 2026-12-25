(() => {
  "use strict";

  // ==================== STATE ====================
  const state = {
    chatHistory: [],
    chatRecords: [],
    currentSessionId: `CHAT_${Date.now().toString(36).toUpperCase()}`,
    currentSessionTitle: "Đoạn chat mới",
    sessions: [],
    isSending: false,
    documents: [],
  };

  const SOURCE_LABELS = {
    direct_match: { text: "Đích danh", cls: "badge-gold" },
    vector_hybrid: { text: "Hybrid Vector", cls: "badge-emerald" },
    graph_reference: { text: "Dẫn chiếu Graph", cls: "badge-indigo" },
    graph_amendment: { text: "Sửa đổi / Thay thế", cls: "badge-amber" },
  };

  const REL_COLORS = {
    REFERENCES: "#3730a3",
    AMENDS: "#b45309",
    REPLACES: "#b91c1c",
    GUIDES: "#0f766e",
    BELONGS_TO: "#64748b",
    IN_DOCUMENT: "#475569",
  };

  // ==================== HELPERS ====================
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const container = $("#toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 0.25s ease";
      setTimeout(() => el.remove(), 260);
    }, 3600);
  }

  /**
   * Lightweight, XSS-safe Markdown renderer with <think>...</think> support.
   */
  function renderMarkdown(rawText) {
    let text = String(rawText || "");
    let thinkHtml = "";

    const thinkMatch = text.match(/^<think>([\s\S]*?)(?:<\/think>|$)/i);
    if (thinkMatch) {
      const thinkContent = thinkMatch[1].trim();
      const closed = /<\/think>/i.test(text);
      text = text.slice(thinkMatch[0].length).trimStart();
      if (thinkContent) {
        thinkHtml = `
          <details class="think-box"${closed ? "" : " open"}>
            <summary>${closed ? "Quá trình suy luận của mô hình" : "Đang suy luận..."}</summary>
            <div class="think-body">${escapeHtml(thinkContent)}</div>
          </details>
        `;
      }
    }

    const escaped = escapeHtml(text);
    const lines = escaped.split(/\r?\n/);
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    const inlineFmt = (s) =>
      s
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*]+)\*/g, "<em>$1</em>");

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        closeLists();
        continue;
      }

      const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (hMatch) {
        closeLists();
        const level = Math.min(hMatch[1].length + 1, 4);
        out.push(`<h${level}>${inlineFmt(hMatch[2])}</h${level}>`);
        continue;
      }

      if (trimmed.startsWith("&gt; ")) {
        closeLists();
        out.push(`<blockquote>${inlineFmt(trimmed.slice(5))}</blockquote>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
      if (ulMatch) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${inlineFmt(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${inlineFmt(olMatch[1])}</li>`);
        continue;
      }

      closeLists();
      out.push(`<p>${inlineFmt(trimmed)}</p>`);
    }
    closeLists();

    return thinkHtml + (out.join("") || (thinkHtml ? "" : "<p><em>Đang chờ phản hồi...</em></p>"));
  }

  // ==================== NAVIGATION ====================
  function switchTab(tabName) {
    $$(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    $$(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    $("#sidebar").classList.remove("open");
  }

  $$(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $("#menuToggleBtn")?.addEventListener("click", () => {
    $("#sidebar").classList.toggle("open");
  });

  // ==================== HEALTH CHECK ====================
  async function loadHealth() {
    const rowsEl = $("#healthRows");
    const metaEl = $("#healthMeta");
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const s = data.services || {};
      const qOk = s.qdrant?.connected;
      const nOk = s.neo4j?.connected;

      rowsEl.innerHTML = `
        <div class="health-row">
          <span class="dot ${qOk ? "ok" : "err"}"></span>
          <span class="label">Qdrant</span>
          <span class="val">${qOk ? escapeHtml(s.qdrant.mode) : "offline"}</span>
        </div>
        <div class="health-row">
          <span class="dot ${nOk ? "ok" : "err"}"></span>
          <span class="label">Neo4j Graph</span>
          <span class="val">${nOk ? "connected" : "offline"}</span>
        </div>
        <div class="health-row">
          <span class="dot ok"></span>
          <span class="label">LLM</span>
          <span class="val">${escapeHtml(s.llm?.provider || "")}</span>
        </div>
      `;
      metaEl.innerHTML = `
        <div><strong>Model:</strong> ${escapeHtml(s.llm?.model || "N/A")}</div>
        <div><strong>Embed:</strong> ${escapeHtml(s.embeddings?.dense || "")}</div>
        <div><strong>Rerank:</strong> ${escapeHtml(s.embeddings?.reranker || "")}</div>
      `;
    } catch (err) {
      rowsEl.innerHTML = `<div class="health-row"><span class="dot err"></span><span>Không kết nối được API</span></div>`;
      metaEl.textContent = "";
    }
  }

  $("#refreshHealthBtn").addEventListener("click", () => {
    loadHealth();
    showToast("Đã làm mới trạng thái hệ thống");
  });

  // ==================== DOCUMENTS LIST ====================
  async function loadDocuments() {
    const wrap = $("#docsTableWrap");
    const badge = $("#docsCountBadge");
    const chips = $("#graphQuickChips");

    try {
      const res = await fetch("/api/v1/documents");
      const data = await res.json();
      const docs = data.documents || [];
      state.documents = docs;
      badge.textContent = `${docs.length} văn bản`;

      // Update Graph quick chips
      const sampleIds = [];
      for (const d of docs) {
        for (const aid of d.sample_article_ids || []) {
          if (sampleIds.length < 8) sampleIds.push(aid);
        }
      }
      if (sampleIds.length) {
        chips.innerHTML = `<span class="chip-label">Chọn nhanh:</span>` + sampleIds
          .map((id) => `<button type="button" class="quick-chip" data-node="${escapeHtml(id)}">${escapeHtml(id)}</button>`)
          .join("");
        $$(".quick-chip", chips).forEach((btn) => {
          btn.addEventListener("click", () => openGraphArticle(btn.dataset.node));
        });
      } else {
        chips.innerHTML = `<span class="chip-label">Chưa có văn bản nào được nạp. Hãy sang tab <strong>Nạp Văn bản</strong> để nạp file mẫu.</span>`;
      }

      if (!docs.length) {
        wrap.innerHTML = `
          <div class="empty-state">
            <p>Chưa có văn bản pháp luật nào trên Neo4j. Nhấn <strong>Nạp từ đường dẫn này</strong> ở trên để nạp Bộ luật Lao động mẫu.</p>
          </div>
        `;
        return;
      }

      wrap.innerHTML = `
        <table class="docs-table">
          <thead>
            <tr>
              <th>Số hiệu</th>
              <th>Tên văn bản</th>
              <th>Loại</th>
              <th>Hiệu lực</th>
              <th>Số Điều</th>
              <th>Điều mẫu (Xem Graph)</th>
            </tr>
          </thead>
          <tbody>
            ${docs.map((d) => `
              <tr>
                <td><strong>${escapeHtml(d.number)}</strong></td>
                <td>${escapeHtml(d.title)}</td>
                <td><span class="badge badge-neutral">${escapeHtml(d.doc_type)}</span></td>
                <td>
                  <div>${escapeHtml(d.effective_date || "—")}</div>
                  <div style="font-size:0.75rem;color:var(--emerald)">${escapeHtml(d.status)}</div>
                </td>
                <td><strong>${d.articles_count}</strong></td>
                <td>
                  <div style="display:flex;gap:5px;flex-wrap:wrap;">
                    ${(d.sample_article_ids || []).slice(0, 4).map((aid) => `
                      <button type="button" class="quick-chip doc-art-btn" data-node="${escapeHtml(aid)}">${escapeHtml(aid.split(":").pop())}</button>
                    `).join("")}
                  </div>
                </td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;

      $$(".doc-art-btn", wrap).forEach((btn) => {
        btn.addEventListener("click", () => {
          switchTab("graph");
          openGraphArticle(btn.dataset.node);
        });
      });
    } catch (err) {
      wrap.innerHTML = `<div class="empty-state"><p>Lỗi tải danh sách văn bản: ${escapeHtml(err.message)}</p></div>`;
    }
  }

  $("#refreshDocsBtn").addEventListener("click", loadDocuments);

  // ==================== CHAT ====================
  const chatMessagesEl = $("#chatMessages");
  const chatInput = $("#chatInput");
  const chatSendBtn = $("#chatSendBtn");

  function autoResizeTextarea() {
    chatInput.style.height = "auto";
    chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + "px";
  }

  chatInput.addEventListener("input", autoResizeTextarea);
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("#chatForm").requestSubmit();
    }
  });

  $$(".prompt-card").forEach((card) => {
    card.addEventListener("click", () => {
      chatInput.value = card.dataset.prompt;
      autoResizeTextarea();
      $("#chatForm").requestSubmit();
    });
  });

  $("#clearChatBtn").addEventListener("click", () => {
    state.chatHistory = [];
    $$(".msg", chatMessagesEl).forEach((el) => el.remove());
    $("#chatWelcome").classList.remove("hidden");
    showToast("Đã bắt đầu phiên tư vấn mới");
  });

  function renderCitationsBar(container, citations, standaloneQuery) {
    container.innerHTML = "";
    if (standaloneQuery) {
      const note = document.createElement("div");
      note.className = "standalone-note";
      note.style.width = "100%";
      note.textContent = `Truy vấn chuẩn hóa: "${standaloneQuery}"`;
      container.appendChild(note);
    }
    if (!citations || !citations.length) return;

    citations.forEach((c) => {
      const isEnterprise = c.source_type === "ENTERPRISE";
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "citation-chip";
      if (isEnterprise) {
        btn.title = `${c.title} (${c.code_or_number}) — Tài liệu nội bộ Doanh nghiệp`;
        btn.innerHTML = `
          <span>🏢 ${escapeHtml(c.heading || c.title)} · ${escapeHtml(c.code_or_number || "")}</span>
          <span class="citation-src badge-teal">Nội bộ DN</span>
        `;
        btn.addEventListener("click", () => switchTab("enterprise"));
      } else {
        const artId = c.source_id || c.article_id;
        const docTitle = c.title || c.doc_title || "";
        const docNum = c.code_or_number || c.doc_number || "";
        const heading = c.heading || c.article_heading || "";
        const srcInfo = SOURCE_LABELS[c.retrieval_source] || { text: c.retrieval_source, cls: "badge-neutral" };
        btn.title = `${docTitle} (${docNum}) — Nhấn để xem Đồ thị Neo4j`;
        btn.innerHTML = `
          <span>⚖️ ${escapeHtml(heading.split(".")[0])} · ${escapeHtml(docNum)}</span>
          <span class="citation-src ${srcInfo.cls}">${escapeHtml(srcInfo.text)}</span>
        `;
        btn.addEventListener("click", () => {
          switchTab("graph");
          openGraphArticle(artId);
        });
      }
      container.appendChild(btn);
    });
  }

  function appendMessage(role, contentHtml) {
    $("#chatWelcome").classList.add("hidden");
    const wrapper = document.createElement("div");
    wrapper.className = `msg ${role}`;

    const roleLabel = document.createElement("div");
    roleLabel.className = "msg-role";
    roleLabel.textContent = role === "user" ? "Bạn" : "Trợ lý Pháp lý TPV";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    if (role === "user") {
      bubble.textContent = contentHtml;
    } else {
      bubble.innerHTML = contentHtml;
    }

    wrapper.appendChild(roleLabel);
    wrapper.appendChild(bubble);

    let citationsBar = null;
    if (role === "assistant") {
      citationsBar = document.createElement("div");
      citationsBar.className = "citations-bar";
      wrapper.appendChild(citationsBar);
    }

    chatMessagesEl.appendChild(wrapper);
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
    return { wrapper, bubble, citationsBar };
  }

  $("#chatForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (state.isSending) return;

    const question = chatInput.value.trim();
    if (question.length < 2) return;

    state.isSending = true;
    chatSendBtn.disabled = true;
    chatInput.value = "";
    autoResizeTextarea();

    appendMessage("user", question);
    const { bubble, citationsBar } = appendMessage("assistant", `<p class="typing-cursor">Đang truy xuất căn cứ pháp lý và phân tích...</p>`);

    const payload = {
      question,
      history: state.chatHistory.slice(-6),
      knowledge_scope: $("#chatKnowledgeScope") ? $("#chatKnowledgeScope").value : "auto",
      doc_number_filter: $("#chatDocFilter").value.trim() || null,
      top_k: Number($("#chatTopK").value) || 5,
      stream: $("#chatStreamToggle").checked,
    };

    try {
      const res = await fetch("/api/v1/enterprise/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }

      let fullAnswer = "";
      let lastCitations = [];
      let lastStandalone = "";

      if (payload.stream && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          const parts = buffer.split("\n\n");
          buffer = parts.pop() || "";

          for (const part of parts) {
            const line = part.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (dataStr === "[DONE]") continue;

            try {
              const evt = JSON.parse(dataStr);
              if (evt.type === "citations") {
                lastCitations = evt.citations || [];
                lastStandalone = evt.standalone_query || "";
                renderCitationsBar(citationsBar, lastCitations, lastStandalone);
              } else if (evt.type === "token") {
                fullAnswer += evt.content || "";
                bubble.innerHTML = renderMarkdown(fullAnswer);
                chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
              }
            } catch (_) {
              // ignore malformed SSE chunk
            }
          }
        }
        if (!fullAnswer) {
          bubble.innerHTML = renderMarkdown("Không nhận được nội dung phản hồi từ mô hình.");
        }
      } else {
        const data = await res.json();
        fullAnswer = data.answer || "";
        lastCitations = data.citations || [];
        lastStandalone = data.standalone_query || "";
        bubble.innerHTML = renderMarkdown(fullAnswer);
        renderCitationsBar(citationsBar, lastCitations, lastStandalone);
      }

      state.chatHistory.push({ role: "user", content: question });
      state.chatHistory.push({ role: "assistant", content: fullAnswer });
      state.chatRecords.push({ role: "user", content: question });
      state.chatRecords.push({
        role: "assistant",
        content: fullAnswer,
        citations: lastCitations,
        standaloneQuery: lastStandalone,
      });
      if (state.currentSessionTitle === "Đoạn chat mới") {
        state.currentSessionTitle = question.slice(0, 48) + (question.length > 48 ? "..." : "");
      }
      saveCurrentChatSession();
    } catch (err) {
      bubble.innerHTML = `<p style="color:var(--crimson)"><strong>Lỗi:</strong> ${escapeHtml(err.message)}</p>`;
      showToast(`Lỗi tư vấn: ${err.message}`, "error");
    } finally {
      state.isSending = false;
      chatSendBtn.disabled = false;
      chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
    }
  });

  // ==================== HYBRID SEARCH ====================
  $("#searchForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = $("#searchQuery").value.trim();
    if (query.length < 2) return;

    const btn = $("#searchBtn");
    const resultsEl = $("#searchResults");
    const detectedEl = $("#searchDetected");
    btn.disabled = true;
    btn.textContent = "Đang tìm...";
    resultsEl.innerHTML = `<div class="empty-state"><p>Đang chạy Hybrid Search (Dense + BM25 RRF + Reranker)...</p></div>`;

    try {
      const res = await fetch("/api/v1/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          doc_number_filter: $("#searchDocFilter").value.trim() || null,
          only_active: $("#searchOnlyActive").checked,
          top_k: Number($("#searchTopK").value) || 5,
          expand_graph: $("#searchExpandGraph").checked,
        }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();

      // Detected entities strip
      const hasDet = (data.detected_articles?.length || 0) + (data.detected_doc_numbers?.length || 0) > 0;
      if (hasDet) {
        detectedEl.classList.remove("hidden");
        detectedEl.innerHTML = `
          <strong>Nhận diện thực thể:</strong>
          ${(data.detected_articles || []).map((a) => `<span class="badge badge-gold">Điều ${escapeHtml(a)}</span>`).join("")}
          ${(data.detected_doc_numbers || []).map((d) => `<span class="badge badge-indigo">Số hiệu ${escapeHtml(d)}</span>`).join("")}
        `;
      } else {
        detectedEl.classList.add("hidden");
      }

      const items = data.results || [];
      if (!items.length) {
        resultsEl.innerHTML = `<div class="empty-state"><p>Không tìm thấy điều luật phù hợp. Hãy thử nạp văn bản hoặc nới lỏng bộ lọc.</p></div>`;
        return;
      }

      resultsEl.innerHTML = items.map((ctx, i) => {
        const src = SOURCE_LABELS[ctx.retrieval_source] || { text: ctx.retrieval_source, cls: "badge-neutral" };
        const loc = [ctx.chapter_title, ctx.section_title].filter(Boolean).join(" › ");
        return `
          <article class="article-card">
            <div class="article-card-top">
              <div>
                <div class="article-heading">#${i + 1}. ${escapeHtml(ctx.article_heading)}</div>
                <div class="article-meta">
                  <strong>${escapeHtml(ctx.doc_title)}</strong> (${escapeHtml(ctx.doc_number)})
                  ${loc ? ` · ${escapeHtml(loc)}` : ""}
                </div>
              </div>
              <div class="article-badges">
                <span class="badge ${src.cls}">${escapeHtml(src.text)}</span>
                <span class="badge badge-neutral">Score: ${Number(ctx.score).toFixed(4)}</span>
                <span class="badge ${ctx.status.includes("Hết") ? "badge-crimson" : "badge-emerald"}">${escapeHtml(ctx.status)}</span>
              </div>
            </div>

            ${(ctx.referenced_from?.length || ctx.amended_by?.length || ctx.guided_by?.length) ? `
              <div class="article-alerts">
                ${ctx.referenced_from?.length ? `<div class="alert-pill info">🔗 Được dẫn chiếu từ: ${escapeHtml(ctx.referenced_from.join(", "))}</div>` : ""}
                ${ctx.amended_by?.length ? `<div class="alert-pill warn">⚠️ Sửa đổi / thay thế bởi: ${escapeHtml(ctx.amended_by.join(", "))}</div>` : ""}
                ${ctx.guided_by?.length ? `<div class="alert-pill info">📘 Văn bản hướng dẫn: ${escapeHtml(ctx.guided_by.join(", "))}</div>` : ""}
              </div>
            ` : ""}

            <div class="article-content">${escapeHtml(ctx.content)}</div>

            <div class="article-footer">
              <code>${escapeHtml(ctx.article_id)}</code>
              <button type="button" class="btn btn-ghost btn-sm inspect-graph-btn" data-node="${escapeHtml(ctx.article_id)}">
                Xem Đồ thị Neo4j →
              </button>
            </div>
          </article>
        `;
      }).join("");

      $$(".inspect-graph-btn", resultsEl).forEach((b) => {
        b.addEventListener("click", () => {
          switchTab("graph");
          openGraphArticle(b.dataset.node);
        });
      });
    } catch (err) {
      resultsEl.innerHTML = `<div class="empty-state"><p style="color:var(--crimson)">Lỗi tra cứu: ${escapeHtml(err.message)}</p></div>`;
      showToast(`Lỗi tra cứu: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Tra cứu";
    }
  });

  // ==================== GRAPH INSPECTOR ====================
  function buildGraphSvg(data) {
    const art = data.article;
    const incoming = data.incoming_relations || [];
    const outgoing = data.outgoing_relations || [];

    const maxSide = Math.max(incoming.length, outgoing.length, 1);
    const height = Math.max(340, maxSide * 68 + 60);
    const width = 860;
    const cx = width / 2;
    const cy = height / 2;

    const svgParts = [
      `<svg class="graph-svg" viewBox="0 0 ${width} ${height}" style="height:${height}px" xmlns="http://www.w3.org/2000/svg">`,
      `<defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b" />
        </marker>
      </defs>`,
    ];

    const truncate = (s, n) => (s && s.length > n ? s.slice(0, n - 1) + "…" : s || "");

    // Incoming nodes (left column)
    incoming.forEach((rel, idx) => {
      const y = ((idx + 1) * height) / (incoming.length + 1);
      const nx = 145;
      const color = REL_COLORS[rel.relation_type] || "#475569";
      svgParts.push(`
        <line x1="${nx + 105}" y1="${y}" x2="${cx - 118}" y2="${cy}" stroke="${color}" stroke-width="1.8" marker-end="url(#arrow)" opacity="0.8" />
        <text x="${(nx + 105 + cx - 118) / 2}" y="${(y + cy) / 2 - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="${color}">${escapeHtml(rel.relation_type)}</text>
        <g class="graph-node" data-label="${escapeHtml(rel.label)}" data-node="${escapeHtml(rel.node_id)}">
          <rect x="${nx - 105}" y="${y - 24}" width="210" height="48" rx="10" fill="#ffffff" stroke="${color}" stroke-width="1.6" />
          <text x="${nx}" y="${y - 5}" text-anchor="middle" font-size="11" font-weight="700" fill="#102542">${escapeHtml(truncate(rel.heading || rel.node_id, 28))}</text>
          <text x="${nx}" y="${y + 13}" text-anchor="middle" font-size="10" fill="#64748b">${escapeHtml(rel.label)} · ${escapeHtml(rel.doc_number || rel.node_id)}</text>
        </g>
      `);
    });

    // Outgoing nodes (right column)
    outgoing.forEach((rel, idx) => {
      const y = ((idx + 1) * height) / (outgoing.length + 1);
      const nx = width - 145;
      const color = REL_COLORS[rel.relation_type] || "#475569";
      svgParts.push(`
        <line x1="${cx + 118}" y1="${cy}" x2="${nx - 105}" y2="${y}" stroke="${color}" stroke-width="1.8" marker-end="url(#arrow)" opacity="0.8" />
        <text x="${(cx + 118 + nx - 105) / 2}" y="${(y + cy) / 2 - 5}" text-anchor="middle" font-size="10" font-weight="700" fill="${color}">${escapeHtml(rel.relation_type)}</text>
        <g class="graph-node" data-label="${escapeHtml(rel.label)}" data-node="${escapeHtml(rel.node_id)}">
          <rect x="${nx - 105}" y="${y - 24}" width="210" height="48" rx="10" fill="#ffffff" stroke="${color}" stroke-width="1.6" />
          <text x="${nx}" y="${y - 5}" text-anchor="middle" font-size="11" font-weight="700" fill="#102542">${escapeHtml(truncate(rel.heading || rel.node_id, 28))}</text>
          <text x="${nx}" y="${y + 13}" text-anchor="middle" font-size="10" fill="#64748b">${escapeHtml(rel.label)} · ${escapeHtml(rel.doc_number || rel.node_id)}</text>
        </g>
      `);
    });

    // Center Article node
    svgParts.push(`
      <g>
        <rect x="${cx - 115}" y="${cy - 36}" width="230" height="72" rx="14" fill="#102542" stroke="#d5a74a" stroke-width="2.5" />
        <text x="${cx}" y="${cy - 10}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">${escapeHtml(truncate(art.heading, 28))}</text>
        <text x="${cx}" y="${cy + 9}" text-anchor="middle" font-size="10.5" fill="#e4bd6b">${escapeHtml(art.doc_number)}</text>
        <text x="${cx}" y="${cy + 25}" text-anchor="middle" font-size="9.5" fill="#9cb0cc">${escapeHtml(art.node_id)}</text>
      </g>
    `);

    svgParts.push("</svg>");
    return svgParts.join("");
  }

  async function openGraphArticle(nodeId) {
    if (!nodeId) return;
    $("#graphNodeInput").value = nodeId;
    const workspace = $("#graphWorkspace");
    workspace.innerHTML = `<div class="empty-state"><p>Đang tải đồ thị cho <code>${escapeHtml(nodeId)}</code>...</p></div>`;

    try {
      const res = await fetch(`/api/v1/graph/article/${encodeURIComponent(nodeId)}`);
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const art = data.article;

      const renderRelList = (list, emptyText) => {
        if (!list.length) return `<p style="font-size:0.84rem;color:var(--text-muted);margin-top:8px;">${emptyText}</p>`;
        return `<div class="rel-list">${list.map((r) => {
          const isArt = r.label === "Article";
          return `
            <div class="rel-item ${isArt ? "clickable" : ""}" ${isArt ? `data-node="${escapeHtml(r.node_id)}"` : ""}>
              <div>
                <div><strong>${escapeHtml(r.heading || r.node_id)}</strong></div>
                <div style="font-size:0.76rem;color:var(--text-muted)">${escapeHtml(r.label)} · <code>${escapeHtml(r.node_id)}</code></div>
              </div>
              <span class="badge badge-indigo">${escapeHtml(r.relation_type)}</span>
            </div>
          `;
        }).join("")}</div>`;
      };

      workspace.innerHTML = `
        <div class="graph-canvas-card">
          <div class="card-header">
            <h3>Sơ đồ quan hệ 1-hop trên Neo4j</h3>
            <span class="badge badge-neutral">Nhấn vào node Article để điều hướng</span>
          </div>
          <div class="graph-svg-wrap">${buildGraphSvg(data)}</div>
        </div>

        <div class="graph-details-grid">
          <div class="card">
            <div class="card-header">
              <h3>${escapeHtml(art.heading)}</h3>
              <span class="badge badge-emerald">${escapeHtml(art.status)}</span>
            </div>
            <p class="card-desc">
              <strong>${escapeHtml(art.doc_title)}</strong> (${escapeHtml(art.doc_number)})
              ${art.chapter_title ? `<br/>${escapeHtml(art.chapter_title)}` : ""}
              ${art.section_title ? ` › ${escapeHtml(art.section_title)}` : ""}
            </p>
            <div class="article-content" style="max-height:360px">${escapeHtml(art.full_text)}</div>
          </div>

          <div class="card">
            <h3>Cạnh đi ra (Outgoing · ${data.outgoing_relations.length})</h3>
            ${renderRelList(data.outgoing_relations, "Không có cạnh đi ra.")}
            <h3 style="margin-top:18px;">Cạnh đi vào (Incoming · ${data.incoming_relations.length})</h3>
            ${renderRelList(data.incoming_relations, "Chưa có Điều/Văn bản nào trỏ tới Điều này.")}
          </div>
        </div>
      `;

      $$(".graph-node[data-label='Article'], .rel-item.clickable", workspace).forEach((el) => {
        el.addEventListener("click", () => openGraphArticle(el.dataset.node));
      });
    } catch (err) {
      workspace.innerHTML = `<div class="empty-state"><p style="color:var(--crimson)">${escapeHtml(err.message)}</p></div>`;
      showToast(err.message, "error");
    }
  }

  $("#graphForm").addEventListener("submit", (e) => {
    e.preventDefault();
    openGraphArticle($("#graphNodeInput").value.trim());
  });

  // ==================== INGESTION ====================
  const dropzone = $("#dropzone");
  const fileInput = $("#fileInput");
  const dropzoneLabel = $("#dropzoneLabel");
  let selectedFile = null;

  function setSelectedFile(file) {
    selectedFile = file || null;
    if (selectedFile) {
      dropzoneLabel.innerHTML = `Đã chọn: <strong>${escapeHtml(selectedFile.name)}</strong> (${(selectedFile.size / 1024).toFixed(1)} KB)`;
    } else {
      dropzoneLabel.innerHTML = `Kéo thả file vào đây hoặc <span>chọn file</span>`;
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => setSelectedFile(fileInput.files[0]));

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files?.length) {
      setSelectedFile(e.dataTransfer.files[0]);
    }
  });

  function showIngestSummary(results) {
    const box = $("#ingestResult");
    box.classList.remove("hidden");
    const list = Array.isArray(results) ? results : [results];
    box.innerHTML = list.map((r) => `
      <div>
        <strong>✓ [${escapeHtml(r.number)}] ${escapeHtml(r.title)}</strong><br/>
        ${r.chapters_count} Chương · ${r.sections_count} Mục · ${r.articles_count} Điều · ${r.clauses_count} Khoản/Điểm · ${r.relations_count} Cạnh Graph
      </div>
    `).join("<hr style='border:none;border-top:1px solid #99f6e4;margin:8px 0'/>");
  }

  $("#uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      showToast("Vui lòng chọn file văn bản trước khi nạp", "error");
      return;
    }

    const btn = $("#uploadBtn");
    btn.disabled = true;
    btn.textContent = "Đang chuẩn hóa & nạp vào Neo4j + Qdrant...";

    try {
      const fd = new FormData(e.target);
      fd.set("file", selectedFile);

      const res = await fetch("/api/v1/ingest/file", { method: "POST", body: fd });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      showIngestSummary(data);
      showToast(`Đã nạp thành công: ${data.number}`, "success");
      setSelectedFile(null);
      e.target.reset();
      loadDocuments();
    } catch (err) {
      showToast(`Lỗi nạp file: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Nạp văn bản vào hệ thống";
    }
  });

  $("#pathIngestForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const pathVal = $("#localPathInput").value.trim();
    if (!pathVal) return;

    const btn = $("#pathIngestBtn");
    btn.disabled = true;
    btn.textContent = "Đang xử lý & Embedding...";

    try {
      const res = await fetch("/api/v1/ingest/path", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path: pathVal }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      showIngestSummary(data);
      showToast(`Đã nạp xong ${data.length} văn bản!`, "success");
      loadDocuments();
    } catch (err) {
      showToast(`Lỗi nạp đường dẫn: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Nạp từ đường dẫn này";
    }
  });

  // ==================== TÍNH NĂNG B: RÀ SOÁT TÀI LIỆU DOANH NGHIỆP ====================
  const reviewDropzone = $("#reviewDropzone");
  const reviewFilesInput = $("#reviewFilesInput");
  if (reviewDropzone && reviewFilesInput) {
    reviewDropzone.addEventListener("click", () => reviewFilesInput.click());
    reviewFilesInput.addEventListener("change", () => {
      const count = reviewFilesInput.files.length;
      $("#reviewDropLabel").innerHTML = count
        ? `Đã chọn <strong>${count} file</strong> để rà soát`
        : `Chọn hoặc kéo thả 1 hay nhiều file văn bản doanh nghiệp <span>tại đây</span>`;
    });
  }

  $("#reviewForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const files = reviewFilesInput?.files;
    if (!files || !files.length) {
      showToast("Vui lòng chọn ít nhất 1 file văn bản doanh nghiệp!", "error");
      return;
    }
    const btn = $("#runReviewBtn");
    btn.disabled = true;
    btn.textContent = "Đang đọc, chấm điểm Format & rà soát xung đột...";

    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    fd.append("style_profile_id", $("#reviewStyleProfile").value);
    fd.append("check_enterprise_policy", $("#reviewCheckEnterprise").checked ? "true" : "false");

    try {
      const res = await fetch("/api/v1/review/analyze", { method: "POST", body: fd });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const report = await res.json();
      renderReviewReport(report);
      showToast(`Hoàn tất rà soát ${report.files_count} file (Mức rủi ro: ${report.overall_risk_level})`, "success");
    } catch (err) {
      showToast(`Lỗi rà soát: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Phân tích & Rà soát Hồ sơ";
    }
  });

  const ERROR_TYPE_LABELS = {
    thua_dau_cach: "Thừa dấu cách / khoảng trắng",
    cach_truoc_dau_cau: "Khoảng trắng thừa trước dấu câu",
    thieu_cach_sau_dau_cau: "Thiếu dấu cách sau dấu câu",
    lap_tu: "Lỗi lặp từ liên tiếp",
    ngoac_khong_dong: "Lỗi ngoặc đơn không đóng/mở",
    placeholder_chua_dien: "Biến / Chỗ trống chưa điền",
    spelling: "Lỗi chính tả",
    grammar: "Lỗi ngữ pháp / cấu trúc câu",
    wording: "Diễn đạt / Dùng từ chưa chuẩn",
    logic: "Mâu thuẫn logic / số liệu",
    missing: "Thiếu thông tin cần thiết",
    conflict: "Xung đột Pháp luật / Chính sách",
  };

  function buildAnnotatedDocHtml(docText, annotations, appliedFixes) {
    if (!docText) return "<em>Không có nội dung văn bản để hiển thị.</em>";
    // Sắp xếp theo start tăng dần, bỏ qua các span chồng lấn nhau để không làm gãy HTML
    const sorted = annotations
      .filter((a) => a.start >= 0 && a.end > a.start && a.end <= docText.length)
      .sort((a, b) => a.start - b.start || b.end - a.end);

    let html = "";
    let cursor = 0;
    for (const ann of sorted) {
      if (ann.start < cursor) continue;
      if (ann.start > cursor) {
        html += escapeHtml(docText.slice(cursor, ann.start));
      }
      if (appliedFixes && appliedFixes[ann.uid] !== undefined) {
        html += `<span class="hl-fixed" data-uid="${escapeHtml(ann.uid)}" title="Đã áp dụng sửa mẫu">${escapeHtml(appliedFixes[ann.uid])}</span>`;
      } else {
        const snippet = docText.slice(ann.start, ann.end);
        html += `<mark class="hl-err hl-${escapeHtml(ann.cssType)}" data-uid="${escapeHtml(ann.uid)}" title="${escapeHtml(ann.title)}">${escapeHtml(snippet)}</mark>`;
      }
      cursor = ann.end;
    }
    if (cursor < docText.length) {
      html += escapeHtml(docText.slice(cursor));
    }
    return html;
  }

  function renderReviewReport(report) {
    const wrap = $("#reviewResultWrap");
    wrap.classList.remove("hidden");
    const riskCls = report.overall_risk_level === "HIGH" ? "badge-danger" : report.overall_risk_level === "MEDIUM" ? "badge-warn" : "badge-ok";

    let html = `
      <div class="card" style="margin-bottom:16px;">
        <div class="card-header">
          <h3>Báo cáo Rà soát #${escapeHtml(report.review_id)}</h3>
          <span class="badge ${riskCls}">Rủi ro tổng thể: ${escapeHtml(report.overall_risk_level)}</span>
        </div>
    `;

    const fileContexts = [];

    (report.file_results || []).forEach((fr, fIdx) => {
      const fmt = fr.format_report;
      const mechList = fr.mechanical_findings || [];
      const spellList = fr.spelling_findings || [];
      const textRevList = fr.text_review_findings || [];
      const docText = fr.document_text || "";

      // Gom toàn bộ lỗi có tọa độ [start, end] để khoanh vùng trực tiếp trên văn bản
      const annotations = [];
      mechList.forEach((mf, idx) => {
        annotations.push({
          uid: `f${fIdx}_m_${idx}`,
          start: mf.start,
          end: mf.end,
          cssType: mf.type,
          title: ERROR_TYPE_LABELS[mf.rule_code] || mf.rule_code,
          ruleCode: mf.rule_code,
          severity: mf.severity,
          reason: mf.message,
          quote: docText.slice(mf.start, mf.end) || mf.excerpt,
          suggest: mf.suggest,
          canApplyFix: true,
        });
      });
      spellList.concat(textRevList).forEach((tf, idx) => {
        annotations.push({
          uid: `f${fIdx}_t_${idx}`,
          start: tf.start,
          end: tf.end,
          cssType: tf.type,
          title: ERROR_TYPE_LABELS[tf.type] || tf.type,
          ruleCode: `${tf.type} (${tf.source})`,
          severity: tf.severity,
          reason: tf.reason,
          quote: tf.quote,
          suggest: tf.suggest,
          canApplyFix: Boolean(tf.suggest),
        });
      });
      (fr.conflict_findings || []).forEach((cf, idx) => {
        if ((cf.severity === "CONFLICT" || cf.severity === "WARNING") && cf.clause_excerpt && docText) {
          const pos = docText.indexOf(cf.clause_excerpt.slice(0, 60));
          if (pos !== -1) {
            annotations.push({
              uid: `f${fIdx}_c_${idx}`,
              start: pos,
              end: pos + Math.min(cf.clause_excerpt.length, 140),
              cssType: "conflict",
              title: `${ERROR_TYPE_LABELS.conflict} (${cf.legal_basis || "Pháp luật"})`,
              ruleCode: cf.legal_basis || cf.severity,
              severity: cf.severity,
              reason: cf.explanation,
              quote: cf.clause_excerpt,
              suggest: cf.suggested_revision,
              canApplyFix: Boolean(cf.suggested_revision),
            });
          }
        }
      });

      fileContexts.push({ fIdx, docText, annotations, appliedFixes: {} });

      const totalInline = annotations.length;

      html += `
        <div style="border-top:1px solid var(--border); padding-top:14px; margin-top:14px;">
          <h4 style="color:var(--navy); margin-bottom:8px;">📄 ${escapeHtml(fr.filename)} <span class="badge badge-neutral">${escapeHtml(fr.doc_type_guess)}</span></h4>
          <div class="review-summary-grid">
            <div class="metric-box"><div class="metric-label">Điểm Cấu trúc &amp; Trình bày</div><div class="metric-value">${fmt.score}/100</div></div>
            <div class="metric-box"><div class="metric-label">Lỗi được khoanh vùng trên văn bản</div><div class="metric-value">${totalInline}</div></div>
            <div class="metric-box"><div class="metric-label">Đối chiếu Pháp luật &amp; Chính sách</div><div class="metric-value">${fr.conflict_findings.length}</div></div>
          </div>
          <p style="font-size:0.9rem; line-height:1.6; margin-bottom:10px;"><strong>Tóm tắt:</strong> ${escapeHtml(fr.executive_summary)}</p>
      `;

      if (docText) {
        html += `
          <div style="margin:12px 0 6px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <h5 style="margin:0;">Văn bản &amp; Khoanh vùng lỗi trực tiếp (Nhấn vào vùng tô màu để xem lỗi và cách sửa):</h5>
            <div class="err-legend">
              <span class="err-legend-item"><span class="err-swatch" style="background:#fef3c7;border:1px solid #d97706;"></span>Chính tả / Cơ học</span>
              <span class="err-legend-item"><span class="err-swatch" style="background:#f3e8ff;border:1px solid #7c3aed;"></span>Chỗ trống / Placeholder</span>
              <span class="err-legend-item"><span class="err-swatch" style="background:#dbeafe;border:1px solid #2563eb;"></span>Diễn đạt / Thiếu ý</span>
              <span class="err-legend-item"><span class="err-swatch" style="background:#fee2e2;border:1px solid #dc2626;"></span>Ngữ pháp / Logic / Xung đột</span>
            </div>
          </div>
          <div class="doc-annotate-layout">
            <div class="doc-viewer-box" id="docViewer_${fIdx}">${buildAnnotatedDocHtml(docText, annotations, {})}</div>
            <div class="err-inspector-card" id="errInspector_${fIdx}">
              <p style="font-size:0.86rem;color:var(--text-muted);margin:0;">
                ${totalInline ? "👆 Nhấn vào một đoạn được khoanh màu bên trái để xem tên lỗi, lý do và cách sửa đề xuất." : "✅ Không phát hiện lỗi chính tả, cơ học hay diễn đạt nào trên văn bản."}
              </p>
            </div>
          </div>
        `;
      }

      if (fmt.skipped_groups && fmt.skipped_groups.length) {
        html += `<div class="article-alerts" style="margin-bottom:10px;">${fmt.skipped_groups.map((sg) => `<div class="alert-pill info">ℹ️ Bỏ qua nhóm <code>${escapeHtml(sg.group)}</code> (${escapeHtml(sg.status)}): ${escapeHtml(sg.reason)}</div>`).join("")}</div>`;
      }

      if (fmt.issues.length) {
        html += `<details open style="margin:10px 0;"><summary style="cursor:pointer;font-weight:600;color:var(--navy);">Chi tiết Cấu trúc, Nhất quán, Lùi đầu dòng &amp; Thể thức (${fmt.issues.length} mục)</summary><div style="margin-top:8px;">`;
        fmt.issues.forEach((iss, iIdx) => {
          html += `
            <div class="finding-card sev-${escapeHtml(iss.severity)}">
              <div class="finding-head"><strong>${escapeHtml(iss.rule_code)} · ${escapeHtml(iss.location)}</strong><span class="badge badge-neutral">${escapeHtml(iss.severity)}</span></div>
              <div style="font-size:0.86rem;">${escapeHtml(iss.message)}</div>
              ${iss.suggestion ? `<div style="font-size:0.82rem;color:var(--emerald);margin-top:4px;">💡 Gợi ý: ${escapeHtml(iss.suggestion)}</div>` : ""}
            </div>
          `;
        });
        html += `</div></details>`;
      }

      if (fr.conflict_findings.length) {
        html += `<details open style="margin:10px 0;"><summary style="cursor:pointer;font-weight:600;color:var(--navy);">Đối chiếu Xung đột Pháp luật &amp; Chính sách Nội bộ (${fr.conflict_findings.length} mục)</summary><div style="margin-top:8px;">`;
        fr.conflict_findings.forEach((cf) => {
          html += `
            <div class="finding-card sev-${escapeHtml(cf.severity)}">
              <div class="finding-head">
                <strong>${escapeHtml(cf.clause_id || "Điều khoản")} · ${escapeHtml(cf.legal_basis)}</strong>
                <span class="badge ${cf.severity === "CONFLICT" ? "badge-danger" : cf.severity === "COMPLIANT" ? "badge-ok" : "badge-warn"}">${escapeHtml(cf.severity)}</span>
              </div>
              ${cf.clause_excerpt ? `<div class="finding-excerpt">"${escapeHtml(cf.clause_excerpt)}"</div>` : ""}
              <div style="font-size:0.86rem;">${escapeHtml(cf.explanation)}</div>
              ${cf.suggested_revision ? `<div style="font-size:0.82rem;color:var(--navy);margin-top:4px;">✍️ Đề xuất sửa: ${escapeHtml(cf.suggested_revision)}</div>` : ""}
            </div>
          `;
        });
        html += `</div></details>`;
      }
      html += `</div>`;
    });

    if (report.cross_document_findings && report.cross_document_findings.length) {
      html += `<h4 style="margin-top:16px;color:var(--crimson);">Đối chiếu chéo giữa các file đính kèm:</h4>`;
      report.cross_document_findings.forEach((cf) => {
        html += `
          <div class="finding-card sev-${escapeHtml(cf.severity)}">
            <div class="finding-head"><strong>${escapeHtml(cf.clause_id)}</strong><span class="badge badge-danger">${escapeHtml(cf.severity)}</span></div>
            <div class="finding-excerpt">${escapeHtml(cf.clause_excerpt)}</div>
            <div style="font-size:0.86rem;">${escapeHtml(cf.explanation)}</div>
          </div>
        `;
      });
    }

    html += `</div>`;
    wrap.innerHTML = html;

    // Gắn sự kiện click trực tiếp vào từng vùng lỗi trên văn bản
    fileContexts.forEach((ctx) => {
      const viewer = $(`#docViewer_${ctx.fIdx}`);
      const inspector = $(`#errInspector_${ctx.fIdx}`);
      if (!viewer || !inspector) return;

      const selectAnnotation = (uid) => {
        const ann = ctx.annotations.find((a) => a.uid === uid);
        if (!ann) return;

        viewer.querySelectorAll(".hl-err.active").forEach((el) => el.classList.remove("active"));
        const targetEl = viewer.querySelector(`[data-uid="${uid}"]`);
        if (targetEl) targetEl.classList.add("active");

        const isFixed = ctx.appliedFixes[uid] !== undefined;
        inspector.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">
            <strong style="color:var(--navy);font-size:0.95rem;">${escapeHtml(ann.title)}</strong>
            <span class="badge ${ann.severity === "CONFLICT" ? "badge-danger" : "badge-warn"}">${escapeHtml(ann.severity)}</span>
          </div>
          <div style="font-size:0.78rem;color:var(--text-muted);margin-bottom:8px;">Mã rule: <code>${escapeHtml(ann.ruleCode)}</code></div>
          <div class="finding-excerpt" style="margin-bottom:10px;">"${escapeHtml(ann.quote)}"</div>
          <p style="font-size:0.86rem;line-height:1.55;margin-bottom:10px;"><strong>Lý do:</strong> ${escapeHtml(ann.reason)}</p>
          <div style="background:#eaf7ef;border:1px solid #bae6c9;border-radius:6px;padding:10px;margin-bottom:12px;">
            <div style="font-size:0.78rem;font-weight:700;color:#15803d;margin-bottom:3px;">✍️ Cách sửa đề xuất:</div>
            <div style="font-size:0.88rem;color:#14532d;font-weight:600;">${escapeHtml(ann.suggest === "" ? "(Xóa bỏ khoảng trắng/ký tự thừa)" : (ann.suggest || "Xem lại nội dung câu này"))}</div>
          </div>
          ${
            ann.canApplyFix
              ? `<button type="button" class="btn btn-primary btn-full" id="applyFixBtn_${uid}">${isFixed ? "↩ Khôi phục bản gốc" : "✅ Thử áp dụng sửa lên văn bản"}</button>`
              : ""
          }
        `;

        if (ann.canApplyFix) {
          const fixBtn = $(`#applyFixBtn_${uid}`);
          fixBtn?.addEventListener("click", () => {
            if (ctx.appliedFixes[uid] !== undefined) {
              delete ctx.appliedFixes[uid];
            } else {
              ctx.appliedFixes[uid] = ann.suggest;
            }
            viewer.innerHTML = buildAnnotatedDocHtml(ctx.docText, ctx.annotations, ctx.appliedFixes);
            selectAnnotation(uid);
          });
        }
      };

      viewer.addEventListener("click", (ev) => {
        const mark = ev.target.closest("[data-uid]");
        if (mark) {
          selectAnnotation(mark.dataset.uid);
        }
      });

      // Tự động chọn sẵn lỗi đầu tiên để người dùng thấy ngay cách hoạt động
      if (ctx.annotations.length > 0) {
        selectAnnotation(ctx.annotations[0].uid);
      }
    });
  }

  // ==================== TÍNH NĂNG C & KHO 2/3 ====================
  let cachedTemplates = [];

  async function loadEnterpriseDocs() {
    const listEl = $("#entDocsList");
    if (!listEl) return;
    try {
      const res = await fetch("/api/v1/enterprise/documents");
      const data = await res.json();
      const docs = data.documents || [];
      $("#entDocsCount").textContent = `${docs.length} tài liệu`;
      if (!docs.length) {
        listEl.innerHTML = `<div class="empty-state"><p>Chưa có tài liệu doanh nghiệp nào.</p></div>`;
        return;
      }
      listEl.innerHTML = docs
        .map(
          (d) => `
          <div class="finding-card sev-COMPLIANT" style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
            <div>
              <strong>${escapeHtml(d.title)}</strong> <span class="badge badge-teal">${escapeHtml(d.doc_code || "v" + d.version)}</span>
              <div style="font-size:0.78rem;color:var(--text-muted);">${escapeHtml(d.category)} · ${escapeHtml(d.department)} · ${d.sections_count} mục / ${d.clauses_count} đoạn · <em>${escapeHtml(d.status)}</em></div>
            </div>
            <button type="button" class="btn btn-sm" onclick="window.__deleteEntDoc('${escapeHtml(d.doc_id)}')">Xóa</button>
          </div>`
        )
        .join("");
    } catch (_) {
      listEl.innerHTML = `<div class="empty-state"><p>Không tải được danh sách tài liệu DN.</p></div>`;
    }
  }

  window.__deleteEntDoc = async (docId) => {
    await fetch(`/api/v1/enterprise/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    showToast("Đã xóa tài liệu doanh nghiệp", "success");
    loadEnterpriseDocs();
  };

  async function loadTemplates() {
    const listEl = $("#tplList");
    const selEl = $("#draftTemplateSelect");
    try {
      const res = await fetch("/api/v1/templates");
      const data = await res.json();
      cachedTemplates = data.templates || [];
      if ($("#tplCount")) $("#tplCount").textContent = `${cachedTemplates.length} mẫu`;
      if (selEl) {
        const curVal = selEl.value;
        selEl.innerHTML = `<option value="">-- Tự động chọn Template phù hợp nhất --</option>` +
          cachedTemplates.map((t) => `<option value="${escapeHtml(t.template_id)}">${escapeHtml(t.name)} (${escapeHtml(t.category)})</option>`).join("");
        selEl.value = curVal;
      }
      if (listEl) {
        if (!cachedTemplates.length) {
          listEl.innerHTML = `<div class="empty-state"><p>Chưa có mẫu văn bản nào.</p></div>`;
          return;
        }
        listEl.innerHTML = cachedTemplates
          .map(
            (t) => `
            <div class="finding-card" style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
              <div>
                <strong>${escapeHtml(t.name)}</strong> <span class="badge badge-gold">${escapeHtml(t.category)}</span>
                <div style="font-size:0.78rem;color:var(--text-muted);">${t.variables_schema.length} biến điền: ${escapeHtml(t.variables_schema.map((v) => v.key).join(", ") || "Không có")}</div>
              </div>
              <button type="button" class="btn btn-sm" onclick="window.__deleteTpl('${escapeHtml(t.template_id)}')">Xóa</button>
            </div>`
          )
          .join("");
      }
    } catch (_) {}
  }

  window.__deleteTpl = async (tplId) => {
    await fetch(`/api/v1/templates/${encodeURIComponent(tplId)}`, { method: "DELETE" });
    showToast("Đã xóa mẫu văn bản", "success");
    loadTemplates();
  };

  $("#draftTemplateSelect")?.addEventListener("change", () => {
    const tid = $("#draftTemplateSelect").value;
    const container = $("#draftDynamicVars");
    const tpl = cachedTemplates.find((t) => t.template_id === tid);
    if (!tpl || !tpl.variables_schema.length) {
      container.innerHTML = "";
      return;
    }
    container.innerHTML = tpl.variables_schema
      .map(
        (v) => `
        <div class="var-field">
          <label>${escapeHtml(v.label)} (${escapeHtml(v.key)})${v.required ? " *" : ""}</label>
          <input type="text" class="input-sm draft-var-input" data-key="${escapeHtml(v.key)}" placeholder="Để trống nếu muốn AI tự trích từ mô tả" />
        </div>`
      )
      .join("");
  });

  $("#draftForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("#runDraftBtn");
    btn.disabled = true;
    btn.textContent = "Đang trích xuất dữ liệu & soạn thảo...";

    const vars = {};
    document.querySelectorAll(".draft-var-input").forEach((inp) => {
      if (inp.value.trim()) vars[inp.dataset.key] = inp.value.trim();
    });

    const payload = {
      template_id: $("#draftTemplateSelect").value || null,
      user_prompt: $("#draftPromptInput").value.trim(),
      variables: vars,
      run_compliance_check: $("#draftComplianceCheck").checked,
    };

    try {
      const res = await fetch("/api/v1/draft", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      const wrap = $("#draftResultWrap");
      wrap.classList.remove("hidden");

      if (data.status === "NEEDS_MORE_INFO") {
        // Tự động hiển thị các trường còn thiếu để người dùng điền bổ sung
        const container = $("#draftDynamicVars");
        container.innerHTML = data.missing_required_variables
          .map(
            (v) => `
            <div class="var-field">
              <label>${escapeHtml(v.label)} (${escapeHtml(v.key)}) *</label>
              <input type="text" class="input-sm draft-var-input" data-key="${escapeHtml(v.key)}" value="${escapeHtml(data.extracted_variables[v.key] || "")}" placeholder="Vui lòng nhập bổ sung..." />
            </div>`
          )
          .join("");
        wrap.innerHTML = `<div class="card"><p style="color:var(--amber);font-weight:600;">⚠️ Mẫu "${escapeHtml(data.template_name)}" còn thiếu ${data.missing_required_variables.length} thông tin bắt buộc. Vui lòng điền thêm ở các ô phía trên rồi bấm Soạn thảo lại.</p></div>`;
      } else {
        const warnsHtml = (data.compliance_warnings || []).length
          ? `<div class="article-alerts" style="margin-bottom:10px;">${data.compliance_warnings.map((w) => `<div class="alert-pill warn">⚠️ ${escapeHtml(w)}</div>`).join("")}</div>`
          : `<div class="alert-pill" style="background:#eaf7ef;color:#15803d;margin-bottom:10px;">✅ Không phát hiện cảnh báo xung đột pháp luật.</div>`;

        wrap.innerHTML = `
          <div class="card">
            <div class="card-header">
              <h3>Dự thảo: ${escapeHtml(data.template_name)}</h3>
              <a href="${escapeHtml(data.download_url)}" class="btn btn-primary" download>⬇ Tải file .docx</a>
            </div>
            ${warnsHtml}
            <div class="draft-preview-box">${escapeHtml(data.preview_text)}</div>
          </div>
        `;
        showToast("Đã tạo xong file dự thảo .docx!", "success");
      }
    } catch (err) {
      showToast(`Lỗi soạn thảo: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Soạn thảo Văn bản";
    }
  });

  $("#entUploadForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("#entFileInput").files[0];
    if (!file) return;
    const btn = $("#entUploadBtn");
    btn.disabled = true;
    const fd = new FormData();
    fd.append("file", file);
    if ($("#entTitleInput").value.trim()) fd.append("title", $("#entTitleInput").value.trim());
    fd.append("doc_code", $("#entCodeInput").value.trim());
    fd.append("category", $("#entCategoryInput").value.trim());
    fd.append("department", $("#entDeptInput").value.trim());
    fd.append("version", $("#entVersionInput").value.trim());
    if ($("#entSupersedesInput").value.trim()) fd.append("supersedes_doc_ids", $("#entSupersedesInput").value.trim());
    try {
      const res = await fetch("/api/v1/enterprise/ingest", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
      showToast("Đã nạp tài liệu doanh nghiệp vào PostgreSQL + Qdrant + Neo4j!", "success");
      $("#entUploadForm").reset();
      loadEnterpriseDocs();
    } catch (err) {
      showToast(`Lỗi nạp tài liệu DN: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  $("#tplUploadForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = $("#tplFileInput").files[0];
    if (!file) return;
    const btn = $("#tplUploadBtn");
    btn.disabled = true;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", $("#tplNameInput").value.trim());
    fd.append("category", $("#tplCategoryInput").value.trim());
    fd.append("description", $("#tplDescInput").value.trim());
    try {
      const res = await fetch("/api/v1/templates/upload", { method: "POST", body: fd });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `HTTP ${res.status}`);
      const tpl = await res.json();
      showToast(`Đã lưu template "${tpl.name}" (${tpl.variables_schema.length} biến điền)!`, "success");
      $("#tplUploadForm").reset();
      loadTemplates();
    } catch (err) {
      showToast(`Lỗi lưu template: ${err.message}`, "error");
    } finally {
      btn.disabled = false;
    }
  });

  // ==================== QUẢN LÝ ĐOẠN CHAT (SIDEBAR) ====================
  function renderChatSessionList() {
    const listEl = $("#chatSessionList");
    if (!listEl) return;
    if (!state.sessions.length) {
      listEl.innerHTML = `<div class="session-empty">Chưa có lịch sử chat</div>`;
      return;
    }
    listEl.innerHTML = state.sessions
      .map(
        (s) => `
        <div class="session-item ${s.session_id === state.currentSessionId ? "active" : ""}" data-sid="${escapeHtml(s.session_id)}">
          <span class="session-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
          <span class="session-actions">
            <button type="button" class="session-act-btn" data-act="rename" data-sid="${escapeHtml(s.session_id)}" title="Đổi tên">✎</button>
            <button type="button" class="session-act-btn delete-btn" data-act="delete" data-sid="${escapeHtml(s.session_id)}" title="Xóa đoạn chat">🗑️</button>
          </span>
        </div>`
      )
      .join("");
  }

  async function loadChatSessions() {
    try {
      const res = await fetch("/api/v1/chat/sessions");
      if (!res.ok) return;
      const data = await res.json();
      state.sessions = data.sessions || [];
      renderChatSessionList();
    } catch (_) {}
  }

  async function saveCurrentChatSession() {
    if (!state.chatRecords.length) return;
    try {
      await fetch("/api/v1/chat/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: state.currentSessionId,
          title: state.currentSessionTitle,
          knowledge_scope: $("#chatKnowledgeScope") ? $("#chatKnowledgeScope").value : "auto",
          messages: state.chatRecords,
        }),
      });
      await loadChatSessions();
    } catch (_) {}
  }

  function startNewChatSession() {
    state.currentSessionId = `CHAT_${Date.now().toString(36).toUpperCase()}`;
    state.currentSessionTitle = "Đoạn chat mới";
    state.chatHistory = [];
    state.chatRecords = [];
    $$(".msg", chatMessagesEl).forEach((m) => m.remove());
    $("#chatWelcome").classList.remove("hidden");
    renderChatSessionList();
    switchTab("chat");
  }

  async function openChatSession(sessionId) {
    try {
      const res = await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sessionId)}`);
      if (!res.ok) return;
      const sess = await res.json();
      state.currentSessionId = sess.session_id;
      state.currentSessionTitle = sess.title || "Đoạn chat";
      state.chatRecords = sess.messages || [];
      state.chatHistory = state.chatRecords.map((m) => ({ role: m.role, content: m.content }));
      if ($("#chatKnowledgeScope") && sess.knowledge_scope) {
        $("#chatKnowledgeScope").value = sess.knowledge_scope;
      }

      $$(".msg", chatMessagesEl).forEach((m) => m.remove());
      if (!state.chatRecords.length) {
        $("#chatWelcome").classList.remove("hidden");
      } else {
        $("#chatWelcome").classList.add("hidden");
        state.chatRecords.forEach((m) => {
          if (m.role === "user") {
            appendMessage("user", m.content);
          } else {
            const { bubble, citationsBar } = appendMessage("assistant", renderMarkdown(m.content));
            if (citationsBar && (m.citations?.length || m.standaloneQuery)) {
              renderCitationsBar(citationsBar, m.citations || [], m.standaloneQuery || "");
            }
          }
        });
      }
      renderChatSessionList();
      switchTab("chat");
    } catch (err) {
      showToast(`Không tải được đoạn chat: ${err.message}`, "error");
    }
  }

  $("#newSessionBtn")?.addEventListener("click", startNewChatSession);

  $("#deleteCurrentSessionBtn")?.addEventListener("click", async () => {
    const sid = state.currentSessionId;
    const existsInDb = state.sessions.some((s) => s.session_id === sid);
    if (existsInDb) {
      await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
      await loadChatSessions();
    }
    startNewChatSession();
    showToast("Đã xóa đoạn chat hiện tại", "success");
  });

  $("#chatSessionList")?.addEventListener("click", async (ev) => {
    const actBtn = ev.target.closest(".session-act-btn");
    if (actBtn) {
      ev.stopPropagation();
      const sid = actBtn.dataset.sid;
      const act = actBtn.dataset.act;
      if (act === "delete") {
        await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
        if (sid === state.currentSessionId) {
          startNewChatSession();
        }
        await loadChatSessions();
        showToast("Đã xóa đoạn chat", "success");
      } else if (act === "rename") {
        const cur = state.sessions.find((s) => s.session_id === sid);
        const nextTitle = window.prompt("Nhập tên mới cho đoạn chat:", cur?.title || "");
        if (nextTitle && nextTitle.trim()) {
          await fetch(`/api/v1/chat/sessions/${encodeURIComponent(sid)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: nextTitle.trim() }),
          });
          if (sid === state.currentSessionId) state.currentSessionTitle = nextTitle.trim();
          await loadChatSessions();
        }
      }
      return;
    }
    const item = ev.target.closest(".session-item");
    if (item) {
      openChatSession(item.dataset.sid);
    }
  });

  // ==================== INIT ====================
  loadHealth();
  loadDocuments();
  loadEnterpriseDocs();
  loadTemplates();
  loadChatSessions();
})();
