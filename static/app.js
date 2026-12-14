(() => {
  "use strict";

  const state = {
    sessionId: null,
    data: null,
    activeTab: "tab-overview",
    memberColors: new Map(),
  };

  const PALETTE = [
    "#10b981", "#0ea5e9", "#8b5cf6", "#f59e0b",
    "#ec4899", "#14b8a6", "#6366f1", "#ef4444",
    "#84cc16", "#f97316",
  ];

  // --- Theme toggle (two-state model following Modern Web Guidance) ---
  const metaScheme = document.querySelector('meta[name="color-scheme"]');
  const themeBtn = document.getElementById("theme-toggle");

  function systemPrefersDark() {
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }

  function currentRenderedDark() {
    const c = metaScheme.content;
    if (c === "dark") return true;
    if (c === "light") return false;
    return systemPrefersDark();
  }

  themeBtn.addEventListener("click", () => {
    const target = currentRenderedDark() ? "light" : "dark";
    const sysTarget = systemPrefersDark() ? "dark" : "light";
    try {
      if (target === sysTarget) {
        localStorage.removeItem("color-scheme");
        metaScheme.content = "light dark";
      } else {
        localStorage.setItem("color-scheme", target);
        metaScheme.content = target;
      }
    } catch {
      metaScheme.content = target;
    }
  });

  window.addEventListener("storage", (e) => {
    if (e.key === "color-scheme") {
      metaScheme.content = e.newValue || "light dark";
    }
  });

  // --- Dialog helpers & light-dismiss fallback ---
  const exportGuideDialog = document.getElementById("dialog-export-guide");
  const pasteDialog = document.getElementById("dialog-paste");

  document.getElementById("btn-export-guide").addEventListener("click", () => {
    exportGuideDialog.showModal();
  });
  document.getElementById("btn-paste-modal").addEventListener("click", () => {
    pasteDialog.showModal();
  });

  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dlg of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dlg.addEventListener("pointerdown", (e) => { pressedOutside = outside(e, dlg); });
      dlg.addEventListener("pointerup", (e) => {
        if (pressedOutside && outside(e, dlg)) dlg.close();
      });
    }
  }

  // --- Accessible Tabs ---
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const panels = [...document.querySelectorAll('[role="tabpanel"]')];

  function selectTab(tab, focusTab = false) {
    state.activeTab = tab.id;
    for (const t of tabs) {
      const active = t === tab;
      t.setAttribute("aria-selected", String(active));
      t.tabIndex = active ? 0 : -1;
    }
    for (const p of panels) {
      const match = p.id === tab.dataset.panel;
      p.hidden = !match;
      if (match) p.tabIndex = 0;
      else p.removeAttribute("tabindex");
    }
    tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (focusTab) tab.focus();
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      const idx = tabs.indexOf(tab);
      let next = null;
      if (e.key === "ArrowRight") next = tabs[(idx + 1) % tabs.length];
      else if (e.key === "ArrowLeft") next = tabs[(idx - 1 + tabs.length) % tabs.length];
      else if (e.key === "Home") next = tabs[0];
      else if (e.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        e.preventDefault();
        selectTab(next, true);
      }
    });
  }

  // --- Status helper ---
  const statusBanner = document.getElementById("status-banner");
  function showStatus(msg, isError = false) {
    statusBanner.textContent = msg;
    statusBanner.classList.toggle("error", isError);
    statusBanner.hidden = false;
  }
  function hideStatus() {
    statusBanner.hidden = true;
  }

  // --- Upload, Drag & Drop, Sample Loading, Paste ---
  const fileInput = document.getElementById("file-input");
  const dropzone = document.getElementById("dropzone");

  async function handleFileUpload(file) {
    if (!file) return;
    showStatus(`Analyzing "${file.name}" with NLP pipeline...`);
    const fd = new FormData();
    fd.append("file", file);
    try {
      const res = await fetch("/api/analyze/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      loadAnalysis(data);
      hideStatus();
    } catch (err) {
      showStatus(err.message, true);
    }
  }

  fileInput.addEventListener("change", (e) => handleFileUpload(e.target.files[0]));
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("drag-over");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag-over");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileUpload(file);
  });

  document.getElementById("sample-buttons").addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-sample]");
    if (!btn) return;
    await loadSample(btn.dataset.sample);
  });

  async function loadSample(sampleId) {
    showStatus("Running NLP analysis on sample group chat...");
    try {
      const res = await fetch("/api/analyze/sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: sampleId }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load sample");
      loadAnalysis(data);
      hideStatus();
    } catch (err) {
      showStatus(err.message, true);
    }
  }

  document.getElementById("btn-run-paste").addEventListener("click", async () => {
    const text = document.getElementById("paste-textarea").value;
    const title = document.getElementById("paste-title").value || "Pasted WhatsApp Chat";
    showStatus("Analyzing pasted WhatsApp chat...");
    try {
      const res = await fetch("/api/analyze/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, title }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Could not parse pasted text");
      pasteDialog.close();
      loadAnalysis(data);
      hideStatus();
    } catch (err) {
      showStatus(err.message, true);
    }
  });

  // --- Utilities ---
  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtHour(h) {
    const suffix = h >= 12 ? "PM" : "AM";
    const h12 = h % 12 === 0 ? 12 : h % 12;
    return `${h12} ${suffix}`;
  }

  function colorForMember(name) {
    if (!state.memberColors.has(name)) {
      state.memberColors.set(name, PALETTE[state.memberColors.size % PALETTE.length]);
    }
    return state.memberColors.get(name);
  }

  // --- Main Render Orchestrator ---
  function loadAnalysis(data) {
    state.sessionId = data.session_id;
    state.data = data;
    state.memberColors.clear();
    data.members.forEach((m) => colorForMember(m.name));

    document.getElementById("dashboard").hidden = false;
    document.getElementById("export-controls").hidden = false;
    document.getElementById("btn-download-html").href = `/api/export/report?session_id=${encodeURIComponent(state.sessionId)}&format=html`;
    document.getElementById("btn-download-json").href = `/api/export/report?session_id=${encodeURIComponent(state.sessionId)}&format=json`;

    renderOverview(data);
    renderSentiment(data);
    renderTopics(data);
    renderMembersAndNetwork(data);
    setupExplorer(data);
  }

  function renderOverview(data) {
    const ov = data.overview;
    document.getElementById("chat-title").textContent = data.title || "WhatsApp Group Chat";
    document.getElementById("meta-format").textContent = `${ov.format_detected.toUpperCase()} FORMAT`;
    document.getElementById("meta-dates").textContent = `${ov.start_date} → ${ov.end_date} (${ov.span_days}d)`;
    document.getElementById("meta-sessions").textContent = `${ov.total_sessions} Conversation Sessions`;

    const pill = document.getElementById("overall-sentiment-pill");
    pill.classList.remove("neg", "neu");
    if (ov.avg_sentiment <= -0.12) pill.classList.add("neg");
    else if (ov.avg_sentiment < 0.12) pill.classList.add("neu");
    document.getElementById("overall-sentiment-text").textContent =
      `${ov.sentiment_label} (${ov.avg_sentiment >= 0 ? "+" : ""}${ov.avg_sentiment.toFixed(2)})`;

    document.getElementById("kpi-messages").textContent = ov.total_messages.toLocaleString();
    document.getElementById("kpi-msg-rate").textContent = `${ov.messages_per_day} / day`;
    document.getElementById("kpi-members").textContent = ov.active_members;
    document.getElementById("kpi-system").textContent = `${ov.system_events} system events`;
    document.getElementById("kpi-words").textContent = ov.total_words.toLocaleString();
    document.getElementById("kpi-avg-words").textContent = `${ov.avg_words_per_message} avg / msg`;
    document.getElementById("kpi-sentiment").textContent = `${ov.avg_sentiment >= 0 ? "+" : ""}${ov.avg_sentiment.toFixed(2)}`;
    document.getElementById("kpi-sentiment-label").textContent = ov.sentiment_label;
    document.getElementById("kpi-q-links").textContent = `${ov.total_questions} / ${ov.total_links}`;
    document.getElementById("kpi-media-emojis").textContent = `${ov.total_media} media • ${ov.total_emojis} emojis`;
    document.getElementById("kpi-peak-time").textContent = `${ov.peak_weekday} ${fmtHour(ov.peak_hour)}`;
    document.getElementById("kpi-peak-day").textContent = ov.peak_day
      ? `Busiest: ${ov.peak_day.date} (${ov.peak_day.messages} msgs)`
      : "—";

    const insightsEl = document.getElementById("insights-list");
    insightsEl.innerHTML = data.insights.map((txt) => `<li>${esc(txt)}</li>`).join("");

    document.getElementById("timeline-span-badge").textContent = `${data.timeline.length} active days`;
    renderTimelineChart(document.getElementById("chart-timeline"), data.timeline);
    renderHeatmap(document.getElementById("chart-heatmap"), data.heatmap);
    renderHourlyChart(document.getElementById("chart-hourly"), data.hourly, ov.peak_hour);

    const comp = data.composition;
    const total = Math.max(1, ov.total_messages);
    const compItems = [
      { label: "Standard Text", val: comp.text, color: "#10b981" },
      { label: "Questions (?)", val: comp.questions, color: "#0ea5e9" },
      { label: "Links Shared", val: comp.links, color: "#8b5cf6" },
      { label: "Media Omitted", val: comp.media, color: "#f59e0b" },
      { label: "Deleted", val: comp.deleted, color: "#ef4444" },
    ];
    document.getElementById("composition-wrap").innerHTML = `<div class="bar-list">${compItems
      .map(
        (it) => `<div class="bar-row">
          <div class="bar-meta"><span>${it.label}</span><span>${it.val} (${Math.round((100 * it.val) / total)}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * it.val) / total}%;background:${it.color}"></div></div>
        </div>`
      )
      .join("")}</div>`;

    document.getElementById("top-emojis").innerHTML = data.top_emojis.length
      ? data.top_emojis.map((e) => `<span class="emoji-chip">${esc(e.emoji)}<span>${e.count}</span></span>`).join("")
      : `<span class="card-sub">No emojis found</span>`;

    document.getElementById("top-domains").innerHTML = data.top_domains.length
      ? data.top_domains.map((d) => `<span class="domain-chip">🔗 ${esc(d.domain)} (${d.count})</span>`).join("")
      : `<span class="card-sub">No links shared</span>`;
  }

  function renderTimelineChart(container, timeline) {
    if (!timeline.length) {
      container.innerHTML = `<p class="card-sub">Not enough timeline data.</p>`;
      return;
    }
    const w = 860, h = 230, padL = 42, padR = 20, padT = 18, padB = 34;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const maxVal = Math.max(1, ...timeline.map((d) => d.messages));

    const pts = timeline.map((d, i) => {
      const x = timeline.length === 1 ? padL + plotW / 2 : padL + (i / (timeline.length - 1)) * plotW;
      const y = padT + plotH - (d.messages / maxVal) * plotH;
      return { x, y, ...d };
    });

    const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const areaPath = `${linePath} L${pts[pts.length - 1].x.toFixed(1)},${padT + plotH} L${pts[0].x.toFixed(1)},${padT + plotH} Z`;

    const gridLines = [0, 0.5, 1].map((frac) => {
      const y = padT + plotH * (1 - frac);
      const val = Math.round(maxVal * frac);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3 3"/>
              <text x="${padL - 8}" y="${y + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.6">${val}</text>`;
    }).join("");

    const labelStep = Math.max(1, Math.ceil(pts.length / 7));
    const xLabels = pts
      .filter((_, i) => i % labelStep === 0 || i === pts.length - 1)
      .map((p) => `<text x="${p.x}" y="${h - 8}" text-anchor="middle" font-size="11" fill="currentColor" opacity="0.65">${p.date.slice(5)}</text>`)
      .join("");

    const dots = pts
      .map((p) => `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="#10b981" stroke="#ffffff" stroke-width="1.5"><title>${p.date}: ${p.messages} msgs (${p.words} words)</title></circle>`)
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Message volume over time">
      <defs>
        <linearGradient id="tl-grad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#10b981" stop-opacity="0.38"/>
          <stop offset="100%" stop-color="#10b981" stop-opacity="0.02"/>
        </linearGradient>
      </defs>
      ${gridLines}
      <path d="${areaPath}" fill="url(#tl-grad)"/>
      <path d="${linePath}" fill="none" stroke="#10b981" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      ${dots}
      ${xLabels}
    </svg>`;
  }

  function renderHeatmap(container, heatmap) {
    const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const flatMax = Math.max(1, ...heatmap.flat());
    let html = `<div class="heatmap-grid"><div></div>`;
    for (let h = 0; h < 24; h++) {
      html += `<div class="hm-label">${h}</div>`;
    }
    heatmap.forEach((row, dIdx) => {
      html += `<div class="hm-label hm-day">${days[dIdx]}</div>`;
      row.forEach((val, hr) => {
        const alpha = val === 0 ? 0 : 0.18 + 0.82 * (val / flatMax);
        const bg = val === 0 ? "" : `style="background:rgba(16,185,129,${alpha.toFixed(2)})"`;
        html += `<div class="hm-cell" ${bg} title="${days[dIdx]} ${fmtHour(hr)}: ${val} messages">${val || ""}</div>`;
      });
    });
    html += `</div>`;
    container.innerHTML = html;
  }

  function renderHourlyChart(container, hourly, peakHour) {
    const w = 440, h = 190, padL = 28, padR = 10, padT = 14, padB = 28;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const maxVal = Math.max(1, ...hourly.map((x) => x.count));
    const barW = plotW / 24 - 3;

    const bars = hourly.map((item, i) => {
      const bh = (item.count / maxVal) * plotH;
      const x = padL + i * (plotW / 24) + 1.5;
      const y = padT + plotH - bh;
      const fill = item.hour === peakHour ? "#10b981" : "#34d399";
      const op = item.hour === peakHour ? "1" : "0.55";
      const lbl = item.hour % 4 === 0 ? `<text x="${x + barW / 2}" y="${h - 8}" text-anchor="middle" font-size="10" fill="currentColor" opacity="0.65">${item.hour}</text>` : "";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${fill}" fill-opacity="${op}"><title>${fmtHour(item.hour)}: ${item.count} msgs</title></rect>${lbl}`;
    }).join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Hourly message distribution">${bars}</svg>`;
  }

  function renderSentiment(data) {
    const sb = data.sentiment_breakdown;
    const total = Math.max(1, sb.Positive + sb.Neutral + sb.Negative);
    const items = [
      { name: "Positive", val: sb.Positive, color: "var(--pos)" },
      { name: "Neutral", val: sb.Neutral, color: "var(--neu)" },
      { name: "Negative", val: sb.Negative, color: "var(--neg)" },
    ];
    document.getElementById("sentiment-summary-bars").innerHTML = `<div class="bar-list">${items
      .map(
        (it) => `<div class="bar-row">
          <div class="bar-meta"><span>${it.name}</span><span>${it.val} msgs (${Math.round((100 * it.val) / total)}%)</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * it.val) / total}%;background:${it.color}"></div></div>
        </div>`
      )
      .join("")}</div>`;

    const emoMax = Math.max(1, ...data.emotions.map((e) => e.count));
    const emoColors = {
      Joy: "#10b981", Excitement: "#f59e0b", Gratitude: "#ec4899",
      Curiosity: "#0ea5e9", Frustration: "#ef4444", Sadness: "#6366f1",
    };
    document.getElementById("emotion-bars").innerHTML = `<div class="bar-list">${data.emotions
      .map(
        (e) => `<div class="bar-row">
          <div class="bar-meta"><span>${e.emotion}</span><span>${e.count}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * e.count) / emoMax}%;background:${emoColors[e.emotion] || "var(--accent)"}"></div></div>
        </div>`
      )
      .join("")}</div>`;

    renderSentimentTrend(document.getElementById("chart-sentiment-trend"), data.timeline);

    document.getElementById("member-sentiment-bars").innerHTML = `<div class="bar-list">${data.members
      .map((m) => {
        const pct = ((m.avg_sentiment + 1) / 2) * 100;
        const color = m.avg_sentiment >= 0.12 ? "var(--pos)" : m.avg_sentiment <= -0.12 ? "var(--neg)" : "var(--neu)";
        return `<div class="bar-row">
          <div class="bar-meta">
            <span>${esc(m.name)}</span>
            <span>${m.avg_sentiment >= 0 ? "+" : ""}${m.avg_sentiment.toFixed(2)} (${m.positive}+ / ${m.neutral}= / ${m.negative}-)</span>
          </div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>
        </div>`;
      })
      .join("")}</div>`;

    renderHighlights(document.getElementById("highlights-positive"), data.highlights.most_positive, false);
    renderHighlights(document.getElementById("highlights-negative"), data.highlights.most_negative, true);
  }

  function renderSentimentTrend(container, timeline) {
    if (!timeline.length) return;
    const w = 860, h = 200, padL = 42, padR = 20, padT = 16, padB = 30;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const zeroY = padT + plotH / 2;

    const pts = timeline.map((d, i) => {
      const x = timeline.length === 1 ? padL + plotW / 2 : padL + (i / (timeline.length - 1)) * plotW;
      const y = zeroY - d.avg_sentiment * (plotH / 2);
      return { x, y, ...d };
    });

    const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const dots = pts
      .map((p) => {
        const c = p.avg_sentiment >= 0.1 ? "#10b981" : p.avg_sentiment <= -0.1 ? "#ef4444" : "#64748b";
        return `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="${c}" stroke="#ffffff" stroke-width="1.5"><title>${p.date}: ${p.avg_sentiment >= 0 ? "+" : ""}${p.avg_sentiment}</title></circle>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Sentiment trajectory">
      <line x1="${padL}" y1="${zeroY}" x2="${w - padR}" y2="${zeroY}" stroke="currentColor" stroke-opacity="0.3" stroke-dasharray="4 4"/>
      <text x="${padL - 8}" y="${padT + 8}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.6">+1.0</text>
      <text x="${padL - 8}" y="${zeroY + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.6">0.0</text>
      <text x="${padL - 8}" y="${padT + plotH}" text-anchor="end" font-size="11" fill="currentColor" opacity="0.6">-1.0</text>
      <path d="${linePath}" fill="none" stroke="#0ea5e9" stroke-width="2.6" stroke-linecap="round"/>
      ${dots}
    </svg>`;
  }

  function renderHighlights(container, list, isNeg) {
    if (!list.length) {
      container.innerHTML = `<p class="card-sub">No strongly ${isNeg ? "negative" : "positive"} messages detected.</p>`;
      return;
    }
    container.innerHTML = list
      .map(
        (m) => `<div class="highlight-item ${isNeg ? "neg" : ""}">
          <div class="highlight-top">
            <span>${esc(m.sender)} • ${m.date}</span>
            <span>${m.sentiment >= 0 ? "+" : ""}${m.sentiment.toFixed(2)} (${esc(m.emotion)})</span>
          </div>
          <div class="highlight-text">${esc(m.text)}</div>
        </div>`
      )
      .join("");
  }

  function renderTopics(data) {
    const topicsEl = document.getElementById("topics-grid");
    if (!data.topics.length) {
      topicsEl.innerHTML = `<p class="card-sub">Not enough substantive text messages to fit NMF topics.</p>`;
    } else {
      topicsEl.innerHTML = data.topics
        .map(
          (t) => `<button type="button" class="topic-card" data-topic-id="${t.id}">
            <div class="topic-head">
              <span class="topic-title">${esc(t.title)}</span>
              <span class="topic-share">${t.share_pct}% (${t.message_count})</span>
            </div>
            <div class="kw-pills">${t.keywords.map((k) => `<span class="kw-pill">${esc(k.term)}</span>`).join("")}</div>
            ${t.sample_messages[0] ? `<p class="topic-sample">"${esc(t.sample_messages[0].text)}"</p>` : ""}
          </button>`
        )
        .join("");
    }

    topicsEl.onclick = (e) => {
      const card = e.target.closest("[data-topic-id]");
      if (!card) return;
      document.getElementById("filter-topic").value = card.dataset.topicId;
      selectTab(document.getElementById("tab-explorer"));
      runSearch();
    };

    const wcEl = document.getElementById("wordcloud");
    const maxScore = Math.max(1, ...data.wordcloud.map((w) => w.score));
    const minScore = Math.min(...data.wordcloud.map((w) => w.score), 0);
    wcEl.innerHTML = data.wordcloud
      .map((w, idx) => {
        const norm = (w.score - minScore) / Math.max(1, maxScore - minScore);
        const size = (0.85 + norm * 1.45).toFixed(2);
        const color = PALETTE[idx % PALETTE.length];
        return `<button type="button" class="wc-word" data-term="${esc(w.term)}" style="font-size:${size}rem;color:${color}" title="${w.count} occurrences">${esc(w.term)}</button>`;
      })
      .join("");

    wcEl.onclick = (e) => {
      const btn = e.target.closest("[data-term]");
      if (!btn) return;
      document.getElementById("search-query").value = btn.dataset.term;
      selectTab(document.getElementById("tab-explorer"));
      runSearch();
    };

    renderNgramList(document.getElementById("bigrams-list"), data.bigrams);
    renderNgramList(document.getElementById("trigrams-list"), data.trigrams);

    document.getElementById("signature-words-grid").innerHTML = data.members
      .map(
        (m) => `<div class="sig-card">
          <strong>${esc(m.name)}</strong>
          <div class="kw-pills">${
            m.signature_words.length
              ? m.signature_words.map((w) => `<span class="kw-pill">${esc(w)}</span>`).join("")
              : `<span class="card-sub">No distinct terms</span>`
          }</div>
        </div>`
      )
      .join("");
  }

  function renderNgramList(container, items) {
    if (!items.length) {
      container.innerHTML = `<p class="card-sub">Not enough recurring phrases found.</p>`;
      return;
    }
    const max = Math.max(1, ...items.map((i) => i.count));
    container.innerHTML = `<div class="bar-list">${items
      .slice(0, 10)
      .map(
        (i) => `<div class="bar-row">
          <div class="bar-meta"><span>${esc(i.term)}</span><span>${i.count}</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:${(100 * i.count) / max}%"></div></div>
        </div>`
      )
      .join("")}</div>`;
  }

  function renderMembersAndNetwork(data) {
    renderNetworkGraph(document.getElementById("network-graph"), document.getElementById("network-inspector"), data.network);

    const tbody = document.getElementById("members-tbody");
    tbody.innerHTML = data.members
      .map((m) => {
        const resp = m.median_response_min !== null ? m.median_response_min.toFixed(1) : "—";
        const respVal = m.median_response_min !== null ? m.median_response_min : 99999;
        const badges = m.badges.map((b) => `<span class="mini-badge">${esc(b)}</span>`).join("");
        return `<tr>
          <td><strong>${esc(m.name)}</strong></td>
          <td data-value="${m.messages}">${m.messages} (${m.share_pct}%)</td>
          <td data-value="${m.words}">${m.words.toLocaleString()}</td>
          <td data-value="${m.avg_words}">${m.avg_words}</td>
          <td data-value="${m.avg_sentiment}">${m.avg_sentiment >= 0 ? "+" : ""}${m.avg_sentiment.toFixed(2)}</td>
          <td data-value="${respVal}">${resp}</td>
          <td data-value="${m.starters}">${m.starters}</td>
          <td>${esc(m.chronotype)}</td>
          <td><div class="badge-list">${badges || `<span class="card-sub">—</span>`}</div></td>
        </tr>`;
      })
      .join("");
  }

  function renderNetworkGraph(container, inspector, network) {
    const { nodes, edges } = network;
    if (!nodes.length) {
      container.innerHTML = `<p class="card-sub">No interaction network available.</p>`;
      return;
    }
    const w = 560, h = 400, cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.34;
    const pos = new Map();
    nodes.forEach((n, i) => {
      const angle = (i / nodes.length) * Math.PI * 2 - Math.PI / 2;
      pos.set(n.id, { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) });
    });

    const maxW = Math.max(1, ...edges.map((e) => e.weight));
    const maxM = Math.max(1, ...nodes.map((n) => n.messages));

    const edgeSvg = edges
      .map((e) => {
        const a = pos.get(e.source), b = pos.get(e.target);
        if (!a || !b) return "";
        const mx = (a.x + b.x) / 2 + (cy - (a.y + b.y) / 2) * 0.14;
        const my = (a.y + b.y) / 2 + ((a.x + b.x) / 2 - cx) * 0.14;
        const sw = (1 + (e.weight / maxW) * 4).toFixed(1);
        return `<path class="net-edge" data-source="${esc(e.source)}" data-target="${esc(e.target)}" d="M${a.x.toFixed(1)},${a.y.toFixed(1)} Q${mx.toFixed(1)},${my.toFixed(1)} ${b.x.toFixed(1)},${b.y.toFixed(1)}" fill="none" stroke="currentColor" stroke-opacity="0.24" stroke-width="${sw}"><title>${esc(e.source)} → ${esc(e.target)} (weight ${e.weight})</title></path>`;
      })
      .join("");

    const nodeSvg = nodes
      .map((n) => {
        const p = pos.get(n.id);
        const nr = 14 + (n.messages / maxM) * 14;
        const col = colorForMember(n.id);
        return `<g class="net-node" data-node="${esc(n.id)}" style="cursor:pointer">
          <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="${nr.toFixed(1)}" fill="${col}" stroke="#ffffff" stroke-width="2"/>
          <text x="${p.x.toFixed(1)}" y="${(p.y + nr + 15).toFixed(1)}" text-anchor="middle" font-size="12" font-weight="700" fill="currentColor">${esc(n.id)}</text>
        </g>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Member reply interaction network">${edgeSvg}${nodeSvg}</svg>`;

    function inspectMember(name) {
      const outgoing = edges.filter((e) => e.source === name).sort((a, b) => b.weight - a.weight);
      const incoming = edges.filter((e) => e.target === name).sort((a, b) => b.weight - a.weight);
      container.querySelectorAll(".net-edge").forEach((el) => {
        const connected = el.dataset.source === name || el.dataset.target === name;
        el.setAttribute("stroke-opacity", connected ? "0.85" : "0.08");
        el.setAttribute("stroke", connected ? "#10b981" : "currentColor");
      });
      inspector.innerHTML = `
        <h4>${esc(name)}</h4>
        <p class="card-sub">Replies &amp; mentions sent:</p>
        <ul>${outgoing.slice(0, 4).map((e) => `<li>→ <strong>${esc(e.target)}</strong> (${e.weight})</li>`).join("") || "<li>None</li>"}</ul>
        <p class="card-sub">Replies &amp; mentions received:</p>
        <ul>${incoming.slice(0, 4).map((e) => `<li>← <strong>${esc(e.source)}</strong> (${e.weight})</li>`).join("") || "<li>None</li>"}</ul>
      `;
    }

    container.querySelectorAll(".net-node").forEach((g) => {
      g.addEventListener("mouseenter", () => inspectMember(g.dataset.node));
      g.addEventListener("click", () => inspectMember(g.dataset.node));
    });
  }

  // --- Sortable Table (Modern Web Guidance) ---
  const table = document.getElementById("members-table");
  const tbody = document.getElementById("members-tbody");
  const sortStatus = document.getElementById("table-sort-status");
  const collator = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

  function sortTableBy(button) {
    const th = button.closest("th");
    const direction = th.getAttribute("aria-sort") === "ascending" ? "descending" : "ascending";
    for (const header of table.tHead.rows[0].cells) header.removeAttribute("aria-sort");
    th.setAttribute("aria-sort", direction);

    const factor = direction === "ascending" ? 1 : -1;
    const type = th.dataset.type;
    const idx = th.cellIndex;
    const val = (row) => row.cells[idx].dataset.value ?? row.cells[idx].textContent.trim();

    const rows = [...tbody.rows].sort((a, b) =>
      factor * (type === "number" ? Number(val(a)) - Number(val(b)) : collator.compare(val(a), val(b)))
    );

    const move = typeof tbody.moveBefore === "function"
      ? (row) => tbody.moveBefore(row, null)
      : (row) => tbody.appendChild(row);
    rows.forEach(move);
    sortStatus.textContent = `Sorted by ${button.textContent.trim()}, ${direction}, ${rows.length} rows`;
  }

  table.addEventListener("command", (e) => {
    if (e.command === "--sort") sortTableBy(e.source);
  });
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    for (const btn of table.tHead.querySelectorAll('button[command="--sort"]')) {
      btn.addEventListener("click", () => sortTableBy(btn));
    }
  }

  // --- Chat Explorer & Semantic Search ---
  function setupExplorer(data) {
    const senderSel = document.getElementById("filter-sender");
    senderSel.innerHTML = `<option value="">All Members</option>` +
      data.members.map((m) => `<option value="${esc(m.name)}">${esc(m.name)}</option>`).join("");

    const topicSel = document.getElementById("filter-topic");
    topicSel.innerHTML = `<option value="">All NLP Topics</option>` +
      data.topics.map((t) => `<option value="${t.id}">${esc(t.title)}</option>`).join("");

    document.getElementById("search-query").value = "";
    document.getElementById("filter-sentiment").value = "";
    document.getElementById("filter-emotion").value = "";
    document.getElementById("filter-questions").checked = false;
    document.getElementById("filter-links").checked = false;

    renderMessages(data.messages.slice(0, 120), data.messages.length);
  }

  async function runSearch() {
    if (!state.sessionId) return;
    const payload = {
      session_id: state.sessionId,
      query: document.getElementById("search-query").value,
      sender: document.getElementById("filter-sender").value,
      sentiment_label: document.getElementById("filter-sentiment").value,
      emotion: document.getElementById("filter-emotion").value,
      topic_id: document.getElementById("filter-topic").value || null,
      only_questions: document.getElementById("filter-questions").checked,
      only_links: document.getElementById("filter-links").checked,
      limit: 120,
    };

    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (res.ok) renderMessages(out.messages, out.count);
    } catch (err) {
      showStatus(err.message, true);
    }
  }

  function renderMessages(msgs, totalMatched) {
    document.getElementById("explorer-count").textContent = `Showing ${msgs.length} of ${totalMatched} matching messages`;
    const feed = document.getElementById("chat-feed");
    if (!msgs.length) {
      feed.innerHTML = `<p class="card-sub">No messages matched your search or filter criteria.</p>`;
      return;
    }
    feed.innerHTML = msgs
      .map((m) => {
        const sCls = m.sentiment_label === "Positive" ? "pos" : m.sentiment_label === "Negative" ? "neg" : "";
        const col = colorForMember(m.sender);
        return `<article class="chat-bubble">
          <div class="chat-bubble-head">
            <span class="chat-sender" style="color:${col}">${esc(m.sender)}</span>
            <span class="chat-time">${m.date} • ${m.time}</span>
          </div>
          <div class="chat-body">${esc(m.text)}</div>
          <div class="chat-tags">
            <span class="tag-pill ${sCls}">${m.sentiment_label} (${m.sentiment >= 0 ? "+" : ""}${m.sentiment.toFixed(2)})</span>
            ${m.emotion !== "Neutral" ? `<span class="tag-pill">${esc(m.emotion)}</span>` : ""}
            ${m.topic_title ? `<span class="tag-pill">🧠 ${esc(m.topic_title)}</span>` : ""}
            ${m.is_question ? `<span class="tag-pill">❓ Question</span>` : ""}
            ${m.relevance != null ? `<span class="tag-pill pos">Match ${(m.relevance * 100).toFixed(0)}%</span>` : ""}
          </div>
        </article>`;
      })
      .join("");
  }

  document.getElementById("btn-search").addEventListener("click", runSearch);
  document.getElementById("search-query").addEventListener("keydown", (e) => {
    if (e.key === "Enter") runSearch();
  });
  ["filter-sender", "filter-sentiment", "filter-emotion", "filter-topic", "filter-questions", "filter-links"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runSearch);
  });
  document.getElementById("btn-reset-filters").addEventListener("click", () => {
    if (state.data) setupExplorer(state.data);
  });

  // Auto-load default sample on startup so user gets an instant, rich experience
  loadSample("college_tech_group");
})();
