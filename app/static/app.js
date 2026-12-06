(() => {
  const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
  const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));

  function selectTab(targetTab) {
    tabs.forEach((tab) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
    panels.forEach((panel) => {
      panel.hidden = panel.dataset.panel !== targetTab.id;
    });
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        const next = tabs[(idx + 1) % tabs.length];
        next.focus();
        selectTab(next);
      } else if (e.key === "ArrowLeft") {
        const prev = tabs[(idx - 1 + tabs.length) % tabs.length];
        prev.focus();
        selectTab(prev);
      }
    });
  });

  // Elements
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const previewImg = document.getElementById("preview-img");
  const placeholder = document.getElementById("dropzone-placeholder");
  const inspector = document.getElementById("image-inspector");
  const sampleGrid = document.getElementById("sample-grid");

  const resultEmpty = document.getElementById("result-empty");
  const resultContent = document.getElementById("result-content");
  const timingBadge = document.getElementById("timing-badge");

  function renderPrediction(data) {
    resultEmpty.hidden = true;
    resultContent.hidden = false;

    const p = data.prediction;
    document.getElementById("pred-en").textContent = p.label.toUpperCase();
    document.getElementById("pred-vi").textContent = p.label_vi;
    document.getElementById("pred-conf").textContent = `${(p.confidence * 100).toFixed(1)}%`;
    timingBadge.textContent = `${data.timing_ms.total.toFixed(1)} ms (trích: ${data.timing_ms.extract.toFixed(1)} ms)`;

    const notice = document.getElementById("uncertain-notice");
    notice.hidden = !p.uncertain;
    document.getElementById("runner-up-name").textContent = p.runner_up;

    // Image inspector
    inspector.hidden = false;
    document.getElementById("meta-size").textContent = data.image_info.orig_size;
    document.getElementById("meta-bright").textContent = data.image_info.brightness.toFixed(2);
    document.getElementById("meta-sat").textContent = data.image_info.saturation.toFixed(2);
    document.getElementById("meta-dcp").textContent = data.image_info.dark_channel.toFixed(2);

    // Probabilities sorted descending
    const probList = document.getElementById("prob-list");
    probList.innerHTML = "";
    const sorted = [...data.probabilities].sort((a, b) => b.prob - a.prob);
    sorted.forEach((item, i) => {
      const pct = (item.prob * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span class="bar-label">${item.label_vi} <span class="muted">(${item.label})</span></span>
        <span class="bar-val">${pct}%</span>
        <div class="bar-track"><div class="bar-fill ${i === 0 ? "is-top" : ""}" style="width:${pct}%"></div></div>
      `;
      probList.appendChild(row);
    });

    // Layer 1 -> Layer 2 breakdown
    const layerList = document.getElementById("layer-list");
    layerList.innerHTML = "";
    data.layer_breakdown.forEach((m) => {
      const div = document.createElement("div");
      div.className = "layer-item";
      div.innerHTML = `
        <div><strong>${m.model}</strong> <span class="layer-w">· trọng số ${(m.weight * 100).toFixed(1)}%</span></div>
        <div>${m.pred_vi} <span class="muted">(${(m.conf * 100).toFixed(1)}%)</span></div>
      `;
      layerList.appendChild(div);
    });

    // Top physical feature explanations
    const explainList = document.getElementById("explain-list");
    explainList.innerHTML = "";
    data.explanations.forEach((ex, i) => {
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span class="bar-label">${ex.factor}</span>
        <span class="bar-val">+${ex.score.toFixed(2)}</span>
        <div class="bar-track"><div class="bar-fill ${i === 0 ? "is-top" : ""}" style="width:${ex.rel_pct}%"></div></div>
      `;
      explainList.appendChild(row);
    });
  }

  async function predictFile(file) {
    previewImg.src = URL.createObjectURL(file);
    previewImg.hidden = false;
    placeholder.hidden = true;
    timingBadge.textContent = "Đang phân tích...";

    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    if (!res.ok) {
      timingBadge.textContent = "Lỗi xử lý ảnh";
      return;
    }
    const data = await res.json();
    renderPrediction(data);
  }

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) predictFile(file);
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
    const file = e.dataTransfer.files[0];
    if (file) predictFile(file);
  });

  // Load sample gallery
  async function loadSamples() {
    const res = await fetch("/api/samples");
    const data = await res.json();
    sampleGrid.innerHTML = "";
    data.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.innerHTML = `<img src="${s.url}" alt="${s.true_label_vi}" loading="lazy" /><span>${s.true_label_vi}</span>`;
      btn.addEventListener("click", async () => {
        document.querySelectorAll(".sample-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        previewImg.src = s.url;
        previewImg.hidden = false;
        placeholder.hidden = true;
        timingBadge.textContent = "Đang phân tích...";
        const r = await fetch(`/api/predict-sample/${encodeURIComponent(s.filename)}`, { method: "POST" });
        const out = await r.json();
        renderPrediction(out);
      });
      sampleGrid.appendChild(btn);
    });
  }

  // Batch prediction
  const batchInput = document.getElementById("batch-input");
  const batchEmpty = document.getElementById("batch-empty");
  const batchWrap = document.getElementById("batch-table-wrap");
  const batchTbody = document.getElementById("batch-tbody");
  const exportBtn = document.getElementById("btn-export-csv");
  let lastBatch = [];

  batchInput.addEventListener("change", async (e) => {
    const files = Array.from(e.target.files);
    if (!files.length) return;
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    batchEmpty.hidden = false;
    batchEmpty.innerHTML = `<p>Đang phân loại ${files.length} ảnh...</p>`;
    const res = await fetch("/api/predict-batch", { method: "POST", body: fd });
    const data = await res.json();
    lastBatch = data.results;
    batchEmpty.hidden = true;
    batchWrap.hidden = false;
    exportBtn.disabled = false;
    batchTbody.innerHTML = "";
    lastBatch.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.error) {
        tr.innerHTML = `<th>${r.filename}</th><td colspan="5">${r.error}</td>`;
      } else {
        tr.innerHTML = `
          <th>${r.filename}</th>
          <td>${r.label_vi} <span class="muted">(${r.label})</span></td>
          <td>${(r.confidence * 100).toFixed(1)}%</td>
          <td>${r.orig_size}</td>
          <td>${r.total_ms.toFixed(1)} ms</td>
          <td>${r.uncertain ? "Giao thoa (cần xem thêm)" : "Ổn định"}</td>
        `;
      }
      batchTbody.appendChild(tr);
    });
  });

  exportBtn.addEventListener("click", () => {
    if (!lastBatch.length) return;
    const header = ["filename", "label", "label_vi", "confidence", "orig_size", "total_ms", "uncertain"];
    const lines = [header.join(",")].concat(
      lastBatch.map((r) => header.map((k) => `"${String(r[k] ?? "").replace(/"/g, '""')}"`).join(","))
    );
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "weather_batch_predictions.csv";
    a.click();
  });

  // Load Benchmark Dashboard
  async function loadDashboard() {
    const res = await fetch("/api/dashboard");
    const d = await res.json();
    const winner = d.stage7_final_test.find((r) => r.model === d.deployment_model) || d.stage7_final_test[0];

    document.getElementById("kpi-grid").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Internal Test (280 ảnh)</div>
        <div class="kpi-value">${(winner.int_macro_f1 * 100).toFixed(2)}%</div>
        <div class="kpi-sub">Macro-F1 · Acc ${(winner.int_acc * 100).toFixed(2)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">External alien_test (30 ảnh)</div>
        <div class="kpi-value">${(winner.alien_acc * 100).toFixed(1)}%</div>
        <div class="kpi-sub">Accuracy (27/30) · F1 ${(winner.alien_macro_f1 * 100).toFixed(2)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Log-Loss (Internal Test)</div>
        <div class="kpi-value">${winner.int_log_loss.toFixed(4)}</div>
        <div class="kpi-sub">Brier ${winner.int_brier.toFixed(4)} · Tốt nhất</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Triển khai thuần CPU</div>
        <div class="kpi-value">${d.pipeline_size_mb} MB</div>
        <div class="kpi-sub">~${d.extract_ms_per_img} ms/ảnh · 0% Deep Learning</div>
      </div>
    `;

    // Final test table
    const tbFinal = document.querySelector("#tbl-final tbody");
    tbFinal.innerHTML = "";
    d.stage7_final_test.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.model === d.deployment_model) tr.className = "is-winner";
      tr.innerHTML = `
        <th>${r.model}</th>
        <td>${r.type}</td>
        <td>${r.int_macro_f1.toFixed(4)}</td>
        <td>${(r.int_acc * 100).toFixed(2)}%</td>
        <td>${r.int_log_loss.toFixed(4)}</td>
        <td>${r.alien_macro_f1.toFixed(4)}</td>
        <td>${(r.alien_acc * 100).toFixed(2)}%</td>
      `;
      tbFinal.appendChild(tr);
    });

    // Anti-shortcut table
    const tbStress = document.querySelector("#tbl-stress tbody");
    tbStress.innerHTML = "";
    d.stage4_anti_shortcut.forEach((r) => {
      const tr = document.createElement("tr");
      if (r.variant === "gaussian_s1") tr.className = "is-winner";
      tr.innerHTML = `
        <th>${r.variant}</th>
        <td>${r.val_f1_mean.toFixed(4)}</td>
        <td>${r.stress_f1_mean.toFixed(4)}</td>
        <td>${r.shortcut_drop >= 0 ? "+" : ""}${r.shortcut_drop.toFixed(4)}</td>
      `;
      tbStress.appendChild(tr);
    });

    // Confusion Matrix
    const cmHead = document.querySelector("#tbl-cm thead");
    const cmBody = document.querySelector("#tbl-cm tbody");
    cmHead.innerHTML = `<tr><th scope="col">Thật \\ Đoán</th>${d.class_names.map((c) => `<th scope="col">${c}</th>`).join("")}</tr>`;
    cmBody.innerHTML = "";
    d.confusion_matrix_internal.forEach((row, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `<th>${d.class_names[i]}</th>${row
        .map((val, j) => `<td class="${i === j ? "cm-diag" : ""}">${val}</td>`)
        .join("")}`;
      cmBody.appendChild(tr);
    });

    // Stage 5 table
    const tbS5 = document.querySelector("#tbl-s5 tbody");
    tbS5.innerHTML = "";
    d.stage5_single_models.forEach((r, idx) => {
      const tr = document.createElement("tr");
      if (idx === 0) tr.className = "is-winner";
      tr.innerHTML = `
        <th>${r.model}</th>
        <td>${r.family}</td>
        <td>${r.preprocessing}</td>
        <td>${r.val_f1_mean.toFixed(4)} ± ${r.val_f1_std.toFixed(4)}</td>
        <td>${r.stress_f1_mean.toFixed(4)}</td>
        <td>${r.log_loss_mean.toFixed(4)}</td>
        <td>${r.infer_ms_img.toFixed(3)}</td>
      `;
      tbS5.appendChild(tr);
    });
  }

  loadSamples();
  loadDashboard();
})();
