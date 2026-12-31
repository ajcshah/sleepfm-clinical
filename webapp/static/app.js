(() => {
  const STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"];
  const STAGE_COLORS = {
    0: "#f59e0b", // Wake
    1: "#38bdf8", // N1
    2: "#3b82f6", // N2
    3: "#6366f1", // N3
    4: "#ec4899", // REM
  };
  // Standard clinical hypnogram y-order: Wake (top), REM, N1, N2, N3 (bottom)
  const HYPNO_Y_INDEX = { 0: 0, 4: 1, 1: 2, 2: 3, 3: 4 };
  const HYPNO_Y_LABELS = ["Wake", "REM", "N1", "N2", "N3"];

  const state = {
    singleFile: null,
    singleUploaded: null,
    singleJobId: null,
    singlePollTimer: null,
    currentConditions: [],
    currentStaging: null,
    batchItems: [], // { name, path, size_bytes, source, fileObj? }
    batchJobId: null,
    batchPollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function fmtBytes(bytes) {
    if (!bytes && bytes !== 0) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function fmtTimeMin(epochIdx30s) {
    const totalSec = epochIdx30s * 30;
    const h = Math.floor(totalSec / 3600);
    const m = Math.floor((totalSec % 3600) / 60);
    const s = totalSec % 60;
    return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  async function fetchJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function uploadRawFile(file) {
    const res = await fetch("/api/upload", {
      method: "POST",
      headers: { "X-Filename": encodeURIComponent(file.name) },
      body: file,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Upload failed (HTTP ${res.status})`);
    return data;
  }

  // -------------------- TABS --------------------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "history") loadRuns();
    });
  });

  // -------------------- HEALTH --------------------
  async function loadHealth() {
    try {
      const info = await fetchJson("/api/health");
      const pills = [];
      const devLabel = info.cuda_available ? `GPU: ${info.gpu_name}` : "CPU Mode";
      pills.push(`<span class="pill pill-ok">${devLabel}</span>`);
      const allCkpts = info.checkpoints.model_base && info.checkpoints.model_sleep_staging && info.checkpoints.model_diagnosis;
      pills.push(
        allCkpts
          ? `<span class="pill pill-ok">All 3 Checkpoints Ready</span>`
          : `<span class="pill pill-warn">Some Checkpoints Missing</span>`
      );
      pills.push(`<span class="pill pill-muted">PyTorch ${info.torch_version}</span>`);
      $("systemPills").innerHTML = pills.join("");
      if (!info.demo_edf_available) {
        $("btnRunDemo").classList.add("hidden");
      }
    } catch (err) {
      $("systemPills").innerHTML = `<span class="pill pill-warn">Server unreachable</span>`;
    }
  }

  // -------------------- SINGLE FILE UI --------------------
  const singleDrop = $("singleDropzone");
  const singleInput = $("singleFileInput");

  singleDrop.addEventListener("click", () => singleInput.click());
  singleDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    singleDrop.classList.add("dragover");
  });
  singleDrop.addEventListener("dragleave", () => singleDrop.classList.remove("dragover"));
  singleDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    singleDrop.classList.remove("dragover");
    if (e.dataTransfer.files.length) selectSingleFile(e.dataTransfer.files[0]);
  });
  singleInput.addEventListener("change", () => {
    if (singleInput.files.length) selectSingleFile(singleInput.files[0]);
  });

  function selectSingleFile(file) {
    state.singleFile = file;
    state.singleUploaded = null;
    $("singleFileMeta").textContent = `Selected: ${file.name} (${fmtBytes(file.size)})`;
    $("btnRunSingle").disabled = false;
    $("singleError").classList.add("hidden");
  }

  async function startSingleAnalysis(useDemo = false) {
    $("singleError").classList.add("hidden");
    $("singleResults").classList.add("hidden");
    $("singleProgressWrap").classList.remove("hidden");
    $("singleProgressBar").style.width = "3%";
    $("singleProgressText").textContent = useDemo ? "Starting built-in demo EDF…" : "Uploading file to local server…";
    $("btnRunSingle").disabled = true;
    $("btnRunDemo").disabled = true;

    try {
      let payload = {
        use_demo: useDemo,
        age: parseFloat($("singleAge").value) || 55,
        sex: $("singleSex").value,
        run_sleep_staging: $("singleRunStaging").checked,
        run_disease_prediction: $("singleRunDiagnosis").checked,
        keep_embeddings: $("singleKeepEmbeddings").checked,
      };
      if (!useDemo) {
        if (!state.singleFile) throw new Error("Please select an EDF or HDF5 file first.");
        const uploaded = await uploadRawFile(state.singleFile);
        state.singleUploaded = uploaded;
        payload.path = uploaded.path;
        payload.filename = uploaded.filename;
      }

      const resp = await fetchJson("/api/analyze/single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.singleJobId = resp.job_id;
      pollSingleJob(resp.job_id);
    } catch (err) {
      showSingleError(err.message);
      $("btnRunSingle").disabled = !state.singleFile;
      $("btnRunDemo").disabled = false;
    }
  }

  function showSingleError(msg) {
    $("singleError").textContent = msg;
    $("singleError").classList.remove("hidden");
    $("singleProgressWrap").classList.add("hidden");
  }

  function pollSingleJob(jobId) {
    if (state.singlePollTimer) clearInterval(state.singlePollTimer);
    const tick = async () => {
      try {
        const job = await fetchJson(`/api/jobs/${jobId}`);
        const pct = Math.max(3, Math.round((job.progress || 0) * 100));
        $("singleProgressBar").style.width = `${pct}%`;
        $("singleProgressText").textContent = `${pct}% — ${job.message || job.status}`;

        if (job.status === "completed") {
          clearInterval(state.singlePollTimer);
          $("btnRunSingle").disabled = !state.singleFile;
          $("btnRunDemo").disabled = false;
          renderSingleResult(job.job_id, job.result);
        } else if (job.status === "failed") {
          clearInterval(state.singlePollTimer);
          $("btnRunSingle").disabled = !state.singleFile;
          $("btnRunDemo").disabled = false;
          showSingleError(job.message || "Analysis failed.");
        }
      } catch (err) {
        clearInterval(state.singlePollTimer);
        showSingleError(err.message);
        $("btnRunSingle").disabled = !state.singleFile;
        $("btnRunDemo").disabled = false;
      }
    };
    tick();
    state.singlePollTimer = setInterval(tick, 900);
  }

  $("btnRunSingle").addEventListener("click", () => startSingleAnalysis(false));
  $("btnRunDemo").addEventListener("click", () => startSingleAnalysis(true));

  function renderSingleResult(jobId, res) {
    $("singleResults").classList.remove("hidden");
    $("resTitle").textContent = `Results: ${res.subject_id}`;
    const durMin = (res.recording.duration_sec / 60).toFixed(1);
    const anMin = (res.recording.analyzed_duration_sec / 60).toFixed(1);
    $("resSubtitle").textContent = `File: ${res.source_filename} • Recording: ${durMin} min (analyzed ${anMin} min) • Device: ${res.device} • Runtime: ${res.elapsed_sec}s`;

    // Download buttons
    const dlMap = [
      ["results_zip", "Download All (.zip)", "btn-primary"],
      ["sleep_staging_30s_csv", "Sleep Stages 30s (.csv)", "btn-secondary"],
      ["sleep_staging_5s_csv", "Sleep Stages 5s (.csv)", "btn-secondary"],
      ["disease_predictions_csv", "Disease Risk (.csv)", "btn-secondary"],
      ["embeddings_5s_hdf5", "Embeddings 5s (.hdf5)", "btn-secondary"],
      ["embeddings_5min_hdf5", "Embeddings 5m (.hdf5)", "btn-secondary"],
      ["summary_json", "Summary (.json)", "btn-secondary"],
    ];
    $("resDownloads").innerHTML = dlMap
      .filter(([key]) => res.downloads && res.downloads[key])
      .map(
        ([key, label, cls]) =>
          `<a class="btn btn-sm ${cls}" href="/api/download/${encodeURIComponent(jobId)}/${encodeURIComponent(res.downloads[key])}" download>${label}</a>`
      )
      .join("");

    // Modalities
    const modHtml = [];
    for (const m of ["BAS", "RESP", "EKG", "EMG"]) {
      const chs = res.recording.modality_to_channels[m] || [];
      if (chs.length) {
        modHtml.push(`<span class="pill pill-ok" title="${chs.join(", ")}">${m}: ${chs.length} ch (${chs.slice(0, 3).join(", ")}${chs.length > 3 ? "…" : ""})</span>`);
      } else {
        modHtml.push(`<span class="pill pill-warn">${m}: missing (masked)</span>`);
      }
    }
    if (res.recording.unmapped_channels && res.recording.unmapped_channels.length) {
      modHtml.push(`<span class="pill pill-muted" title="${res.recording.unmapped_channels.join(", ")}">Unmapped: ${res.recording.unmapped_channels.length} ch</span>`);
    }
    $("resModalityRow").innerHTML = modHtml.join("");

    // Sleep staging section
    if (res.sleep_staging) {
      const m = res.sleep_staging.metrics;
      $("resKpiGrid").innerHTML = [
        ["Total Recording", `${m.total_recording_time_min} min`, `${m.num_30s_epochs} epochs (30s)`],
        ["Total Sleep Time", `${m.total_sleep_time_min} min`, `${m.stage_transitions} transitions`],
        ["Sleep Efficiency", `${m.sleep_efficiency_pct}%`, "TST / TRT"],
        ["Sleep Latency", `${m.sleep_onset_latency_min} min`, "Time to first sleep"],
        ["WASO", `${m.waso_min} min`, "Wake after sleep onset"],
        ["REM Latency", m.rem_latency_min !== null ? `${m.rem_latency_min} min` : "—", "From sleep onset"],
      ]
        .map(
          ([label, val, sub]) =>
            `<div class="kpi"><div class="kpi-label">${label}</div><div class="kpi-val">${val}</div><div class="kpi-sub">${sub}</div></div>`
        )
        .join("");

      $("resStagingCard").classList.remove("hidden");
      state.currentStaging = res.sleep_staging;
      drawHypnogram(res.sleep_staging.epochs_30s);
      drawProbChart(res.sleep_staging.epochs_30s);
      renderStageDist(m);
    } else {
      $("resKpiGrid").innerHTML = "";
      $("resStagingCard").classList.add("hidden");
    }

    // Disease risk section
    if (res.disease_prediction) {
      $("resDiseaseCard").classList.remove("hidden");
      state.currentConditions = res.disease_prediction.all_conditions || [];
      renderTopDiseases(state.currentConditions.slice(0, 15));
      $("diseaseSearch").value = "";
      renderDiseaseTable("");
    } else {
      $("resDiseaseCard").classList.add("hidden");
    }
  }

  function drawHypnogram(epochs) {
    const canvas = $("hypnogramCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 58, r: 18, t: 18, b: 32 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const ids = epochs.stage_ids || [];
    const n = ids.length;
    if (!n) return;

    // Grid & Y labels
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    HYPNO_Y_LABELS.forEach((lbl, i) => {
      const y = pad.t + (i / 4) * plotH;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(W - pad.r, y);
      ctx.stroke();

      ctx.fillStyle = "#94a3b8";
      ctx.fillText(lbl, pad.l - 10, y);
    });

    // X axis ticks (hours)
    const totalHours = (n * 30) / 3600;
    const stepH = totalHours > 6 ? 1 : 0.5;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let h = 0; h <= totalHours + 0.01; h += stepH) {
      const x = pad.l + (h / Math.max(totalHours, 0.01)) * plotW;
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(`${h.toFixed(stepH < 1 ? 1 : 0)}h`, x, H - pad.b + 8);
    }

    // Step line + colored segments
    const dx = plotW / n;
    ctx.lineWidth = 2.2;
    for (let i = 0; i < n; i++) {
      const st = ids[i];
      const y = pad.t + (HYPNO_Y_INDEX[st] / 4) * plotH;
      const x0 = pad.l + i * dx;
      const x1 = pad.l + (i + 1) * dx;
      ctx.strokeStyle = STAGE_COLORS[st] || "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(x0, y);
      ctx.lineTo(x1, y);
      ctx.stroke();

      if (i > 0 && ids[i] !== ids[i - 1]) {
        const yPrev = pad.t + (HYPNO_Y_INDEX[ids[i - 1]] / 4) * plotH;
        ctx.strokeStyle = "rgba(148, 163, 184, 0.4)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x0, yPrev);
        ctx.lineTo(x0, y);
        ctx.stroke();
        ctx.lineWidth = 2.2;
      }
    }

    // Hover tooltip
    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = ((e.clientX - rect.left) / rect.width) * W;
      const idx = Math.floor(((mx - pad.l) / plotW) * n);
      const tip = $("hypnoTooltip");
      if (idx < 0 || idx >= n) {
        tip.classList.add("hidden");
        return;
      }
      const st = ids[idx];
      const pr = epochs.probs[idx] || [];
      tip.innerHTML =
        `<strong>${fmtTimeMin(idx)}</strong> — ${STAGE_NAMES[st]}<br/>` +
        STAGE_NAMES.map((nm, k) => `${nm}: ${((pr[k] || 0) * 100).toFixed(0)}%`).join(" · ");
      tip.classList.remove("hidden");
      const leftPx = Math.min(rect.width - 260, Math.max(8, e.clientX - rect.left + 12));
      tip.style.left = `${leftPx}px`;
      tip.style.top = `10px`;
    };
    canvas.onmouseleave = () => $("hypnoTooltip").classList.add("hidden");
  }

  function drawProbChart(epochs) {
    const canvas = $("probCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 58, r: 18, t: 10, b: 22 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const probs = epochs.probs || [];
    const n = probs.length;
    if (!n) return;

    const barW = Math.max(1, plotW / n);
    for (let i = 0; i < n; i++) {
      const x = pad.l + (i / n) * plotW;
      let yBottom = pad.t + plotH;
      for (let k = 0; k < 5; k++) {
        const h = (probs[i][k] || 0) * plotH;
        ctx.fillStyle = STAGE_COLORS[k];
        ctx.fillRect(x, yBottom - h, barW + 0.5, h);
        yBottom -= h;
      }
    }

    // Legend
    ctx.font = "11px Segoe UI, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    let lx = pad.l;
    STAGE_NAMES.forEach((nm, k) => {
      ctx.fillStyle = STAGE_COLORS[k];
      ctx.fillRect(lx, H - 14, 10, 10);
      ctx.fillStyle = "#cbd5e1";
      ctx.fillText(nm, lx + 14, H - 9);
      lx += 66;
    });
  }

  function renderStageDist(metrics) {
    const html = STAGE_NAMES.map((nm, idx) => {
      const mins = metrics.stage_minutes[nm] || 0;
      const pctTrt = metrics.stage_pct_trt[nm] || 0;
      const pctTst = metrics.stage_pct_tst[nm] || 0;
      const extra = idx === 0 ? `${pctTrt}% TRT` : `${pctTst}% TST`;
      return `
        <div class="bar-row">
          <div class="bar-label"><strong>${nm}</strong> (${mins} min)</div>
          <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, pctTrt)}%; background:${STAGE_COLORS[idx]}"></div></div>
          <div class="bar-val">${extra}</div>
        </div>
      `;
    }).join("");
    $("stageDistBars").innerHTML = html;
  }

  function renderTopDiseases(topList) {
    if (!topList.length) return;
    const maxVal = Math.max(...topList.map((d) => d.log_hazard), 1);
    const minVal = Math.min(...topList.map((d) => d.log_hazard), 0);
    const span = Math.max(maxVal - minVal, 0.001);

    $("topDiseaseBars").innerHTML = topList
      .map((d) => {
        const w = Math.max(5, ((d.log_hazard - minVal) / span) * 100);
        return `
          <div class="bar-row">
            <div class="bar-label" title="${d.phenotype} (Phecode ${d.phecode})">${d.phenotype}</div>
            <div class="bar-track"><div class="bar-fill" style="width:${w.toFixed(1)}%; background: linear-gradient(90deg, #0284c7, #ec4899)"></div></div>
            <div class="bar-val">${d.log_hazard.toFixed(3)}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderDiseaseTable(query) {
    const q = (query || "").trim().toLowerCase();
    const filtered = q
      ? state.currentConditions.filter(
          (c) => c.phenotype.toLowerCase().includes(q) || c.phecode.toLowerCase().includes(q)
        )
      : state.currentConditions;

    const shown = filtered.slice(0, 200);
    $("diseaseCountLabel").textContent =
      filtered.length > shown.length
        ? `Showing top ${shown.length} of ${filtered.length} matching phenotypes`
        : `${filtered.length} phenotypes`;

    $("diseaseTableBody").innerHTML = shown
      .map(
        (c) => `
          <tr>
            <td>#${c.rank}</td>
            <td><code>${c.phecode}</code></td>
            <td>${c.phenotype}</td>
            <td class="num">${c.log_hazard.toFixed(4)}</td>
          </tr>
        `
      )
      .join("");
  }

  $("diseaseSearch").addEventListener("input", (e) => renderDiseaseTable(e.target.value));

  // -------------------- BATCH UI --------------------
  const batchDrop = $("batchDropzone");
  const batchInput = $("batchFileInput");

  batchDrop.addEventListener("click", () => batchInput.click());
  batchDrop.addEventListener("dragover", (e) => {
    e.preventDefault();
    batchDrop.classList.add("dragover");
  });
  batchDrop.addEventListener("dragleave", () => batchDrop.classList.remove("dragover"));
  batchDrop.addEventListener("drop", (e) => {
    e.preventDefault();
    batchDrop.classList.remove("dragover");
    addBatchUploadFiles(Array.from(e.dataTransfer.files));
  });
  batchInput.addEventListener("change", () => {
    addBatchUploadFiles(Array.from(batchInput.files));
    batchInput.value = "";
  });

  function addBatchUploadFiles(fileList) {
    for (const f of fileList) {
      if (!/\.(edf|hdf5|h5)$/i.test(f.name)) continue;
      state.batchItems.push({
        name: f.name,
        size_bytes: f.size,
        source: "Upload",
        fileObj: f,
        path: null,
      });
    }
    renderBatchQueue();
  }

  $("btnScanFolder").addEventListener("click", async () => {
    $("batchError").classList.add("hidden");
    const folder = $("batchFolderInput").value.trim();
    if (!folder) return;
    try {
      const resp = await fetchJson("/api/scan-folder", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ folder, recursive: $("batchRecursive").checked }),
      });
      if (!resp.files.length) {
        $("batchError").textContent = `No .edf or .hdf5 files found in ${resp.folder}`;
        $("batchError").classList.remove("hidden");
        return;
      }
      for (const f of resp.files) {
        state.batchItems.push({
          name: f.name,
          path: f.path,
          size_bytes: f.size_bytes,
          source: "Local Folder",
          fileObj: null,
        });
      }
      renderBatchQueue();
    } catch (err) {
      $("batchError").textContent = err.message;
      $("batchError").classList.remove("hidden");
    }
  });

  $("btnClearBatch").addEventListener("click", () => {
    state.batchItems = [];
    renderBatchQueue();
  });

  function renderBatchQueue() {
    const hasItems = state.batchItems.length > 0;
    $("batchQueueWrap").classList.toggle("hidden", !hasItems);
    $("btnRunBatch").disabled = !hasItems;
    $("batchQueueTitle").textContent = `Selected Recordings (${state.batchItems.length})`;

    $("batchQueueBody").innerHTML = state.batchItems
      .map(
        (item, idx) => `
          <tr>
            <td>${idx + 1}</td>
            <td>${item.name}</td>
            <td>${item.source}</td>
            <td class="num">${fmtBytes(item.size_bytes)}</td>
            <td><button class="btn btn-ghost btn-sm" data-rm="${idx}">Remove</button></td>
          </tr>
        `
      )
      .join("");

    $("batchQueueBody").querySelectorAll("button[data-rm]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.batchItems.splice(parseInt(btn.dataset.rm, 10), 1);
        renderBatchQueue();
      });
    });
  }

  $("btnRunBatch").addEventListener("click", async () => {
    $("batchError").classList.add("hidden");
    $("batchResults").classList.add("hidden");
    $("batchProgressWrap").classList.remove("hidden");
    $("batchProgressBar").style.width = "2%";
    $("btnRunBatch").disabled = true;

    try {
      const resolvedFiles = [];
      for (let i = 0; i < state.batchItems.length; i++) {
        const item = state.batchItems[i];
        if (item.fileObj && !item.path) {
          $("batchProgressText").textContent = `Uploading ${i + 1}/${state.batchItems.length}: ${item.name}…`;
          const up = await uploadRawFile(item.fileObj);
          item.path = up.path;
        }
        resolvedFiles.push({ name: item.name, path: item.path });
      }

      let demoCsvText = "";
      const csvFile = $("batchDemoCsv").files[0];
      if (csvFile) demoCsvText = await csvFile.text();

      const resp = await fetchJson("/api/analyze/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          files: resolvedFiles,
          default_age: parseFloat($("batchDefaultAge").value) || 55,
          default_sex: $("batchDefaultSex").value,
          demographics_csv: demoCsvText,
          run_sleep_staging: $("batchRunStaging").checked,
          run_disease_prediction: $("batchRunDiagnosis").checked,
          keep_embeddings: $("batchKeepEmbeddings").checked,
        }),
      });
      state.batchJobId = resp.job_id;
      pollBatchJob(resp.job_id);
    } catch (err) {
      $("batchError").textContent = err.message;
      $("batchError").classList.remove("hidden");
      $("batchProgressWrap").classList.add("hidden");
      $("btnRunBatch").disabled = state.batchItems.length === 0;
    }
  });

  function pollBatchJob(jobId) {
    if (state.batchPollTimer) clearInterval(state.batchPollTimer);
    const tick = async () => {
      try {
        const job = await fetchJson(`/api/jobs/${jobId}`);
        const pct = Math.max(3, Math.round((job.progress || 0) * 100));
        $("batchProgressBar").style.width = `${pct}%`;
        $("batchProgressText").textContent = `${pct}% — ${job.message || job.status}`;

        if (job.status === "completed") {
          clearInterval(state.batchPollTimer);
          $("btnRunBatch").disabled = state.batchItems.length === 0;
          renderBatchResult(job.job_id, job.result);
        } else if (job.status === "failed") {
          clearInterval(state.batchPollTimer);
          $("btnRunBatch").disabled = state.batchItems.length === 0;
          $("batchError").textContent = job.message || "Batch failed.";
          $("batchError").classList.remove("hidden");
        }
      } catch (err) {
        clearInterval(state.batchPollTimer);
        $("batchError").textContent = err.message;
        $("batchError").classList.remove("hidden");
        $("btnRunBatch").disabled = state.batchItems.length === 0;
      }
    };
    tick();
    state.batchPollTimer = setInterval(tick, 1200);
  }

  function renderBatchResult(jobId, res) {
    $("batchResults").classList.remove("hidden");
    $("batchResTitle").textContent = `Batch Dataset (${res.completed_files}/${res.total_files} Succeeded)`;
    $("batchResSubtitle").textContent =
      res.failed_files > 0 ? `${res.failed_files} file(s) failed — see table below.` : "All recordings processed cleanly.";

    const dlMap = [
      ["batch_dataset_zip", "Download Full Dataset (.zip)", "btn-primary"],
      ["batch_summary_csv", "Cohort Summary (.csv)", "btn-secondary"],
      ["batch_disease_hazards_csv", "Disease Hazards Matrix (.csv)", "btn-secondary"],
      ["batch_sleep_stages_30s_csv", "All 30s Sleep Stages (.csv)", "btn-secondary"],
    ];
    $("batchDownloads").innerHTML = dlMap
      .filter(([key]) => res.downloads && res.downloads[key])
      .map(
        ([key, label, cls]) =>
          `<a class="btn btn-sm ${cls}" href="/api/download/${encodeURIComponent(jobId)}/${encodeURIComponent(res.downloads[key])}" download>${label}</a>`
      )
      .join("");

    $("batchResultsBody").innerHTML = (res.rows || [])
      .map((r) => {
        const badge =
          r.status === "ok"
            ? `<span class="badge badge-ok">OK</span>`
            : `<span class="badge badge-fail" title="${r.error || ""}">Failed</span>`;
        return `
          <tr>
            <td><strong>${r.subject_id}</strong></td>
            <td>${badge}</td>
            <td>${r.present_modalities || "—"}</td>
            <td class="num">${r.duration_min ?? "—"}</td>
            <td class="num">${r.tst_min ?? "—"}</td>
            <td class="num">${r.sleep_efficiency_pct ?? "—"}</td>
            <td class="num">${r.rem_pct_tst ?? "—"}</td>
            <td>${r.top_5_phenotypes || r.error || "—"}</td>
          </tr>
        `;
      })
      .join("");
  }

  // -------------------- SAVED RUNS --------------------
  async function loadRuns() {
    try {
      const data = await fetchJson("/api/runs");
      const runs = data.runs || [];
      if (!runs.length) {
        $("runsTableBody").innerHTML = `<tr><td colspan="5" class="muted">No saved runs yet.</td></tr>`;
        return;
      }
      $("runsTableBody").innerHTML = runs
        .map((r) => {
          const bCls =
            r.status === "completed" ? "badge-ok" : r.status === "failed" ? "badge-fail" : "badge-run";
          const btn =
            r.status === "completed"
              ? `<button class="btn btn-secondary btn-sm" data-open-run="${r.job_id}" data-mode="${r.mode}">Open</button>`
              : `<span class="muted">${r.message || ""}</span>`;
          return `
            <tr>
              <td>${r.created_at || ""}</td>
              <td>${r.mode || ""}</td>
              <td>${r.title || r.job_id}</td>
              <td><span class="badge ${bCls}">${r.status}</span></td>
              <td>${btn}</td>
            </tr>
          `;
        })
        .join("");

      $("runsTableBody").querySelectorAll("button[data-open-run]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const job = await fetchJson(`/api/jobs/${btn.dataset.openRun}`);
          if (job.mode === "single" && job.result) {
            document.querySelector('.tab-btn[data-tab="single"]').click();
            renderSingleResult(job.job_id, job.result);
          } else if (job.mode === "batch" && job.result) {
            document.querySelector('.tab-btn[data-tab="batch"]').click();
            renderBatchResult(job.job_id, job.result);
          }
        });
      });
    } catch (err) {
      $("runsTableBody").innerHTML = `<tr><td colspan="5" class="muted">Failed to load runs: ${err.message}</td></tr>`;
    }
  }

  $("btnRefreshRuns").addEventListener("click", loadRuns);

  loadHealth();
})();
