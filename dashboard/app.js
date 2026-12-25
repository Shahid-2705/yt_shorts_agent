const state = { selectedTaskId: null, pollTimer: null };
const $ = (id) => document.getElementById(id);

async function api(url, opts = {}) {
  const res = await fetch(url, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

function esc(v) {
  const d = document.createElement("div");
  d.textContent = v == null ? "" : String(v);
  return d.innerHTML;
}

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 2600);
}

function badgeCls(status) {
  if (status === "scheduled" || status === "completed") return "b-ok";
  if (status === "dry_run_scheduled" || status === "running") return "b-info";
  if (status === "quarantined" || status === "queued" || status === "deferred_quota") return "b-warn";
  if (status === "failed" || status === "blocked_copyright") return "b-bad";
  return "b-muted";
}

function scoreCls(s) {
  if (s == null) return "b-muted";
  return s >= 80 ? "b-ok" : s >= 75 ? "b-warn" : "b-bad";
}

function renderHardware(hw, plan, vram) {
  const active = (hw && hw.active_tier) || (vram && vram.available ? "dgpu" : "cpu");
  const override = (hw && hw.override) || "auto";

  document.querySelectorAll(".hw-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.hw === override);
  });

  $("hw-tier-pill").textContent = `${active.toUpperCase()} TIER${override === "auto" ? " (AUTO)" : ""}`;
  $("gpu-name").textContent = (hw && hw.gpu_name) || (vram && vram.name) || "CPU-Only System";

  if (active === "dgpu" && vram && vram.available) {
    $("vram-text").textContent = `VRAM ${vram.used_mib} / ${vram.total_mib} MiB (${vram.percent}%)`;
    $("vram-bar").style.width = `${Math.min(100, vram.percent)}%`;
  } else if (hw && hw.ram_total_gb > 0) {
    $("vram-text").textContent = `RAM ${hw.ram_used_gb} / ${hw.ram_total_gb} GB (${hw.ram_percent}%)`;
    $("vram-bar").style.width = `${Math.min(100, hw.ram_percent)}%`;
  } else {
    $("vram-text").textContent = `${(hw && hw.optimal_threads) || "?"} threads`;
    $("vram-bar").style.width = "100%";
  }

  $("hw-plan-note").textContent = (plan && plan.notes) || "Adaptive local compute ready.";
  $("ram-text").textContent = hw && hw.ram_total_gb ? `${hw.optimal_threads}/${hw.cpu_threads}T · ${hw.ram_total_gb}GB RAM` : "";
  $("enc-badge").textContent = `ENC: ${(plan && plan.ffmpeg_codec_plan && plan.ffmpeg_codec_plan[0]) || "libx264"}`;
}

async function loadStatus() {
  try {
    const data = await api("/api/status");
    $("tz-badge").textContent = `TZ ${data.timezone_offset}`;
    renderHardware(data.hardware, data.optimization_plan, data.gpu_vram);

    const svc = data.services || {};
    const imgModel = svc.diffusers?.model ? String(svc.diffusers.model).split("/").pop() : "Diffusers";
    const pills = [
      { label: "Ollama", ok: !!svc.ollama?.ok },
      { label: `Whisper:${svc.whisper?.model || "auto"}`, ok: !!svc.whisper?.ok },
      { label: "TTS", ok: !!svc.piper?.ok },
      { label: imgModel, ok: !!svc.diffusers?.ok },
      { label: "FFmpeg", ok: !!svc.ffmpeg?.ok },
      { label: "yt-dlp", ok: !!svc.yt_dlp?.ok },
    ];
    for (const [k, v] of Object.entries(svc.oauth?.profiles || {})) {
      pills.push({ label: `OAuth:${k}`, ok: !!v });
    }
    $("service-pills").innerHTML = pills
      .map((p) => `<span class="svc-pill ${p.ok ? "ok" : "bad"}">${esc(p.label)}</span>`)
      .join("");

    const st = data.stats || {};
    $("kpi-scheduled").textContent = st.scheduled_count ?? 0;
    $("kpi-today").textContent = `${st.uploads_today_utc ?? 0}/${st.max_daily_api_uploads ?? 6}`;
    $("kpi-compliance").textContent = st.avg_compliance_score ?? 0;
    $("kpi-quarantined").textContent = st.quarantined_count ?? 0;
  } catch (err) {
    console.error("Status error:", err);
  }
}

async function setHardwareProfile(profile) {
  try {
    const res = await api("/api/hardware/profile", {
      method: "POST",
      body: JSON.stringify({ profile }),
    });
    renderHardware(res.hardware, res.optimization_plan, {
      available: res.hardware?.vram_available,
      name: res.hardware?.gpu_name,
      used_mib: res.hardware?.vram_used_mib,
      total_mib: res.hardware?.vram_total_mib,
      percent: res.hardware?.vram_percent,
    });
    toast(`Compute profile -> ${profile.toUpperCase()}`);
    loadStatus();
  } catch (err) {
    toast(`Profile switch failed: ${err.message}`);
  }
}

async function loadStreamers() {
  try {
    const data = await api("/api/config/streamers");
    const sel = $("streamer-select");
    const prev = sel.value;
    sel.innerHTML = ['<option value="">Auto-Rotate</option>']
      .concat((data.streamers || []).filter((e) => e.name).map((e) => `<option value="${esc(e.name)}">${esc(e.name)}</option>`))
      .join("");
    if (prev) sel.value = prev;
  } catch (err) {
    console.error("Streamers error:", err);
  }
}

async function loadJobs() {
  const qs = new URLSearchParams();
  if ($("filter-profile").value) qs.set("profile", $("filter-profile").value);
  if ($("filter-status").value) qs.set("status", $("filter-status").value);
  try {
    const data = await api(`/api/jobs?${qs}`);
    const jobs = data.jobs || [];
    const grid = $("gallery-grid");
    if (!jobs.length) {
      grid.innerHTML = `<div class="muted mono tiny">No reels match the active filter.</div>`;
      return;
    }
    grid.innerHTML = jobs.map((j) => {
      const vid = j.preview_url
        ? `<video controls preload="metadata" src="${esc(j.preview_url)}"></video>`
        : `<div class="reel-empty">NO LOCAL MP4<br/>[${esc(j.status)}]</div>`;
      const score = j.compliance_score != null ? `${j.compliance_score}/100` : "N/A";
      const yt = j.youtube_url
        ? `<a href="${esc(j.youtube_url)}" target="_blank" rel="noopener">Open Short ↗</a>`
        : `<span class="mono tiny muted">${esc(j.job_id)}</span>`;
      const del = j.media_bucket && j.media_filename
        ? `<button class="btn btn-danger" onclick="deleteMedia('${esc(j.media_bucket)}','${esc(j.media_filename)}')">Delete</button>`
        : "";
      return `
        <article class="reel-card">
          <div class="reel-stage">${vid}</div>
          <div class="reel-body">
            <h3 class="reel-title">${esc(j.title || j.job_id)}</h3>
            <div class="badge-row">
              <span class="badge ${badgeCls(j.status)}">${esc(j.status)}</span>
              <span class="badge ${scoreCls(j.compliance_score)}">${score}</span>
              <span class="badge b-muted">${esc(j.profile || "default")}</span>
              ${j.made_for_kids ? `<span class="badge b-info">Kids</span>` : ""}
            </div>
            <div class="mono tiny muted">${j.scheduled_publish_at_utc ? `Publish: ${esc(j.scheduled_publish_at_utc)}` : "Unscheduled"}</div>
            <div class="reel-foot">${yt}${del}</div>
          </div>
        </article>`;
    }).join("");
  } catch (err) {
    console.error("Jobs error:", err);
  }
}

async function deleteMedia(bucket, filename) {
  if (!confirm(`Delete ${bucket}/${filename} from disk?`)) return;
  try {
    await api(`/api/media/${encodeURIComponent(bucket)}/${encodeURIComponent(filename)}`, { method: "DELETE" });
    toast("Deleted media file");
    await Promise.all([loadJobs(), loadStatus()]);
  } catch (err) {
    toast(`Delete failed: ${err.message}`);
  }
}

function renderLogs(lines) {
  const box = $("task-logs");
  const stick = box.scrollHeight - box.scrollTop - box.clientHeight < 48;
  box.innerHTML = lines.length
    ? lines.map((ln) => {
        let cls = "";
        if (/\[ERROR\]|ERROR|Traceback|FAILED/i.test(ln)) cls = "err";
        else if (/\[WARN\]|WARNING|NOTICE/i.test(ln)) cls = "warn";
        else if (/\[OK\]|completed|scheduled/i.test(ln)) cls = "ok";
        else if (/^\[?\d+\/\d+\]|\[INFO\]/.test(ln)) cls = "info";
        return `<div class="log-line ${cls}">${esc(ln)}</div>`;
      }).join("")
    : `<div class="log-line muted">Waiting for worker output...</div>`;
  if (stick) box.scrollTop = box.scrollHeight;
}

async function loadTasksAndLogs() {
  try {
    const data = await api("/api/tasks");
    const tasks = data.tasks || [];
    const active = tasks.some((t) => t.status === "running" || t.status === "queued");
    $("queue-indicator").textContent = active ? "WORKER ACTIVE" : "IDLE";
    $("live-beacon").classList.toggle("busy", active);

    if (!state.selectedTaskId && tasks.length) state.selectedTaskId = tasks[0].task_id;
    $("tasks-list").innerHTML = tasks.length
      ? tasks.map((t) => `
          <button type="button" class="q-chip ${t.task_id === state.selectedTaskId ? "active" : ""}" onclick="selectTask('${esc(t.task_id)}')">
            <span>${esc(t.summary || t.action)}</span>
            <span class="badge ${badgeCls(t.status)}">${esc(t.status)}</span>
          </button>`).join("")
      : `<span class="mono tiny muted">Queue empty.</span>`;

    if (state.selectedTaskId) {
      const logData = await api(`/api/tasks/${encodeURIComponent(state.selectedTaskId)}/logs`);
      renderLogs(logData.logs || []);
    }
    active ? startPoll() : stopPoll();
  } catch (err) {
    console.error("Tasks error:", err);
  }
}

function selectTask(id) {
  state.selectedTaskId = id;
  loadTasksAndLogs();
}

function startPoll() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(() => Promise.all([loadTasksAndLogs(), loadStatus(), loadJobs()]), 2500);
}

function stopPoll() {
  if (!state.pollTimer) return;
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

async function triggerRun(action) {
  const payload = {
    action,
    dry_run: $("dry-run-toggle").checked,
    streamer: $("streamer-select").value,
    count: Number($("streamer-count").value || 3),
    genre: $("kids-genre").value,
    profile: $("sync-profile").value,
  };
  try {
    const task = await api("/api/run", { method: "POST", body: JSON.stringify(payload) });
    state.selectedTaskId = task.task_id;
    toast(`Queued ${action}`);
    await loadTasksAndLogs();
    startPoll();
  } catch (err) {
    toast(`Queue failed: ${err.message}`);
  }
}

async function loadAutopilot() {
  try {
    const c = await api("/api/autopilot");
    $("ap-enabled").checked = !!c.enabled;
    $("ap-times").value = (c.daily_times_local || []).join(", ");
    $("ap-sync").checked = !!c.sync_analytics_first;
    $("ap-dry-run").checked = !!c.dry_run;
    $("ap-count").value = c.streamer_clip_count || 3;
    const set = new Set(c.profiles || []);
    document.querySelectorAll('input[name="ap-profile"]').forEach((cb) => { cb.checked = set.has(cb.value); });
  } catch (err) {
    console.error("Autopilot error:", err);
  }
}

async function saveAutopilot(ev) {
  ev.preventDefault();
  const payload = {
    enabled: $("ap-enabled").checked,
    daily_times_local: $("ap-times").value.split(",").map((s) => s.trim()).filter(Boolean),
    profiles: [...document.querySelectorAll('input[name="ap-profile"]:checked')].map((c) => c.value),
    sync_analytics_first: $("ap-sync").checked,
    dry_run: $("ap-dry-run").checked,
    streamer_clip_count: Number($("ap-count").value || 3),
  };
  try {
    await api("/api/autopilot", { method: "POST", body: JSON.stringify(payload) });
    $("ap-save-msg").textContent = "SAVED";
    setTimeout(() => ($("ap-save-msg").textContent = ""), 2200);
    toast("Autopilot schedule saved");
    loadAutopilot();
  } catch (err) {
    toast(`Save failed: ${err.message}`);
  }
}

async function loadAnalytics() {
  const p = $("analytics-profile").value;
  try {
    const data = await api(`/api/analytics${p ? `?profile=${encodeURIComponent(p)}` : ""}`);
    $("analytics-guidance").textContent = data.guidance || "No retention guidance yet.";
    const rows = data.metrics || [];
    $("analytics-tbody").innerHTML = rows.length
      ? rows.map((r) => `
          <tr>
            <td>${esc(r.title || r.youtube_video_id)}</td>
            <td>${esc(r.profile || "-")}</td>
            <td>${r.views ?? 0}</td>
            <td>${r.likes ?? 0}</td>
            <td>${Number(r.avg_view_percentage || 0).toFixed(1)}%</td>
          </tr>`).join("")
      : `<tr><td colspan="5" class="muted mono tiny">No synced retention metrics yet.</td></tr>`;
  } catch (err) {
    console.error("Analytics error:", err);
  }
}

function init() {
  $("btn-refresh-all").addEventListener("click", () => {
    loadStatus(); loadJobs(); loadTasksAndLogs(); loadAnalytics();
    toast("Studio synced");
  });
  $("dry-run-toggle").addEventListener("change", (e) => {
    $("dry-run-label").textContent = e.target.checked ? "DRY-RUN" : "LIVE UPLOAD";
  });
  document.querySelectorAll(".hw-btn").forEach((b) => {
    b.addEventListener("click", () => setHardwareProfile(b.dataset.hw));
  });
  document.querySelectorAll("button[data-action]").forEach((b) => {
    b.addEventListener("click", () => triggerRun(b.dataset.action));
  });
  $("filter-profile").addEventListener("change", loadJobs);
  $("filter-status").addEventListener("change", loadJobs);
  $("analytics-profile").addEventListener("change", loadAnalytics);
  $("autopilot-form").addEventListener("submit", saveAutopilot);

  loadStatus(); loadStreamers(); loadJobs(); loadTasksAndLogs(); loadAutopilot(); loadAnalytics();
}

window.deleteMedia = deleteMedia;
window.selectTask = selectTask;
document.addEventListener("DOMContentLoaded", init);
