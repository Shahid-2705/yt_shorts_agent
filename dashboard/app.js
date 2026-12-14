const state = {
  selectedTaskId: null,
  pollTimer: null,
};

async function apiJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!resp.ok) {
    const msg = await resp.text();
    throw new Error(`${resp.status}: ${msg}`);
  }
  return resp.json();
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

async function loadStatus() {
  try {
    const data = await apiJson("/api/status");
    document.getElementById("tz-badge").textContent = `TZ ${data.timezone_offset}`;

    const vram = data.gpu_vram || {};
    const vramText = document.getElementById("vram-text");
    const vramBar = document.getElementById("vram-bar");
    const gpuName = document.getElementById("gpu-name");
    if (vram.available) {
      vramText.textContent = `${vram.used_mib} / ${vram.total_mib} MiB (${vram.percent}%)`;
      vramBar.style.width = `${Math.min(100, vram.percent)}%`;
      gpuName.textContent = vram.name;
    } else {
      vramText.textContent = "Unavailable";
      vramBar.style.width = "0%";
      gpuName.textContent = vram.name || "nvidia-smi unavailable";
    }

    const svc = data.services || {};
    const imgModelLabel =
      svc.diffusers && svc.diffusers.model
        ? String(svc.diffusers.model).split("/").pop()
        : "Diffusers";
    const pills = [
      { label: "Ollama", ok: Boolean(svc.ollama && svc.ollama.ok) },
      { label: "Whisper", ok: Boolean(svc.whisper && svc.whisper.ok) },
      { label: "Piper TTS", ok: Boolean(svc.piper && svc.piper.ok) },
      { label: imgModelLabel, ok: Boolean(svc.diffusers && svc.diffusers.ok) },
      { label: "FFmpeg", ok: Boolean(svc.ffmpeg && svc.ffmpeg.ok) },
      { label: "yt-dlp", ok: Boolean(svc.yt_dlp && svc.yt_dlp.ok) },
    ];
    const oauthProfiles = (svc.oauth && svc.oauth.profiles) || {};
    for (const [pname, ok] of Object.entries(oauthProfiles)) {
      pills.push({ label: `OAuth:${pname}`, ok: Boolean(ok) });
    }
    document.getElementById("service-pills").innerHTML = pills
      .map((p) => `<span class="pill ${p.ok ? "ok" : "bad"}">${escapeHtml(p.label)}</span>`)
      .join("");

    const stats = data.stats || {};
    document.getElementById("kpi-scheduled").textContent = stats.scheduled_count ?? 0;
    document.getElementById("kpi-today").textContent = `${stats.uploads_today_utc ?? 0} / ${stats.max_daily_api_uploads ?? 6}`;
    document.getElementById("kpi-compliance").textContent = stats.avg_compliance_score ?? 0;
    document.getElementById("kpi-quarantined").textContent = stats.quarantined_count ?? 0;
  } catch (err) {
    console.error("Failed to load status:", err);
  }
}

async function loadStreamers() {
  try {
    const data = await apiJson("/api/config/streamers");
    const sel = document.getElementById("streamer-select");
    const current = sel.value;
    const opts = ['<option value="">Auto-Rotate Watchlist</option>'];
    for (const entry of data.streamers || []) {
      const name = entry.name || "";
      if (name) {
        opts.push(`<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`);
      }
    }
    sel.innerHTML = opts.join("");
    if (current) sel.value = current;
  } catch (err) {
    console.error("Failed to load streamers:", err);
  }
}

function statusBadgeClass(status) {
  if (status === "scheduled" || status === "completed") return "badge-ok";
  if (status === "dry_run_scheduled" || status === "running") return "badge-info";
  if (status === "quarantined" || status === "queued" || status === "deferred_quota") return "badge-warn";
  if (status === "failed" || status === "blocked_copyright") return "badge-bad";
  return "badge-muted";
}

function scoreBadgeClass(score) {
  if (score == null) return "badge-muted";
  if (score >= 80) return "badge-ok";
  if (score >= 75) return "badge-warn";
  return "badge-bad";
}

async function loadJobs() {
  const profile = document.getElementById("filter-profile").value;
  const status = document.getElementById("filter-status").value;
  const params = new URLSearchParams();
  if (profile) params.set("profile", profile);
  if (status) params.set("status", status);

  try {
    const data = await apiJson(`/api/jobs?${params.toString()}`);
    const grid = document.getElementById("gallery-grid");
    const jobs = data.jobs || [];
    if (!jobs.length) {
      grid.innerHTML = `<div class="muted small">No jobs match the current filter.</div>`;
      return;
    }

    grid.innerHTML = jobs
      .map((j) => {
        const videoHtml = j.preview_url
          ? `<video controls preload="metadata" src="${escapeHtml(j.preview_url)}"></video>`
          : `<div class="video-placeholder">No local MP4<br/>(${escapeHtml(j.status)})</div>`;

        const kidsBadge = j.made_for_kids
          ? `<span class="badge badge-info">Made for Kids</span>`
          : `<span class="badge badge-muted">General</span>`;

        const scoreText = j.compliance_score != null ? `${j.compliance_score}/100` : "N/A";
        const schedText = j.scheduled_publish_at_utc
          ? `Publish: ${escapeHtml(j.scheduled_publish_at_utc)}`
          : "Not scheduled";

        const ytLink = j.youtube_url
          ? `<a href="${escapeHtml(j.youtube_url)}" target="_blank" rel="noopener">YouTube Short</a>`
          : `<span class="muted small">${escapeHtml(j.job_id)}</span>`;

        const delBtn =
          j.media_bucket && j.media_filename
            ? `<button class="btn btn-danger" onclick="deleteMedia('${escapeHtml(j.media_bucket)}','${escapeHtml(j.media_filename)}')">Delete</button>`
            : "";

        return `
          <article class="short-card">
            <div class="video-shell">${videoHtml}</div>
            <div class="short-body">
              <p class="short-title">${escapeHtml(j.title || j.job_id)}</p>
              <div class="badge-row">
                <span class="badge ${statusBadgeClass(j.status)}">${escapeHtml(j.status)}</span>
                <span class="badge ${scoreBadgeClass(j.compliance_score)}">Score ${scoreText}</span>
                <span class="badge badge-muted">${escapeHtml(j.profile || "default")}</span>
                ${kidsBadge}
              </div>
              <div class="muted small">${schedText}</div>
              <div class="short-footer">
                ${ytLink}
                ${delBtn}
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  } catch (err) {
    console.error("Failed to load jobs:", err);
  }
}

async function deleteMedia(bucket, filename) {
  if (!confirm(`Delete ${bucket}/${filename} from disk?`)) return;
  try {
    await apiJson(`/api/media/${encodeURIComponent(bucket)}/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    await Promise.all([loadJobs(), loadStatus()]);
  } catch (err) {
    alert(`Delete failed: ${err.message}`);
  }
}

async function loadTasksAndLogs() {
  try {
    const data = await apiJson("/api/tasks");
    const tasks = data.tasks || [];
    const listEl = document.getElementById("tasks-list");
    const indicator = document.getElementById("queue-indicator");

    const hasActive = tasks.some((t) => t.status === "running" || t.status === "queued");
    indicator.textContent = hasActive ? "GPU Worker Active" : "Idle";
    indicator.className = `badge ${hasActive ? "badge-info" : "badge-muted"}`;

    if (!state.selectedTaskId && tasks.length > 0) {
      state.selectedTaskId = tasks[0].task_id;
    }

    listEl.innerHTML = tasks.length
      ? tasks
          .map(
            (t) => `
          <div class="task-item ${t.task_id === state.selectedTaskId ? "active" : ""}" onclick="selectTask('${escapeHtml(t.task_id)}')">
            <span>${escapeHtml(t.summary || t.action)}</span>
            <span class="badge ${statusBadgeClass(t.status)}">${escapeHtml(t.status)}</span>
          </div>`
          )
          .join("")
      : `<div class="muted small">No background tasks queued yet.</div>`;

    if (state.selectedTaskId) {
      const logData = await apiJson(`/api/tasks/${encodeURIComponent(state.selectedTaskId)}/logs`);
      const pre = document.getElementById("task-logs");
      const wasAtBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
      pre.textContent = (logData.logs || []).join("\n") || "Waiting for output...";
      if (wasAtBottom) {
        pre.scrollTop = pre.scrollHeight;
      }
    }

    if (hasActive) {
      scheduleFastPoll();
    } else {
      stopFastPoll();
    }
  } catch (err) {
    console.error("Failed to load tasks:", err);
  }
}

function selectTask(taskId) {
  state.selectedTaskId = taskId;
  loadTasksAndLogs();
}

function scheduleFastPoll() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    await Promise.all([loadTasksAndLogs(), loadStatus(), loadJobs()]);
  }, 2500);
}

function stopFastPoll() {
  if (!state.pollTimer) return;
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

async function triggerRun(action) {
  const dryRun = document.getElementById("dry-run-toggle").checked;
  const payload = {
    action,
    dry_run: dryRun,
    streamer: document.getElementById("streamer-select").value,
    count: Number(document.getElementById("streamer-count").value || 3),
    genre: document.getElementById("kids-genre").value,
    profile: document.getElementById("sync-profile").value,
  };
  try {
    const task = await apiJson("/api/run", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.selectedTaskId = task.task_id;
    await loadTasksAndLogs();
    scheduleFastPoll();
  } catch (err) {
    alert(`Failed to enqueue job: ${err.message}`);
  }
}

async function loadAutopilot() {
  try {
    const cfg = await apiJson("/api/autopilot");
    document.getElementById("ap-enabled").checked = Boolean(cfg.enabled);
    document.getElementById("ap-times").value = (cfg.daily_times_local || []).join(", ");
    document.getElementById("ap-sync").checked = Boolean(cfg.sync_analytics_first);
    document.getElementById("ap-dry-run").checked = Boolean(cfg.dry_run);
    document.getElementById("ap-count").value = cfg.streamer_clip_count || 3;

    const active = new Set(cfg.profiles || []);
    document.querySelectorAll('input[name="ap-profile"]').forEach((cb) => {
      cb.checked = active.has(cb.value);
    });
  } catch (err) {
    console.error("Failed to load autopilot config:", err);
  }
}

async function saveAutopilot(ev) {
  ev.preventDefault();
  const times = document
    .getElementById("ap-times")
    .value.split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const profiles = Array.from(document.querySelectorAll('input[name="ap-profile"]:checked')).map(
    (cb) => cb.value
  );

  const payload = {
    enabled: document.getElementById("ap-enabled").checked,
    daily_times_local: times,
    profiles,
    sync_analytics_first: document.getElementById("ap-sync").checked,
    dry_run: document.getElementById("ap-dry-run").checked,
    streamer_clip_count: Number(document.getElementById("ap-count").value || 3),
  };
  try {
    await apiJson("/api/autopilot", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const msg = document.getElementById("ap-save-msg");
    msg.textContent = "Saved!";
    setTimeout(() => (msg.textContent = ""), 2500);
    await loadAutopilot();
  } catch (err) {
    alert(`Save failed: ${err.message}`);
  }
}

async function loadAnalytics() {
  const profile = document.getElementById("analytics-profile").value;
  const params = profile ? `?profile=${encodeURIComponent(profile)}` : "";
  try {
    const data = await apiJson(`/api/analytics${params}`);
    document.getElementById("analytics-guidance").textContent = data.guidance || "No guidance yet.";
    const tbody = document.getElementById("analytics-tbody");
    const rows = data.metrics || [];
    tbody.innerHTML = rows.length
      ? rows
          .map(
            (r) => `
          <tr>
            <td>${escapeHtml(r.title || r.youtube_video_id)}</td>
            <td>${escapeHtml(r.profile || "-")}</td>
            <td>${r.views ?? 0}</td>
            <td>${r.likes ?? 0}</td>
            <td>${Number(r.avg_view_percentage || 0).toFixed(1)}%</td>
          </tr>`
          )
          .join("")
      : `<tr><td colspan="5" class="muted">No synced retention metrics yet.</td></tr>`;
  } catch (err) {
    console.error("Failed to load analytics:", err);
  }
}

function init() {
  document.getElementById("btn-refresh-all").addEventListener("click", () => {
    loadStatus();
    loadJobs();
    loadTasksAndLogs();
    loadAnalytics();
  });
  document.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", () => triggerRun(btn.dataset.action));
  });
  document.getElementById("filter-profile").addEventListener("change", loadJobs);
  document.getElementById("filter-status").addEventListener("change", loadJobs);
  document.getElementById("analytics-profile").addEventListener("change", loadAnalytics);
  document.getElementById("autopilot-form").addEventListener("submit", saveAutopilot);

  loadStatus();
  loadStreamers();
  loadJobs();
  loadTasksAndLogs();
  loadAutopilot();
  loadAnalytics();
}

window.deleteMedia = deleteMedia;
window.selectTask = selectTask;
document.addEventListener("DOMContentLoaded", init);
