const THEME_KEY = "colab-studio-color-scheme";

const state = {
  activeKind: "image",
  userPickedTab: false,
  status: null,
  jobs: [],
  outputs: [],
  selectedId: null,
  filter: "all",
  search: "",
  sort: "newest",
  inspectorId: null,
  seenJobOutcomes: new Set(),
};

const els = {
  statusPill: document.getElementById("statusPill"),
  statusModel: document.getElementById("statusModel"),
  statusMeta: document.getElementById("statusMeta"),
  outputDirBadge: document.getElementById("outputDirBadge"),
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeLabel: document.getElementById("themeLabel"),
  tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
  forms: {
    image: document.getElementById("panel-image"),
    music: document.getElementById("panel-music"),
    video: document.getElementById("panel-video"),
  },
  submitBtns: {
    image: document.getElementById("imgSubmitBtn"),
    music: document.getElementById("musSubmitBtn"),
    video: document.getElementById("vidSubmitBtn"),
  },
  connectionNotice: document.getElementById("connectionNotice"),
  noticeText: document.getElementById("noticeText"),
  noticeCmd: document.getElementById("noticeCmd"),
  copyNoticeCmdBtn: document.getElementById("copyNoticeCmdBtn"),
  jobsSection: document.getElementById("jobsSection"),
  jobsCount: document.getElementById("jobsCount"),
  jobsList: document.getElementById("jobsList"),
  stageBox: document.getElementById("stageBox"),
  stageMedia: document.getElementById("stageMedia"),
  stageMetaRow: document.getElementById("stageMetaRow"),
  stagePrompt: document.getElementById("stagePrompt"),
  stageLyrics: document.getElementById("stageLyrics"),
  stageRemixBtn: document.getElementById("stageRemixBtn"),
  stageFavBtn: document.getElementById("stageFavBtn"),
  stageDownloadLink: document.getElementById("stageDownloadLink"),
  stageCopyBtn: document.getElementById("stageCopyBtn"),
  stageInspectBtn: document.getElementById("stageInspectBtn"),
  stageDeleteBtn: document.getElementById("stageDeleteBtn"),
  filterPills: Array.from(document.querySelectorAll(".pill-btn")),
  gallerySearch: document.getElementById("gallerySearch"),
  gallerySort: document.getElementById("gallerySort"),
  emptyGallery: document.getElementById("emptyGallery"),
  galleryGrid: document.getElementById("galleryGrid"),
  inspectorDialog: document.getElementById("inspectorDialog"),
  dialogCloseBtn: document.getElementById("dialogCloseBtn"),
  dialogPreview: document.getElementById("dialogPreview"),
  dialogPrompt: document.getElementById("dialogPrompt"),
  dialogParams: document.getElementById("dialogParams"),
  dialogNoteInput: document.getElementById("dialogNoteInput"),
  dialogSaveNoteBtn: document.getElementById("dialogSaveNoteBtn"),
  dialogRemixBtn: document.getElementById("dialogRemixBtn"),
  dialogFavBtn: document.getElementById("dialogFavBtn"),
  dialogDownloadLink: document.getElementById("dialogDownloadLink"),
  dialogDeleteBtn: document.getElementById("dialogDeleteBtn"),
  toast: document.getElementById("toast"),
};

let toastTimer = null;
let jobTimer = null;

function showToast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 2600);
}

function fmtDuration(seconds) {
  const sec = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  if (m > 0) return `${m}m ${String(s).padStart(2, "0")}s`;
  return `${s}s`;
}

function fmtBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function mediaUrl(relFile) {
  const encoded = relFile.split("/").map(encodeURIComponent).join("/");
  return `/outputs/${encoded}`;
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const text = await res.text();
  let data = {};
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = { detail: text };
    }
  }
  if (!res.ok) {
    throw new Error(data.detail || data.error || `HTTP ${res.status}`);
  }
  return data;
}

/* Theme toggle (Modern Web Guidance two-state override) */
function getSystemScheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function getEffectiveScheme() {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const val = meta ? meta.content : "light dark";
  if (val === "light" || val === "dark") return val;
  return getSystemScheme();
}

function syncThemeUi() {
  const eff = getEffectiveScheme();
  let stored = null;
  try {
    stored = localStorage.getItem(THEME_KEY);
  } catch {}
  els.themeLabel.textContent = stored ? (eff === "dark" ? "Dark" : "Light") : "System";
}

function toggleTheme() {
  const target = getEffectiveScheme() === "dark" ? "light" : "dark";
  const sys = getSystemScheme();
  const meta = document.querySelector('meta[name="color-scheme"]');
  try {
    if (target === sys) {
      localStorage.removeItem(THEME_KEY);
      if (meta) meta.content = "light dark";
    } else {
      localStorage.setItem(THEME_KEY, target);
      if (meta) meta.content = target;
    }
  } catch {
    if (meta) meta.content = target;
  }
  syncThemeUi();
}

window.addEventListener("storage", (e) => {
  if (e.key !== THEME_KEY) return;
  const meta = document.querySelector('meta[name="color-scheme"]');
  if (meta) meta.content = e.newValue === "light" || e.newValue === "dark" ? e.newValue : "light dark";
  syncThemeUi();
});

/* Tabs */
function setActiveTab(kind, fromUser = false) {
  if (!els.forms[kind]) return;
  if (fromUser) state.userPickedTab = true;
  state.activeKind = kind;
  for (const btn of els.tabBtns) {
    const active = btn.dataset.kind === kind;
    btn.setAttribute("aria-selected", active ? "true" : "false");
    btn.tabIndex = active ? 0 : -1;
  }
  for (const [k, form] of Object.entries(els.forms)) {
    form.hidden = k !== kind;
  }
  updateConnectionNotice();
}

function cliHintForKind(kind) {
  if (kind === "image") return "colab-api start qwen-image-2.1-turbo-uncensored --gpu L4";
  if (kind === "music") return "colab-api start music-ace-step --gpu T4";
  return "colab-api start video-wan21-1.3b --gpu L4";
}

function updateConnectionNotice() {
  const st = state.status;
  const kind = state.activeKind;
  const submitBtn = els.submitBtns[kind];

  if (!st || !st.connected) {
    els.connectionNotice.hidden = false;
    els.noticeText.textContent = "Proxy offline. Start a model from your terminal to generate:";
    els.noticeCmd.textContent = cliHintForKind(kind);
    submitBtn.disabled = true;
    return;
  }

  const activeCat = (st.category || "").toLowerCase();
  if (activeCat && activeCat !== kind) {
    els.connectionNotice.hidden = false;
    els.noticeText.textContent = `Active model "${st.model}" is ${activeCat.toUpperCase()}. Switch via CLI to generate ${kind}:`;
    els.noticeCmd.textContent = cliHintForKind(kind);
    submitBtn.disabled = true;
    return;
  }

  els.connectionNotice.hidden = true;
  submitBtn.disabled = false;
}

function renderStatus() {
  const st = state.status;
  els.statusPill.classList.remove("online", "degraded");

  for (const btn of els.tabBtns) {
    const dot = btn.querySelector(".tab-live-dot");
    if (dot) dot.hidden = !(st && st.connected && st.category === btn.dataset.kind);
  }

  if (!st || !st.connected) {
    els.statusModel.textContent = "Offline · Start model via CLI";
    els.statusMeta.textContent = "";
    updateConnectionNotice();
    return;
  }

  els.statusPill.classList.add(st.upstream_ok ? "online" : "degraded");
  els.statusModel.textContent = st.model || "active-model";
  const parts = [];
  if (st.category) parts.push(st.category.toUpperCase());
  if (st.gpu) parts.push(st.backend ? `${st.gpu} · ${st.backend}` : st.gpu);
  if (st.timeout_seconds > 0 && st.remaining_seconds >= 0) {
    parts.push(`WD ${fmtDuration(st.remaining_seconds)}`);
  }
  if (st.est_cu_spent > 0) {
    parts.push(`~${Number(st.est_cu_spent).toFixed(2)} CU`);
  }
  els.statusMeta.textContent = parts.join(" · ");
  if (st.output_dir) {
    els.outputDirBadge.textContent = `${st.total_outputs ?? 0} saved`;
    els.outputDirBadge.title = st.output_dir;
  }

  if (!state.userPickedTab && ["image", "music", "video"].includes(st.category) && state.activeKind !== st.category) {
    setActiveTab(st.category, false);
  } else {
    updateConnectionNotice();
  }
}

async function pollStatus() {
  try {
    state.status = await apiJson("/api/status");
  } catch {
    state.status = { connected: false };
  }
  renderStatus();
}

/* Jobs */
function renderJobs() {
  const jobs = state.jobs || [];
  els.jobsSection.hidden = jobs.length === 0;
  const activeCount = jobs.filter((j) => j.status === "queued" || j.status === "running").length;
  els.jobsCount.textContent = activeCount > 0 ? `${activeCount} active` : `${jobs.length} recent`;

  els.jobsList.replaceChildren();
  for (const job of jobs.slice(0, 8)) {
    const li = document.createElement("li");
    li.className = "job-item";

    const row = document.createElement("div");
    row.className = "job-row";

    const left = document.createElement("span");
    left.textContent = `${job.kind.toUpperCase()} · ${fmtDuration(job.elapsed_s)}`;
    left.className = "mono-readout";

    const rightWrap = document.createElement("div");
    rightWrap.style.display = "flex";
    rightWrap.style.gap = "6px";
    rightWrap.style.alignItems = "center";

    const badge = document.createElement("span");
    badge.className = `job-badge ${job.status}`;
    badge.textContent = job.status;
    rightWrap.appendChild(badge);

    if (job.status === "queued" || job.status === "running") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "mini-btn";
      cancelBtn.textContent = "Cancel";
      cancelBtn.addEventListener("click", async () => {
        try {
          await apiJson(`/api/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" });
          await pollJobs();
        } catch (err) {
          showToast(err.message);
        }
      });
      rightWrap.appendChild(cancelBtn);
    }

    row.append(left, rightWrap);
    li.appendChild(row);

    const promptEl = document.createElement("p");
    promptEl.className = "job-prompt";
    promptEl.textContent = job.prompt;
    li.appendChild(promptEl);

    if (job.error) {
      const errEl = document.createElement("p");
      errEl.className = "job-error";
      errEl.textContent = job.error;
      li.appendChild(errEl);
    }

    els.jobsList.appendChild(li);
  }
}

async function pollJobs() {
  try {
    const data = await apiJson("/api/jobs");
    state.jobs = data.jobs || [];
  } catch {
    return;
  }

  let shouldRefreshOutputs = false;
  let newestCompletedId = null;
  for (const job of state.jobs) {
    if ((job.status === "completed" || job.status === "failed") && !state.seenJobOutcomes.has(job.id)) {
      state.seenJobOutcomes.add(job.id);
      if (job.status === "completed") {
        shouldRefreshOutputs = true;
        if (Array.isArray(job.item_ids) && job.item_ids.length > 0) {
          newestCompletedId = job.item_ids[0];
        }
        showToast(`${job.kind.toUpperCase()} render completed`);
      } else if (job.status === "failed") {
        showToast(`Render failed: ${job.error || "error"}`);
      }
    }
  }

  renderJobs();

  if (shouldRefreshOutputs) {
    await loadOutputs(newestCompletedId);
  }

  const hasActive = state.jobs.some((j) => j.status === "queued" || j.status === "running");
  clearTimeout(jobTimer);
  if (hasActive) {
    jobTimer = setTimeout(pollJobs, 1500);
  }
}

/* Outputs, Stage & Gallery */
function createMediaElement(item, { controls = true, autoplay = false } = {}) {
  const src = mediaUrl(item.file);
  if (item.kind === "image") {
    const img = document.createElement("img");
    img.src = src;
    img.alt = item.prompt || "Generated image";
    img.loading = "lazy";
    return img;
  }
  if (item.kind === "music") {
    const box = document.createElement("div");
    box.className = "audio-stage-card";
    const audio = document.createElement("audio");
    audio.src = src;
    audio.controls = controls;
    audio.preload = "metadata";
    box.appendChild(audio);
    return box;
  }
  const video = document.createElement("video");
  video.src = src;
  video.controls = controls;
  video.loop = true;
  video.playsInline = true;
  video.preload = "metadata";
  if (autoplay) video.autoplay = false;
  return video;
}

function buildItemTags(item) {
  const tags = [item.kind.toUpperCase()];
  if (item.model) tags.push(item.model);
  if (item.gpu) tags.push(item.gpu);
  const p = item.params || {};
  if (item.kind === "image" && p.size) tags.push(p.size);
  if (item.kind === "music" && p.duration) tags.push(`${p.duration}s`);
  if (item.kind === "video" && p.width && p.height) {
    tags.push(`${p.width}×${p.height}`);
    if (p.num_frames && p.fps) tags.push(`${p.num_frames}f @ ${p.fps}fps`);
  }
  if (p.seed !== undefined && Number(p.seed) >= 0) tags.push(`seed ${p.seed}`);
  if (item.duration_s > 0) tags.push(`${item.duration_s}s render`);
  tags.push(fmtBytes(item.file_size_bytes));
  return tags;
}

function renderStage() {
  const item = state.outputs.find((o) => o.id === state.selectedId) || state.outputs[0] || null;
  if (!item) {
    els.stageBox.hidden = true;
    return;
  }
  state.selectedId = item.id;
  els.stageBox.hidden = false;

  els.stageMedia.replaceChildren();
  const mediaEl = createMediaElement(item);
  if (item.kind === "image") {
    mediaEl.addEventListener("click", () => openInspector(item.id));
  }
  els.stageMedia.appendChild(mediaEl);

  els.stageMetaRow.replaceChildren();
  for (const label of buildItemTags(item)) {
    const span = document.createElement("span");
    span.className = "meta-tag";
    span.textContent = label;
    els.stageMetaRow.appendChild(span);
  }

  els.stagePrompt.textContent = item.prompt;
  const lyrics = (item.params && item.params.lyrics) || "";
  if (item.kind === "music" && lyrics && lyrics !== "[instrumental]") {
    els.stageLyrics.hidden = false;
    els.stageLyrics.textContent = lyrics;
  } else {
    els.stageLyrics.hidden = true;
    els.stageLyrics.textContent = "";
  }

  els.stageFavBtn.textContent = item.favorite ? "Favorited ★" : "Favorite";
  els.stageFavBtn.classList.toggle("fav-active", Boolean(item.favorite));

  const url = mediaUrl(item.file);
  els.stageDownloadLink.href = url;
  els.stageDownloadLink.download = item.file.split("/").pop() || `${item.id}`;
}

function renderGallery() {
  els.galleryGrid.replaceChildren();
  els.emptyGallery.hidden = state.outputs.length > 0;

  for (const item of state.outputs) {
    const card = document.createElement("article");
    card.className = "card" + (item.id === state.selectedId ? " selected" : "");

    const thumb = document.createElement("div");
    thumb.className = "card-thumb";
    thumb.addEventListener("click", () => {
      state.selectedId = item.id;
      renderStage();
      renderGallery();
    });

    const src = mediaUrl(item.file);
    if (item.kind === "image") {
      const img = document.createElement("img");
      img.src = src;
      img.alt = item.prompt;
      img.loading = "lazy";
      thumb.appendChild(img);
    } else if (item.kind === "video") {
      const vid = document.createElement("video");
      vid.src = src;
      vid.muted = true;
      vid.playsInline = true;
      vid.preload = "metadata";
      thumb.appendChild(vid);
    } else {
      const audBox = document.createElement("div");
      audBox.className = "card-audio-thumb";
      audBox.innerHTML = `<svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 18V5l12-2v13"></path><circle cx="6" cy="18" r="3"></circle><circle cx="18" cy="16" r="3"></circle></svg>`;
      const durLabel = document.createElement("span");
      durLabel.className = "mono-readout";
      durLabel.textContent = `${(item.params && item.params.duration) || 15}s WAV`;
      audBox.appendChild(durLabel);
      thumb.appendChild(audBox);
    }

    const kindBadge = document.createElement("span");
    kindBadge.className = "card-kind-badge";
    kindBadge.textContent = item.kind;
    thumb.appendChild(kindBadge);

    const favBtn = document.createElement("button");
    favBtn.type = "button";
    favBtn.className = "card-fav-btn" + (item.favorite ? " active" : "");
    favBtn.textContent = item.favorite ? "★" : "☆";
    favBtn.setAttribute("aria-label", item.favorite ? "Remove from favorites" : "Add to favorites");
    favBtn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await toggleFavorite(item);
    });
    thumb.appendChild(favBtn);

    const body = document.createElement("div");
    body.className = "card-body";

    const promptEl = document.createElement("p");
    promptEl.className = "card-prompt";
    promptEl.textContent = item.prompt;
    body.appendChild(promptEl);

    const footer = document.createElement("div");
    footer.className = "card-footer";

    const metaSpan = document.createElement("span");
    metaSpan.textContent = item.model ? item.model.slice(0, 18) : fmtBytes(item.file_size_bytes);

    const actions = document.createElement("div");
    actions.className = "card-actions";

    const remixBtn = document.createElement("button");
    remixBtn.type = "button";
    remixBtn.className = "mini-btn";
    remixBtn.textContent = "Remix";
    remixBtn.addEventListener("click", () => remixItem(item));

    const inspectBtn = document.createElement("button");
    inspectBtn.type = "button";
    inspectBtn.className = "mini-btn";
    inspectBtn.textContent = "Info";
    inspectBtn.addEventListener("click", () => openInspector(item.id));

    actions.append(remixBtn, inspectBtn);
    footer.append(metaSpan, actions);
    body.appendChild(footer);

    card.append(thumb, body);
    els.galleryGrid.appendChild(card);
  }
}

async function loadOutputs(selectId = null) {
  const params = new URLSearchParams();
  if (state.filter === "favorites") {
    params.set("favorite", "true");
  } else if (state.filter !== "all") {
    params.set("kind", state.filter);
  }
  if (state.search.trim()) {
    params.set("q", state.search.trim());
  }
  params.set("sort", state.sort);

  try {
    const data = await apiJson(`/api/outputs?${params.toString()}`);
    state.outputs = data.items || [];
    if (selectId) state.selectedId = selectId;
    renderStage();
    renderGallery();
  } catch (err) {
    showToast(`Failed to load gallery: ${err.message}`);
  }
}

async function toggleFavorite(item) {
  try {
    const data = await apiJson(`/api/outputs/${encodeURIComponent(item.id)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ favorite: !item.favorite }),
    });
    const updated = data.item;
    state.outputs = state.outputs.map((o) => (o.id === updated.id ? updated : o));
    if (state.filter === "favorites" && !updated.favorite) {
      state.outputs = state.outputs.filter((o) => o.id !== updated.id);
    }
    renderStage();
    renderGallery();
    if (state.inspectorId === updated.id) {
      renderInspector(updated);
    }
  } catch (err) {
    showToast(err.message);
  }
}

async function deleteItem(item) {
  if (!window.confirm("Delete this output file and manifest entry permanently?")) return;
  try {
    await apiJson(`/api/outputs/${encodeURIComponent(item.id)}`, { method: "DELETE" });
    state.outputs = state.outputs.filter((o) => o.id !== item.id);
    if (state.selectedId === item.id) state.selectedId = state.outputs[0]?.id || null;
    if (state.inspectorId === item.id) {
      state.inspectorId = null;
      els.inspectorDialog.close();
    }
    renderStage();
    renderGallery();
    showToast("Output deleted");
  } catch (err) {
    showToast(err.message);
  }
}

function remixItem(item) {
  const p = item.params || {};
  setActiveTab(item.kind, true);

  if (item.kind === "image") {
    document.getElementById("imgPrompt").value = item.prompt || "";
    document.getElementById("imgNeg").value = p.negative_prompt || "";
    document.getElementById("imgWidth").value = Number(p.width || 1024);
    document.getElementById("imgHeight").value = Number(p.height || 1024);
    document.getElementById("imgSteps").value = Number(p.steps || 0);
    document.getElementById("imgGuidance").value = Number(p.guidance_scale || 0);
    document.getElementById("imgCount").value = Number(p.n || 1);
    document.getElementById("imgSeed").value = p.seed !== undefined ? Number(p.seed) : -1;
    syncSizePreset("image-size", "imgWidth", "imgHeight", "imgSizeReadout");
    document.getElementById("imgPrompt").focus();
  } else if (item.kind === "music") {
    document.getElementById("musPrompt").value = item.prompt || "";
    const lyrics = p.lyrics || "[instrumental]";
    const isInst = lyrics === "[instrumental]";
    const instBox = document.getElementById("musInstrumental");
    const lyricsEl = document.getElementById("musLyrics");
    instBox.checked = isInst;
    lyricsEl.disabled = isInst;
    lyricsEl.value = lyrics;
    const dur = Number(p.duration || 15);
    document.getElementById("musDuration").value = dur;
    document.getElementById("musDurationVal").textContent = `${dur}s`;
    document.getElementById("musSteps").value = Number(p.steps || 27);
    document.getElementById("musGuidance").value = Number(p.guidance_scale || 0);
    document.getElementById("musSeed").value = p.seed !== undefined ? Number(p.seed) : -1;
    document.getElementById("musPrompt").focus();
  } else if (item.kind === "video") {
    document.getElementById("vidPrompt").value = item.prompt || "";
    document.getElementById("vidNeg").value = p.negative_prompt || "";
    document.getElementById("vidWidth").value = Number(p.width || 832);
    document.getElementById("vidHeight").value = Number(p.height || 480);
    document.getElementById("vidFrames").value = Number(p.num_frames || 49);
    document.getElementById("vidFps").value = Number(p.fps || 16);
    document.getElementById("vidSteps").value = Number(p.steps || 30);
    document.getElementById("vidGuidance").value = Number(p.guidance_scale || 0);
    document.getElementById("vidSeed").value = p.seed !== undefined ? Number(p.seed) : -1;
    syncSizePreset("video-size", "vidWidth", "vidHeight", "vidSizeReadout");
    updateVideoClipReadout();
    document.getElementById("vidPrompt").focus();
  }

  if (els.inspectorDialog.open) els.inspectorDialog.close();
  window.scrollTo({ top: 0, behavior: "smooth" });
  showToast(`Loaded ${item.kind} parameters into composer`);
}

/* Inspector Dialog */
function renderInspector(item) {
  state.inspectorId = item.id;
  els.dialogPreview.replaceChildren(createMediaElement(item));
  els.dialogPrompt.textContent = item.prompt;
  els.dialogNoteInput.value = item.note || "";
  els.dialogFavBtn.textContent = item.favorite ? "Favorited ★" : "Favorite";
  els.dialogFavBtn.classList.toggle("fav-active", Boolean(item.favorite));

  const url = mediaUrl(item.file);
  els.dialogDownloadLink.href = url;
  els.dialogDownloadLink.download = item.file.split("/").pop() || item.id;

  const rows = [
    ["Kind", item.kind],
    ["File", item.file],
    ["Model", item.model || "-"],
    ["GPU / Backend", [item.gpu, item.backend].filter(Boolean).join(" · ") || "-"],
    ["Created", new Date(item.created_at * 1000).toLocaleString()],
    ["Render Time", `${item.duration_s}s`],
    ["Size", fmtBytes(item.file_size_bytes)],
  ];
  for (const [k, v] of Object.entries(item.params || {})) {
    if (v === "" || v === null || v === undefined) continue;
    rows.push([k, String(v)]);
  }

  els.dialogParams.replaceChildren();
  for (const [label, val] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = val;
    els.dialogParams.append(dt, dd);
  }
}

function openInspector(itemId) {
  const item = state.outputs.find((o) => o.id === itemId);
  if (!item) return;
  renderInspector(item);
  els.inspectorDialog.showModal();
}

/* Mandatory Safari fallback for <dialog closedby="any"> */
if (!("closedBy" in HTMLDialogElement.prototype)) {
  els.inspectorDialog.addEventListener("click", (event) => {
    if (event.target !== els.inspectorDialog) return;
    const rect = els.inspectorDialog.getBoundingClientRect();
    const inside =
      rect.top <= event.clientY &&
      event.clientY <= rect.top + rect.height &&
      rect.left <= event.clientX &&
      event.clientX <= rect.left + rect.width;
    if (!inside) els.inspectorDialog.close();
  });
}

/* Form helpers */
function syncSizePreset(groupName, wId, hId, readoutId) {
  const w = Number(document.getElementById(wId).value || 0);
  const h = Number(document.getElementById(hId).value || 0);
  document.getElementById(readoutId).textContent = `${w} × ${h}`;
  const btns = document.querySelectorAll(`[data-preset-group="${groupName}"] .chip-btn`);
  for (const btn of btns) {
    btn.classList.toggle("active", Number(btn.dataset.w) === w && Number(btn.dataset.h) === h);
  }
}

function updateVideoClipReadout() {
  const frames = Number(document.getElementById("vidFrames").value || 49);
  const fps = Math.max(1, Number(document.getElementById("vidFps").value || 16));
  const secs = (frames / fps).toFixed(1);
  document.getElementById("vidClipReadout").textContent = `${frames}f @ ${fps} fps ≈ ${secs}s`;
}

function bindEvents() {
  els.themeToggleBtn.addEventListener("click", toggleTheme);

  els.tabBtns.forEach((btn, idx) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.kind, true));
    btn.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const next = e.key === "ArrowRight" ? (idx + 1) % els.tabBtns.length : (idx - 1 + els.tabBtns.length) % els.tabBtns.length;
      els.tabBtns[next].focus();
      setActiveTab(els.tabBtns[next].dataset.kind, true);
    });
  });

  els.copyNoticeCmdBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.noticeCmd.textContent);
      showToast("CLI command copied");
    } catch {
      showToast("Could not access clipboard");
    }
  });

  /* Preset size chips */
  for (const group of ["image-size", "video-size"]) {
    const wId = group === "image-size" ? "imgWidth" : "vidWidth";
    const hId = group === "image-size" ? "imgHeight" : "vidHeight";
    const rId = group === "image-size" ? "imgSizeReadout" : "vidSizeReadout";
    document.querySelectorAll(`[data-preset-group="${group}"] .chip-btn`).forEach((btn) => {
      btn.addEventListener("click", () => {
        document.getElementById(wId).value = btn.dataset.w;
        document.getElementById(hId).value = btn.dataset.h;
        syncSizePreset(group, wId, hId, rId);
      });
    });
    document.getElementById(wId).addEventListener("input", () => syncSizePreset(group, wId, hId, rId));
    document.getElementById(hId).addEventListener("input", () => syncSizePreset(group, wId, hId, rId));
  }

  /* Music helpers */
  document.querySelectorAll("[data-music-tags] .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("musPrompt").value = btn.dataset.tag;
    });
  });

  const musInst = document.getElementById("musInstrumental");
  const musLyrics = document.getElementById("musLyrics");
  musInst.addEventListener("change", () => {
    musLyrics.disabled = musInst.checked;
    if (musInst.checked) {
      musLyrics.value = "[instrumental]";
    } else if (musLyrics.value.trim() === "[instrumental]") {
      musLyrics.value = "";
      musLyrics.focus();
    }
  });

  const musDur = document.getElementById("musDuration");
  musDur.addEventListener("input", () => {
    document.getElementById("musDurationVal").textContent = `${musDur.value}s`;
  });

  document.getElementById("vidFrames").addEventListener("input", updateVideoClipReadout);
  document.getElementById("vidFps").addEventListener("input", updateVideoClipReadout);

  document.querySelectorAll("[data-random-seed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.randomSeed);
      if (target) target.value = Math.floor(Math.random() * 2147483647);
    });
  });

  /* Form submissions + Cmd/Ctrl+Enter */
  Object.entries(els.forms).forEach(([kind, form]) => {
    form.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
        e.preventDefault();
        if (!els.submitBtns[kind].disabled) form.requestSubmit();
      }
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(form);
      const body = Object.fromEntries(fd.entries());
      for (const numKey of ["width", "height", "steps", "seed", "n", "num_frames", "fps"]) {
        if (numKey in body) body[numKey] = Number(body[numKey]);
      }
      for (const fltKey of ["guidance_scale", "duration"]) {
        if (fltKey in body) body[fltKey] = Number(body[fltKey]);
      }
      if (kind === "music" && musInst.checked) {
        body.lyrics = "[instrumental]";
      }
      try {
        await apiJson(`/api/generate/${kind}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        showToast(`Queued ${kind} render`);
        await pollJobs();
      } catch (err) {
        showToast(err.message);
      }
    });
  });

  /* Stage actions */
  els.stageRemixBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.selectedId);
    if (item) remixItem(item);
  });
  els.stageFavBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.selectedId);
    if (item) toggleFavorite(item);
  });
  els.stageCopyBtn.addEventListener("click", async () => {
    const item = state.outputs.find((o) => o.id === state.selectedId);
    if (!item) return;
    try {
      await navigator.clipboard.writeText(item.prompt);
      showToast("Prompt copied");
    } catch {
      showToast("Could not copy prompt");
    }
  });
  els.stageInspectBtn.addEventListener("click", () => {
    if (state.selectedId) openInspector(state.selectedId);
  });
  els.stageDeleteBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.selectedId);
    if (item) deleteItem(item);
  });

  /* Gallery filters */
  els.filterPills.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.filter = btn.dataset.filter;
      els.filterPills.forEach((b) => b.classList.toggle("active", b === btn));
      loadOutputs();
    });
  });

  let searchDebounce = null;
  els.gallerySearch.addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => {
      state.search = els.gallerySearch.value;
      loadOutputs();
    }, 200);
  });

  els.gallerySort.addEventListener("change", () => {
    state.sort = els.gallerySort.value;
    loadOutputs();
  });

  /* Inspector actions */
  els.dialogCloseBtn.addEventListener("click", () => els.inspectorDialog.close());
  els.dialogSaveNoteBtn.addEventListener("click", async () => {
    if (!state.inspectorId) return;
    try {
      const data = await apiJson(`/api/outputs/${encodeURIComponent(state.inspectorId)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ note: els.dialogNoteInput.value }),
      });
      const updated = data.item;
      state.outputs = state.outputs.map((o) => (o.id === updated.id ? updated : o));
      renderInspector(updated);
      showToast("Note saved");
    } catch (err) {
      showToast(err.message);
    }
  });
  els.dialogRemixBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.inspectorId);
    if (item) remixItem(item);
  });
  els.dialogFavBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.inspectorId);
    if (item) toggleFavorite(item);
  });
  els.dialogDeleteBtn.addEventListener("click", () => {
    const item = state.outputs.find((o) => o.id === state.inspectorId);
    if (item) deleteItem(item);
  });
}

async function init() {
  syncThemeUi();
  bindEvents();
  updateVideoClipReadout();
  await Promise.all([pollStatus(), loadOutputs(), pollJobs()]);
  setInterval(pollStatus, 3000);
}

init();
