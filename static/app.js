/* Монгол Улсын Хууль Тогтоомжийн Давхардал Илрүүлэх AI Систем — Frontend v2.1.0 */
(function () {
  "use strict";

  const TOKEN_STORAGE_KEY = "mn_legal_jwt";

  const TYPE_LABELS = {
    EXACT_DUPLICATE: "Шууд давхардал (EXACT_DUPLICATE)",
    NORM_CONTRADICTION: "Хэм хэмжээний зөрчил (NORM_CONTRADICTION)",
    TERM_CONFLICT: "Нэр томьёоны зөрүү (TERM_CONFLICT)",
    MANDATE_OVERLAP: "Чиг үүргийн давхцал (MANDATE_OVERLAP)",
    HIERARCHY_CONFLICT: "Эрэмблэлийн зөрчил (HIERARCHY_CONFLICT)",
    BROKEN_CITATION: "Хүчингүй/буруу ишлэл (BROKEN_CITATION)",
    INTERNAL_CONFLICT: "Дотоод зөрчил (INTERNAL_CONFLICT)",
    NO_OVERLAP: "Давхардалгүй (NO_OVERLAP)"
  };

  const GAP_TYPE_LABELS = {
    MISSING_LIABILITY: "Хариуцлагын заалт дутуу",
    MISSING_IMPLEMENTING_AGENCY: "Хэрэгжүүлэгч байгууллага тодорхойгүй",
    MISSING_RULEMAKING_AUTHORITY: "Журам батлах эрх хэмжээ дутуу",
    MISSING_TRANSITIONAL_EFFECTIVE: "Дагаж мөрдөх / шилжилтийн зохицуулалт дутуу",
    MISSING_COMPANION_AMENDMENT: "Дагалдах хуулийн төсөл дутуу",
    BROKEN_OR_REPEALED_CITATION: "Хүчингүй буюу буруу ишлэл",
    UNSANCTIONED_PROHIBITION: "Хариуцлагагүй хориглолт/үүрэг (7.3.6)",
    MISSING_ME_MECHANISM: "ХШҮ / тайлагналын механизм дутуу",
    DECLARATORY_NO_PROCEDURE: "Хэрэгжих журамгүй тунхаглал",
    MISSING_FUNDING_MECHANISM: "Санхүүжилтийн эх үүсвэр тодорхойгүй",
    AUTHORITY_TYPE_MISCLASSIFICATION: "Бүрэн эрх ба эрх/үүрэг холилдсон",
    AMBIGUOUS_DRAFTING: "Тодорхой бус найруулга / зөрүүтэй товчлол",
    MISSING_DELEGATION_BASIS: "Дэд актын хуулийн үндэслэл дутуу (ЗЕХ 40)"
  };

  const REVIEW_LABELS = {
    pending: "⏳ Хүлээгдэж буй",
    confirmed: "✅ Баталгаажсан",
    false_positive: "❌ Хуурамч илэрц"
  };

  const ROLE_LABELS = {
    admin: "Админ",
    lawyer: "Хуульч-Шинжээч",
    analyst: "Хуульч-Шинжээч",
    reader: "Уншигч",
    viewer: "Уншигч"
  };

  function normalizeRole(role) {
    const raw = String(role || "reader").toLowerCase();
    if (raw === "viewer") return "reader";
    if (raw === "analyst") return "lawyer";
    return raw;
  }

  function isAdminUser() {
    return Boolean(currentUser && normalizeRole(currentUser.role) === "admin");
  }

  const MN_SUFFIXES = [
    "уудыг", "үүдийг", "уудын", "үүдийн", "уудад", "үүдэд",
    "уудаас", "үүдээс", "чууд", "чүүд",
    "гийн", "ийн", "ын", "ны", "ний", "ийг", "ыг", "тай", "тэй", "той",
    "аар", "ээр", "оор", "өөр", "аас", "ээс", "оос", "өөс",
    "нд", "т", "д", "г", "н", "с"
  ];

  let selectedFile = null;
  let inputMode = "file"; // "file" | "text"
  let currentReport = null;
  let activeFilter = "ALL";
  let currentUser = null;
  let historyItems = [];

  // DOM References (preserving all v1 IDs)
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const selectedFileBox = document.getElementById("selected-file");
  const selectedFileName = document.getElementById("selected-file-name");
  const selectedFileSize = document.getElementById("selected-file-size");
  const pasteTitleInput = document.getElementById("paste-title-input");
  const pasteTextArea = document.getElementById("paste-text-area");
  const documentTypeSelect = document.getElementById("document-type-select");
  const sectorSelect = document.getElementById("sector-select");
  const thresholdSlider = document.getElementById("threshold-slider");
  const thresholdVal = document.getElementById("threshold-val");
  const useLlmToggle = document.getElementById("use-llm-toggle");
  const useSseToggle = document.getElementById("use-sse-toggle");
  const sseProgressWrap = document.getElementById("sse-progress-wrap");
  const sseProgressBar = document.getElementById("sse-progress-bar");
  const sseProgressText = document.getElementById("sse-progress-text");
  const sseProgressPct = document.getElementById("sse-progress-pct");
  const runAuditBtn = document.getElementById("run-audit-btn");
  const demoBtn = document.getElementById("demo-btn");
  const downloadJsonBtn = document.getElementById("download-json-btn");
  const exportMnsDocxBtn = document.getElementById("export-mns-docx-btn");
  const exportMnsPdfBtn = document.getElementById("export-mns-pdf-btn");
  const exportRedlineDocxBtn = document.getElementById("export-redline-docx-btn");
  const auditSpinner = document.getElementById("audit-spinner");
  const auditBtnLabel = document.getElementById("audit-btn-label");

  const authUserBadge = document.getElementById("auth-user-badge");
  const openLoginBtn = document.getElementById("open-login-btn");
  const logoutBtn = document.getElementById("logout-btn");
  const loginModal = document.getElementById("login-modal");
  const closeLoginModalBtn = document.getElementById("close-login-modal");
  const loginForm = document.getElementById("login-form");
  const loginErrorBox = document.getElementById("login-error-box");
  const danSsoBtn = document.getElementById("dan-sso-btn");

  // ------------------------------------------------------------------
  // Utilities & Escaping
  // ------------------------------------------------------------------
  function escapeHtml(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(url) {
    const raw = String(url || "").trim();
    if (/^https?:\/\//i.test(raw)) {
      return raw;
    }
    return "";
  }

  function showToast(msg) {
    const t = document.getElementById("toast");
    if (!t) return;
    t.textContent = msg;
    t.style.display = "block";
    clearTimeout(window.__toastTimer);
    window.__toastTimer = setTimeout(() => {
      t.style.display = "none";
    }, 3000);
  }

  function stemMnWord(word) {
    const clean = String(word || "").toLowerCase().replace(/[^а-яөүёa-z0-9]/g, "");
    if (clean.length <= 4) return clean;
    for (const suf of MN_SUFFIXES) {
      if (clean.endsWith(suf) && clean.length - suf.length >= 3) {
        return clean.slice(0, clean.length - suf.length);
      }
    }
    return clean;
  }

  function renderSideBySideDiff(draftText, activeText) {
    const draftTokens = String(draftText || "").split(/(\s+)/);
    const activeTokens = String(activeText || "").split(/(\s+)/);
    const draftStems = new Set(draftTokens.map(stemMnWord).filter((s) => s.length >= 2));
    const activeStems = new Set(activeTokens.map(stemMnWord).filter((s) => s.length >= 2));

    const leftHtml = draftTokens
      .map((tok) => {
        if (/^\s+$/.test(tok)) return tok;
        const st = stemMnWord(tok);
        if (st.length >= 2 && activeStems.has(st)) {
          return `<span class="tok-shared">${escapeHtml(tok)}</span>`;
        }
        if (st.length >= 2) {
          return `<span class="tok-draft-only">${escapeHtml(tok)}</span>`;
        }
        return escapeHtml(tok);
      })
      .join("");

    const rightHtml = activeTokens
      .map((tok) => {
        if (/^\s+$/.test(tok)) return tok;
        const st = stemMnWord(tok);
        if (st.length >= 2 && draftStems.has(st)) {
          return `<span class="tok-shared">${escapeHtml(tok)}</span>`;
        }
        if (st.length >= 2) {
          return `<span class="tok-active-only">${escapeHtml(tok)}</span>`;
        }
        return escapeHtml(tok);
      })
      .join("");

    return { leftHtml, rightHtml };
  }

  function formatDateTime(val) {
    if (!val) return "—";
    try {
      const d = new Date(val);
      if (Number.isNaN(d.getTime())) return String(val);
      return d.toLocaleString("mn-MN", {
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit"
      });
    } catch {
      return String(val);
    }
  }

  async function copyToClipboard(text, buttonEl, defaultLabel) {
    try {
      await navigator.clipboard.writeText(text || "");
      if (buttonEl) {
        buttonEl.textContent = "✅ Хуулагдлаа";
        setTimeout(() => {
          buttonEl.textContent = defaultLabel;
        }, 1800);
      }
      showToast("Амжилттай хуулагдлаа");
    } catch {
      showToast("Хуулахад алдаа гарлаа");
    }
  }

  // ------------------------------------------------------------------
  // Auth & API Wrapper
  // ------------------------------------------------------------------
  function getToken() {
    try {
      return localStorage.getItem(TOKEN_STORAGE_KEY) || "";
    } catch {
      return "";
    }
  }

  function setToken(token) {
    try {
      if (token) {
        localStorage.setItem(TOKEN_STORAGE_KEY, token);
      } else {
        localStorage.removeItem(TOKEN_STORAGE_KEY);
      }
    } catch {
      // ignore storage errors
    }
  }

  function updateAuthUI() {
    const adminUsersCard = document.getElementById("admin-users-card");
    if (currentUser) {
      const roleKey = normalizeRole(currentUser.role);
      const roleLabel = ROLE_LABELS[roleKey] || ROLE_LABELS[String(currentUser.role || "").toLowerCase()] || currentUser.role || "Хэрэглэгч";
      authUserBadge.textContent = `👤 ${currentUser.username} • ${roleLabel}`;
      openLoginBtn.style.display = "none";
      logoutBtn.style.display = "inline-flex";
    } else {
      authUserBadge.textContent = "👤 Уншигч / Зочин";
      openLoginBtn.style.display = "inline-flex";
      logoutBtn.style.display = "none";
    }
    if (adminUsersCard) {
      adminUsersCard.style.display = isAdminUser() ? "block" : "none";
    }
  }

  async function apiFetch(url, options) {
    const opts = Object.assign({}, options || {});
    const headers = new Headers(opts.headers || {});
    const token = getToken();
    if (token && !headers.has("Authorization")) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    opts.headers = headers;

    const resp = await fetch(url, opts);
    if (resp.status === 401 && token) {
      // Token expired or invalid
      setToken("");
      currentUser = null;
      updateAuthUI();
    }
    return resp;
  }

  async function extractErrorMessage(resp, fallback) {
    try {
      const data = await resp.json();
      return data.detail || data.message || fallback || resp.statusText;
    } catch {
      return fallback || resp.statusText || `HTTP ${resp.status}`;
    }
  }

  async function restoreSession() {
    const token = getToken();
    if (!token) {
      currentUser = null;
      updateAuthUI();
      return;
    }
    try {
      const resp = await apiFetch("/api/v1/auth/me");
      if (resp.ok) {
        const data = await resp.json();
        currentUser = data.user || data;
      } else {
        setToken("");
        currentUser = null;
      }
    } catch {
      currentUser = null;
    }
    updateAuthUI();
  }

  function openLoginModal() {
    loginErrorBox.style.display = "none";
    loginModal.style.display = "grid";
    const uInput = document.getElementById("login-username");
    if (uInput) uInput.focus();
  }

  function closeLoginModal() {
    loginModal.style.display = "none";
  }

  openLoginBtn.addEventListener("click", openLoginModal);
  closeLoginModalBtn.addEventListener("click", closeLoginModal);
  loginModal.addEventListener("click", (e) => {
    if (e.target === loginModal) closeLoginModal();
  });

  danSsoBtn.addEventListener("click", () => {
    showToast("ДАН (DAN.gov.mn) OAuth2 нэгдсэн танилт нь төрийн орчинд тохируулагдана.");
  });

  logoutBtn.addEventListener("click", async () => {
    try {
      if (getToken()) {
        await apiFetch("/api/v1/auth/logout", { method: "POST" });
      }
    } catch {
      // Clear local token even if server-side revocation fails
    }
    setToken("");
    currentUser = null;
    updateAuthUI();
    showToast("Системээс гарлаа");
  });

  loginForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    loginErrorBox.style.display = "none";
    const username = document.getElementById("login-username").value.trim();
    const password = document.getElementById("login-password").value;
    const submitBtn = document.getElementById("login-submit-btn");
    submitBtn.disabled = true;

    try {
      const resp = await fetch("/api/v1/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password })
      });
      if (!resp.ok) {
        const msg = await extractErrorMessage(resp, "Нэвтрэх нэр эсвэл нууц үг буруу байна");
        throw new Error(msg);
      }
      const data = await resp.json();
      if (!data.access_token) {
        throw new Error("Токен буцаагдсангүй");
      }
      setToken(data.access_token);
      currentUser = data.user || { username, role: "reader" };
      updateAuthUI();
      closeLoginModal();
      loginForm.reset();
      showToast(`Тавтай морил, ${currentUser.username}`);
      loadAuditLogs();
      loadHistory();
      if (isAdminUser()) {
        loadAdminUsers();
      }
    } catch (err) {
      loginErrorBox.textContent = err.message;
      loginErrorBox.style.display = "block";
    } finally {
      submitBtn.disabled = false;
    }
  });

  // ------------------------------------------------------------------
  // Top Navigation & Sub-tabs
  // ------------------------------------------------------------------
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(`tab-${target}`);
      if (panel) panel.classList.add("active");

      if (target === "history") {
        loadHistory();
      } else if (target === "admin") {
        loadLaws();
        loadAuditLogs();
        if (isAdminUser()) {
          loadAdminUsers();
        }
      }
    });
  });

  // ------------------------------------------------------------------
  // Feature flag: "Чиг үүргийн граф" (KG insights). Server env KG_INSIGHTS_ENABLED,
  // exposed via /health -> features.kg_insights. Hidden unless explicitly enabled.
  // ------------------------------------------------------------------
  let kgFeatureEnabled = false;

  function kgVisible() {
    if (!kgFeatureEnabled) return false;
    const f = currentReport && currentReport.features;
    return !(f && f.kg_insights === false);
  }

  function applyKgVisibility() {
    const show = kgVisible();
    const btn = document.querySelector('.subtab-btn[data-subtab="kg"]');
    const panel = document.getElementById("subtab-kg");
    if (btn) btn.style.display = show ? "" : "none";
    if (panel) panel.style.display = show ? "" : "none";
    if (!show && btn && btn.classList.contains("active")) {
      const fallback = [...document.querySelectorAll(".subtab-btn")].find((b) => b.style.display !== "none");
      if (fallback) fallback.click();
    }
  }

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(`subtab-${target}`);
      if (panel) panel.classList.add("active");
      if (target === "kg") kgRerenderIfBucketChanged();
    });
  });

  // ------------------------------------------------------------------
  // Audit Input Mode & Controls
  // ------------------------------------------------------------------
  function updateRunAuditButtonState() {
    if (inputMode === "file") {
      runAuditBtn.disabled = !selectedFile;
    } else {
      runAuditBtn.disabled = pasteTextArea.value.trim().length === 0;
    }
  }

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      inputMode = btn.dataset.inputMode;
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("input-mode-file").style.display = inputMode === "file" ? "block" : "none";
      document.getElementById("input-mode-text").style.display = inputMode === "text" ? "block" : "none";
      updateRunAuditButtonState();
    });
  });

  function handleFileSelection(file) {
    if (!file) return;
    selectedFile = file;
    selectedFileName.textContent = `📄 ${file.name}`;
    selectedFileSize.textContent = `${(file.size / 1024).toFixed(1)} KB`;
    selectedFileBox.style.display = "flex";
    updateRunAuditButtonState();
  }

  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => handleFileSelection(e.target.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) handleFileSelection(e.dataTransfer.files[0]);
  });

  pasteTextArea.addEventListener("input", updateRunAuditButtonState);

  thresholdSlider.addEventListener("input", () => {
    thresholdVal.textContent = Number(thresholdSlider.value).toFixed(2);
  });

  document.getElementById("filter-pills").addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-btn");
    if (!btn) return;
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    renderFindings();
  });

  // ------------------------------------------------------------------
  // Audit Execution (Sync + Async SSE)
  // ------------------------------------------------------------------
  function setAuditBusy(isBusy, label) {
    runAuditBtn.disabled = isBusy;
    auditSpinner.style.display = isBusy ? "inline-block" : "none";
    auditBtnLabel.textContent = label || (isBusy ? "Шалгаж байна..." : "🔍 Төсөл шалгах (Audit)");
    if (!isBusy) {
      updateRunAuditButtonState();
    }
  }

  function updateSseProgress(progress, total, message, percentOverride) {
    sseProgressWrap.style.display = "block";
    let pct = 0;
    if (typeof percentOverride === "number") {
      pct = Math.max(0, Math.min(100, percentOverride));
    } else if (total > 0) {
      pct = Math.round((progress / total) * 100);
    }
    sseProgressBar.style.width = `${pct}%`;
    sseProgressPct.textContent = `${pct}%`;
    sseProgressText.textContent = message || "Шинжилгээ үргэлжилж байна...";
  }

  async function pollJobUntilDone(statusUrl, maxWaitMs = 1800000) {
    const startMs = Date.now();
    while (Date.now() - startMs < maxWaitMs) {
      await new Promise((resolve) => setTimeout(resolve, 2500));
      const jobResp = await apiFetch(statusUrl);
      if (!jobResp.ok) continue;
      const job = await jobResp.json();
      updateSseProgress(
        job.progress || 0,
        job.total || 0,
        job.message || "Аудит үргэлжилж байна...",
        job.percent
      );
      if (job.status === "completed") {
        return job.result_json || null;
      }
      if (job.status === "failed") {
        throw new Error(job.error_text || job.message || "Аудитын ажил амжилтгүй боллоо");
      }
    }
    throw new Error("Аудитын хүлээлгийн хугацаа хэтэрлээ.");
  }

  async function consumeSseJobStream(streamUrl, statusUrl) {
    let finalReport = null;
    try {
      const resp = await apiFetch(streamUrl, {
        headers: { Accept: "text/event-stream" }
      });
      if (!resp.ok || !resp.body) {
        if (statusUrl) {
          return await pollJobUntilDone(statusUrl);
        }
        throw new Error(await extractErrorMessage(resp, "SSE урсгал холбогдож чадсангүй"));
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          const dataLines = lines
            .filter((l) => l.startsWith("data:"))
            .map((l) => l.slice(5).trim());
          if (dataLines.length === 0) continue;

          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          updateSseProgress(payload.progress || 0, payload.total || 0, payload.message, payload.percent);

          if (payload.status === "failed") {
            const errTxt = String(payload.error_text || "");
            if (statusUrl && errTxt.includes("SSE stream timed out")) {
              return await pollJobUntilDone(statusUrl);
            }
            throw new Error(payload.error_text || payload.message || "Аудитын ажил амжилтгүй боллоо");
          }
          if (payload.status === "completed") {
            if (payload.result_json) {
              finalReport = payload.result_json;
            } else if (statusUrl) {
              const jobResp = await apiFetch(statusUrl);
              if (jobResp.ok) {
                const jobData = await jobResp.json();
                finalReport = jobData.result_json || null;
              }
            }
            return finalReport;
          }
        }
      }
    } catch (err) {
      if (statusUrl && !finalReport) {
        const errMsg = String((err && err.message) || "");
        if (!errMsg.includes("Аудитын ажил амжилтгүй боллоо")) {
          return await pollJobUntilDone(statusUrl);
        }
      }
      throw err;
    }

    if (!finalReport && statusUrl) {
      return await pollJobUntilDone(statusUrl);
    }
    return finalReport;
  }

  async function getPdfOcrNotice(file) {
    // Pre-check scanned PDFs so the user knows why the upload takes long. Any failure -> null.
    try {
      if (!file || !file.name.toLowerCase().endsWith(".pdf")) return null;
      const form = new FormData();
      form.append("file", file);
      const resp = await apiFetch("/api/v1/drafts/pdf/inspect", { method: "POST", body: form });
      if (!resp.ok) return null;
      const info = await resp.json();
      const ocrPages = Number(info.ocr_pages) || 0;
      if (ocrPages <= 0) return null;
      const seconds = Number(info.estimated_seconds) || 0;
      const eta = seconds < 60 ? "1 минут хүрэхгүй" : `ойролцоогоор ${Math.ceil(seconds / 60)} мин`;
      return { message: `Сканнердсан файл (${ocrPages} хуудас), OCR хийж байна… ${eta}`, seconds };
    } catch {
      return null;
    }
  }

  function startOcrProgress(notice) {
    // Simulated progress while the server OCRs: linear 5→85% over the estimate,
    // then creeps toward 95% so the bar never stalls or claims completion.
    const estimateMs = Math.max(notice.seconds, 5) * 1000;
    const startedAt = Date.now();
    const tick = () => {
      const ratio = (Date.now() - startedAt) / estimateMs;
      const pct = ratio < 1 ? 5 + 80 * ratio : 85 + 10 * (1 - Math.exp(-(ratio - 1)));
      updateSseProgress(0, 100, notice.message, Math.round(pct));
    };
    tick();
    const timer = setInterval(tick, 500);
    return () => clearInterval(timer);
  }

  runAuditBtn.addEventListener("click", async () => {
    const threshold = thresholdSlider.value;
    const useLlm = useLlmToggle.checked;
    const documentType = documentTypeSelect ? documentTypeSelect.value : "auto";
    const sector = sectorSelect.value;
    const useSse = useSseToggle.checked;
    const modelSelEl = document.getElementById("llm-model-select");
    const selectedModel = modelSelEl ? modelSelEl.value : "auto";
    const useTwoTierParam =
      selectedModel === "two-tier-default" ? "true" : selectedModel !== "auto" ? "false" : "";

    if (inputMode === "file" && !selectedFile) return;
    if (inputMode === "text" && !pasteTextArea.value.trim()) return;

    setAuditBusy(true, "Шалгаж байна...");
    sseProgressWrap.style.display = "none";

    let stopOcrProgress = null;
    try {
      let data = null;
      const ocrNotice = inputMode === "file" ? await getPdfOcrNotice(selectedFile) : null;

      if (useSse) {
        const form = new FormData();
        if (inputMode === "file") {
          form.append("file", selectedFile);
          form.append("title", selectedFile.name);
        } else {
          form.append("raw_text", pasteTextArea.value);
          form.append("title", pasteTitleInput.value.trim() || "Хуулийн төсөл");
        }
        form.append("threshold", threshold);
        form.append("use_llm", useLlm ? "true" : "false");
        form.append("use_celery", "true");
        form.append("top_k", "2");
        form.append("document_type", documentType);
        if (sector) form.append("sector", sector);
        if (selectedModel && selectedModel !== "auto") form.append("llm_model", selectedModel);
        if (useTwoTierParam) form.append("use_two_tier", useTwoTierParam);

        if (ocrNotice) {
          stopOcrProgress = startOcrProgress(ocrNotice);
        } else {
          updateSseProgress(0, 100, "Аудитын даалгавар бүртгэж байна...", 5);
        }
        const jobResp = await apiFetch("/api/v1/jobs/audit", {
          method: "POST",
          body: form
        });
        if (stopOcrProgress) stopOcrProgress();
        if (!jobResp.ok) {
          throw new Error(await extractErrorMessage(jobResp, "Аудитын даалгавар үүсгэхэд алдаа гарлаа"));
        }
        const jobInfo = await jobResp.json();
        const streamUrl = jobInfo.stream_url || `/api/v1/jobs/${jobInfo.job_id}/stream`;
        const statusUrl = jobInfo.status_url || `/api/v1/jobs/${jobInfo.job_id}`;
        data = await consumeSseJobStream(streamUrl, statusUrl);
        if (!data) {
          throw new Error("Аудитын үр дүн хоосон ирлээ");
        }
      } else if (inputMode === "file") {
        const isPdf = selectedFile.name.toLowerCase().endsWith(".pdf");
        const endpoint = isPdf ? "/api/v1/drafts/audit/pdf" : "/api/v1/drafts/audit/docx";
        const form = new FormData();
        form.append("file", selectedFile);
        form.append("threshold", threshold);
        form.append("use_llm", useLlm ? "true" : "false");
        form.append("use_celery", "true");
        form.append("top_k", "2");
        form.append("document_type", documentType);
        if (sector) form.append("sector", sector);
        if (selectedModel && selectedModel !== "auto") form.append("llm_model", selectedModel);
        if (useTwoTierParam) form.append("use_two_tier", useTwoTierParam);

        if (ocrNotice) {
          setAuditBusy(true, "OCR хийж байна...");
          stopOcrProgress = startOcrProgress(ocrNotice);
        }
        const resp = await apiFetch(endpoint, { method: "POST", body: form });
        if (stopOcrProgress) {
          stopOcrProgress();
          sseProgressWrap.style.display = "none";
        }
        if (!resp.ok) {
          throw new Error(await extractErrorMessage(resp, "Шалгалтын алдаа"));
        }
        data = await resp.json();
      } else {
        const textBody = {
          raw_text: pasteTextArea.value,
          title: pasteTitleInput.value.trim() || "Хуулийн төсөл",
          threshold: Number(threshold),
          use_llm: useLlm,
          top_k: 2,
          document_type: documentType,
          sector: sector || null
        };
        if (selectedModel && selectedModel !== "auto") textBody.llm_model = selectedModel;
        if (useTwoTierParam) textBody.use_two_tier = useTwoTierParam === "true";

        const resp = await apiFetch("/api/v1/drafts/audit/text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(textBody)
        });
        if (!resp.ok) {
          throw new Error(await extractErrorMessage(resp, "Текст шалгалтын алдаа"));
        }
        data = await resp.json();
      }

      renderReport(data);
      const total = data && data.summary ? data.summary.total_findings || 0 : (data.findings || []).length;
      showToast(`Шалгалт дууслаа: ${total} илэрц`);
    } catch (err) {
      showToast(`Алдаа: ${err.message}`);
    } finally {
      if (stopOcrProgress) stopOcrProgress();
      setAuditBusy(false);
    }
  });

  demoBtn.addEventListener("click", async () => {
    try {
      const resp = await apiFetch("/api/v1/demo");
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Демо тайлан ачаалж чадсангүй"));
      }
      const data = await resp.json();
      renderReport(data);
      showToast("Демо тайлан ачааллаа");
    } catch (err) {
      showToast(`Алдаа: ${err.message}`);
    }
  });

  // ------------------------------------------------------------------
  // Report Rendering (Findings, Gaps, KG Insights, ZZS)
  // ------------------------------------------------------------------
  function renderReport(report) {
    currentReport = report;
    downloadJsonBtn.disabled = false;
    exportMnsDocxBtn.disabled = false;
    exportMnsPdfBtn.disabled = false;
    exportRedlineDocxBtn.disabled = false;

    const s = report.summary || {};
    const findings = Array.isArray(report.findings) ? report.findings : [];
    const gaps = Array.isArray(report.gaps) ? report.gaps : [];
    const kg = Array.isArray(report.kg_insights) ? report.kg_insights : [];
    const zzs = Array.isArray(report.zzs_proposals) ? report.zzs_proposals : [];

    document.getElementById("kpi-provs").textContent = s.total_draft_provisions ?? 0;
    document.getElementById("kpi-total").textContent = s.total_findings ?? findings.length;
    document.getElementById("kpi-high").textContent = s.high_severity ?? findings.filter((f) => f.severity === "HIGH").length;
    document.getElementById("kpi-dup").textContent = s.exact_duplicate ?? findings.filter((f) => f.overlap_type === "EXACT_DUPLICATE").length;
    document.getElementById("kpi-contra").textContent = s.norm_contradiction ?? findings.filter((f) => f.overlap_type === "NORM_CONTRADICTION").length;
    document.getElementById("kpi-other").textContent =
      (s.mandate_overlap ?? findings.filter((f) => f.overlap_type === "MANDATE_OVERLAP").length) +
      (s.term_conflict ?? findings.filter((f) => f.overlap_type === "TERM_CONFLICT").length) +
      (s.hierarchy_conflict ?? findings.filter((f) => f.overlap_type === "HIERARCHY_CONFLICT").length) +
      (s.broken_citation ?? findings.filter((f) => f.overlap_type === "BROKEN_CITATION").length) +
      (s.internal_conflict ?? findings.filter((f) => f.overlap_type === "INTERNAL_CONFLICT").length);

    document.getElementById("chip-findings").textContent = findings.length;
    document.getElementById("chip-gaps").textContent = gaps.length;
    document.getElementById("chip-kg").textContent = kg.length;
    document.getElementById("chip-zzs").textContent = zzs.length;
    const chipMethod = document.getElementById("chip-methodology");
    if (chipMethod) {
      const mScore = report.methodology_analysis && report.methodology_analysis.matrix_score_pct;
      chipMethod.textContent = mScore != null ? `${mScore}%` : "0%";
    }
    const chipOntology = document.getElementById("chip-ontology");
    if (chipOntology) {
      const ontPaths = report.ontology_graph_rag && Array.isArray(report.ontology_graph_rag.paths) ? report.ontology_graph_rag.paths.length : 0;
      const ontEnts = report.ontology_graph_rag && Array.isArray(report.ontology_graph_rag.draft_entities) ? report.ontology_graph_rag.draft_entities.length : 0;
      chipOntology.textContent = String(ontPaths || ontEnts);
    }

    const docTypeBadge =
      report.document_type === "subordinate_act" ? "Дэд акт / ЗХХА" : "Хуулийн төсөл";
    const modelLabel =
      report.auditor_model_profile ||
      (findings[0] && findings[0].auditor_model) ||
      "";
    document.getElementById("draft-title-label").textContent = report.draft_title
      ? `Төсөл: ${report.draft_title} • Төрөл: ${docTypeBadge}${modelLabel ? ` • Модель: ${modelLabel}` : ""}`
      : "";

    const warningBanner = document.getElementById("llm-warning-banner");
    if (warningBanner) {
      const warnings = Array.isArray(report.llm_warnings) ? report.llm_warnings.filter(Boolean) : [];
      const isHeuristic = report.audit_engine === "heuristic_fallback";
      if (warnings.length > 0 || isHeuristic) {
        const lines = [];
        if (isHeuristic) {
          lines.push("⚠️ AI шинжилгээний загвар ашиглах боломжгүй байсан тул эвристик (heuristic_fallback) горимоор урьдчилсан шалгалт хийгдлээ.");
        }
        for (const w of warnings) {
          lines.push(`⚠️ ${escapeHtml(String(w))}`);
        }
        warningBanner.innerHTML = lines.map((line) => `<div>${line}</div>`).join("");
        warningBanner.style.display = "flex";
      } else {
        warningBanner.style.display = "none";
        warningBanner.innerHTML = "";
      }
    }

    applyKgVisibility();
    renderFindings();
    renderGaps();
    if (kgVisible()) {
      renderKgInsights();
    } else {
      kgRenderedBucket = null;
      document.getElementById("kg-container").innerHTML = "";
    }
    renderZzsProposals();
    renderMethodology();
    renderOntologyGraphRag();
  }

  function renderFindings() {
    const container = document.getElementById("results-container");
    if (!currentReport || !Array.isArray(currentReport.findings)) {
      return;
    }

    const indexedFindings = currentReport.findings.map((f, realIdx) => ({ f, realIdx }));
    const filtered = indexedFindings.filter(({ f }) => {
      if (activeFilter === "ALL") return true;
      if (activeFilter === "HIGH") return f.severity === "HIGH";
      return f.overlap_type === activeFilter;
    });

    if (filtered.length === 0) {
      container.innerHTML = `<div class="empty-state">Сонгосон шүүлтүүрээр илэрц олдсонгүй.</div>`;
      return;
    }

    container.innerHTML = filtered
      .map(({ f, realIdx }) => {
        const { leftHtml, rightHtml } = renderSideBySideDiff(f.draft_raw_text, f.matched_raw_text);
        const simPct = Math.round((f.cosine_similarity || 0) * 100);
        const typeLabel = TYPE_LABELS[f.overlap_type] || f.overlap_type;
        const revision = f.suggested_draft_revision || "";
        const sourceUrl = safeUrl(f.matched_source_url || f.source_url);
        const reviewStatus = f.review_status || "pending";
        const reviewNote = f.review_note || "";
        const reviewLabel = REVIEW_LABELS[reviewStatus] || REVIEW_LABELS.pending;

        return `
          <article class="finding-card sev-${escapeHtml(f.severity)}" data-finding-idx="${realIdx}">
            <div class="finding-head">
              <div class="badge-group">
                <span class="badge badge-${escapeHtml(f.severity)}">${escapeHtml(f.severity)}</span>
                <span class="badge badge-type">${escapeHtml(typeLabel)}</span>
                ${f.criterion_code ? `<span class="criterion-badge">${escapeHtml(f.criterion_code)}</span>` : ""}
                <span class="badge badge-review-${escapeHtml(reviewStatus)}" id="review-badge-${realIdx}">${escapeHtml(reviewLabel)}</span>
                <span style="font-size:0.84rem; font-weight:700;">Төслийн заалт ${escapeHtml(f.draft_provision_code)}</span>
              </div>
              <div class="sim-meter">
                <span>Cosine: ${simPct}%</span>
                <div class="sim-bar"><span style="width:${Math.min(100, Math.max(5, simPct))}%"></span></div>
                <span>Шинжээч: ${escapeHtml(f.auditor_model || "AI")}</span>
              </div>
            </div>

            <div class="diff-grid">
              <div class="diff-pane">
                <div class="diff-pane-title">
                  <span>📝 Шинэ хуулийн төсөл (${escapeHtml(f.draft_provision_code)})</span>
                  <span>${escapeHtml(f.draft_article_title || "")}</span>
                </div>
                <div class="diff-text">${leftHtml}</div>
              </div>
              <div class="diff-pane">
                <div class="diff-pane-title">
                  <span>📜 Хүчин төгөлдөр хууль (${escapeHtml(f.matched_provision_code)})</span>
                  <span>
                    ${escapeHtml(f.matched_act_title || "")}
                    ${
                      sourceUrl
                        ? ` • <a class="source-link" href="${escapeHtml(sourceUrl)}" target="_blank" rel="noopener noreferrer">🔗 legalinfo.mn</a>`
                        : ""
                    }
                  </span>
                </div>
                <div class="diff-text">${rightHtml}</div>
              </div>
            </div>

            <div class="finding-body">
              <div class="reasoning-box">
                <strong>Зөрчигдөж буй заалт:</strong> ${escapeHtml(f.violated_law_article)}<br />
                <strong>Хууль зүйн дүгнэлт (ХТтХ 29–30-р зүйл):</strong> ${escapeHtml(f.legal_reasoning)}
                ${
                  Array.isArray(f.graph_paths) && f.graph_paths.length
                    ? `<div style="margin-top:6px; font-size:0.82rem; color:#0f3d2e;">
                        <strong>🕸️ Graph RAG (${escapeHtml(f.retrieval_source || "graph_rag")}):</strong>
                        ${f.graph_paths.slice(0, 2).map((p) => `<div style="margin-top:2px;">• ${escapeHtml(p)}</div>`).join("")}
                      </div>`
                    : ""
                }
              </div>

              <div class="revision-box">
                <div>
                  <div style="font-size:0.74rem; text-transform:uppercase; font-weight:700; color:#047857; margin-bottom:2px;">
                    Санал болгох шууд ишлэлийн томьёолол
                  </div>
                  <div class="revision-text" id="rev-text-${realIdx}">${escapeHtml(revision)}</div>
                </div>
                <button type="button" class="copy-btn" data-copy-idx="${realIdx}">📋 Хуулах</button>
              </div>

              <div class="hitl-bar">
                <div class="hitl-actions">
                  <button type="button" class="hitl-btn ${reviewStatus === "confirmed" ? "active-confirmed" : ""}" data-hitl-action="confirmed" data-idx="${realIdx}">
                    ✅ Баталгаажуулах
                  </button>
                  <button type="button" class="hitl-btn ${reviewStatus === "false_positive" ? "active-false_positive" : ""}" data-hitl-action="false_positive" data-idx="${realIdx}">
                    ❌ Хуурамч илэрц
                  </button>
                  <button type="button" class="hitl-btn" data-hitl-toggle-note="${realIdx}">
                    📝 Тэмдэглэл
                  </button>
                </div>
                ${
                  reviewNote
                    ? `<div class="hitl-saved-note" id="hitl-saved-note-${realIdx}">Тэмдэглэл: ${escapeHtml(reviewNote)}</div>`
                    : `<div class="hitl-saved-note" id="hitl-saved-note-${realIdx}" style="display:none;"></div>`
                }
              </div>

              <div class="hitl-note-box" id="hitl-note-box-${realIdx}" style="display:none;">
                <input type="text" class="text-input" id="hitl-note-input-${realIdx}" value="${escapeHtml(reviewNote)}" placeholder="Хуулийн шинжээчийн тэмдэглэл бичих..." />
                <button type="button" class="btn btn-secondary" data-hitl-save-note="${realIdx}">Хадгалах</button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    container.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const textEl = document.getElementById(`rev-text-${btn.dataset.copyIdx}`);
        copyToClipboard(textEl ? textEl.textContent : "", btn, "📋 Хуулах");
      });
    });

    container.querySelectorAll("[data-hitl-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.idx);
        const status = btn.dataset.hitlAction;
        submitFindingReview(idx, status, null);
      });
    });

    container.querySelectorAll("[data-hitl-toggle-note]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.hitlToggleNote);
        const box = document.getElementById(`hitl-note-box-${idx}`);
        if (box) {
          box.style.display = box.style.display === "none" ? "flex" : "none";
        }
      });
    });

    container.querySelectorAll("[data-hitl-save-note]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.hitlSaveNote);
        const input = document.getElementById(`hitl-note-input-${idx}`);
        const f = currentReport.findings[idx];
        const currentStatus = (f && f.review_status) || "pending";
        submitFindingReview(idx, currentStatus, input ? input.value.trim() : "");
      });
    });
  }

  async function submitFindingReview(idx, reviewStatus, noteOverride) {
    if (!currentReport || !currentReport.findings || !currentReport.findings[idx]) return;
    const finding = currentReport.findings[idx];
    const findingId = finding.id || finding.finding_id;
    const note = noteOverride !== null ? noteOverride : finding.review_note || "";

    if (findingId) {
      try {
        const resp = await apiFetch(`/api/v1/findings/${encodeURIComponent(findingId)}/review`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            review_status: reviewStatus,
            review_note: note
          })
        });
        if (resp.status === 401) {
          showToast("Баталгаажуулахын тулд нэвтэрнэ үү");
          openLoginModal();
          return;
        }
        if (!resp.ok) {
          throw new Error(await extractErrorMessage(resp, "Хяналтын төлөв хадгалж чадсангүй"));
        }
      } catch (err) {
        showToast(`Алдаа: ${err.message}`);
        return;
      }
    }

    finding.review_status = reviewStatus;
    finding.review_note = note;
    renderFindings();
    showToast(
      findingId
        ? `Илэрцийн төлөв шинэчлэгдлээ: ${REVIEW_LABELS[reviewStatus] || reviewStatus}`
        : "Локал төлөв шинэчлэгдлээ (Демо/хадгалагдаагүй илэрц)"
    );
  }

  function renderGaps() {
    const container = document.getElementById("gaps-container");
    const gaps = (currentReport && currentReport.gaps) || [];
    if (!gaps.length) {
      container.innerHTML = `<div class="empty-state">Хуулийн хийдэл (Gap) илрээгүй байна.</div>`;
      return;
    }

    container.innerHTML = gaps
      .map((g) => {
        const src = safeUrl(g.source_url);
        const typeLabel = GAP_TYPE_LABELS[g.gap_type] || g.gap_type;
        return `
          <article class="insight-card sev-${escapeHtml(g.severity || "MEDIUM")}">
            <div class="insight-head">
              <div class="badge-group">
                <span class="badge badge-${escapeHtml(g.severity || "MEDIUM")}">${escapeHtml(g.severity || "MEDIUM")}</span>
                <span class="badge badge-type">${escapeHtml(typeLabel)}</span>
                ${g.criterion_code ? `<span class="criterion-badge">${escapeHtml(g.criterion_code)}</span>` : ""}
              </div>
              ${src ? `<a class="source-link" href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer">🔗 ${escapeHtml(g.legal_basis || "legalinfo.mn")}</a>` : ""}
            </div>
            <h3 class="insight-title">${escapeHtml(g.title)}</h3>
            <p class="insight-meta">${escapeHtml(g.description)}</p>
            <div class="verbatim-box">
              <strong>Дутуу зохицуулалт:</strong> ${escapeHtml(g.missing_element)}<br />
              <strong>Хууль зүйн үндэслэл:</strong> ${escapeHtml(g.legal_basis)}
              ${g.verbatim_source_text ? `<br /><strong>Төслийн эх хэсэг:</strong> «${escapeHtml(g.verbatim_source_text)}»` : ""}
            </div>
            <div class="revision-box">
              <div>
                <div style="font-size:0.74rem; text-transform:uppercase; font-weight:700; color:#047857;">Санал болгох зөвлөмж</div>
                <div class="revision-text">${escapeHtml(g.recommendation)}</div>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  // ---------------------------------------------------------------------------
  // KG Insights (Чиг үүргийн граф): overview, Agency × Law matrix, cards with SVG
  // ---------------------------------------------------------------------------
  const KG_RELATION_LABELS = {
    ASSIGNS_MANDATE_TO: "чиг үүрэг олгосон",
    MANDATE: "чиг үүрэг олгосон",
    HAS_MANDATE: "чиг үүрэгтэй",
    ASSIGNED_TO: "хариуцуулсан",
    REFERENCES_LAW: "иш татсан",
    REFERENCES: "иш татсан",
    REQUIRES: "шаардсан",
    AMENDS: "нэмэлт, өөрчлөлт оруулсан",
    DEPENDS_ON: "хамааралтай",
    ALTERS_OR_CONTRADICTS: "өөрчилсөн / зөрчилтэй",
  };
  const KG_SEVERITY_LABELS = { HIGH: "Өндөр эрсдэл", MEDIUM: "Дунд эрсдэл", LOW: "Бага эрсдэл" };
  const KG_SEVERITY_ORDER = { HIGH: 0, MEDIUM: 1, LOW: 2 };
  const KG_TYPE_LABELS = { MANDATE_COLLISION: "Чиг үүргийн давхардал", CASCADE_IMPACT: "Дам нөлөөлөл" };
  const KG_SVG = {
    boxW: 200,
    boxH: 66,
    agencyR: 76,
    colGap: 190,
    rowGap: 26,
    pad: 18,
    lawChars: 24,
    agencyChars: 19,
    maxLines: 3,
    lineH: 16,
  };
  const KG_PATH_TOKEN_RE =
    /«([^»]+)»(?:\s*\(([^()]*)\))?|<--\[([A-Za-z_]+)[^\]]*\]--|--\[([A-Za-z_]+)[^\]]*\]-->|\(([^()]+)\)/g;
  let kgSvgSeq = 0;

  function kgRelationLabel(rel) {
    const code = String(rel || "");
    return KG_RELATION_LABELS[code.toUpperCase()] || code;
  }

  function kgNormKey(s) {
    return String(s || "").replace(/\s+/g, " ").trim().toLowerCase();
  }

  function kgSeverity(k) {
    const s = String((k && k.severity) || "MEDIUM").toUpperCase();
    return KG_SEVERITY_LABELS[s] ? s : "MEDIUM";
  }

  function kgCodeOrEmpty(code) {
    const c = String(code || "").trim();
    return /\d/.test(c) ? c : "";
  }

  /** Normalized {nodes, edges} from the API `graph` field, or derived from path_description for old reports. */
  function kgGraphFor(k) {
    const g = k && k.graph;
    if (g && Array.isArray(g.nodes) && g.nodes.length && Array.isArray(g.edges)) {
      const nodes = g.nodes.map((n) => ({
        id: String(n.id),
        label: String(n.label || ""),
        kind: String(n.kind || "active"),
      }));
      const ids = new Set(nodes.map((n) => n.id));
      const edges = g.edges
        .filter((e) => ids.has(String(e.source)) && ids.has(String(e.target)))
        .map((e) => ({
          source: String(e.source),
          target: String(e.target),
          relation: String(e.relation || ""),
          provision_code: kgCodeOrEmpty(e.provision_code),
        }));
      if (edges.length) return { nodes, edges };
    }
    return kgGraphFromPath(k);
  }

  function kgGraphFromPath(k) {
    const path = String((k && k.path_description) || "");
    if (!path) return null;
    const isCascade = k.insight_type === "CASCADE_IMPACT";
    const nodes = [];
    const byKey = new Map();
    const edges = [];
    const edgeKeys = new Set();
    const addNode = (label, isAgency) => {
      const key = (isAgency ? "agency:" : "law:") + kgNormKey(label);
      if (byKey.has(key)) return byKey.get(key);
      const id = "p" + nodes.length;
      nodes.push({ id, label, kind: isAgency ? "agency" : "active" });
      byKey.set(key, id);
      return id;
    };

    path.split(/\s+[|;]\s+/).forEach((seg) => {
      const toks = [];
      let m;
      KG_PATH_TOKEN_RE.lastIndex = 0;
      while ((m = KG_PATH_TOKEN_RE.exec(seg))) {
        if (m[1] !== undefined) toks.push({ t: "node", id: addNode(m[1].trim(), false), code: kgCodeOrEmpty(m[2]) });
        else if (m[3] !== undefined) toks.push({ t: "arrow", dir: "back", rel: m[3] });
        else if (m[4] !== undefined) toks.push({ t: "arrow", dir: "fwd", rel: m[4] });
        else if (m[5] !== undefined) toks.push({ t: "node", id: addNode(m[5].trim(), true), code: "" });
      }
      for (let i = 1; i + 1 < toks.length; i += 2) {
        const a = toks[i - 1];
        const arrow = toks[i];
        const b = toks[i + 1];
        if (a.t !== "node" || arrow.t !== "arrow" || b.t !== "node") return;
        const src = arrow.dir === "fwd" ? a : b;
        const tgt = arrow.dir === "fwd" ? b : a;
        const key = `${src.id}>${tgt.id}>${arrow.rel}`;
        if (src.id === tgt.id || edgeKeys.has(key)) continue;
        edgeKeys.add(key);
        edges.push({ source: src.id, target: tgt.id, relation: arrow.rel, provision_code: src.code || "" });
      }
    });
    if (!edges.length) return null;

    const laws = nodes.filter((n) => n.kind !== "agency");
    const draftKey = kgNormKey(Array.isArray(k.involved_laws) ? k.involved_laws[0] : "");
    const draft = laws.find((n) => kgNormKey(n.label) === draftKey) || laws[0];
    if (draft) draft.kind = "draft";
    if (isCascade) {
      nodes.forEach((n) => {
        if (n.kind === "active") n.kind = "downstream";
      });
      if (draft) {
        edges.forEach((e) => {
          const hub = e.source === draft.id ? nodes.find((n) => n.id === e.target) : null;
          if (hub && hub.kind !== "draft" && hub.kind !== "agency") hub.kind = "hub";
        });
      }
    }
    return { nodes, edges };
  }

  function kgWrapLabel(label, maxChars, maxLines) {
    const words = String(label || "").replace(/\s+/g, " ").trim().split(" ").filter(Boolean);
    const lines = [];
    let cur = "";
    words.forEach((word) => {
      let w = word;
      while (w.length > maxChars) {
        if (cur) {
          lines.push(cur);
          cur = "";
        }
        lines.push(w.slice(0, maxChars - 1) + "-");
        w = w.slice(maxChars - 1);
      }
      const cand = cur ? `${cur} ${w}` : w;
      if (cand.length <= maxChars) {
        cur = cand;
      } else {
        lines.push(cur);
        cur = w;
      }
    });
    if (cur) lines.push(cur);
    if (lines.length <= maxLines) return lines;
    const kept = lines.slice(0, maxLines);
    const last = kept[maxLines - 1].slice(0, maxChars - 1).replace(/[\s,.;:-]+$/, "");
    kept[maxLines - 1] = `${last}…`;
    return kept;
  }

  function kgSvgText(lines, cx, cy, cls) {
    const startY = cy - ((lines.length - 1) * KG_SVG.lineH) / 2;
    return `<text class="${cls}" x="${cx}" y="${startY}" text-anchor="middle" dominant-baseline="central">${lines
      .map((ln, i) => `<tspan x="${cx}" y="${(startY + i * KG_SVG.lineH).toFixed(1)}">${escapeHtml(ln)}</tspan>`)
      .join("")}</text>`;
  }

  function kgLayout(graph, isCascade) {
    const col = new Map();
    const draft = graph.nodes.find((n) => n.kind === "draft") || graph.nodes[0];
    if (!isCascade) {
      graph.nodes.forEach((n) => col.set(n.id, n.kind === "draft" ? 0 : n.kind === "agency" ? 1 : 2));
    } else {
      const adj = new Map(graph.nodes.map((n) => [n.id, []]));
      graph.edges.forEach((e) => {
        adj.get(e.source).push(e.target);
        adj.get(e.target).push(e.source);
      });
      col.set(draft.id, 0);
      const queue = [draft.id];
      while (queue.length) {
        const cur = queue.shift();
        adj.get(cur).forEach((nb) => {
          if (!col.has(nb)) {
            col.set(nb, col.get(cur) + 1);
            queue.push(nb);
          }
        });
      }
      const maxCol = Math.max(0, ...col.values());
      graph.nodes.forEach((n) => {
        if (!col.has(n.id)) col.set(n.id, maxCol + 1);
      });
    }
    const used = [...new Set(col.values())].sort((a, b) => a - b);
    const columns = used.map(() => []);
    graph.nodes.forEach((n) => columns[used.indexOf(col.get(n.id))].push(n));

    const nodeH = (n) => (n.kind === "agency" ? KG_SVG.agencyR * 2 : KG_SVG.boxH);
    const colHeights = columns.map(
      (c) => c.reduce((sum, n) => sum + nodeH(n), 0) + Math.max(0, c.length - 1) * KG_SVG.rowGap
    );
    const height = Math.max(...colHeights) + KG_SVG.pad * 2;
    const width = KG_SVG.pad * 2 + columns.length * KG_SVG.boxW + (columns.length - 1) * KG_SVG.colGap;
    const pos = new Map();
    columns.forEach((c, ci) => {
      const cx = KG_SVG.pad + ci * (KG_SVG.boxW + KG_SVG.colGap) + KG_SVG.boxW / 2;
      let y = (height - colHeights[ci]) / 2;
      c.forEach((n) => {
        const h = nodeH(n);
        pos.set(n.id, { cx, cy: y + h / 2, col: ci, node: n });
        y += h + KG_SVG.rowGap;
      });
    });
    return { width, height, pos };
  }

  function kgAnchor(p, tx, ty) {
    const dx = tx - p.cx;
    const dy = ty - p.cy;
    if (!dx && !dy) return { x: p.cx, y: p.cy };
    if (p.node.kind === "agency") {
      const len = Math.hypot(dx, dy);
      return { x: p.cx + (dx / len) * KG_SVG.agencyR, y: p.cy + (dy / len) * KG_SVG.agencyR };
    }
    const sx = dx ? KG_SVG.boxW / 2 / Math.abs(dx) : Infinity;
    const sy = dy ? KG_SVG.boxH / 2 / Math.abs(dy) : Infinity;
    const s = Math.min(sx, sy);
    return { x: p.cx + dx * s, y: p.cy + dy * s };
  }

  function kgEdgeLabelLines(edge, isCascade) {
    const code = edge.provision_code ? `${edge.provision_code} заалт` : "";
    if (!isCascade) return [code || kgRelationLabel(edge.relation)];
    return code ? [kgRelationLabel(edge.relation), code] : [kgRelationLabel(edge.relation)];
  }

  // Vertical (narrow container) diagram: one column, elbow edges routed through a left gutter.
  const KG_VSVG = {
    width: 360,
    pad: 10,
    rowGap: 50,
    lineH: 19,
    boxPadY: 12,
    minBoxH: 46,
    maxChars: 28,
    charW: 8.6,
    laneGap: 12,
    labelLineH: 17,
    labelCharW: 8.4,
    elbowLabelChars: 12,
  };

  function kgLayoutBucket() {
    let el = document.getElementById("kg-container");
    while (el && !el.clientWidth) el = el.parentElement;
    const width = el ? el.clientWidth : window.innerWidth;
    return width < 640 ? "vertical" : "horizontal";
  }

  function kgLabelBox(lines, x, cy, anchor) {
    const lh = KG_VSVG.labelLineH;
    const w = Math.max(...lines.map((l) => l.length)) * KG_VSVG.labelCharW + 10;
    const h = lines.length * lh + 6;
    const left = anchor === "end" ? x - w + 5 : x - 5;
    return `<rect x="${left.toFixed(1)}" y="${(cy - h / 2).toFixed(1)}" width="${w.toFixed(1)}" height="${h}" rx="5" class="kg-edge-label-bg" />
      <text class="kg-edge-label" text-anchor="${anchor}" dominant-baseline="central">${lines
        .map(
          (ln, i) =>
            `<tspan x="${x.toFixed(1)}" y="${(cy + (i - (lines.length - 1) / 2) * lh).toFixed(1)}">${escapeHtml(ln)}</tspan>`
        )
        .join("")}</text>`;
  }

  function kgRenderSvgVertical(k, graph, summary, uid) {
    const V = KG_VSVG;
    const isCascade = k.insight_type === "CASCADE_IMPACT";
    const order = [...kgLayout(graph, isCascade).pos.values()].map((p) => p.node);
    const idx = new Map(order.map((n, i) => [n.id, i]));
    const edges = graph.edges.filter((e) => idx.has(e.source) && idx.has(e.target) && e.source !== e.target);
    const lowerOf = (e) => Math.max(idx.get(e.source), idx.get(e.target));
    const elbows = edges.filter((e) => Math.abs(idx.get(e.source) - idx.get(e.target)) !== 1).sort((a, b) => lowerOf(a) - lowerOf(b));
    const elbowLabels = new Map(
      elbows.map((e) => [
        e,
        kgEdgeLabelLines(e, isCascade).flatMap((ln) => kgWrapLabel(ln, V.elbowLabelChars, 2)),
      ])
    );
    // Gutter holds only the lanes; elbow labels sit in the row gap right of their lane.
    const boxX = elbows.length ? V.pad + elbows.length * V.laneGap + 4 : V.pad;
    const boxW = V.width - V.pad - boxX;
    const cx = boxX + boxW / 2;
    const chars = Math.max(12, Math.min(V.maxChars, Math.floor((boxW - 18) / V.charW)));
    // Direct-edge labels sit right of the centre arrow: wrap them to the space left of the viewBox edge.
    const directChars = Math.max(8, Math.floor((V.width - V.pad - (cx + 14) - 10) / V.labelCharW));
    const directLabels = new Map(
      edges
        .filter((e) => !elbows.includes(e))
        .map((e) => [e, kgEdgeLabelLines(e, isCascade).flatMap((ln) => kgWrapLabel(ln, directChars, 2))])
    );
    const maxLabelLines = Math.max(1, ...[...directLabels.values(), ...elbowLabels.values()].map((l) => l.length));
    const rowGap = Math.max(V.rowGap, maxLabelLines * V.labelLineH + 22);

    const geo = new Map();
    let y = V.pad;
    order.forEach((n) => {
      const lines = kgWrapLabel(n.label, chars, KG_SVG.maxLines);
      const h = Math.max(V.minBoxH, lines.length * V.lineH + V.boxPadY * 2);
      geo.set(n.id, { node: n, lines, top: y, h, cy: y + h / 2 });
      y += h + rowGap;
    });
    const height = y - rowGap + V.pad;

    const arrow = (d) => `<path d="${d}" class="kg-edge-line" marker-end="url(#${uid}-arrow)" />`;
    const directSvg = edges
      .filter((e) => !elbows.includes(e))
      .map((e) => {
        const s = geo.get(e.source);
        const t = geo.get(e.target);
        const sy = s.top < t.top ? s.top + s.h : s.top;
        const ty = s.top < t.top ? t.top : t.top + t.h;
        const lines = directLabels.get(e);
        return `<g class="kg-edge"><title>${escapeHtml(kgEdgeLabelLines(e, isCascade).join(" · "))}</title>
          ${arrow(`M${cx},${sy} L${cx},${ty}`)}
          ${kgLabelBox(lines, cx + 14, (sy + ty) / 2, "start")}
        </g>`;
      })
      .join("");

    const entryCount = new Map();
    const stubCount = new Map();
    const elbowSvg = elbows
      .map((e, k2) => {
        const laneX = V.pad + (elbows.length - 1 - k2) * V.laneGap + 2;
        const upperId = idx.get(e.source) < idx.get(e.target) ? e.source : e.target;
        const lowerId = upperId === e.source ? e.target : e.source;
        const u = geo.get(upperId);
        const l = geo.get(lowerId);
        const ce = entryCount.get(upperId) || 0;
        entryCount.set(upperId, ce + 1);
        const cs = stubCount.get(lowerId) || 0;
        stubCount.set(lowerId, cs + 1);
        const entryY = Math.max(u.top + 8, u.cy + Math.min(u.h / 2 - 8, 12) - ce * 10);
        const stubY = Math.min(l.top + l.h - 8, l.cy + 8 + cs * 10);
        const pts =
          upperId === e.target
            ? [[boxX, stubY], [laneX, stubY], [laneX, entryY], [boxX, entryY]]
            : [[boxX, entryY], [laneX, entryY], [laneX, stubY], [boxX, stubY]];
        const lines = elbowLabels.get(e);
        return `<g class="kg-edge"><title>${escapeHtml(kgEdgeLabelLines(e, isCascade).join(" · "))}</title>
          ${arrow("M" + pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" L"))}
          ${kgLabelBox(lines, laneX + 12, l.top - rowGap / 2, "start")}
        </g>`;
      })
      .join("");

    const nodesSvg = [...geo.values()]
      .map((g) => {
        const n = g.node;
        const kindCls = n.kind === "agency" ? "agency" : n.kind === "draft" ? "draft" : n.kind === "hub" ? "hub" : "active";
        const textCls = n.kind === "agency" ? "kg-node-text kg-node-text-agency" : "kg-node-text";
        const startY = g.cy - ((g.lines.length - 1) * V.lineH) / 2;
        return `<g class="kg-node kg-node-${kindCls}"><title>${escapeHtml(n.label)}</title>
          <rect x="${boxX}" y="${g.top}" width="${boxW}" height="${g.h}" rx="${n.kind === "agency" ? 18 : 8}" />
          <text class="${textCls}" text-anchor="middle" dominant-baseline="central">${g.lines
            .map((ln, i) => `<tspan x="${cx}" y="${(startY + i * V.lineH).toFixed(1)}">${escapeHtml(ln)}</tspan>`)
            .join("")}</text>
        </g>`;
      })
      .join("");

    return `<figure class="kg-diagram">
      <svg class="kg-svg kg-svg-vertical" viewBox="0 0 ${V.width} ${height}" role="img" aria-label="${escapeHtml(summary)}" preserveAspectRatio="xMidYMin meet">
        <defs>
          <marker id="${uid}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" class="kg-arrow-head" />
          </marker>
        </defs>
        ${directSvg}
        ${elbowSvg}
        ${nodesSvg}
      </svg>
    </figure>`;
  }

  function kgRenderSvg(k, graph, summary, bucket) {
    if (!graph || !graph.nodes.length) return "";
    const uid = `kg${++kgSvgSeq}`;
    if (bucket === "vertical") return kgRenderSvgVertical(k, graph, summary, uid);
    const isCascade = k.insight_type === "CASCADE_IMPACT";
    const { width, height, pos } = kgLayout(graph, isCascade);

    const edgesSvg = graph.edges
      .map((e) => {
        const a = pos.get(e.source);
        const b = pos.get(e.target);
        if (!a || !b) return "";
        let d;
        let lx;
        let ly;
        if (a.col === b.col) {
          const x1 = a.cx + KG_SVG.boxW / 2;
          const x2 = b.cx + KG_SVG.boxW / 2;
          const bulge = Math.max(x1, x2) + 60;
          d = `M${x1},${a.cy} C${bulge},${a.cy} ${bulge},${b.cy} ${x2 + 4},${b.cy}`;
          lx = bulge - 12;
          ly = (a.cy + b.cy) / 2;
        } else {
          const s = kgAnchor(a, b.cx, b.cy);
          const t = kgAnchor(b, a.cx, a.cy);
          d = `M${s.x.toFixed(1)},${s.y.toFixed(1)} L${t.x.toFixed(1)},${t.y.toFixed(1)}`;
          lx = (s.x + t.x) / 2;
          ly = (s.y + t.y) / 2;
        }
        const lines = kgEdgeLabelLines(e, isCascade);
        const lw = Math.max(...lines.map((l) => l.length)) * 7.2 + 14;
        const lh = lines.length * 15 + 6;
        const hl = escapeHtml(lines.join(" · "));
        return `<g class="kg-edge">
          <title>${hl}</title>
          <path d="${d}" class="kg-edge-line" marker-end="url(#${uid}-arrow)" />
          <rect x="${(lx - lw / 2).toFixed(1)}" y="${(ly - lh / 2).toFixed(1)}" width="${lw.toFixed(1)}" height="${lh}" rx="5" class="kg-edge-label-bg" />
          <text class="kg-edge-label" x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" dominant-baseline="central">${lines
            .map(
              (ln, i) =>
                `<tspan x="${lx.toFixed(1)}" y="${(ly + (i - (lines.length - 1) / 2) * 15).toFixed(1)}">${escapeHtml(ln)}</tspan>`
            )
            .join("")}</text>
        </g>`;
      })
      .join("");

    const nodesSvg = [...pos.values()]
      .map((p) => {
        const n = p.node;
        const title = `<title>${escapeHtml(n.label)}</title>`;
        if (n.kind === "agency") {
          const lines = kgWrapLabel(n.label, KG_SVG.agencyChars, KG_SVG.maxLines);
          return `<g class="kg-node kg-node-agency">${title}
            <circle cx="${p.cx}" cy="${p.cy}" r="${KG_SVG.agencyR}" />
            ${kgSvgText(lines, p.cx, p.cy, "kg-node-text kg-node-text-agency")}
          </g>`;
        }
        const kindCls = n.kind === "draft" ? "draft" : n.kind === "hub" ? "hub" : "active";
        const lines = kgWrapLabel(n.label, KG_SVG.lawChars, KG_SVG.maxLines);
        return `<g class="kg-node kg-node-${kindCls}">${title}
          <rect x="${p.cx - KG_SVG.boxW / 2}" y="${p.cy - KG_SVG.boxH / 2}" width="${KG_SVG.boxW}" height="${KG_SVG.boxH}" rx="8" />
          ${kgSvgText(lines, p.cx, p.cy, "kg-node-text")}
        </g>`;
      })
      .join("");

    return `<figure class="kg-diagram">
      <div class="kg-diagram-scroll">
        <svg class="kg-svg kg-svg-horizontal" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(summary)}" preserveAspectRatio="xMidYMid meet">
          <defs>
            <marker id="${uid}-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
              <path d="M0,0 L10,5 L0,10 z" class="kg-arrow-head" />
            </marker>
          </defs>
          ${edgesSvg}
          ${nodesSvg}
        </svg>
      </div>
    </figure>`;
  }

  function kgLawsOf(graph, kinds) {
    return graph ? graph.nodes.filter((n) => kinds.includes(n.kind)).map((n) => n.label) : [];
  }

  function kgCardTitle(k, graph) {
    if (k.insight_type === "CASCADE_IMPACT") {
      const hub = (graph && graph.nodes.find((n) => n.kind === "hub")) || null;
      const hubLabel = hub ? hub.label : (k.involved_laws || [])[1] || "суурь хууль";
      const downstream = graph ? kgLawsOf(graph, ["downstream"]).length : Math.max(0, (k.involved_laws || []).length - 2);
      return `Төсөл “${hubLabel}”-д нөлөөлснөөр ${downstream} хуульд дам нөлөө үзүүлнэ`;
    }
    const n = graph ? kgLawsOf(graph, ["draft", "active"]).length : (k.involved_laws || []).length;
    return `“${k.agency_name || "Байгууллага"}”-д “${k.domain_label || "тодорхой"}” чиглэлийн чиг үүргийг ${n} хууль давхар олгож байна`;
  }

  function kgExplanation(k, graph) {
    if (k.insight_type === "CASCADE_IMPACT") {
      const hub = graph && graph.nodes.find((n) => n.kind === "hub");
      const hubLabel = hub ? hub.label : (k.involved_laws || [])[1] || "суурь хууль";
      const downstream = graph ? kgLawsOf(graph, ["downstream"]) : (k.involved_laws || []).slice(2);
      const draftEdge = graph && hub ? graph.edges.find((e) => e.target === hub.id) : null;
      const verb =
        draftEdge && String(draftEdge.relation).toUpperCase() === "ALTERS_OR_CONTRADICTS"
          ? "зохицуулалтыг өөрчилж эсвэл түүнтэй зөрчилдөж"
          : "заалтыг иш татаж";
      return (
        `Төсөл “${hubLabel}”-ийн ${verb} байна. ` +
        `Энэ хуульд тулгуурласан ${downstream.map((l) => `“${l}”`).join(", ") || "бусад хууль"}-ийн холбогдох заалтыг ` +
        "хамт шалгаж, шаардлагатай бол дагалдах өөрчлөлт оруулах хэрэгтэй."
      );
    }
    const active = graph ? kgLawsOf(graph, ["active"]) : (k.involved_laws || []).slice(1);
    return (
      `Төсөл болон хүчин төгөлдөр ${active.map((l) => `“${l}”`).join(", ") || "хууль"} нь “${k.agency_name || "байгууллага"}”-д ` +
      `“${k.domain_label || ""}” чиглэлийн ижил төстэй чиг үүргийг тус тусдаа олгож байна. ` +
      "Чиг үүргийг зааглахгүй бол аль хуулийн дагуу хэрэгжүүлэх нь тодорхойгүй болж, хариуцлага давхардах эрсдэлтэй."
    );
  }

  function kgParseExcerpts(text) {
    const raw = String(text || "").trim();
    if (!raw) return null;
    const out = [];
    for (const seg of raw.split(/\s+\|\s+/)) {
      const m = seg.match(/^\[([^\]]+)\]:\s*([\s\S]*)$/);
      if (!m) return null;
      let law = m[1].trim();
      let code = "";
      const cm = law.match(/^(.*?)\s+(\d[\w./-]*)$/);
      if (cm) {
        law = cm[1].trim();
        code = cm[2];
      }
      const isDraft = /^төсөл(\s|$)/i.test(law);
      out.push({ law: isDraft ? "Төсөл" : law, code, text: m[2].trim(), isDraft });
    }
    return out.length ? out : null;
  }

  function kgRenderCompare(k) {
    const segs = kgParseExcerpts(k.verbatim_source_text);
    if (!segs) {
      return k.verbatim_source_text
        ? `<div class="verbatim-box"><strong>Эх бичвэр:</strong> «${escapeHtml(k.verbatim_source_text)}»</div>`
        : "";
    }
    const seg = (s) => `
      <div class="kg-excerpt ${s.isDraft ? "kg-excerpt-draft" : "kg-excerpt-active"}">
        <div class="kg-excerpt-head">${escapeHtml(s.law)}${s.code ? ` · ${escapeHtml(s.code)} заалт` : ""}</div>
        <div class="kg-excerpt-text">${escapeHtml(s.text)}</div>
      </div>`;
    const drafts = segs.filter((s) => s.isDraft);
    const others = segs.filter((s) => !s.isDraft);
    const cols = [drafts, others].filter((c) => c.length);
    return `<div class="kg-compare">
      <div class="kg-subhead">Заалтын харьцуулалт</div>
      <div class="kg-compare-grid${cols.length > 1 ? "" : " kg-compare-single"}">
        ${cols.map((c) => `<div class="kg-compare-col">${c.map(seg).join("")}</div>`).join("")}
      </div>
    </div>`;
  }

  function kgTechPath(path) {
    const segs = String(path || "")
      .split(/\s+[|;]\s+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!segs.length) return "";
    const readable = (s) => s.replace(/\b[A-Z][A-Z_]{2,}\b/g, (code) => KG_RELATION_LABELS[code] || code);
    return `<details class="kg-tech">
      <summary>Техникийн дэлгэрэнгүй</summary>
      <ul>${segs.map((s) => `<li>${escapeHtml(readable(s))}</li>`).join("")}</ul>
    </details>`;
  }

  function kgRenderOverview(items) {
    const collisions = items.filter((k) => k.insight_type === "MANDATE_COLLISION").length;
    const cascades = items.filter((k) => k.insight_type === "CASCADE_IMPACT").length;
    const high = items.filter((k) => kgSeverity(k) === "HIGH").length;
    const tile = (value, label, extra) =>
      `<div class="kg-stat${extra || ""}"><span class="kg-stat-value">${value}</span><span class="kg-stat-label">${escapeHtml(label)}</span></div>`;
    return `<section class="kg-overview">
      <div class="kg-stats">
        ${tile(collisions, "Чиг үүргийн давхардал")}
        ${tile(cascades, "Дам нөлөөлөл")}
        ${tile(high, "Өндөр эрсдэлтэй", " kg-stat-high")}
      </div>
      <div class="kg-howto">
        <div class="kg-subhead">Хэрхэн унших вэ?</div>
        <p><strong>Давхардал</strong> гэдэг нь нэг байгууллагад нэг чиглэлийн чиг үүргийг хэд хэдэн хууль давхар олгосныг хэлнэ.
        <strong>Дам нөлөөлөл</strong> гэдэг нь төсөл суурь хуулийг өөрчилснөөр түүнд тулгуурласан бусад хуульд нөлөөлөхийг хэлнэ.</p>
        <ul class="kg-legend">
          <li><span class="kg-swatch kg-swatch-draft"></span>Төсөл</li>
          <li><span class="kg-swatch kg-swatch-active"></span>Хүчин төгөлдөр хууль</li>
          <li><span class="kg-swatch kg-swatch-agency"></span>Байгууллага</li>
          <li><svg class="kg-swatch-arrow" viewBox="0 0 28 10" aria-hidden="true"><line x1="1" y1="5" x2="21" y2="5" /><path d="M20,1 L27,5 L20,9 z" /></svg>Харилцаа</li>
        </ul>
      </div>
    </section>`;
  }

  function kgRenderMatrix(items) {
    const collisions = items.filter((k) => k.insight_type === "MANDATE_COLLISION");
    if (!collisions.length) return "";
    const columns = new Map(); // key -> {label, isDraft}
    const rows = new Map(); // key -> {agency, domain, cells: Map(colKey -> Set(codes)), sev}
    collisions.forEach((k) => {
      const graph = kgGraphFor(k);
      const rowKey = `${kgNormKey(k.agency_name)}|${kgNormKey(k.domain_label)}`;
      if (!rows.has(rowKey)) {
        rows.set(rowKey, { agency: k.agency_name || "", domain: k.domain_label || "", cells: new Map() });
      }
      const row = rows.get(rowKey);
      const assign = (label, isDraft, code) => {
        const ck = kgNormKey(label);
        if (!ck) return;
        if (!columns.has(ck)) columns.set(ck, { label, isDraft });
        if (isDraft) columns.get(ck).isDraft = true;
        if (!row.cells.has(ck)) row.cells.set(ck, new Set());
        if (code) row.cells.get(ck).add(code);
      };
      if (graph) {
        const byId = new Map(graph.nodes.map((n) => [n.id, n]));
        graph.edges.forEach((e) => {
          const src = byId.get(e.source);
          const tgt = byId.get(e.target);
          if (!src || !tgt || tgt.kind !== "agency" || src.kind === "agency") return;
          assign(src.label, src.kind === "draft", e.provision_code);
        });
      } else {
        (k.involved_laws || []).forEach((l, i) => assign(l, i === 0, ""));
      }
    });
    const cols = [...columns.entries()].sort((a, b) => Number(b[1].isDraft) - Number(a[1].isDraft));
    const head = cols
      .map(
        ([, c]) =>
          `<th scope="col" class="${c.isDraft ? "kg-col-draft" : "kg-col-active"}" title="${escapeHtml(c.label)}">
            <span class="kg-col-kind">${c.isDraft ? "Төсөл" : "Хүчин төгөлдөр"}</span>
            <span class="kg-col-title">${escapeHtml(c.label)}</span>
          </th>`
      )
      .join("");
    const body = [...rows.values()]
      .map((r) => {
        const dup = r.cells.size >= 2;
        const cells = cols
          .map(([ck]) => {
            const codes = r.cells.get(ck);
            if (!codes) return `<td class="kg-cell-empty"></td>`;
            const chips = codes.size
              ? [...codes].map((c) => `<span class="kg-code-chip">${escapeHtml(c)}</span>`).join("")
              : `<span class="kg-code-chip">✓</span>`;
            return `<td>${chips}</td>`;
          })
          .join("");
        return `<tr class="${dup ? "kg-row-dup" : ""}">
          <th scope="row"><div class="kg-row-agency">${escapeHtml(r.agency)}</div><div class="kg-row-domain">${escapeHtml(r.domain)}</div></th>
          ${cells}
          <td class="kg-cell-verdict">${dup ? `<span class="kg-dup-tag">Давхардал</span>` : ""}</td>
        </tr>`;
      })
      .join("");
    return `<section class="kg-matrix-card">
      <div class="kg-subhead">Байгууллага × Хууль</div>
      <p class="kg-caption">Аль хууль аль байгууллагад ямар чиг үүрэг олгож байгааг харуулна. Нэг мөрөнд 2+ хууль байвал давхардал.</p>
      <div class="kg-matrix-scroll">
        <table class="kg-matrix">
          <thead><tr><th scope="col" class="kg-matrix-corner">Байгууллага / чиглэл</th>${head}<th scope="col" class="kg-matrix-corner">Дүгнэлт</th></tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </section>`;
  }

  function kgRenderCard(k, bucket) {
    const sev = kgSeverity(k);
    const graph = kgGraphFor(k);
    const title = kgCardTitle(k, graph);
    const urls = Array.isArray(k.source_urls) ? k.source_urls.map(safeUrl).filter(Boolean) : [];
    return `
      <article class="insight-card kg-card sev-${sev}">
        <div class="insight-head">
          <div class="badge-group">
            <span class="badge badge-${sev}">${escapeHtml(KG_SEVERITY_LABELS[sev])}</span>
            <span class="badge badge-type">${escapeHtml(KG_TYPE_LABELS[k.insight_type] || k.insight_type || "")}</span>
          </div>
        </div>
        <h3 class="insight-title kg-card-title">${escapeHtml(title)}</h3>
        ${graph ? kgRenderSvg(k, graph, `Диаграм: ${title}`, bucket) : ""}
        <div class="kg-explain">
          <div class="kg-subhead">Энэ юу гэсэн үг вэ?</div>
          <p>${escapeHtml(kgExplanation(k, graph))}</p>
        </div>
        ${kgRenderCompare(k)}
        <div class="revision-box">
          <div>
            <div style="font-size:0.74rem; text-transform:uppercase; font-weight:700; color:#047857;">Зөвлөмж</div>
            <div class="revision-text">${escapeHtml(k.recommendation)}</div>
          </div>
        </div>
        ${
          urls.length
            ? `<div style="margin-top:8px; display:flex; gap:10px; flex-wrap:wrap;">
                ${urls.map((u, i) => `<a class="source-link" href="${escapeHtml(u)}" target="_blank" rel="noopener noreferrer">🔗 Эх сурвалж ${i + 1}</a>`).join("")}
              </div>`
            : ""
        }
        ${kgTechPath(k.path_description)}
      </article>
    `;
  }

  let kgRenderedBucket = null;

  function renderKgInsights() {
    const container = document.getElementById("kg-container");
    const items = (currentReport && currentReport.kg_insights) || [];
    kgRenderedBucket = null;
    if (!items.length) {
      container.innerHTML = `<div class="empty-state">Чиг үүргийн граф болон олон шатлалт нөлөөллийн зөрчил илрээгүй байна.</div>`;
      return;
    }
    const sorted = items
      .map((k, i) => ({ k, i }))
      .sort((a, b) => KG_SEVERITY_ORDER[kgSeverity(a.k)] - KG_SEVERITY_ORDER[kgSeverity(b.k)] || a.i - b.i)
      .map((x) => x.k);
    const bucket = kgLayoutBucket();
    kgRenderedBucket = bucket;
    container.innerHTML =
      kgRenderOverview(items) + kgRenderMatrix(items) + sorted.map((k) => kgRenderCard(k, bucket)).join("");
  }

  /** Re-render the KG tab only when the diagram layout bucket (vertical/horizontal) actually changes. */
  function kgRerenderIfBucketChanged() {
    if (kgRenderedBucket && kgLayoutBucket() !== kgRenderedBucket) renderKgInsights();
  }

  let kgResizeTimer = null;
  window.addEventListener("resize", () => {
    if (!kgVisible()) return;
    clearTimeout(kgResizeTimer);
    kgResizeTimer = setTimeout(kgRerenderIfBucketChanged, 200);
  });

  function renderZzsProposals() {
    const container = document.getElementById("zzs-container");
    const items = (currentReport && currentReport.zzs_proposals) || [];
    if (!items.length) {
      container.innerHTML = `<div class="empty-state">Зарчмын зөрүүтэй санал (ЗЗС) болон дагалдах хуулийн өөрчлөлтийн санал үүсээгүй байна.</div>`;
      return;
    }

    container.innerHTML = items
      .map((z, idx) => {
        const isDraftZzs = z.proposal_type === "DRAFT_ZZS";
        const typeBadge = isDraftZzs ? "Төсөлд оруулах ЗЗС (DRAFT_ZZS)" : "Дагалдах хуулийн төсөл (COMPANION)";
        const src = safeUrl(z.target_source_url || z.source_url);
        return `
          <article class="insight-card sev-${isDraftZzs ? "HIGH" : "MEDIUM"}">
            <div class="insight-head">
              <div class="badge-group">
                <span class="badge ${isDraftZzs ? "badge-HIGH" : "badge-MEDIUM"}">${escapeHtml(typeBadge)}</span>
                <span style="font-size:0.85rem; font-weight:700;">${escapeHtml(z.target_law_title || "")} • ${escapeHtml(z.target_article_code || "")}</span>
              </div>
              ${src ? `<a class="source-link" href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer">🔗 legalinfo.mn</a>` : ""}
            </div>

            ${
              z.verbatim_active_text || z.draft_conflict_excerpt
                ? `<div class="verbatim-box">
                    ${z.draft_conflict_excerpt ? `<div><strong>Төслийн эх заалт:</strong> ${escapeHtml(z.draft_conflict_excerpt)}</div>` : ""}
                    ${z.verbatim_active_text ? `<div style="margin-top:4px;"><strong>Хүчин төгөлдөр заалт:</strong> ${escapeHtml(z.verbatim_active_text)}</div>` : ""}
                  </div>`
                : ""
            }

            <div class="revision-box">
              <div>
                <div style="font-size:0.74rem; text-transform:uppercase; font-weight:700; color:#047857; margin-bottom:2px;">
                  Томьёолол
                </div>
                <div class="revision-text" id="zzs-wording-${idx}">${escapeHtml(z.amendment_wording || "")}</div>
              </div>
              <button type="button" class="copy-btn" data-copy-zzs="${idx}">📋 Хуулах</button>
            </div>

            <div class="reasoning-box" style="margin-top:10px;">
              <strong>Хууль зүйн үндэслэл:</strong> ${escapeHtml(z.legal_justification || "")}
            </div>
          </article>
        `;
      })
      .join("");

    container.querySelectorAll("[data-copy-zzs]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const el = document.getElementById(`zzs-wording-${btn.dataset.copyZzs}`);
        copyToClipboard(el ? el.textContent : "", btn, "📋 Хуулах");
      });
    });
  }

  function renderOntologyGraphRag() {
    const container = document.getElementById("ontology-container");
    if (!container) return;
    const og = currentReport && currentReport.ontology_graph_rag;
    if (!og || (!Array.isArray(og.draft_entities) && !Array.isArray(og.paths))) {
      container.innerHTML = `<div class="empty-state">Энэхүү тайланд онтологи & Graph RAG өгөгдөл үүсээгүй байна.</div>`;
      return;
    }
    const st = og.stats || {};
    const paths = Array.isArray(og.paths) ? og.paths : [];
    const ents = Array.isArray(og.draft_entities) ? og.draft_entities : [];
    const laws = Array.isArray(og.connected_laws) ? og.connected_laws : [];
    const held = Array.isArray(og.held) ? og.held : [];

    container.innerHTML = `
      <div class="card section-card" style="margin-bottom:14px;">
        <div class="section-head">
          <div>
            <h3>🕸️ Онтологи + Multi-Hop Graph RAG (${escapeHtml(og.engine || "ontology-anything")} ${escapeHtml(og.engine_version || "")})</h3>
            <p class="section-sub">Стратеги: <strong>${escapeHtml(og.strategy || "mn_legal_statutory")}</strong> • Горим: <strong>${escapeHtml(og.schema_mode || "strict")}</strong></p>
          </div>
          <button type="button" class="btn btn-secondary" id="download-mermaid-btn">⬇️ Mermaid (.mmd)</button>
        </div>
        <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px; margin-top:10px;">
          <div class="kpi-card"><div class="kpi-label">Зангилаа</div><div class="kpi-value">${escapeHtml(st.draft_entities ?? ents.length)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Холбоос</div><div class="kpi-value">${escapeHtml(st.draft_relations ?? 0)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Graph RAG зам</div><div class="kpi-value">${escapeHtml(st.graph_paths ?? paths.length)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Граф нэмэлт илэрц</div><div class="kpi-value">${escapeHtml(st.graph_candidates_added ?? 0)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Баталгаажсан</div><div class="kpi-value">${escapeHtml(st.verified_facts ?? 0)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Түр саатуулсан (held)</div><div class="kpi-value">${escapeHtml(st.held_facts ?? held.length)}</div></div>
        </div>
      </div>
      <div class="card section-card" style="margin-bottom:14px;">
        <h3>🔗 Олон шатлалт Graph RAG холбоосын замууд (${paths.length})</h3>
        ${
          paths.length
            ? paths.slice(0, 25).map((p) => `
              <div class="verbatim-box" style="margin-top:8px;">
                <div style="display:flex; justify-content:space-between; gap:8px; flex-wrap:wrap;">
                  <strong>${escapeHtml(p.hop_count || 1)}-hop • ${escapeHtml(p.path_kind || "")} • ${escapeHtml(p.shared_entity || "")}</strong>
                  ${p.matched_source_url ? `<a class="source-link" href="${escapeHtml(safeUrl(p.matched_source_url))}" target="_blank" rel="noopener noreferrer">🔗 ${escapeHtml(p.matched_act_title || "legalinfo.mn")}</a>` : ""}
                </div>
                <div style="margin-top:4px; font-family:monospace; font-size:0.84rem;">${escapeHtml(p.path_text || "")}</div>
                ${p.corpus_quote ? `<div style="margin-top:4px; font-size:0.82rem; color:#475569;">Эх заалт (§${escapeHtml(p.matched_provision_code || "")}): «${escapeHtml(p.corpus_quote)}»</div>` : ""}
              </div>`).join("")
            : `<div class="empty-state">720 хуулийн сантай давхцах онтологийн зам илрээгүй байна.</div>`
        }
      </div>
      <div class="card section-card">
        <h3>📚 Төслөөс ялгасан зангилаа (${ents.length}) &amp; Холбогдсон хуулиуд (${laws.length})</h3>
        <div class="data-table-wrap" style="margin-top:8px;">
          <table class="data-table matrix-table">
            <thead><tr><th>Төрөл</th><th>Зангилаа</th><th>Эх баталгаа</th><th>Заалт</th></tr></thead>
            <tbody>
              ${ents.slice(0, 35).map((e) => `
                <tr>
                  <td><span class="criterion-badge">${escapeHtml(e.entity_type || "")}</span></td>
                  <td><strong>${escapeHtml(e.name || (e.properties && e.properties.name) || "")}</strong></td>
                  <td>${escapeHtml(e.evidence || "")}</td>
                  <td>${escapeHtml((e.provision_codes || []).join(", ") || "—")}</td>
                </tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
    const dlBtn = document.getElementById("download-mermaid-btn");
    if (dlBtn) {
      dlBtn.addEventListener("click", () => {
        const blob = new Blob([og.mermaid || "graph LR"], { type: "text/plain;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "ontology_graph.mmd";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      });
    }
  }

  function renderMethodology() {
    const container = document.getElementById("methodology-container");
    if (!container) return;
    const method = currentReport && currentReport.methodology_analysis;
    if (!method) {
      container.innerHTML = `<div class="empty-state">Энэхүү тайланд v2.1 арга зүйн матриц үүсээгүй байна.</div>`;
      return;
    }

    const matrix5d = Array.isArray(method.matrix_5d) ? method.matrix_5d : [];
    const matrix736 = Array.isArray(method.prohibition_sanction_matrix) ? method.prohibition_sanction_matrix : [];
    const delegatedActs = Array.isArray(method.delegated_acts) ? method.delegated_acts : [];
    const subCheck = method.subordinate_act_check || {};
    const citAudit = method.citation_audit || {};

    const docBanner = subCheck.is_subordinate_act
      ? `<div class="subordinate-banner ${subCheck.zekh_40_compliant ? "is-ok" : "is-warn"}">
           <strong>📜 Захиргааны хэм хэмжээний дэд акт (ЗЕХ 40.2.3, 40.3):</strong>
           ${escapeHtml(subCheck.notes || "")}
           ${
             Array.isArray(subCheck.cited_enabling_clauses) && subCheck.cited_enabling_clauses.length
               ? `<div style="margin-top:4px; font-size:0.82rem;"><strong>Үндэслэсэн заалт:</strong> ${escapeHtml(subCheck.cited_enabling_clauses.join("; "))}</div>`
               : ""
           }
         </div>`
      : "";

    const matrixHtml = `
      <div class="card section-card" style="margin-bottom:14px;">
        <div class="section-head">
          <div>
            <h3>📊 5-Хэмжээст Агуулгын Матриц (ХЗДХС-84 / 3.1.3.б)</h3>
            <p class="section-sub">${escapeHtml(method.methodology_version || "v2.1")} • Нийцлийн оноо: <strong>${escapeHtml(method.matrix_score_pct ?? 0)}%</strong></p>
          </div>
          <span class="badge ${method.matrix_score_pct >= 70 ? "badge-LOW" : method.matrix_score_pct >= 40 ? "badge-MEDIUM" : "badge-HIGH"}">
            ${escapeHtml(method.matrix_score_pct ?? 0)}% бүрэн бүрдэл
          </span>
        </div>
        ${docBanner}
        <div class="data-table-wrap">
          <table class="data-table matrix-table">
            <thead>
              <tr>
                <th>Хэмжээс ба Шалгуур</th>
                <th>Зохицуулалтын зэрэг</th>
                <th>Холбогдох заалт</th>
                <th>Тайлбар</th>
              </tr>
            </thead>
            <tbody>
              ${matrix5d
                .map(
                  (r) => `
                  <tr>
                    <td><strong>${escapeHtml(r.name_mn)}</strong><br /><span class="criterion-badge">${escapeHtml(r.criterion_code)}</span></td>
                    <td><span class="coverage-pill coverage-${escapeHtml(r.status || "missing")}">${escapeHtml(r.coverage_level_mn || "-")}</span></td>
                    <td>${escapeHtml((r.matched_provisions || []).join(", ") || "—")}</td>
                    <td>${escapeHtml(r.notes || "")}</td>
                  </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;

    const tbl736Html = `
      <div class="card section-card" style="margin-bottom:14px;">
        <h3>⚖️ Хориглолт / Үүрэг ↔ Хариуцлагын 1:1 Тулгалт (Шалгуур 7.3.6)</h3>
        ${
          matrix736.length
            ? `<div class="data-table-wrap"><table class="data-table matrix-table">
                <thead><tr><th>Заалт</th><th>Төрөл</th><th>Холбосон хариуцлага</th><th>Төлөв</th><th>Эх бичвэр</th></tr></thead>
                <tbody>
                  ${matrix736
                    .map(
                      (r) => `
                      <tr>
                        <td><strong>${escapeHtml(r.provision_code)}</strong></td>
                        <td>${escapeHtml(r.obligation_type)}</td>
                        <td>${escapeHtml(r.linked_sanction_code || "Байхгүй")}</td>
                        <td><span class="coverage-pill coverage-${r.mapping_status === "explicit_1to1" ? "covered" : r.mapping_status === "general_catchall" ? "partial" : "missing"}">${escapeHtml(r.mapping_status)}</span></td>
                        <td>${escapeHtml(r.clause_excerpt || "")}</td>
                      </tr>`
                    )
                    .join("")}
                </tbody>
              </table></div>`
            : `<p class="section-sub">Төсөлд хориглолт эсвэл тусгай хугацаатай үүрэг бүхий заалт илрээгүй байна.</p>`
        }
      </div>
    `;

    const delegatedHtml = `
      <div class="card section-card">
        <h3>📑 Эрх шилжүүлсэн дэд актын бүртгэл ба Ишлэлийн шалгалт</h3>
        <p class="section-sub">Дотоод ишлэл: ${escapeHtml(citAudit.total_internal_refs ?? 0)} | Алдаатай дотоод ишлэл: ${escapeHtml((citAudit.broken_internal_refs || []).length)} | Хүчингүй гадаад хуулийн ишлэл: ${escapeHtml((citAudit.repealed_external_refs || []).length)}</p>
        ${
          delegatedActs.length
            ? `<div class="data-table-wrap" style="margin-top:10px;"><table class="data-table matrix-table">
                <thead><tr><th>Заалт</th><th>Актын төрөл</th><th>Батлах эрх бүхий этгээд</th><th>Тодорхой эсэх</th><th>Эх бичвэр</th></tr></thead>
                <tbody>
                  ${delegatedActs
                    .map(
                      (d) => `
                      <tr>
                        <td><strong>${escapeHtml(d.provision_code)}</strong></td>
                        <td>${escapeHtml(d.act_kind)}</td>
                        <td>${escapeHtml(d.delegated_authority)}</td>
                        <td><span class="coverage-pill coverage-${d.has_clear_authority ? "covered" : "missing"}">${d.has_clear_authority ? "Тодорхой" : "Тодорхойгүй"}</span></td>
                        <td>${escapeHtml(d.clause_excerpt || "")}</td>
                      </tr>`
                    )
                    .join("")}
                </tbody>
              </table></div>`
            : `<p class="section-sub" style="margin-top:8px;">Журам, дүрэм, аргачлал батлах эрх шилжүүлэлт бүртгэгдээгүй байна.</p>`
        }
      </div>
    `;

    container.innerHTML = matrixHtml + tbl736Html + delegatedHtml;
  }

  // ------------------------------------------------------------------
  // Exports (JSON, MNS 5140-2021 .docx / .pdf, Redline .docx)
  // ------------------------------------------------------------------
  function triggerBlobDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function filenameFromDisposition(resp, fallback) {
    const cd = resp.headers.get("Content-Disposition") || "";
    const match = cd.match(/filename\*?=(?:UTF-8''|")?([^";]+)/i);
    if (match && match[1]) {
      try {
        return decodeURIComponent(match[1].replace(/"/g, "").trim());
      } catch {
        return match[1].replace(/"/g, "").trim();
      }
    }
    return fallback;
  }

  downloadJsonBtn.addEventListener("click", () => {
    if (!currentReport) return;
    const blob = new Blob([JSON.stringify(currentReport, null, 2)], { type: "application/json" });
    triggerBlobDownload(blob, "audit_report.json");
    showToast("audit_report.json татагдлаа");
  });

  async function exportMns5140(format) {
    if (!currentReport) return;
    const endpoint = format === "pdf" ? "/api/v1/exports/mns5140/pdf" : "/api/v1/exports/mns5140/docx";
    const defaultName = format === "pdf" ? "mns5140_audit_report.pdf" : "mns5140_audit_report.docx";
    const orgInput = document.getElementById("export-org-name");
    const regInput = document.getElementById("export-reg-no");
    const payload = Object.assign({}, currentReport);
    if (orgInput && orgInput.value.trim()) {
      payload.org_name = orgInput.value.trim();
    }
    if (regInput && regInput.value.trim()) {
      payload.registration_no = regInput.value.trim();
    }
    try {
      const resp = await apiFetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Экспорт хийхэд алдаа гарлаа"));
      }
      const blob = await resp.blob();
      const fname = filenameFromDisposition(resp, defaultName);
      triggerBlobDownload(blob, fname);
      showToast(`${fname} татагдлаа`);
    } catch (err) {
      showToast(`Алдаа: ${err.message}`);
    }
  }

  exportMnsDocxBtn.addEventListener("click", () => exportMns5140("docx"));
  exportMnsPdfBtn.addEventListener("click", () => exportMns5140("pdf"));

  exportRedlineDocxBtn.addEventListener("click", async () => {
    if (!currentReport) return;
    if (!selectedFile || !selectedFile.name.toLowerCase().endsWith(".docx")) {
      showToast("Redline .docx экспортын хувьд эх .docx файл оруулсан байх шаардлагатай");
      return;
    }
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      form.append("findings_json", JSON.stringify(currentReport.findings || []));

      const resp = await apiFetch("/api/v1/exports/redline/docx", {
        method: "POST",
        body: form
      });
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Redline .docx үүсгэхэд алдаа гарлаа"));
      }
      const blob = await resp.blob();
      const fname = filenameFromDisposition(resp, "redline_draft.docx");
      triggerBlobDownload(blob, fname);
      showToast(`${fname} татагдлаа`);
    } catch (err) {
      showToast(`Алдаа: ${err.message}`);
    }
  });

  // ------------------------------------------------------------------
  // Tab 2: Audit History & v1 vs v2 Comparison
  // ------------------------------------------------------------------
  async function loadHistory() {
    const listEl = document.getElementById("history-list");
    const v1Sel = document.getElementById("compare-v1-select");
    const v2Sel = document.getElementById("compare-v2-select");

    try {
      const resp = await apiFetch("/api/v1/audits/history");
      if (resp.status === 401) {
        listEl.innerHTML = `<div class="empty-state">Шалгалтын түүх харахын тулд системд нэвтэрнэ үү.</div>`;
        return;
      }
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Түүх ачаалж чадсангүй"));
      }
      const data = await resp.json();
      historyItems = Array.isArray(data.history) ? data.history : [];

      if (historyItems.length === 0) {
        listEl.innerHTML = `<div class="empty-state">Хадгалагдсан шалгалтын түүх одоогоор алга байна.</div>`;
        v1Sel.innerHTML = `<option value="">— Хувилбар сонгох —</option>`;
        v2Sel.innerHTML = `<option value="">— Хувилбар сонгох —</option>`;
        return;
      }

      const optionsHtml =
        `<option value="">— Хувилбар сонгох —</option>` +
        historyItems
          .map((item) => {
            const id = item.id || item.job_id || item.audit_id;
            const title = item.draft_title || item.title || "Хуулийн төсөл";
            const ts = formatDateTime(item.created_at || item.updated_at);
            return `<option value="${escapeHtml(id)}">${escapeHtml(title)} (${escapeHtml(ts)})</option>`;
          })
          .join("");

      v1Sel.innerHTML = optionsHtml;
      v2Sel.innerHTML = optionsHtml;
      if (historyItems.length >= 2) {
        v1Sel.value = historyItems[1].id || historyItems[1].job_id || historyItems[1].audit_id || "";
        v2Sel.value = historyItems[0].id || historyItems[0].job_id || historyItems[0].audit_id || "";
      }
      const mcSel = document.getElementById("model-compare-audit-select");
      if (mcSel) {
        mcSel.innerHTML = optionsHtml;
        if (historyItems.length >= 1) {
          mcSel.value = historyItems[0].id || historyItems[0].job_id || historyItems[0].audit_id || "";
        }
      }

      listEl.innerHTML = `
        <div class="data-table-wrap">
          <table class="data-table">
            <thead>
              <tr>
                <th>Хуулийн төслийн нэр</th>
                <th>Төлөв</th>
                <th>Нийт илэрц</th>
                <th>Огноо</th>
                <th>Үйлдэл</th>
              </tr>
            </thead>
            <tbody>
              ${historyItems
                .map((item, idx) => {
                  const id = item.id || item.job_id || item.audit_id;
                  const title = item.draft_title || item.title || "Хуулийн төсөл";
                  const findingsCount =
                    item.total_findings ??
                    (item.summary && item.summary.total_findings) ??
                    (item.summary_json && item.summary_json.total_findings) ??
                    (item.result_json && item.result_json.summary && item.result_json.summary.total_findings) ??
                    "—";
                  return `
                    <tr>
                      <td><strong>${escapeHtml(title)}</strong><br /><span style="font-size:0.75rem; color:var(--text-muted);">${escapeHtml(id)}</span></td>
                      <td><span class="badge badge-type">${escapeHtml(item.status || "completed")}</span></td>
                      <td>${escapeHtml(findingsCount)}</td>
                      <td>${escapeHtml(formatDateTime(item.created_at || item.updated_at))}</td>
                      <td>
                        <div style="display:flex; flex-wrap:wrap; gap:6px; align-items:center;">
                          <button type="button" class="btn btn-secondary" data-open-history="${idx}">📂 Тайлан нээх</button>
                          <button type="button" class="btn btn-secondary btn-danger-outline" data-delete-history="${escapeHtml(id)}">🗑️ Устгах</button>
                        </div>
                      </td>
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      `;

      listEl.querySelectorAll("[data-open-history]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const item = historyItems[Number(btn.dataset.openHistory)];
          if (!item) return;
          if (item.result_json) {
            renderReport(item.result_json);
            document.querySelector('.nav-tab[data-tab="audit"]').click();
            showToast("Түүхийн тайлан ачааллаа");
            return;
          }
          const auditId = item.id || item.job_id || item.audit_id;
          if (!auditId) return;
          btn.disabled = true;
          try {
            const resp = await apiFetch(`/api/v1/audits/${encodeURIComponent(auditId)}`);
            if (resp.status === 401) {
              showToast("Тайлан үзэхийн тулд нэвтэрнэ үү");
              openLoginModal();
              return;
            }
            if (!resp.ok) {
              throw new Error(await extractErrorMessage(resp, "Тайлан ачаалж чадсангүй"));
            }
            const report = await resp.json();
            renderReport(report);
            document.querySelector('.nav-tab[data-tab="audit"]').click();
            showToast("Түүхийн тайлан ачааллаа");
          } catch (err) {
            showToast(`Алдаа: ${err.message}`);
          } finally {
            btn.disabled = false;
          }
        });
      });

      listEl.querySelectorAll("[data-delete-history]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const auditId = btn.dataset.deleteHistory;
          if (!auditId) return;
          btn.disabled = true;
          try {
            const resp = await apiFetch(`/api/v1/audits/${encodeURIComponent(auditId)}`, {
              method: "DELETE"
            });
            if (resp.status === 401) {
              showToast("Устгахын тулд нэвтэрнэ үү");
              openLoginModal();
              return;
            }
            if (!resp.ok) {
              throw new Error(await extractErrorMessage(resp, "Түүх устгаж чадсангүй"));
            }
            showToast("Шалгалтын түүх устгагдлаа");
            await loadHistory();
          } catch (err) {
            showToast(`Алдаа: ${err.message}`);
          } finally {
            btn.disabled = false;
          }
        });
      });
    } catch (err) {
      listEl.innerHTML = `<div class="empty-state">Алдаа: ${escapeHtml(err.message)}</div>`;
    }
  }

  function renderCompareColumn(title, badgeClass, items) {
    const list = Array.isArray(items) ? items : [];
    return `
      <div class="compare-col">
        <h4><span class="badge ${badgeClass}">${escapeHtml(title)} (${list.length})</span></h4>
        ${
          list.length
            ? list
                .map(
                  (it) => `
                <div class="compare-item">
                  <strong>${escapeHtml(it.draft_provision_code || it.provision_code || "—")}</strong> •
                  <span>${escapeHtml(it.matched_act_title || it.title || "")}</span>
                  ${it.matched_provision_code ? ` (${escapeHtml(it.matched_provision_code)})` : ""}
                  <div style="color:var(--text-muted); margin-top:4px;">
                    ${escapeHtml(it.overlap_type || "")} ${it.severity ? `• ${escapeHtml(it.severity)}` : ""}
                  </div>
                </div>`
                )
                .join("")
            : `<div style="font-size:0.82rem; color:var(--text-muted);">Илэрц байхгүй</div>`
        }
      </div>
    `;
  }

  document.getElementById("refresh-history-btn").addEventListener("click", loadHistory);

  const modelCompareBtn = document.getElementById("model-compare-btn");
  if (modelCompareBtn) {
    modelCompareBtn.addEventListener("click", async () => {
      const auditSel = document.getElementById("model-compare-audit-select");
      const out = document.getElementById("model-compare-result");
      const auditId = auditSel ? auditSel.value : "";
      const models = Array.from(document.querySelectorAll(".model-compare-cb:checked")).map((cb) => cb.value);

      if (!auditId) {
        showToast("Харьцуулах төслөө сонгоно уу");
        return;
      }
      if (models.length === 0) {
        showToast("Дор хаяж 1 AI загвар сонгоно уу");
        return;
      }

      modelCompareBtn.disabled = true;
      out.innerHTML = `<div class="empty-state">⏳ ${models.length} загвараар ижил заалтуудыг зэрэгцүүлэн шалгаж байна (1–3 мин)...</div>`;
      try {
        const resp = await apiFetch(`/api/v1/audits/${encodeURIComponent(auditId)}/compare-models`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ models, max_candidates: 30 })
        });
        if (!resp.ok) {
          throw new Error(await extractErrorMessage(resp, "Модель харьцуулалт амжилтгүй боллоо"));
        }
        const data = await resp.json();
        const rows = (data.models || [])
          .map((m) => {
            const bt = m.by_type || {};
            const usage = m.usage || {};
            const tokStr = `${(usage.prompt_tokens || 0).toLocaleString()} / ${(usage.completion_tokens || 0).toLocaleString()}`;
            return `
              <tr>
                <td><strong>${escapeHtml(m.profile || m.model)}</strong><br /><span style="font-size:0.75rem; color:var(--text-muted);">${escapeHtml(m.model)}</span></td>
                <td>${escapeHtml(m.total_findings)} (HIGH: ${escapeHtml(m.high_severity)}, MED: ${escapeHtml(m.medium_severity)})</td>
                <td>Д:${escapeHtml(bt.EXACT_DUPLICATE || 0)} · З:${escapeHtml(bt.NORM_CONTRADICTION || 0)} · Ч:${escapeHtml(bt.MANDATE_OVERLAP || 0)} · Н:${escapeHtml(bt.TERM_CONFLICT || 0)}</td>
                <td>${escapeHtml(m.gaps_detected)}</td>
                <td>${escapeHtml(m.zzs_proposals_count)}</td>
                <td>${escapeHtml(m.warnings_count)}</td>
                <td>${escapeHtml(m.elapsed_s)}s</td>
                <td style="font-size:0.78rem;">${escapeHtml(tokStr)}</td>
              </tr>
            `;
          })
          .join("");
        const cons = data.consensus || {};
        out.innerHTML = `
          <div style="margin-bottom:10px; font-size:0.86rem; color:var(--text-muted);">
            Ижил <strong>${escapeHtml(data.candidate_pairs_count)}</strong> сэжигтэй хос дээр шалгав · Нийт зөвшилцсөн давхардал (Unanimous): <strong>${escapeHtml(cons.unanimous_overlaps || 0)}</strong> · Олонхын зөвшилцөл: <strong>${escapeHtml(cons.majority_overlaps || 0)}</strong>
          </div>
          <div class="data-table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Модель</th>
                  <th>Нийт илэрц</th>
                  <th>Төрлөөр (Д/З/Ч/Н)</th>
                  <th>Цоорхой</th>
                  <th>ЗЗС</th>
                  <th>Анхааруулга</th>
                  <th>Хугацаа</th>
                  <th>Токен (In / Out)</th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        `;
        showToast("Модель харьцуулалт дууслаа");
      } catch (err) {
        out.innerHTML = `<div class="empty-state">Алдаа: ${escapeHtml(err.message)}</div>`;
      } finally {
        modelCompareBtn.disabled = false;
      }
    });
  }

  document.getElementById("compare-btn").addEventListener("click", async () => {
    const v1Id = document.getElementById("compare-v1-select").value;
    const v2Id = document.getElementById("compare-v2-select").value;
    const out = document.getElementById("compare-results");

    if (!v1Id || !v2Id) {
      showToast("Хувилбар 1 болон Хувилбар 2-ыг хоёуланг нь сонгоно уу");
      return;
    }

    try {
      const url = `/api/v1/audits/compare?v1_id=${encodeURIComponent(v1Id)}&v2_id=${encodeURIComponent(v2Id)}`;
      const resp = await apiFetch(url);
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Харьцуулалт амжилтгүй боллоо"));
      }
      const data = await resp.json();

      out.innerHTML = `
        <div class="compare-summary-grid">
          <div class="kpi-card">
            <div class="kpi-label">✅ Шийдвэрлэгдсэн (Resolved)</div>
            <div class="kpi-value" style="color:var(--ok);">${escapeHtml(data.resolved_count ?? (data.resolved || []).length)}</div>
          </div>
          <div class="kpi-card kpi-contra">
            <div class="kpi-label">⏳ Хэвээр үлдсэн (Remaining)</div>
            <div class="kpi-value">${escapeHtml(data.remaining_count ?? (data.remaining || []).length)}</div>
          </div>
          <div class="kpi-card kpi-high">
            <div class="kpi-label">🆕 Шинээр үүссэн (New)</div>
            <div class="kpi-value">${escapeHtml(data.new_count ?? (data.new || []).length)}</div>
          </div>
        </div>
        <div class="compare-cols">
          ${renderCompareColumn("Шийдвэрлэгдсэн", "badge-review-confirmed", data.resolved)}
          ${renderCompareColumn("Хэвээр үлдсэн", "badge-MEDIUM", data.remaining)}
          ${renderCompareColumn("Шинээр үүссэн", "badge-HIGH", data.new)}
        </div>
      `;
    } catch (err) {
      out.innerHTML = `<div class="empty-state">Алдаа: ${escapeHtml(err.message)}</div>`;
    }
  });

  // ------------------------------------------------------------------
  // Tab 3: Admin & Corpus Console
  // ------------------------------------------------------------------
  async function loadLaws() {
    const search = document.getElementById("law-search-input").value.trim();
    const sector = document.getElementById("law-sector-select").value;
    const status = document.getElementById("law-status-select").value;

    const params = new URLSearchParams();
    if (sector) params.set("sector", sector);
    if (status) params.set("status_filter", status);
    if (search) params.set("search", search);
    const qs = params.toString();
    const url = qs ? `/api/v1/laws?${qs}` : "/api/v1/laws";

    try {
      const resp = await apiFetch(url);
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Хуулийн сан ачаалж чадсангүй"));
      }
      const data = await resp.json();
      const acts = Array.isArray(data.acts) ? data.acts : [];
      const activeLaws = status ? acts : acts.filter((a) => !a.is_draft);

      document.getElementById("laws-count-badge").textContent = `${activeLaws.length} хууль`;
      document.getElementById("laws-list").innerHTML = activeLaws.length
        ? activeLaws
            .map((a) => {
              const src = safeUrl(a.source_url);
              return `
                <div class="law-item">
                  <div>
                    <strong>${escapeHtml(a.title)}</strong>
                  </div>
                  <div class="law-item-tags">
                    ${a.sector ? `<span class="badge badge-type">${escapeHtml(a.sector)}</span>` : ""}
                    ${a.status ? `<span class="badge ${a.status === "active" ? "badge-review-confirmed" : "badge-review-pending"}">${escapeHtml(a.status)}</span>` : ""}
                    ${a.act_type ? `<span class="badge badge-LOW">${escapeHtml(a.act_type)}</span>` : ""}
                  </div>
                  <div style="color:var(--text-muted); font-size:0.78rem;">
                    ID: ${escapeHtml(a.law_id || "DOCX")} • ${escapeHtml(a.provision_count ?? 0)} заалт • ${escapeHtml(a.definition_count ?? 0)} нэр томьёо
                    ${a.version ? ` • v${escapeHtml(a.version)}` : ""}
                  </div>
                  ${
                    src
                      ? `<a class="source-link" href="${escapeHtml(src)}" target="_blank" rel="noopener noreferrer">🔗 legalinfo.mn эх сурвалж</a>`
                      : ""
                  }
                </div>
              `;
            })
            .join("")
        : `<div class="empty-state" style="grid-column:1 / -1;">Шүүлтүүрт тохирох хууль олдсонгүй.</div>`;
    } catch (err) {
      document.getElementById("laws-list").innerHTML = `<div class="empty-state" style="grid-column:1 / -1;">Алдаа: ${escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("law-filter-btn").addEventListener("click", loadLaws);
  document.getElementById("law-search-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") loadLaws();
  });

  document.getElementById("ingest-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const urlInput = document.getElementById("ingest-url-input").value.trim();
    const actType = document.getElementById("ingest-act-type-select").value;
    const statusBox = document.getElementById("ingest-status-box");
    const btn = document.getElementById("ingest-submit-btn");

    btn.disabled = true;
    statusBox.style.display = "none";
    statusBox.classList.remove("is-error");

    try {
      const resp = await apiFetch("/api/v1/laws/ingest/url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: urlInput, act_type: actType })
      });
      if (resp.status === 401 || resp.status === 403) {
        throw new Error("Хууль индекслэхийн тулд Админ/Шинжээчийн эрхээр нэвтэрнэ үү");
      }
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Индекслэлт амжилтгүй боллоо"));
      }
      const data = await resp.json();
      statusBox.textContent = `Амжилттай индекслэгдлээ: «${data.title || urlInput}» (${data.provisions_indexed ?? 0} заалт, ${data.definitions_indexed ?? 0} нэр томьёо)`;
      statusBox.style.display = "block";
      showToast("Хууль амжилттай индекслэгдлээ");
      loadSystemStatus();
      loadLaws();
    } catch (err) {
      statusBox.textContent = `Алдаа: ${err.message}`;
      statusBox.classList.add("is-error");
      statusBox.style.display = "block";
    } finally {
      btn.disabled = false;
    }
  });

  async function loadAuditLogs() {
    const container = document.getElementById("audit-logs-container");
    try {
      const resp = await apiFetch("/api/v1/admin/audit-logs");
      if (resp.status === 401 || resp.status === 403) {
        container.innerHTML = `<div class="empty-state">Хяналтын лог харахын тулд Админ эрхээр нэвтэрнэ үү.</div>`;
        return;
      }
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Лог ачаалж чадсангүй"));
      }
      const data = await resp.json();
      const logs = Array.isArray(data.logs) ? data.logs : [];
      if (logs.length === 0) {
        container.innerHTML = `<div class="empty-state">Бүртгэгдсэн үйлдлийн лог байхгүй байна.</div>`;
        return;
      }

      container.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Огноо</th>
              <th>Хэрэглэгч</th>
              <th>Үйлдэл</th>
              <th>Нөөц</th>
              <th>IP</th>
            </tr>
          </thead>
          <tbody>
            ${logs
              .map(
                (lg) => `
              <tr>
                <td>${escapeHtml(formatDateTime(lg.created_at))}</td>
                <td>${escapeHtml(lg.username || "system")}</td>
                <td><span class="badge badge-type">${escapeHtml(lg.action)}</span></td>
                <td>${escapeHtml(lg.resource || "—")}</td>
                <td>${escapeHtml(lg.ip_address || "—")}</td>
              </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `;
    } catch (err) {
      container.innerHTML = `<div class="empty-state">Алдаа: ${escapeHtml(err.message)}</div>`;
    }
  }

  document.getElementById("refresh-logs-btn").addEventListener("click", loadAuditLogs);

  // ------------------------------------------------------------------
  // Admin Users Management (admin only)
  // ------------------------------------------------------------------
  async function loadAdminUsers() {
    const container = document.getElementById("admin-users-container");
    if (!container) return;
    if (!isAdminUser()) {
      container.innerHTML = `<div class="empty-state">Зөвхөн Админ эрхтэй хэрэглэгч хандана.</div>`;
      return;
    }

    try {
      const resp = await apiFetch("/api/v1/admin/users");
      if (resp.status === 401 || resp.status === 403) {
        container.innerHTML = `<div class="empty-state">Хэрэглэгчдийн жагсаалт харахын тулд Админ эрхээр нэвтэрнэ үү.</div>`;
        return;
      }
      if (!resp.ok) {
        throw new Error(await extractErrorMessage(resp, "Хэрэглэгчдийг ачаалж чадсангүй"));
      }
      const data = await resp.json();
      const users = Array.isArray(data) ? data : (Array.isArray(data.users) ? data.users : []);
      if (users.length === 0) {
        container.innerHTML = `<div class="empty-state">Бүртгэлтэй хэрэглэгч олдсонгүй.</div>`;
        return;
      }

      container.innerHTML = `
        <table class="data-table">
          <thead>
            <tr>
              <th>Хэрэглэгч</th>
              <th>И-мэйл</th>
              <th>Эрх (Role)</th>
              <th>Өдрийн квот</th>
              <th>Төлөв</th>
              <th>Үйлдэл</th>
            </tr>
          </thead>
          <tbody>
            ${users
              .map((u) => {
                const uid = u.id || u.user_id || u.username;
                const roleVal = normalizeRole(u.role);
                const isActive = u.is_active !== false;
                return `
                  <tr>
                    <td><strong>${escapeHtml(u.username)}</strong></td>
                    <td>${escapeHtml(u.email || "—")}</td>
                    <td>
                      <select class="select-input" data-user-role="${escapeHtml(uid)}" style="min-width:130px; padding:5px 8px;">
                        <option value="reader" ${roleVal === "reader" ? "selected" : ""}>reader</option>
                        <option value="lawyer" ${roleVal === "lawyer" ? "selected" : ""}>lawyer</option>
                        <option value="admin" ${roleVal === "admin" ? "selected" : ""}>admin</option>
                      </select>
                    </td>
                    <td>${escapeHtml(u.daily_quota ?? 100)}</td>
                    <td>
                      <span class="badge ${isActive ? "badge-review-confirmed" : "badge-review-false_positive"}">
                        ${isActive ? "Идэвхтэй" : "Идэвхгүй"}
                      </span>
                    </td>
                    <td>
                      <div style="display:flex; flex-wrap:wrap; gap:6px;">
                        <button type="button" class="btn btn-secondary" data-toggle-user-active="${escapeHtml(uid)}" data-next-active="${isActive ? "false" : "true"}">
                          ${isActive ? "⏸️ Түр хаах" : "▶️ Идэвхжүүлэх"}
                        </button>
                        <button type="button" class="btn btn-secondary btn-danger-outline" data-delete-user="${escapeHtml(uid)}">
                          🗑️ Устгах
                        </button>
                      </div>
                    </td>
                  </tr>
                `;
              })
              .join("")}
          </tbody>
        </table>
      `;

      container.querySelectorAll("[data-user-role]").forEach((sel) => {
        sel.addEventListener("change", async () => {
          const userId = sel.dataset.userRole;
          const newRole = sel.value;
          try {
            const resp = await apiFetch(`/api/v1/admin/users/${encodeURIComponent(userId)}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ role: newRole })
            });
            if (!resp.ok) {
              throw new Error(await extractErrorMessage(resp, "Эрх шинэчилж чадсангүй"));
            }
            showToast(`Хэрэглэгчийн эрх шинэчлэгдлээ: ${newRole}`);
            await loadAdminUsers();
          } catch (err) {
            showToast(`Алдаа: ${err.message}`);
            await loadAdminUsers();
          }
        });
      });

      container.querySelectorAll("[data-toggle-user-active]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const userId = btn.dataset.toggleUserActive;
          const nextActive = btn.dataset.nextActive === "true";
          btn.disabled = true;
          try {
            const resp = await apiFetch(`/api/v1/admin/users/${encodeURIComponent(userId)}`, {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ is_active: nextActive })
            });
            if (!resp.ok) {
              throw new Error(await extractErrorMessage(resp, "Төлөв өөрчилж чадсангүй"));
            }
            showToast(nextActive ? "Хэрэглэгч идэвхжүүлэгдлээ" : "Хэрэглэгч идэвхгүй болголоо");
            await loadAdminUsers();
          } catch (err) {
            showToast(`Алдаа: ${err.message}`);
          } finally {
            btn.disabled = false;
          }
        });
      });

      container.querySelectorAll("[data-delete-user]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const userId = btn.dataset.deleteUser;
          btn.disabled = true;
          try {
            const resp = await apiFetch(`/api/v1/admin/users/${encodeURIComponent(userId)}`, {
              method: "DELETE"
            });
            if (!resp.ok) {
              throw new Error(await extractErrorMessage(resp, "Хэрэглэгч устгаж чадсангүй"));
            }
            showToast("Хэрэглэгч устгагдлаа / идэвхгүй болголоо");
            await loadAdminUsers();
          } catch (err) {
            showToast(`Алдаа: ${err.message}`);
          } finally {
            btn.disabled = false;
          }
        });
      });
    } catch (err) {
      container.innerHTML = `<div class="empty-state">Алдаа: ${escapeHtml(err.message)}</div>`;
    }
  }

  const refreshUsersBtn = document.getElementById("refresh-users-btn");
  if (refreshUsersBtn) {
    refreshUsersBtn.addEventListener("click", loadAdminUsers);
  }

  const createUserForm = document.getElementById("create-user-form");
  if (createUserForm) {
    createUserForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const username = document.getElementById("new-user-username").value.trim();
      const email = document.getElementById("new-user-email").value.trim();
      const password = document.getElementById("new-user-password").value;
      const role = document.getElementById("new-user-role").value;
      const dailyQuota = Number(document.getElementById("new-user-quota").value || 200);
      const submitBtn = document.getElementById("create-user-btn");

      submitBtn.disabled = true;
      try {
        const resp = await apiFetch("/api/v1/admin/users", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username,
            email: email || null,
            password,
            role,
            daily_quota: dailyQuota
          })
        });
        if (!resp.ok) {
          throw new Error(await extractErrorMessage(resp, "Хэрэглэгч үүсгэж чадсангүй"));
        }
        createUserForm.reset();
        document.getElementById("new-user-quota").value = "200";
        showToast(`Хэрэглэгч «${username}» үүсгэгдлээ`);
        await loadAdminUsers();
      } catch (err) {
        showToast(`Алдаа: ${err.message}`);
      } finally {
        submitBtn.disabled = false;
      }
    });
  }

  // ------------------------------------------------------------------
  // System Status Boot
  // ------------------------------------------------------------------
  async function loadSystemStatus() {
    try {
      const hRes = await apiFetch("/health");
      if (!hRes.ok) throw new Error("Health check failed");
      const h = await hRes.json();
      kgFeatureEnabled = Boolean(h.features && h.features.kg_insights);
      applyKgVisibility();
      document.getElementById("status-pill").innerHTML =
        `<span class="dot"></span> ${escapeHtml(h.backend || "ok")} • ${escapeHtml(h.embedding_model || "")}`;
      document.getElementById("corpus-pill").textContent =
        `Индекс: ${h.active_acts ?? 0} хууль / ${h.active_provisions ?? 0} заалт / ${h.active_definitions ?? 0} нэр томьёо`;
    } catch {
      document.getElementById("status-pill").textContent = "Сервертэй холбогдож чадсангүй";
    }
    loadLaws();
  }

  async function init() {
    updateRunAuditButtonState();
    await restoreSession();
    await loadSystemStatus();
  }

  init();
})();
