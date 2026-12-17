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

  document.querySelectorAll(".subtab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      document.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const panel = document.getElementById(`subtab-${target}`);
      if (panel) panel.classList.add("active");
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

    renderFindings();
    renderGaps();
    renderKgInsights();
    renderZzsProposals();
    renderMethodology();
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

  function renderKgInsights() {
    const container = document.getElementById("kg-container");
    const items = (currentReport && currentReport.kg_insights) || [];
    if (!items.length) {
      container.innerHTML = `<div class="empty-state">Чиг үүргийн граф болон олон шатлалт нөлөөллийн зөрчил илрээгүй байна.</div>`;
      return;
    }

    container.innerHTML = items
      .map((k) => {
        const typeText =
          k.insight_type === "MANDATE_COLLISION"
            ? "Чиг үүргийн мөргөлдөөн (MANDATE_COLLISION)"
            : "Олон шатлалт нөлөөлөл (CASCADE_IMPACT)";
        const laws = Array.isArray(k.involved_laws) ? k.involved_laws : [];
        const urls = Array.isArray(k.source_urls) ? k.source_urls.map(safeUrl).filter(Boolean) : [];
        return `
          <article class="insight-card sev-${escapeHtml(k.severity || "MEDIUM")}">
            <div class="insight-head">
              <div class="badge-group">
                <span class="badge badge-${escapeHtml(k.severity || "MEDIUM")}">${escapeHtml(k.severity || "MEDIUM")}</span>
                <span class="badge badge-type">${escapeHtml(typeText)}</span>
              </div>
              <span style="font-size:0.82rem; font-weight:600; color:var(--text-muted);">
                🏛️ ${escapeHtml(k.agency_name || "Эрх бүхий байгууллага")} • ${escapeHtml(k.domain_label || "")}
              </span>
            </div>
            <div class="law-chips">
              ${laws.map((l) => `<span class="law-chip">📜 ${escapeHtml(l)}</span>`).join("")}
            </div>
            <div class="verbatim-box">
              <strong>Чиг үүргийн зам / нөлөөлөл:</strong> ${escapeHtml(k.path_description)}
              ${k.verbatim_source_text ? `<br /><strong>Эх бичвэр:</strong> «${escapeHtml(k.verbatim_source_text)}»` : ""}
            </div>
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
          </article>
        `;
      })
      .join("");
  }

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
