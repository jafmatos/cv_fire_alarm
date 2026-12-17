const DEFAULT_PARAMETERS_ORDER = [
  {
    section: "Fonte de Vídeo e Pré-processamento",
    keys: [
      ["VIDEO_STREAM_URL", "http://192.168.1.10:81/stream", "str"],
      ["PREPROCESSING_FRAME_SIZE", 640, "int"],
      ["PROCESSING_MINIMUM_CONFIDENCE", 0.15, "float"],
      ["PROCESSING_MINIMUM_NMS_IOU", 0.2, "float"],
      ["MAX_PROCESSED_FPS", 5, "int"],
    ],
  },
  {
    section: "Ativação e Desativação",
    keys: [
      ["ACTIVATION_URL", "http://192.168.1.11:80/api/activate", "str"],
      ["DEACTIVATION_URL", "http://192.168.1.11:80/api/deactivate", "str"],
    ],
  },
  {
    section: "Detecção Direta de Fogo",
    keys: [
      ["FIRE_MINIMUM_CONFIDENCE", 0.5, "float"],
      ["FIRE_MINIMUM_COVERAGE", 0.00001, "float"],
      ["FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_1", 4, "int"],
      ["FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_1", 0.5, "float"],
      ["FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_2", 16, "int"],
      ["FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_2", 0.25, "float"],
      ["FIRE_DETECT_DEQUE_TIME_SECONDS_LEVEL_3", 64, "int"],
      ["FIRE_DETECT_DEQUE_THRESHOLD_LEVEL_3", 0.125, "float"],
      ["FIRE_UNDETECT_DEQUE_TIME_SECONDS", 16, "int"],
      ["FIRE_UNDETECT_DEQUE_THRESHOLD", 0.125, "float"],
    ],
  },
  {
    section: "Rastreamento e Propagação de Fumaça",
    keys: [
      ["SMOKE_TRACKER_LOST_TRACK_SECONDS", 64, "int"],
      ["SMOKE_TRACKER_ACTIVATION_CONFIDENCE", 0.5, "float"],
      ["SMOKE_TRACKER_MINIMUM_IOS", 0.5, "float"],
      ["SMOKE_TRACKER_MINIMUM_BOX_SIZE_FACTOR", 0.5, "float"],
      ["SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_1", "absolute", "str"],
      ["SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_1", 16, "int"],
      ["SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_1", 0.125, "float"],
      ["SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_2", "absolute", "str"],
      ["SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_2", 64, "int"],
      ["SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_2", 0.0625, "float"],
      ["SMOKE_DETECT_DEQUE_CENTROID_MODE_LEVEL_3", "absolute", "str"],
      ["SMOKE_DETECT_DEQUE_CENTROID_TIME_SECONDS_LEVEL_3", 256, "int"],
      ["SMOKE_DETECT_DEQUE_CENTROID_GROWTH_LEVEL_3", 0.03125, "float"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_1", "relative", "str"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_1", 16, "int"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_1", 1.0, "float"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_2", "relative", "str"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_2", 64, "int"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_2", 0.5, "float"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_MODE_LEVEL_3", "relative", "str"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_TIME_SECONDS_LEVEL_3", 256, "int"],
      ["SMOKE_DETECT_DEQUE_COVERAGE_GROWTH_LEVEL_3", 0.25, "float"],
    ],
  },
  {
    section: "Retentativas e Retenção de Dados",
    keys: [
      ["RETRY_COUNT", -1, "int"],
      ["RETRY_INTERVAL_SECONDS", 5.0, "float"],
      ["LOGS_MAX_AGE_DAYS", 30, "int"],
      ["INCIDENTS_MAX_AGE_DAYS", 365, "nullable_int"],
      ["INCIDENTS_MAX_OCCURRENCES", 32, "int"],
      ["INCIDENTS_FRAME_WIDTH", 640, "int"],
      ["INCIDENTS_FRAME_HEIGHT", 480, "int"],
      ["INCIDENTS_PRE_RECORD_TIME_SECONDS", 16, "int"],
    ],
  },
];

const API_SESSION_STATUS = {
  RUNNING: "Ativa",
  STOPPED: "Pausada",
  RETRYING: "Reiniciando",
  READY: "Pronta",
};

function serializeParametersToEnv(paramsObj = null) {
  const lines = [];
  const seenKeys = new Set();

  for (const group of DEFAULT_PARAMETERS_ORDER) {
    lines.push(`# ${group.section}`);
    for (const [key, defaultVal] of group.keys) {
      seenKeys.add(key);
      let value = defaultVal;
      if (paramsObj && Object.prototype.hasOwnProperty.call(paramsObj, key)) {
        value = paramsObj[key];
      }
      lines.push(
        `${key}=${value === null || value === undefined ? "" : value}`,
      );
    }
    lines.push("");
  }

  if (paramsObj) {
    const extraKeys = Object.keys(paramsObj).filter((k) => !seenKeys.has(k));
    if (extraKeys.length > 0) {
      lines.push("# Outros Parâmetros");
      for (const key of extraKeys) {
        const value = paramsObj[key];
        lines.push(
          `${key}=${value === null || value === undefined ? "" : value}`,
        );
      }
      lines.push("");
    }
  }

  return lines.join("\n").trim();
}

function parseEnvToParameters(envText) {
  const result = {};
  const lines = envText.split(/\r?\n/);

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;

    const eqIndex = line.indexOf("=");
    if (eqIndex === -1) {
      throw new Error(`Formato inválido na linha ${i + 1}: "${line}"`);
    }

    const key = line.slice(0, eqIndex).trim();
    let rawVal = line.slice(eqIndex + 1).trim();

    if (
      (rawVal.startsWith('"') && rawVal.endsWith('"')) ||
      (rawVal.startsWith("'") && rawVal.endsWith("'"))
    ) {
      rawVal = rawVal.slice(1, -1);
    }

    if (
      rawVal === "" ||
      rawVal.toLowerCase() === "none" ||
      rawVal.toLowerCase() === "null"
    ) {
      result[key] = null;
    } else {
      result[key] = rawVal;
    }
  }

  return result;
}

function formatApiError(errPayload, fallbackMsg) {
  if (!errPayload) return fallbackMsg;
  if (typeof errPayload.detail === "string") return errPayload.detail;
  if (Array.isArray(errPayload.detail)) {
    return errPayload.detail
      .map((item) => {
        const path = Array.isArray(item.loc)
          ? item.loc.slice(1).join(".")
          : "campo";
        return `• ${path}: ${item.msg}`;
      })
      .join("\n");
  }
  return fallbackMsg;
}

window.sentinelApp = function () {
  return {
    activeSection: "runtime",
    apiOnline: false,
    loadingGlobal: false,

    sessions: [],
    runtimeMap: {},
    streamTargets: {},
    streamNonces: {},
    switchingStreamIds: {},
    fullscreenSessionId: null,
    fullscreenFallbackId: null,

    // Modal de criação / edição (.env)
    editorOpen: false,
    editorMode: "create",
    editorSessionId: null,
    editorLabel: "",
    editorStartOnBoot: true,
    editorEnvText: "",
    editorError: "",
    editorSaving: false,

    // Incidentes
    selectedIncidentSessionId: "",
    incidentFiles: [],
    selectedIncidentFile: "",
    loadingIncidents: false,

    // Logs
    selectedLogSessionId: "",
    logFiles: [],
    selectedLogFile: "",
    logContent: "",
    logFilter: "",
    loadingLogs: false,

    toasts: [],
    pollTimer: null,

    async init() {
      const syncFullscreen = () => {
        const fsEl =
          document.fullscreenElement ||
          document.webkitFullscreenElement ||
          null;
        this.fullscreenSessionId =
          fsEl && fsEl.dataset && fsEl.dataset.sessionId
            ? fsEl.dataset.sessionId
            : null;
        if (this.fullscreenSessionId) {
          this.fullscreenFallbackId = null;
        }
      };
      document.addEventListener("fullscreenchange", syncFullscreen);
      document.addEventListener("webkitfullscreenchange", syncFullscreen);
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && this.fullscreenFallbackId) {
          this.fullscreenFallbackId = null;
        }
      });

      await this.refreshAll();
      this.pollTimer = setInterval(() => {
        this.checkHealth();
        if (
          this.activeSection === "runtime" ||
          this.activeSection === "sessions"
        ) {
          this.loadRuntime(true);
        }
      }, 5000);
    },

    notify(message, type = "info") {
      const id = Date.now() + Math.random();
      this.toasts.push({ id, message, type });
      setTimeout(() => {
        this.toasts = this.toasts.filter((t) => t.id !== id);
      }, 4200);
    },

    async apiFetch(url, options = {}) {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 15000);

      let response;
      try {
        response = await fetch(url, {
          credentials: "same-origin",
          ...options,
          signal: controller.signal,
        });
      } catch (err) {
        if (err && err.name === "AbortError") {
          throw new Error("Tempo limite da requisição excedido (15s).");
        }
        throw err;
      } finally {
        clearTimeout(timeoutId);
      }

      if (!response.ok) {
        let payload = null;
        try {
          payload = await response.json();
        } catch (_) {
          payload = null;
        }
        const message = formatApiError(payload, `Erro HTTP ${response.status}`);
        throw new Error(message);
      }

      const contentType = response.headers.get("content-type") || "";
      if (contentType.includes("application/json")) {
        return await response.json();
      }
      return await response.text();
    },

    async checkHealth() {
      try {
        const data = await this.apiFetch("/");
        this.apiOnline = data && data.status === "ok";
      } catch (_) {
        this.apiOnline = false;
      }
    },

    async refreshAll() {
      this.loadingGlobal = true;
      try {
        await Promise.all([
          this.checkHealth(),
          this.loadSessions(),
          this.loadRuntime(),
        ]);
      } finally {
        this.loadingGlobal = false;
      }
    },

    async loadSessions() {
      try {
        const data = await this.apiFetch("/monitoring/sessions/");
        this.sessions = Array.isArray(data.sessions) ? data.sessions : [];

        for (const s of this.sessions) {
          if (!this.streamTargets[s.id]) {
            this.streamTargets[s.id] = "fire";
          }
          if (!this.streamNonces[s.id]) {
            this.streamNonces[s.id] = Date.now();
          }
        }

        if (!this.selectedIncidentSessionId && this.sessions.length > 0) {
          this.selectedIncidentSessionId = this.sessions[0].id;
        }
        if (!this.selectedLogSessionId && this.sessions.length > 0) {
          this.selectedLogSessionId = this.sessions[0].id;
        }
      } catch (err) {
        this.notify(`Falha ao carregar sessões: ${err.message}`, "error");
      }
    },

    async loadRuntime(silent = false) {
      try {
        const data = await this.apiFetch("/monitoring/sessions/runtime/");
        const list = Array.isArray(data.sessions) ? data.sessions : [];
        const map = {};
        for (const item of list) {
          map[item.id] = item;
        }
        this.runtimeMap = map;
      } catch (err) {
        if (!silent) {
          this.notify(
            `Falha ao atualizar status das sessões: ${err.message}`,
            "error",
          );
        }
      }
    },

    switchSection(section) {
      if (this.activeSection === "runtime" && section !== "runtime") {
        this.exitFullscreen();
        this.closeAllStreamSockets();
      }
      this.activeSection = section;
      if (section === "runtime" || section === "sessions") {
        this.refreshAll();
      } else if (section === "incidents") {
        if (!this.selectedIncidentSessionId && this.sessions.length > 0) {
          this.selectedIncidentSessionId = this.sessions[0].id;
        }
        if (this.selectedIncidentSessionId) {
          this.loadIncidentFiles();
        }
      } else if (section === "logs") {
        if (!this.selectedLogSessionId && this.sessions.length > 0) {
          this.selectedLogSessionId = this.sessions[0].id;
        }
        if (this.selectedLogSessionId) {
          this.loadLogFiles();
        }
      }
    },

    getSessionStatus(sessionId) {
      const rt = this.runtimeMap[sessionId];
      return rt && rt.status ? rt.status : API_SESSION_STATUS.STOPPED;
    },

    isPaused(sessionId) {
      return this.getSessionStatus(sessionId) === API_SESSION_STATUS.STOPPED;
    },

    canStart(sessionId) {
      return this.isPaused(sessionId);
    },

    canPause(sessionId) {
      return !this.isPaused(sessionId);
    },

    canRestart(sessionId) {
      return !this.isPaused(sessionId);
    },

    canRemove(sessionId) {
      const status = this.getSessionStatus(sessionId);
      return (
        status !== API_SESSION_STATUS.RUNNING &&
        status !== API_SESSION_STATUS.RETRYING
      );
    },

    getSessionMetadata(sessionId) {
      const rt = this.runtimeMap[sessionId];
      return rt && rt.metadata ? rt.metadata : null;
    },

    hasSessionMetadata(sessionId) {
      return (
        this.isSessionStreaming(sessionId) &&
        this.getSessionMetadata(sessionId) !== null
      );
    },

    isFireDetected(sessionId) {
      const meta = this.getSessionMetadata(sessionId);
      return Boolean(meta && meta.is_detected);
    },

    formatResolution(sessionId) {
      const meta = this.getSessionMetadata(sessionId);
      if (!meta || !meta.frame_width || !meta.frame_height) return "-";
      return `${meta.frame_width}×${meta.frame_height}`;
    },

    formatProcessTime(sessionId) {
      const meta = this.getSessionMetadata(sessionId);
      if (!meta || typeof meta.frame_process_time !== "number") return "-";
      return `${(meta.frame_process_time * 1000).toFixed(0)} ms`;
    },

    isSessionStreaming(sessionId) {
      return this.getSessionStatus(sessionId) === API_SESSION_STATUS.RUNNING;
    },

    streamPlaceholderText(sessionId) {
      const status = this.getSessionStatus(sessionId);
      if (status === API_SESSION_STATUS.RETRYING) {
        return "Reconectando à câmera...";
      }
      if (status === API_SESSION_STATUS.READY) {
        return "Preparando visualização...";
      }
      return "Monitoramento pausado. Inicie a sessão para visualizar a câmera.";
    },

    statusBadgeClass(sessionId) {
      const status = this.getSessionStatus(sessionId);
      if (status === API_SESSION_STATUS.RUNNING)
        return "status-pill status-running";
      if (status === API_SESSION_STATUS.RETRYING)
        return "status-pill status-retrying";
      if (status === API_SESSION_STATUS.READY)
        return "status-pill status-ready";
      return "status-pill status-paused";
    },

    activeCount() {
      return this.sessions.filter(
        (s) => this.getSessionStatus(s.id) === API_SESSION_STATUS.RUNNING,
      ).length;
    },

    retryingCount() {
      return this.sessions.filter(
        (s) => this.getSessionStatus(s.id) === API_SESSION_STATUS.RETRYING,
      ).length;
    },

    closeStreamSocket(sessionId) {
      const img = document.getElementById(`stream-img-${sessionId}`);
      if (img) {
        img.removeAttribute("src");
        img.src = "";
      }
    },

    closeAllStreamSockets() {
      for (const s of this.sessions) {
        this.closeStreamSocket(s.id);
      }
    },

    setStreamTarget(sessionId, target) {
      if ((this.streamTargets[sessionId] || "fire") === target) return;
      this.closeStreamSocket(sessionId);
      this.switchingStreamIds[sessionId] = true;
      this.streamTargets[sessionId] = target;
      this.streamNonces[sessionId] = Date.now();
      setTimeout(() => {
        this.switchingStreamIds[sessionId] = false;
      }, 40);
    },

    getStreamUrl(sessionId) {
      const target = this.streamTargets[sessionId] || "fire";
      const nonce = this.streamNonces[sessionId] || 1;
      return `/monitoring/sessions/runtime/stream/${sessionId}/${target}?t=${nonce}`;
    },

    isFullscreen(sessionId) {
      return (
        this.fullscreenSessionId === sessionId ||
        this.fullscreenFallbackId === sessionId
      );
    },

    isFullscreenFallback(sessionId) {
      return this.fullscreenFallbackId === sessionId;
    },

    async exitFullscreen() {
      this.fullscreenFallbackId = null;
      const fsEl =
        document.fullscreenElement || document.webkitFullscreenElement;
      if (fsEl) {
        try {
          if (document.exitFullscreen) {
            await document.exitFullscreen();
          } else if (document.webkitExitFullscreen) {
            document.webkitExitFullscreen();
          }
        } catch (_) {
          // Ignora falha ao sair de tela cheia
        }
      }
      this.fullscreenSessionId = null;
    },

    async toggleFullscreen(sessionId) {
      if (this.isFullscreen(sessionId)) {
        await this.exitFullscreen();
        return;
      }

      if (this.fullscreenFallbackId) {
        this.fullscreenFallbackId = null;
      }

      const viewport = document.getElementById(`camera-viewport-${sessionId}`);
      if (!viewport) return;

      try {
        if (viewport.requestFullscreen) {
          await viewport.requestFullscreen();
        } else if (viewport.webkitRequestFullscreen) {
          viewport.webkitRequestFullscreen();
        } else {
          this.fullscreenFallbackId = sessionId;
        }
      } catch (_) {
        this.fullscreenFallbackId = sessionId;
      }
    },

    async runtimeAction(sessionId, action) {
      if (action === "pause" || action === "restart") {
        this.closeStreamSocket(sessionId);
        this.switchingStreamIds[sessionId] = true;
      }
      try {
        const res = await this.apiFetch(
          `/monitoring/sessions/runtime/${action}/${sessionId}`,
          {
            method: "PATCH",
          },
        );
        if (res && res.session) {
          this.runtimeMap = { ...this.runtimeMap, [sessionId]: res.session };
        } else {
          await this.loadRuntime();
        }
        this.streamNonces[sessionId] = Date.now();
        const labels = {
          start: "Sessão iniciada",
          pause: "Sessão pausada",
          restart: "Sessão reiniciada",
        };
        this.notify(labels[action] || "Ação concluída", "success");
      } catch (err) {
        this.notify(err.message, "error");
      } finally {
        this.switchingStreamIds[sessionId] = false;
      }
    },

    // CRUD Modal (.env)
    openCreateModal() {
      this.editorMode = "create";
      this.editorSessionId = null;
      this.editorLabel = "";
      this.editorStartOnBoot = true;
      this.editorEnvText = serializeParametersToEnv(null);
      this.editorError = "";
      this.editorOpen = true;
    },

    openEditModal(session) {
      this.editorMode = "edit";
      this.editorSessionId = session.id;
      this.editorLabel = session.label || "";
      this.editorStartOnBoot =
        session.start_on_boot !== undefined
          ? Boolean(session.start_on_boot)
          : true;
      this.editorEnvText = serializeParametersToEnv(session.parameters || {});
      this.editorError = "";
      this.editorOpen = true;
    },

    resetEditorDefaults() {
      this.editorEnvText = serializeParametersToEnv(null);
      this.editorError = "";
    },

    async saveSession(restartIfRunning = false) {
      this.editorError = "";
      const label = this.editorLabel.trim();

      let parameters;
      try {
        parameters = parseEnvToParameters(this.editorEnvText);
      } catch (parseErr) {
        this.editorError = parseErr.message;
        return;
      }

      this.editorSaving = true;
      try {
        const payload = JSON.stringify({
          label,
          start_on_boot: Boolean(this.editorStartOnBoot),
          parameters,
        });
        if (this.editorMode === "create") {
          await this.apiFetch("/monitoring/sessions/create", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: payload,
          });
          this.notify("Sessão cadastrada com sucesso.", "success");
        } else {
          await this.apiFetch(
            `/monitoring/sessions/update/${this.editorSessionId}`,
            {
              method: "PATCH",
              headers: { "Content-Type": "application/json" },
              body: payload,
            },
          );

          if (restartIfRunning && this.canRestart(this.editorSessionId)) {
            const res = await this.apiFetch(
              `/monitoring/sessions/runtime/restart/${this.editorSessionId}`,
              { method: "PATCH" },
            );
            if (res && res.session) {
              this.runtimeMap = {
                ...this.runtimeMap,
                [this.editorSessionId]: res.session,
              };
            }
            this.streamNonces[this.editorSessionId] = Date.now();
            this.notify("Alterações salvas e aplicadas.", "success");
          } else {
            this.notify("Alterações salvas.", "success");
          }
        }

        this.editorOpen = false;
        await this.refreshAll();
      } catch (err) {
        this.editorError = err.message;
      } finally {
        this.editorSaving = false;
      }
    },

    async deleteSession(session) {
      const confirmed = window.confirm(
        `Remover permanentemente a sessão "${session.label || session.id}"?`,
      );
      if (!confirmed) return;

      try {
        await this.apiFetch(`/monitoring/sessions/remove/${session.id}`, {
          method: "DELETE",
        });
        this.notify("Sessão removida.", "success");

        if (this.selectedIncidentSessionId === session.id) {
          this.selectedIncidentSessionId = "";
          this.incidentFiles = [];
          this.selectedIncidentFile = "";
        }
        if (this.selectedLogSessionId === session.id) {
          this.selectedLogSessionId = "";
          this.logFiles = [];
          this.selectedLogFile = "";
          this.logContent = "";
        }

        await this.refreshAll();
      } catch (err) {
        this.notify(err.message, "error");
      }
    },

    // Incidentes
    async loadIncidentFiles() {
      if (!this.selectedIncidentSessionId) {
        this.incidentFiles = [];
        this.selectedIncidentFile = "";
        return;
      }

      this.loadingIncidents = true;
      try {
        const data = await this.apiFetch(
          `/monitoring/sessions/incidents/${this.selectedIncidentSessionId}`,
        );
        this.incidentFiles = Array.isArray(data.filenames)
          ? data.filenames
          : [];
        if (
          this.incidentFiles.length > 0 &&
          !this.incidentFiles.includes(this.selectedIncidentFile)
        ) {
          this.selectedIncidentFile = this.incidentFiles[0];
        } else if (this.incidentFiles.length === 0) {
          this.selectedIncidentFile = "";
        }
      } catch (err) {
        this.incidentFiles = [];
        this.selectedIncidentFile = "";
        this.notify(`Erro ao listar incidentes: ${err.message}`, "error");
      } finally {
        this.loadingIncidents = false;
      }
    },

    getIncidentVideoUrl() {
      if (!this.selectedIncidentSessionId || !this.selectedIncidentFile)
        return "";
      return `/monitoring/sessions/incidents/${this.selectedIncidentSessionId}/${encodeURIComponent(
        this.selectedIncidentFile,
      )}`;
    },

    openSessionIncidents(sessionId) {
      this.selectedIncidentSessionId = sessionId;
      this.selectedIncidentFile = "";
      this.switchSection("incidents");
    },

    // Logs
    async loadLogFiles() {
      if (!this.selectedLogSessionId) {
        this.logFiles = [];
        this.selectedLogFile = "";
        this.logContent = "";
        return;
      }

      this.loadingLogs = true;
      try {
        const data = await this.apiFetch(
          `/monitoring/sessions/logs/${this.selectedLogSessionId}`,
        );
        this.logFiles = Array.isArray(data.filenames) ? data.filenames : [];
        if (this.logFiles.length > 0) {
          const target = this.logFiles.includes(this.selectedLogFile)
            ? this.selectedLogFile
            : this.logFiles[0];
          await this.selectLogFile(target);
        } else {
          this.selectedLogFile = "";
          this.logContent = "";
        }
      } catch (err) {
        this.logFiles = [];
        this.selectedLogFile = "";
        this.logContent = "";
        this.notify(`Erro ao listar logs: ${err.message}`, "error");
      } finally {
        this.loadingLogs = false;
      }
    },

    async selectLogFile(filename) {
      this.selectedLogFile = filename;
      if (!this.selectedLogSessionId || !filename) {
        this.logContent = "";
        return;
      }

      this.loadingLogs = true;
      try {
        const text = await this.apiFetch(
          `/monitoring/sessions/logs/${this.selectedLogSessionId}/${encodeURIComponent(filename)}`,
        );
        this.logContent =
          typeof text === "string" ? text : JSON.stringify(text, null, 2);
      } catch (err) {
        this.logContent = "";
        this.notify(`Erro ao abrir log: ${err.message}`, "error");
      } finally {
        this.loadingLogs = false;
      }
    },

    filteredLogLines() {
      if (!this.logContent) return [];
      const lines = this.logContent.split(/\r?\n/);
      const term = this.logFilter.trim().toLowerCase();
      if (!term) return lines;
      return lines.filter((l) => l.toLowerCase().includes(term));
    },

    logLineClass(line) {
      if (
        line.includes("[ERROR]") ||
        line.includes("Traceback") ||
        line.includes("Error")
      ) {
        return "log-line-error";
      }
      if (line.includes("[WARN")) {
        return "log-line-warn";
      }
      return "";
    },

    getLogDownloadUrl() {
      if (!this.selectedLogSessionId || !this.selectedLogFile) return "#";
      return `/monitoring/sessions/logs/${this.selectedLogSessionId}/${encodeURIComponent(
        this.selectedLogFile,
      )}`;
    },

    openSessionLogs(sessionId) {
      this.selectedLogSessionId = sessionId;
      this.selectedLogFile = "";
      this.switchSection("logs");
    },

    sectionTitle() {
      const map = {
        runtime: "Monitoramento ao Vivo",
        sessions: "Sessões de Monitoramento",
        incidents: "Gravações de Incidentes",
        logs: "Registros de Eventos",
      };
      return map[this.activeSection] || "Sentinela";
    },

    sectionSubtitle() {
      const map = {
        runtime:
          "Visualização em tempo real e controle das câmeras monitoradas.",
        sessions:
          "Cadastro, configuração de parâmetros e gerenciamento das câmeras.",
        incidents:
          "Histórico e reprodução dos vídeos de ocorrências registradas.",
        logs: "Consulta e busca nos registros de atividade por sessão.",
      };
      return map[this.activeSection] || "";
    },
  };
};
