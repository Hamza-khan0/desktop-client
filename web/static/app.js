const CONTROL_SCHEMA = {
  camera: {
    device_index: { label: "Camera index", type: "number", min: 0, max: 10, step: 1 },
    width: { label: "Capture width", type: "number", min: 160, max: 3840, step: 1 },
    height: { label: "Capture height", type: "number", min: 120, max: 2160, step: 1 },
    target_fps: { label: "Target FPS", type: "range", min: 5, max: 60, step: 1 },
    mirror: { label: "Mirror camera", type: "boolean" },
  },
  mediapipe: {
    model_path: { label: "Model asset", type: "text", readonly: true },
    num_hands: { label: "Maximum hands", type: "range", min: 1, max: 4, step: 1 },
    min_hand_detection_confidence: { label: "Detection confidence", type: "range", min: 0, max: 1, step: 0.01 },
    min_hand_presence_confidence: { label: "Presence confidence", type: "range", min: 0, max: 1, step: 0.01 },
    min_tracking_confidence: { label: "Tracking confidence", type: "range", min: 0, max: 1, step: 0.01 },
  },
  filter: {
    min_cutoff: { label: "One Euro min cutoff", type: "range", min: 0.1, max: 5, step: 0.05 },
    beta: { label: "One Euro speed beta", type: "range", min: 0, max: 0.2, step: 0.005 },
    derivative_cutoff: { label: "Derivative cutoff", type: "range", min: 0.1, max: 5, step: 0.05 },
  },
  cursor: {
    anchor: { label: "Cursor anchor", type: "select", options: ["palm", "index"] },
    roi_left: { label: "ROI left", type: "range", min: 0, max: 0.49, step: 0.01 },
    roi_top: { label: "ROI top", type: "range", min: 0, max: 0.49, step: 0.01 },
    roi_right: { label: "ROI right", type: "range", min: 0.51, max: 1, step: 0.01 },
    roi_bottom: { label: "ROI bottom", type: "range", min: 0.51, max: 1, step: 0.01 },
    dead_zone: { label: "Cursor dead zone", type: "range", min: 0, max: 0.04, step: 0.001 },
  },
  face: {
    detector_model_path: { label: "YuNet model", type: "text", readonly: true },
    recognizer_model_path: { label: "SFace model", type: "text", readonly: true },
    profile_database_path: { label: "Profile database", type: "text", readonly: true },
    detection_input_width: { label: "Detection width", type: "range", min: 160, max: 640, step: 32 },
    detection_interval_frames: { label: "Detection frame interval", type: "range", min: 1, max: 10, step: 1 },
    detection_score_threshold: { label: "Face detection threshold", type: "range", min: 0.5, max: 0.98, step: 0.01 },
    nms_threshold: { label: "Face NMS threshold", type: "range", min: 0.1, max: 0.8, step: 0.01 },
    top_k: { label: "Detector top K", type: "range", min: 10, max: 500, step: 10 },
    cosine_match_threshold: { label: "Identity match threshold", type: "range", min: 0.2, max: 0.8, step: 0.01 },
    identity_confirmation_frames: { label: "Identity confirmations", type: "range", min: 1, max: 6, step: 1 },
    identity_loss_grace_ms: { label: "Identity loss grace (ms)", type: "range", min: 0, max: 4000, step: 100 },
    identity_switch_margin: { label: "Identity switch margin", type: "range", min: 0, max: 0.2, step: 0.01 },
    enrollment_samples: { label: "Enrollment samples", type: "range", min: 1, max: 20, step: 1 },
    enrollment_sample_interval_ms: { label: "Sample interval (ms)", type: "range", min: 50, max: 500, step: 10 },
    minimum_face_size: { label: "Minimum face size", type: "range", min: 32, max: 240, step: 8 },
    blur_threshold: { label: "Enrollment sharpness", type: "range", min: 5, max: 200, step: 5 },
  },
  gesture: {
    pinch_start_threshold: { label: "Pinch start threshold", type: "range", min: 0.1, max: 0.7, step: 0.01 },
    pinch_release_threshold: { label: "Pinch release threshold", type: "range", min: 0.15, max: 0.9, step: 0.01 },
    pinch_smoothing_window: { label: "Pinch median samples", type: "range", min: 1, max: 7, step: 2 },
    grab_confirmation_ms: { label: "Grab confirmation (ms)", type: "range", min: 0, max: 800, step: 10 },
    release_confirmation_ms: { label: "Release confirmation (ms)", type: "range", min: 0, max: 800, step: 10 },
    cooldown_ms: { label: "Action cooldown (ms)", type: "range", min: 0, max: 1500, step: 10 },
    lost_hand_grace_ms: { label: "Lost-hand grace (ms)", type: "range", min: 0, max: 3000, step: 50 },
    open_palm_min_fingers: { label: "Open-palm fingers", type: "range", min: 1, max: 5, step: 1 },
    finger_straight_angle_deg: { label: "Straight-finger angle", type: "range", min: 120, max: 175, step: 1 },
  },
  render: {
    jpeg_quality: { label: "Stream JPEG quality", type: "range", min: 30, max: 100, step: 1 },
    draw_landmarks: { label: "Draw landmarks", type: "boolean" },
    draw_cursor: { label: "Draw fingertip cursor", type: "boolean" },
    draw_metrics: { label: "Draw camera metrics", type: "boolean" },
  },
};

let config = null;
let activeSection = "gesture";
let saveTimer = null;
let lastEventKey = null;
let lastEnrollmentState = "idle";
let lastHoldingEvent = null;
let enrollmentActive = false;
let enrollmentFeedbackUntil = 0;
let holdingFeedbackUntil = 0;
const eventEntries = [];

const $ = (selector) => document.querySelector(selector);

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || `Request failed (${response.status})`);
  return payload;
}

function formatValue(value, schema) {
  if (schema.step && schema.step < 1) {
    const decimals = String(schema.step).split(".")[1]?.length || 0;
    return Number(value).toFixed(decimals);
  }
  return String(value);
}

function renderTabs() {
  const tabs = $("#control-tabs");
  tabs.replaceChildren();
  Object.keys(CONTROL_SCHEMA).forEach((section) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = section;
    button.className = section === activeSection ? "active" : "";
    button.addEventListener("click", () => {
      activeSection = section;
      renderTabs();
      renderControls();
    });
    tabs.append(button);
  });
}

function renderControls() {
  const panel = $("#control-panel");
  panel.replaceChildren();
  const values = config[activeSection];
  Object.entries(CONTROL_SCHEMA[activeSection]).forEach(([key, schema]) => {
    const wrapper = document.createElement("div");
    wrapper.className = `control${schema.type === "boolean" ? " toggle-control" : ""}`;
    const id = `control-${activeSection}-${key}`;

    if (schema.type === "boolean") {
      const label = document.createElement("label");
      label.htmlFor = id;
      label.textContent = schema.label;
      const switchLabel = document.createElement("label");
      switchLabel.className = "switch";
      const input = document.createElement("input");
      input.id = id;
      input.type = "checkbox";
      input.checked = Boolean(values[key]);
      input.addEventListener("change", () => queueSave(activeSection, key, input.checked));
      const visual = document.createElement("span");
      switchLabel.append(input, visual);
      wrapper.append(label, switchLabel);
    } else {
      const label = document.createElement("label");
      label.htmlFor = id;
      const name = document.createElement("span");
      name.textContent = schema.label;
      const output = document.createElement("output");
      output.htmlFor = id;
      output.textContent = formatValue(values[key], schema);
      label.append(name, output);

      let input;
      if (schema.type === "select") {
        input = document.createElement("select");
        schema.options.forEach((optionValue) => {
          const option = document.createElement("option");
          option.value = optionValue;
          option.textContent = optionValue;
          input.append(option);
        });
        input.value = values[key];
      } else {
        input = document.createElement("input");
        input.type = schema.type;
        if (schema.min !== undefined) input.min = schema.min;
        if (schema.max !== undefined) input.max = schema.max;
        if (schema.step !== undefined) input.step = schema.step;
        input.value = values[key];
        if (schema.readonly) input.readOnly = true;
      }
      input.id = id;
      if (!schema.readonly) {
        input.addEventListener("input", () => {
          const value = schema.type === "select" ? input.value : Number(input.value);
          output.textContent = formatValue(value, schema);
          queueSave(activeSection, key, value);
        });
      }
      wrapper.append(label, input);
    }
    panel.append(wrapper);
  });
}

function queueSave(section, key, value) {
  config[section][key] = value;
  const saveStatus = $("#save-status");
  saveStatus.className = "saving";
  saveStatus.textContent = "Applying changes";
  clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    try {
      const result = await api("/api/config", {
        method: "PATCH",
        body: JSON.stringify({ [section]: { [key]: value } }),
      });
      config = result.config;
      saveStatus.className = "saved";
      saveStatus.textContent = result.restarted ? "Pipeline restarted" : "Changes applied";
      updateThresholdMarkers();
      setTimeout(() => {
        saveStatus.className = "";
        saveStatus.textContent = "Changes apply automatically";
      }, 1800);
    } catch (error) {
      saveStatus.className = "error";
      saveStatus.textContent = error.message;
      config = await api("/api/config");
      renderControls();
    }
  }, 350);
}

function updateThresholdMarkers() {
  if (!config) return;
  const meterMax = 1.0;
  $("#pinch-start-marker").style.left = `${config.gesture.pinch_start_threshold / meterMax * 100}%`;
  $("#pinch-release-marker").style.left = `${config.gesture.pinch_release_threshold / meterMax * 100}%`;
}

function updateTelemetry(data) {
  const running = data.status === "running";
  $("#status-dot").className = `status-dot ${running ? "running" : data.status === "error" ? "error" : ""}`;
  $("#status-label").textContent = data.status === "error" ? "Pipeline error" : running ? "Camera live" : "Starting camera";
  $("#fps-label").textContent = `${Number(data.fps || 0).toFixed(1)} FPS`;
  const errorBox = $("#camera-error");
  errorBox.hidden = !data.error;
  errorBox.textContent = data.error || "";

  if (!data.gesture) return;
  const hand = data.primary_hand;
  const gesture = data.gesture;
  $("#gesture-state").textContent = gesture.state.replaceAll("_", " ");
  $("#hands-value").textContent = data.hands_detected ?? 0;
  $("#handedness-value").textContent = hand?.handedness || "--";
  $("#confidence-value").textContent = hand ? `${Math.round(hand.handedness_score * 100)}%` : "--";
  $("#fingers-value").textContent = hand ? `${hand.extended_finger_count} / 5` : "--";
  $("#orientation-value").textContent = hand?.palm_orientation || "--";
  $("#holding-value").textContent = gesture.held ? "Yes" : "No";
  $("#anchor-value").textContent = hand ? hand.raw_anchor.map((v) => v.toFixed(3)).join(", ") : "--";
  $("#cursor-value").textContent = hand ? hand.cursor.map((v) => v.toFixed(3)).join(", ") : "--";

  const pinch = hand?.pinch_distance;
  $("#pinch-value").textContent = pinch === undefined ? "--" : pinch.toFixed(3);
  $("#pinch-fill").style.width = `${Math.min(Number(pinch || 0), 1) * 100}%`;

  if (gesture.event) {
    const eventKey = `${data.timestamp_ms}:${gesture.event}`;
    if (eventKey !== lastEventKey) {
      lastEventKey = eventKey;
      eventEntries.unshift({ name: gesture.event, time: new Date().toLocaleTimeString() });
      eventEntries.splice(8);
      renderEvents();
    }
  }
  updateCalibration(data.calibration);
  updateIdentity(data.face || {}, data.holding || {});
}

function updateIdentity(face, holding) {
  const identity = face.identity || {};
  const enrollment = face.enrollment || {};
  const recognized = Boolean(identity.profile_id);
  const displayName = identity.display_name || (identity.status === "confirming" ? "Confirming identity" : "Unknown person");
  $("#identity-name").textContent = displayName;
  $("#identity-state").textContent = face.status === "error" ? "Face pipeline error" : identity.status || face.status || "loading";
  $("#identity-score").textContent = recognized || identity.status === "confirming" ? Number(identity.similarity || 0).toFixed(2) : "--";
  $("#identity-avatar").textContent = recognized ? displayName.charAt(0).toUpperCase() : "?";
  $("#identity-avatar").classList.toggle("recognized", recognized);
  $("#faces-value").textContent = `${face.faces_detected || 0} face${face.faces_detected === 1 ? "" : "s"}`;
  $("#face-latency").textContent = `${Number(face.inference_ms || 0).toFixed(1)} ms`;
  $("#identity-message").textContent = face.error || `${face.profiles_loaded || 0} profiles loaded`;

  $("#enrollment-count").textContent = `${enrollment.collected_samples || 0} / ${enrollment.target_samples || config?.face?.enrollment_samples || 0}`;
  $("#enrollment-progress").style.width = `${Number(enrollment.progress || 0) * 100}%`;
  if (Date.now() > enrollmentFeedbackUntil) {
    $("#enrollment-message").textContent = enrollment.message || "Ready to enroll";
  }
  enrollmentActive = enrollment.status === "capturing";
  $("#enroll-profile").textContent = enrollmentActive ? "Cancel" : "Enroll";
  if (enrollment.status && enrollment.status !== lastEnrollmentState) {
    if (["completed", "duplicate"].includes(enrollment.status)) loadProfiles();
    lastEnrollmentState = enrollment.status;
  }

  $("#holding-profile").textContent = holding.actor_display_name || identity.display_name || "No identity";
  $("#recognized-holding").textContent = holding.recognized_holding || identity.holding_object || "None";
  if (Date.now() > holdingFeedbackUntil) {
    $("#holding-message").textContent = holding.message || "Ready";
  }
  if (holding.last_event && holding.last_event !== lastHoldingEvent) {
    lastHoldingEvent = holding.last_event;
    eventEntries.unshift({ name: holding.last_event, time: new Date().toLocaleTimeString() });
    eventEntries.splice(8);
    renderEvents();
    loadProfiles();
  }
}

function renderEvents() {
  const list = $("#event-list");
  list.replaceChildren();
  eventEntries.forEach((entry) => {
    const item = document.createElement("li");
    item.textContent = `${entry.time}  ${entry.name}`;
    list.append(item);
  });
}

function updateCalibration(calibration = {}) {
  const captured = calibration.captured || [];
  $("#calibration-status").textContent = calibration.complete ? "Calibrated" : `${captured.length} / 4`;
  document.querySelectorAll("[data-corner]").forEach((button) => {
    button.classList.toggle("captured", captured.includes(button.dataset.corner));
  });
}

async function initialize() {
  config = await api("/api/config");
  renderTabs();
  renderControls();
  updateThresholdMarkers();
  await loadProfiles();

  const eventSource = new EventSource("/api/events");
  eventSource.onmessage = (event) => updateTelemetry(JSON.parse(event.data));
  eventSource.onerror = () => {
    $("#status-dot").className = "status-dot error";
    $("#status-label").textContent = "Reconnecting";
  };

  $("#reset-gesture").addEventListener("click", () => api("/api/gesture/reset", { method: "POST" }));
  $("#enroll-profile").addEventListener("click", async () => {
    const nameInput = $("#profile-name");
    try {
      if (enrollmentActive) {
        await api("/api/profiles/enroll/cancel", { method: "POST" });
        return;
      }
      if (!nameInput.value.trim()) {
        nameInput.setCustomValidity("Enter a display name");
        nameInput.reportValidity();
        return;
      }
      nameInput.setCustomValidity("");
      const result = await api("/api/profiles/enroll", {
        method: "POST",
        body: JSON.stringify({ display_name: nameInput.value }),
      });
      $("#enrollment-message").textContent = result.message;
    } catch (error) {
      enrollmentFeedbackUntil = Date.now() + 3000;
      $("#enrollment-message").textContent = error.message;
    }
  });
  $("#stage-object").addEventListener("click", async () => {
    try {
      const result = await api("/api/holding/stage", {
        method: "POST",
        body: JSON.stringify({ object_label: $("#object-label").value }),
      });
      $("#holding-message").textContent = result.message;
    } catch (error) {
      holdingFeedbackUntil = Date.now() + 3000;
      $("#holding-message").textContent = error.message;
    }
  });
  $("#reset-calibration").addEventListener("click", async () => updateCalibration(await api("/api/calibration/reset", { method: "POST" })));
  document.querySelectorAll("[data-corner]").forEach((button) => {
    button.addEventListener("click", async () => {
      const instruction = $("#calibration-instruction");
      try {
        const result = await api(`/api/calibration/capture/${button.dataset.corner}`, { method: "POST" });
        updateCalibration(result);
        instruction.textContent = result.complete
          ? "Desktop mapping is active. The camera overlay remains locked to landmark 8."
          : "Point captured. Continue with the remaining corners.";
      } catch (error) {
        instruction.textContent = error.message;
      }
    });
  });
}

async function loadProfiles() {
  const profiles = await api("/api/profiles");
  $("#profile-count").textContent = String(profiles.length);
  const list = $("#profile-list");
  list.replaceChildren();
  if (!profiles.length) {
    const item = document.createElement("li");
    item.className = "muted";
    item.textContent = "No profiles yet";
    list.append(item);
    return;
  }
  profiles.forEach((profile) => {
    const item = document.createElement("li");
    const copy = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = profile.display_name;
    const detail = document.createElement("small");
    detail.textContent = profile.holding_object ? `${profile.sample_count} samples · holding ${profile.holding_object}` : `${profile.sample_count} samples`;
    copy.append(name, detail);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "×";
    remove.title = `Delete ${profile.display_name}`;
    remove.setAttribute("aria-label", `Delete ${profile.display_name}`);
    remove.addEventListener("click", async () => {
      if (!window.confirm(`Delete profile ${profile.display_name}?`)) return;
      await api(`/api/profiles/${profile.id}`, { method: "DELETE" });
      await loadProfiles();
    });
    item.append(copy, remove);
    list.append(item);
  });
}

initialize().catch((error) => {
  $("#status-dot").className = "status-dot error";
  $("#status-label").textContent = error.message;
});
