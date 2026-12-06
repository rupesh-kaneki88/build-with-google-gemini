import { renderReceiptPanel, stateLabels } from "./receipt-panel.js";
import { emptyState, icon, money, node } from "./ui.js";
import { makeHeroField, makeVisualizer } from "./visualizer.js";
import { clampNoiseGate, createSpeechDetector, gateToStartRms, prepareMicrophone } from "./microphone.js?v=7";
import { connectLive } from "./live-voice.js";

const $ = (selector) => document.querySelector(selector);
const all = (selector) => [...document.querySelectorAll(selector)];
for (const placeholder of all("[data-icon]")) {
  placeholder.replaceWith(icon(placeholder.dataset.icon, placeholder.className));
}

const visualizer = makeVisualizer($("#ribbon"));
const heroField = makeHeroField($("#hero-field"), $("#voice-stage"));
const blank = { state: "IDLE", tasks: [], expenses: [], total_inr: 0 };
const terminal = (state) => ["COMPLETED", "CANCELLED"].includes(state);
const canRead = (snap) =>
  ["AWAITING_CONFIRMATION", "PARTIAL"].includes(snap.state) && !snap.retry_approval_turn_id;
const quoteKey = (snap) => [snap.session_id, snap.quote_version].join("/");
const sessionUrl = (id) => "/api/sessions/" + encodeURIComponent(id);

let current = blank;
let history = [];
let settings = null;
let vertexConfigured = false;
let online = false;
let phase = "loading";
let heard = "";
let askedAnythingElseKey = "";
let queuedCompletedSpeech = false;
let speechNumber = 0;
let playback = null;
let audioRequest = null;
let autoListenTimer = null;
let executionTimer = null;
let micAttempt = 0;
let stopRequested = false;
let live = null;
let capture = null;
let cutoff = null;
let idleGuardTimer = null;
let preferenceReady = false;
let voiceReplyEnabled = true;

const speechBlobCache = new Map();
function speechCacheKey(snap, prompt = "") {
  return [snap.session_id, snap.quote_version, prompt, snap.language, (canRead(snap) && snap.readback_message) || snap.message || ""].join(":");
}
function storeSpeechBlob(key, blob) {
  speechBlobCache.delete(key);
  speechBlobCache.set(key, blob);
  if (speechBlobCache.size > 24) {
    const oldest = speechBlobCache.keys().next().value;
    if (oldest !== undefined) speechBlobCache.delete(oldest);
  }
}

const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let dictation = null;
const storeKey = "speakonce.workspace.v2";

function notice(message = "", error = false) {
  const output = $("#feedback");
  output.textContent = message;
  output.classList.toggle("error", error);
}

async function api(url, options = {}) {
  let response;
  try {
    response = await fetch(url, {
      cache: "no-store",
      signal: AbortSignal.timeout(45000),
      ...options,
    });
  } catch {
    throw new Error("The agent could not reach the API. Check the local server and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const error = new Error(
      typeof body.detail === "string" ? body.detail : "The server could not process this request.",
    );
    error.status = response.status;
    throw error;
  }
  return response.json();
}

function post(url, data = {}) {
  return api(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

function save() {
  try {
    if (current.session_id) {
      sessionStorage.setItem(storeKey, JSON.stringify({ id: current.session_id, history }));
    } else {
      sessionStorage.removeItem(storeKey);
    }
  } catch {
    /* Storage optional. */
  }
}

function appendMessage({ by, text }, scroll = true) {
  const isUser = by.startsWith("You") || by.startsWith("Coordinator");
  const item = node("div", undefined, "message " + (isUser ? "user" : "agent"));
  const head = node("div", undefined, "message-head");
  head.append(node("strong", by === "SpeakOnce" ? "Silky" : by));
  item.append(head, node("p", text));
  const list = $("#messages");
  list.querySelector(".empty")?.remove();
  list.append(item);
  if (scroll) list.scrollTop = list.scrollHeight;
}

function log(by, text, latency) {
  if (!text) return;
  const item = { by, text, latency };
  history.push(item);
  appendMessage(item);
  if (history.length > 80) {
    history.shift();
    $("#messages").firstElementChild?.remove();
  }
  $("#message-count").textContent = history.length + (history.length === 1 ? " turn" : " turns");
  save();
}

function renderMessages() {
  const list = $("#messages");
  list.replaceChildren();
  if (!history.length) {
    list.append(
      emptyState("chat", "Ready when you are", "Speak in English or Hinglish, or type below."),
    );
  } else {
    history.forEach((item) => appendMessage(item, false));
  }
  list.scrollTop = list.scrollHeight;
  $("#message-count").textContent = history.length + (history.length === 1 ? " turn" : " turns");
}

function updateStageCopy() {
  const stage = $("#voice-stage");
  stage.classList.remove("recording", "speaking", "thinking");
  stage.classList.toggle("asking", phase === "idle" && current.state === "NEEDS_CLARIFICATION");
  const activeSession = history.length > 0 || current.state !== "IDLE";
  $("#suggestions").hidden = activeSession;
  $("#workspace-live").hidden = !activeSession;

  const title = $("#stage-title");
  const subtitle = $("#stage-subtitle");
  $("#stage-link").firstChild.textContent = activeSession
    ? "Conversation and request details "
    : "Type or try a suggestion ";

  if (phase === "recording") {
    stage.classList.add("recording");
    title.textContent =
      canRead(current) && heard === quoteKey(current)
        ? "Say “Confirm” or “Haan kar do”"
        : "I’m listening…";
    subtitle.textContent = $("#hands-free").checked
      ? "Pause to send, or tap the microphone to finish."
      : "Speak your request, then tap Finish recording.";
    return;
  }

  if (phase === "speaking") {
    stage.classList.add("speaking");
    title.textContent = canRead(current) ? "Reading back your quote" : "Speaking response";
    subtitle.textContent = "Use Stop agent to interrupt the reply.";
    return;
  }

  if (phase === "processing" || phase === "preparing") {
    stage.classList.add("thinking");
    title.textContent = phase === "preparing" ? "Getting the microphone ready…" : "I’m on it…";
    subtitle.textContent = phase === "preparing" ? "Allow microphone access if prompted." : "";
    return;
  }

  if (phase === "dictating") {
    stage.classList.add("recording");
    title.textContent = "Speak your draft";
    subtitle.textContent = "Your words appear in the prompt bar below.";
    return;
  }

  if (current.state === "NEEDS_CLARIFICATION") {
    const officeSetup = current.clarification_field === "office_address";
    title.textContent = officeSetup ? "Set up your office" : current.message;
    subtitle.textContent = officeSetup
      ? "Save your office address and contact phone in the Coordinator Dashboard."
      : "";
  } else if (current.state === "POLICY_WARNING") {
    title.textContent = "Above office spend cap";
    subtitle.textContent = current.message;
  } else if (canRead(current)) {
    title.textContent = heard ? "Ready for spoken approval" : "Review your quote";
    subtitle.textContent = heard
      ? "Tap Speak approval (or the orb) and say “Confirm” or “Haan kar do”."
      : "Hear the full total aloud before giving spoken approval.";
  } else if (current.state === "EXECUTING") {
    stage.classList.add("thinking");
    title.textContent = "Placing your order…";
    subtitle.textContent = "Finalizing vendor bookings and updating your expense sheet.";
  } else if (current.state === "COMPLETED") {
    title.textContent = "Booking confirmed";
    subtitle.textContent = current.message;
  } else if (current.state === "PARTIAL") {
    title.textContent = "Needs retry";
    subtitle.textContent = current.message;
  } else if (current.state === "CANCELLED" && current.coordinator_decision?.action === "reject") {
    title.textContent = "Request rejected";
    subtitle.textContent = current.message;
  } else if (current.state === "CANCELLED") {
    title.textContent =
      current.message?.startsWith("Sorry") || current.message?.startsWith("Maaf")
        ? "Conversation closed"
        : "Request cancelled";
    subtitle.textContent = current.message || "";
  } else {
    title.textContent = "How can I help the team?";
    subtitle.textContent = "Speak in English or Hinglish. I can arrange rides and team meals.";
  }
}

function controls() {
  const recording = phase === "recording";
  const speaking = phase === "speaking";
  const busy = phase !== "idle";
  const retry = Boolean(current.retry_approval_turn_id && current.state === "PARTIAL");

  const orbBtn = $("#mic");
  const micDisabled = (busy && !recording && !speaking) || !online || current.state === "EXECUTING";

  orbBtn.disabled = micDisabled;
  $("#stop-agent").hidden =
    !["recording", "speaking", "preparing", "processing", "dictating"].includes(phase) &&
    !autoListenTimer;
  orbBtn.setAttribute("aria-pressed", String(recording));

  const orbIcon = recording ? "stop" : speaking ? "stop" : "mic";
  orbBtn.querySelector("svg").replaceWith(icon(orbIcon));
  const micLabel = recording ? "Finish recording" : speaking ? "Interrupt and speak" : "Start speaking";
  orbBtn.setAttribute("aria-label", micLabel);
  orbBtn.title = micLabel;

  const blockedForSubmit =
    !online || current.state === "EXECUTING" || (busy && !speaking);
  $("#command").disabled =
    !online || current.state === "EXECUTING" || phase === "recording" || phase === "preparing";
  $("#send-btn").disabled = blockedForSubmit;
  for (const el of all(".chip, #alternative, #retry, #cancel")) {
    el.disabled = busy || !online || current.state === "EXECUTING";
  }

  $("#dictate").hidden = !Recognition || vertexConfigured;
  $("#dictate").disabled = !online || (busy && phase !== "dictating");
  $("#dictate").textContent = phase === "dictating" ? "Stop" : "Dictate";

  $("#voice-toggle").disabled = !vertexConfigured;
  $("#new-session").disabled = busy || current.state === "EXECUTING";
  $("#voice-toggle").setAttribute("aria-pressed", String(voiceReplyEnabled));
  $("#voice-toggle").querySelector("span").textContent = voiceReplyEnabled
    ? "Voice reply on"
    : "Voice reply off";

  $("#approve-voice").hidden = !heard || !canRead(current) || !vertexConfigured || busy;
  for (const button of all("#read-quote, #read-quote-inline")) {
    button.hidden = !canRead(current) || speaking || !vertexConfigured;
    button.disabled = busy || !online;
    button.querySelector("span").textContent = heard ? "Replay quote" : "Hear quote";
  }

  $("#office-setup-actions").hidden = current.state !== "NEEDS_CLARIFICATION" ||
    current.clarification_field !== "office_address" || busy;
  $("#resume-request").disabled = !online;
  $(".stage-meta").hidden = $("#read-quote").hidden && $("#stop-agent").hidden;
  $("#alternative").hidden = !current.alternative;
  if (current.alternative) {
    $("#alternative").textContent = "Quote combo · " + money(current.alternative.total_inr);
  }
  $("#retry").hidden = !retry;
  $("#cancel").hidden = ![
    "NEEDS_CLARIFICATION",
    "POLICY_WARNING",
    "AWAITING_CONFIRMATION",
    "PARTIAL",
  ].includes(current.state);

  $("#workflow-actions").hidden = all("#workflow-actions button").every((b) => b.hidden);
  $("#session-ledger-wrap").hidden = !(current.expenses && current.expenses.length > 0);
  updateStageCopy();
}

function setPhase(next) {
  phase = next;
  const mode =
    next === "recording"
      ? "listening"
      : next === "speaking"
        ? "speaking"
        : next === "processing" || next === "preparing"
          ? "thinking"
          : "idle";
  visualizer.setMode(mode);
  heroField.setMode(mode);

  if (next !== "recording") {
    const outer = $(".orb-ring-outer");
    if (outer) outer.style.transform = "";
  }
  controls();
}

function apply(snapshot) {
  if (quoteKey(snapshot) !== quoteKey(current) || !snapshot.readback_armed) heard = "";
  if (snapshot.state === "CANCELLED" && live?.open) {
    live.close();
    live = null;
  }
  current = snapshot;
  watchDashboardReview();
  $("#state").textContent = stateLabels[current.state] || current.state;
  $("#state").className =
    "badge " +
    (current.state === "COMPLETED"
      ? "success"
      : ["IDLE", "CANCELLED"].includes(current.state)
        ? ""
        : "pending");
  renderReceiptPanel(current);
  controls();
  save();
}

let dashboardReviewTimer;

function watchDashboardReview() {
  clearTimeout(dashboardReviewTimer);
  if (current.state !== "AWAITING_CONFIRMATION" || !current.session_id) return;
  const pending = current;
  dashboardReviewTimer = setTimeout(async () => {
    if (current !== pending) return;
    if (online && !document.hidden && phase === "idle") {
      try {
        const updated = await api(sessionUrl(pending.session_id));
        if (current !== pending) return;
        const decided = updated.coordinator_decision?.quote_version === pending.quote_version;
        const policyChanged = updated.state === "POLICY_WARNING" && updated.quote_version > pending.quote_version;
        if (phase === "idle" && (decided || policyChanged)) {
          apply(updated);
          log("Silky", updated.message);
          notice(updated.state === "CANCELLED" || updated.state === "POLICY_WARNING" ? "" : updated.message);
          if (updated.state === "EXECUTING") watchExecution();
          return;
        }
      } catch {
        // Leave the pending request visible while the connection recovers.
      }
    }
    if (current === pending) watchDashboardReview();
  }, 3000);
}

function stopExecutionWatch() {
  clearTimeout(executionTimer);
  executionTimer = null;
}

function handleAsyncExecutionUpdate(snapshot) {
  if (!snapshot || snapshot.session_id !== current.session_id) return;
  if (current.state !== "EXECUTING" || snapshot.state === "EXECUTING") return;
  stopExecutionWatch();
  apply(snapshot);
  log("Silky", snapshot.message, snapshot.latency_ms);
  notice(instructions());
  if (vertexConfigured && voiceReplyEnabled && snapshot.message && !stopRequested) {
    if (phase === "speaking") {
      queuedCompletedSpeech = true;
    } else {
      queuedCompletedSpeech = false;
      speakCurrent({ autoListenAfter: false });
    }
  }
}

function watchExecution() {
  if (executionTimer || current.state !== "EXECUTING" || !current.session_id) return;
  const targetSid = current.session_id;
  const poll = async () => {
    executionTimer = null;
    if (current.state !== "EXECUTING" || current.session_id !== targetSid) return;
    try {
      const updated = await api(sessionUrl(targetSid));
      if (updated.state !== "EXECUTING") {
        handleAsyncExecutionUpdate(updated);
        return;
      }
    } catch {
      /* Retry until worker completes or session changes. */
    }
    if (current.state === "EXECUTING" && current.session_id === targetSid) {
      executionTimer = setTimeout(poll, 650);
    }
  };
  executionTimer = setTimeout(poll, 650);
}

function clearSession() {
  speechNumber++;
  stopExecutionWatch();
  queuedCompletedSpeech = false;
  releaseAudio();
  live?.close();
  live = null;
  heard = "";
  askedAnythingElseKey = "";
  history = [];
  renderMessages();
  $("#command").value = "";
  apply(blank);
  notice();
}

function startFreshIfFinished() {
  if (terminal(current.state)) clearSession();
}

function instructions() {
  if (current.state === "NEEDS_CLARIFICATION") return "";
  if (current.state === "POLICY_WARNING") {
    return current.alternative ? "Ask for the combo or select it in the request details." : "";
  }
  if (canRead(current) && !vertexConfigured) {
    return "Quote ready. Spoken approval requires a configured Vertex project.";
  }
  if (canRead(current)) {
    return heard
      ? "Tap the mic, then say “Confirm” or “Haan kar do” to book."
      : "Hear the full quote aloud before giving spoken approval.";
  }
  if (current.state === "PARTIAL") {
    return "Some approved items need attention. Review the receipts and retry.";
  }
  if (current.state === "COMPLETED") return "Booking complete. Receipts are recorded below.";
  if (current.state === "CANCELLED") return current.message;
  return "";
}

function showResult(snapshot, who, request) {
  apply(snapshot);
  log(who, request);
  log(
    "Silky",
    snapshot.message,
    snapshot.state === "COMPLETED" || snapshot.state === "PARTIAL" ? snapshot.latency_ms : null,
  );
  notice(instructions());
}

async function reconcile() {
  if (!current.session_id) return;
  try {
    apply(await api(sessionUrl(current.session_id)));
  } catch {
    /* Keep last snapshot. */
  }
}

async function sendText(text, who = "You", { keepFocus = false } = {}) {
  const fromComposer = keepFocus || document.activeElement === $("#command");
  if (phase === "speaking") stopSpeech(false);
  if (phase !== "idle" || !text.trim()) return;
  releaseAudio();
  stopRequested = false;
  startFreshIfFinished();
  setPhase("processing");
  notice();
  let shouldSpeak = false;
  try {
    const result = await post("/api/voice-command", {
      text,
      session_id: current.session_id || null,
    });
    $("#command").value = "";
    showResult(result, who, text);
    shouldSpeak =
      vertexConfigured && voiceReplyEnabled && Boolean(result.message && result.state !== "IDLE");
  } catch (error) {
    await reconcile();
    notice(error.message, true);
  } finally {
    setPhase("idle");
    if (fromComposer || current.state === "NEEDS_CLARIFICATION") {
      $("#command").focus({ preventScroll: true });
    }
  }
  if (shouldSpeak && !stopRequested) {
    speakCurrent({ autoListenAfter: false, fromTyping: fromComposer });
  }
}

$("#composer").onsubmit = (event) => {
  event.preventDefault();
  sendText($("#command").value.trim(), "You", { keepFocus: true });
};

for (const preset of all("[data-preset]")) {
  preset.onclick = () => sendText(preset.dataset.preset, "You · suggestion");
}

$("#resume-request").onclick = () => sendText("Resume request");
$("#alternative").onclick = () => sendText("Use the combo.", "You");
$("#cancel").onclick = () => sendText("Cancel", "You");
$("#receipt-panel").addEventListener("silky:switch-provider", (event) => {
  const provider = event.detail?.provider;
  if (provider) sendText("Use " + provider, "You");
});

$("#retry").onclick = async () => {
  if (phase !== "idle" || !current.retry_approval_turn_id) return;
  stopRequested = false;
  let shouldSpeak = false;
  setPhase("processing");
  try {
    const result = await post("/api/confirm/" + encodeURIComponent(current.session_id), {
      quote_version: current.quote_version,
      approval_turn_id: current.retry_approval_turn_id,
    });
    showResult(result, "You", "Retry approved items");
    shouldSpeak = vertexConfigured && voiceReplyEnabled && Boolean(result.message);
  } catch (error) {
    await reconcile();
    notice(error.message, true);
  } finally {
    setPhase("idle");
  }
  if (shouldSpeak && !stopRequested) speakCurrent();
};

function releaseAudio() {
  clearTimeout(autoListenTimer);
  autoListenTimer = null;
  audioRequest?.abort();
  audioRequest = null;
  if (playback) {
    playback.player.onended = null;
    playback.player.onerror = null;
    playback.player.pause();
    URL.revokeObjectURL(playback.url);
    playback = null;
  }
}

function stopSpeech(showMessage = true) {
  speechNumber++;
  queuedCompletedSpeech = false;
  releaseAudio();
  heard = "";
  if (phase === "speaking") setPhase("idle");
  if (showMessage && canRead(current)) {
    notice("Playback stopped. Hear the full quote before approving.");
  }
}

async function speakFollowUpPrompt({ quoteVersion, text, autoListenAfter = false } = {}) {
  if (phase !== "idle" || !current.session_id || current.quote_version !== quoteVersion) return;
  const run = ++speechNumber;
  const key = quoteKey(current);
  const controller = new AbortController();
  audioRequest = controller;
  setPhase("speaking");
  log("Silky", text);
  notice("Tell me any changes, or tap Confirm / mic when ready.");
  try {
    const promptSnap = { ...current, message: text };
    const cacheKey = speechCacheKey(promptSnap, "anything_else");
    let clip = speechBlobCache.get(cacheKey);
    if (!clip) {
      const path = sessionUrl(current.session_id);
      const response = await fetch(
        path + "/speech?quote_version=" + quoteVersion + "&prompt=anything_else",
        { signal: controller.signal },
      );
      if (run !== speechNumber) return;
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "Voice playback is unavailable.");
      }
      clip = await response.blob();
      if (run !== speechNumber) return;
      storeSpeechBlob(cacheKey, clip);
    }
    const url = URL.createObjectURL(clip);
    const player = new Audio(url);
    playback = { player, url };
    player.onended = () => {
      if (run !== speechNumber || quoteKey(current) !== key) return;
      releaseAudio();
      const listenAgain =
        autoListenAfter &&
        $("#hands-free").checked &&
        vertexConfigured &&
        current.state === "AWAITING_CONFIRMATION";
      if (listenAgain) {
        autoListenTimer = setTimeout(() => {
          autoListenTimer = null;
          if (phase === "idle" && online && $("#hands-free").checked) {
            startMic({ autoTriggered: true });
          } else controls();
        }, 300);
      }
      setPhase("idle");
      notice(instructions());
    };
    player.onerror = () => {
      if (run !== speechNumber) return;
      releaseAudio();
      setPhase("idle");
    };
    await player.play();
  } catch (error) {
    if (run === speechNumber) {
      releaseAudio();
      setPhase("idle");
      notice(error.name === "NotAllowedError" ? instructions() : error.message, error.name !== "NotAllowedError");
    }
  }
}

async function speakCurrent({ autoListenAfter = false, prompt = "" } = {}) {
  if (phase !== "idle" || !current.session_id) return;
  stopRequested = false;
  releaseAudio();
  const run = ++speechNumber;
  const key = quoteKey(current);
  const arming = canRead(current) && !prompt;
  const controller = new AbortController();
  audioRequest = controller;
  if (arming) heard = "";
  setPhase("speaking");
  notice("Preparing spoken reply…");
  try {
    const path = sessionUrl(current.session_id);
    const cacheKey = speechCacheKey(current, prompt);
    const cachedClip = speechBlobCache.get(cacheKey);
    let snapshot = current;
    let clip = cachedClip || null;
    const querySuffix =
      "?quote_version=" +
      current.quote_version +
      (prompt ? "&prompt=" + encodeURIComponent(prompt) : "");
    if (arming) {
      snapshot = await post(path + "/readback-started", { quote_version: current.quote_version });
      if (run !== speechNumber) return;
      apply(snapshot);
      if (quoteKey(snapshot) !== key || !canRead(snapshot) || !snapshot.readback_message) {
        setPhase("idle");
        notice("The request changed. Review the updated summary.");
        return;
      }
      clip = speechBlobCache.get(speechCacheKey(snapshot, prompt)) || null;
    }
    if (!clip) {
      const response = await fetch(path + "/speech" + querySuffix, {
        signal: controller.signal,
      });
      if (run !== speechNumber) return;
      if (quoteKey(current) !== key) {
        setPhase("idle");
        notice("The request changed. Review the updated summary.");
        return;
      }
      if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "Voice playback is unavailable. Read the response on screen.");
      }
      clip = await response.blob();
      if (run !== speechNumber) return;
      storeSpeechBlob(speechCacheKey(snapshot, prompt), clip);
    }
    const url = URL.createObjectURL(clip);
    const player = new Audio(url);
    playback = { player, url };
    player.onended = async () => {
      if (run !== speechNumber || quoteKey(current) !== key) return;
      releaseAudio();
      let listenAgain = false;
      let askAnythingElse = false;
      try {
        if (arming) {
          const updated = await post(path + "/readback-finished", {
            quote_version: snapshot.quote_version,
          });
          if (run !== speechNumber) return;
          apply(updated);
          if (updated.readback_armed) heard = key;
        }
        notice(instructions());
        const awaitingConfirm = current.state === "AWAITING_CONFIRMATION" && heard === key;
        if (awaitingConfirm && $("#auto-approval").checked && vertexConfigured) {
          listenAgain = autoListenAfter || $("#hands-free").checked;
        } else if (
          awaitingConfirm &&
          !$("#auto-approval").checked &&
          askedAnythingElseKey !== key &&
          voiceReplyEnabled &&
          vertexConfigured
        ) {
          askedAnythingElseKey = key;
          askAnythingElse = true;
        } else {
          listenAgain =
            autoListenAfter &&
            $("#hands-free").checked &&
            vertexConfigured &&
            current.clarification_field !== "office_address" &&
            ["NEEDS_CLARIFICATION", "POLICY_WARNING"].includes(current.state);
        }
      } catch (error) {
        if (run === speechNumber) notice(error.message, true);
      } finally {
        if (run === speechNumber) {
          const speakConfirmedNext = queuedCompletedSpeech;
          queuedCompletedSpeech = false;
          if (
            speakConfirmedNext &&
            vertexConfigured &&
            voiceReplyEnabled &&
            current.message &&
            !stopRequested
          ) {
            setPhase("idle");
            speakCurrent({ autoListenAfter: false });
            return;
          }
          if (askAnythingElse) {
            const followUpText =
              current.language === "hinglish"
                ? "Confirm karne se pehle kya aap kuch aur add ya change karna chahte hain?"
                : "Would you like to do anything else, or make any changes before confirming?";
            setPhase("idle");
            speakFollowUpPrompt({
              quoteVersion: snapshot.quote_version,
              text: followUpText,
              autoListenAfter,
            });
            return;
          }
          const isTypingNow =
            document.activeElement === $("#command") || Boolean($("#command").value.trim());
          if (listenAgain && !isTypingNow) {
            autoListenTimer = setTimeout(() => {
              autoListenTimer = null;
              const typingLater =
                document.activeElement === $("#command") || Boolean($("#command").value.trim());
              if (phase === "idle" && online && !typingLater) startMic({ autoTriggered: true });
              else controls();
            }, 300);
          }
          setPhase("idle");
        }
      }
    };
    player.onerror = () => {
      if (run !== speechNumber) return;
      releaseAudio();
      setPhase("idle");
      notice("Audio could not play. Select Hear quote to try again.", true);
    };
    notice(arming ? "Reading the full quote aloud…" : "");
    await player.play();
  } catch (error) {
    if (run === speechNumber) {
      releaseAudio();
      setPhase("idle");
      notice(
        error.name === "NotAllowedError" ? "Select Hear quote to allow audio playback." : error.message,
        true,
      );
    }
  }
}

$("#read-quote").onclick = () => speakCurrent();
$("#read-quote-inline").onclick = () => speakCurrent();

$("#voice-toggle").onclick = () => {
  voiceReplyEnabled = !voiceReplyEnabled;
  if (!voiceReplyEnabled && phase === "speaking") stopSpeech(true);
  controls();
};

const AUTO_APPROVAL_KEY = "silky.autoApproval";
(() => {
  const el = $("#auto-approval");
  if (!el) return;
  try {
    const saved = localStorage.getItem(AUTO_APPROVAL_KEY);
    if (saved !== null) el.checked = saved !== "false";
  } catch {
    /* Storage optional. */
  }
  el.addEventListener("change", () => {
    try {
      localStorage.setItem(AUTO_APPROVAL_KEY, String(el.checked));
    } catch {
      /* Storage optional. */
    }
  });
})();

const NOISE_STORAGE_KEY = "silky.noiseThreshold";
let noiseGate = (() => {
  try {
    return clampNoiseGate(localStorage.getItem(NOISE_STORAGE_KEY) || 35);
  } catch {
    return 35;
  }
})();

function noiseLabel(gate) {
  if (gate <= 20) return "Sensitive";
  if (gate <= 45) return "Balanced";
  if (gate <= 70) return "Focused";
  return "Strict";
}

function updateNoiseUi(rms = 0, activeThreshold = null) {
  const slider = $("#noise-threshold");
  if (slider && Number(slider.value) !== noiseGate) slider.value = String(noiseGate);
  const label = $("#noise-level-label");
  if (label) label.textContent = noiseLabel(noiseGate);
  const gateRms = activeThreshold ?? gateToStartRms(noiseGate);
  const gateMark = $("#noise-meter-gate");
  if (gateMark) gateMark.style.left = `${Math.min(95, (gateRms / 0.08) * 100).toFixed(1)}%`;
  const fill = $("#noise-meter-fill");
  if (fill) {
    fill.style.width = `${Math.min(100, (rms / 0.08) * 100).toFixed(1)}%`;
    fill.classList.toggle("above-gate", rms >= gateRms);
  }
}

updateNoiseUi();
$("#noise-threshold")?.addEventListener("input", (event) => {
  noiseGate = clampNoiseGate(event.target.value);
  try {
    localStorage.setItem(NOISE_STORAGE_KEY, String(noiseGate));
  } catch {
    /* Storage optional. */
  }
  updateNoiseUi();
});

$("#stop-agent").onclick = () => {
  stopRequested = true;
  micAttempt++;
  const previous = phase;
  stopSpeech(false);
  if (previous === "recording") abortQuietListen();
  if (previous === "preparing") setPhase("idle");
  if (previous === "dictating") dictation?.abort();
  controls();
  if (previous !== "processing") $("#mic").focus({ preventScroll: true });
  notice(
    previous === "processing"
      ? "I’ll stay quiet. Any request already sent can still finish."
      : canRead(current)
        ? "Agent stopped. Hear the full quote before approving."
        : "Agent stopped.",
  );
};

$("#dictate").onclick = () => {
  if (dictation) {
    dictation.stop();
    return;
  }
  if (phase !== "idle" || !Recognition) return;
  const initial = $("#command").value.trim();
  const recognizer = new Recognition();
  recognizer.lang = "en-IN";
  let error = false;
  recognizer.onresult = ({ results }) => {
    const words = Array.from(results, (result) => result[0].transcript)
      .join(" ")
      .trim();
    $("#command").value = [initial, words].filter(Boolean).join(" ").slice(0, 2000);
  };
  recognizer.onerror = () => {
    error = true;
    notice("Browser dictation is unavailable. Type your request below.", true);
  };
  const finish = () => {
    dictation = null;
    setPhase("idle");
    if (!error) notice("Review your draft, then press Send.");
    $("#command").focus();
  };
  recognizer.onend = finish;
  dictation = recognizer;
  setPhase("dictating");
  try {
    recognizer.start();
  } catch {
    recognizer.onerror();
    finish();
  }
};

function abortQuietListen() {
  if (phase !== "recording" || !capture) return;
  const { device, turn, cancelPending } = capture;
  capture = null;
  cancelPending?.();
  clearTimeout(cutoff);
  clearTimeout(idleGuardTimer);
  // Close turn cleanly without submitting an empty recording.
  if (turn) {
    live?.close();
    live = null;
  }
  device.dispose();
  updateNoiseUi(0);
  setPhase("idle");
  notice("No speech detected — tap the mic whenever you're ready.");
}

async function startMic({ autoTriggered = false } = {}) {
  if (phase === "speaking") stopSpeech(true);
  if (phase !== "idle") return;
  releaseAudio();
  stopRequested = false;
  const attempt = ++micAttempt;
  startFreshIfFinished();
  if (!vertexConfigured) {
    $("#command").focus({ preventScroll: true });
    notice(
      Recognition
        ? "Spoken voice requires a configured Vertex project. Type or dictate your request below."
        : "Spoken voice requires a configured Vertex project. Type or pick a suggestion below.",
      true,
    );
    return;
  }

  setPhase("preparing");
  notice("Preparing microphone…");
  let device;
  let aborted = false;
  const pendingPackets = [];
  const eligible = canRead(current) && heard === quoteKey(current);

  const micPromise = prepareMicrophone();
  const capturePromise =
    eligible && (!live || !live.open) && current.session_id
      ? post(sessionUrl(current.session_id) + "/audio-start")
          .then((res) => res.capture_id)
          .catch(() => null)
      : Promise.resolve(null);
  const livePromise =
    !live?.open && !eligible
      ? connectLive(current.session_id, { onSnapshot: handleAsyncExecutionUpdate }).catch(() => null)
      : Promise.resolve(null);

  try {
    device = await micPromise;
    if (attempt !== micAttempt) {
      aborted = true;
      livePromise.then((conn) => conn?.close());
      device.dispose();
      return;
    }

    let attachedTurn = live?.open ? live.start(Boolean(eligible)) : null;
    const captureEntry = {
      device,
      turn: attachedTurn,
      captureId: null,
      capturePromise,
      turnPromise: null,
      cancelPending: () => {
        aborted = true;
        pendingPackets.length = 0;
      },
    };
    capture = captureEntry;

    if (!attachedTurn && !eligible) {
      captureEntry.turnPromise = livePromise.then((connection) => {
        if (!connection) return null;
        if (aborted || attempt !== micAttempt) {
          connection.close();
          return null;
        }
        live = connection;
        if (live.initial?.session_id && current.session_id !== live.initial.session_id) {
          apply(live.initial);
        } else if (live.initial?.mode) {
          current.mode = live.initial.mode;
        }
        attachedTurn = live.start(Boolean(eligible));
        for (const pkt of pendingPackets) attachedTurn.packet(pkt);
        pendingPackets.length = 0;
        captureEntry.turn = attachedTurn;
        return attachedTurn;
      });
    } else if (eligible) {
      capturePromise.then((cid) => {
        if (!aborted && cid) captureEntry.captureId = cid;
      });
    }

    const speech = createSpeechDetector({ getGate: () => noiseGate, pauseMs: 1150 });
    device.start(
      (pkt) => {
        if (attachedTurn) {
          attachedTurn.packet(pkt);
        } else if (!aborted && !eligible && pendingPackets.length < 400) {
          pendingPackets.push(pkt);
        }
      },
      (rms) => {
        visualizer.setLevel(rms);
        heroField.setLevel(rms);
        updateNoiseUi(rms, speech.threshold);
        const outer = $(".orb-ring-outer");
        if (outer && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
          const scale = 1.15 + Math.min(0.45, rms * 3.6);
          outer.style.transform = `scale(${scale.toFixed(3)})`;
        }
        if (speech.update(rms, performance.now()) && $("#hands-free").checked) {
          finishMic();
        }
      },
    );

    setPhase("recording");
    notice();
    cutoff = setTimeout(() => {
      if (speech.heardSpeech || !$("#hands-free").checked) finishMic();
      else abortQuietListen();
    }, 30000);
    if (autoTriggered) {
      idleGuardTimer = setTimeout(() => {
        if (!speech.heardSpeech && phase === "recording") abortQuietListen();
      }, 8000);
    }
  } catch (error) {
    aborted = true;
    livePromise.then((conn) => conn?.close());
    device?.dispose();
    if (attempt !== micAttempt) return;
    capture = null;
    setPhase("idle");
    $("#command").focus({ preventScroll: true });
    notice(error.message, true);
  }
}

async function finishMic() {
  if (phase !== "recording" || !capture) return;
  const cap = capture;
  const { device } = cap;
  capture = null;
  clearTimeout(cutoff);
  clearTimeout(idleGuardTimer);
  setPhase("processing");
  notice();
  let readResponse = false;
  let speechPrompt = "";
  try {
    const wav = await device.stop();
    let turn = cap.turn;
    let captureId = cap.captureId;
    if (!turn && !captureId && cap.capturePromise) {
      captureId = await cap.capturePromise;
    }
    if (!turn) cap.cancelPending?.();
    let snapshot;
    let transcript;
    if (turn) {
      const result = await turn.end();
      transcript = result.transcript;
      snapshot = result.snapshot;
      if (result.recovered) {
        await reconcile();
        snapshot = current;
      }
      if (!snapshot && transcript) {
        snapshot = await post("/api/voice-command", {
          text: transcript,
          session_id: current.session_id,
        });
      }
      if (!snapshot) {
        throw new Error("I didn’t catch that. Tap the mic or type your request.");
      }
    } else {
      if (!wav || wav.size <= 44) {
        throw new Error("No audio detected. Hold the mic briefly while speaking, then stop.");
      }
      const form = new FormData();
      form.set("audio", wav, "request.wav");
      if (current.session_id) form.set("session_id", current.session_id);
      if (captureId) form.set("capture_id", captureId);
      snapshot = await api("/api/voice-command", { method: "POST", body: form });
      transcript = snapshot.input_transcript;
      if (!transcript && (!snapshot.tasks.length || snapshot.quote_version === current.quote_version)) {
        apply(snapshot);
        throw new Error("No clear request was heard. Speak again or type below.");
      }
    }
    showResult(snapshot, "You · voice", transcript || "Voice request");
    if (snapshot.state === "EXECUTING") {
      watchExecution();
      readResponse = Boolean(snapshot.message);
      speechPrompt = "executing";
      notice("Approved — placing your order in the background…");
    } else {
      readResponse = Boolean(snapshot.message && snapshot.state !== "IDLE");
    }
  } catch (error) {
    await reconcile();
    notice(error.message, true);
  } finally {
    device.dispose();
    updateNoiseUi(0);
    setPhase("idle");
  }
  if (readResponse && !stopRequested) {
    if (voiceReplyEnabled) {
      speakCurrent({ autoListenAfter: $("#hands-free").checked, prompt: speechPrompt });
    } else if (canRead(current)) {
      notice("Click Hear quote to listen before confirming aloud.");
    }
  }
}

function handleMicButton() {
  if (phase === "recording") finishMic();
  else startMic();
}

$("#mic").onclick = handleMicButton;
$("#approve-voice").onclick = () => startMic();

/* Dialogs & session lifecycle */
function dialog(title, children, actions = []) {
  $("#dialog-title").textContent = title;
  $("#dialog-body").replaceChildren(...children);
  const buttons = actions.map(([label, cls, action]) => {
    const button = node("button", label, "btn " + cls);
    button.onclick = () => {
      $("#dialog").close();
      action?.();
    };
    return button;
  });
  $("#dialog-actions").replaceChildren(...buttons);
  $("#dialog").showModal();
}

$("#dismiss").onclick = () => $("#dialog").close();
$("#dialog").onclick = (event) => {
  if (event.target !== $("#dialog")) return;
  const { left, right, top, bottom } = event.target.getBoundingClientRect();
  if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) {
    event.target.close();
  }
};

$("#new-session").onclick = () => {
  if (current.session_id) {
    dialog(
      "Start a new conversation?",
      [
        node(
          "p",
          "This clears the current conversation here. Any confirmed receipts stay saved in the Coordinator dashboard.",
        ),
      ],
      [
        ["Keep conversation", "secondary"],
        [
          "New chat",
          "primary",
          () => {
            clearSession();
            $("#mic").focus();
          },
        ],
      ],
    );
  } else {
    clearSession();
    $("#mic").focus();
  }
};

$('[data-dialog="policy"]').onclick = async () => {
  if (online) {
    try {
      settings = await api("/api/workspace");
    } catch {
      /* Use cached settings. */
    }
  }
  if (!settings) {
    return dialog("Office spend policy", [
      node("p", "Policy limits are unavailable while offline. Reconnect to view server caps."),
    ]);
  }
  const caps = settings.budget_caps;
  const officeLabel = settings.office_configured === false
    ? "Not stored yet (Silky will ask once during your request)"
    : (settings.office_name
      ? `${settings.office_name} (${settings.office_location})`
      : settings.office_location);
  const items = [node("p", `Active spend limits for ${officeLabel}:`)];
  for (const [label, value] of [
    ["Cab per ride (C1)", caps.cab_inr],
    ["Team meal order (M1)", caps.meal_inr],
    ["Meal per person (M2)", caps.per_head_inr],
  ]) {
    const row = node("div", undefined, "policy-row");
    row.append(node("span", label), node("strong", money(value)));
    items.push(row);
  }
  items.push(node("p", "Default delivery · " + settings.delivery_location));
  dialog("Office spend policy", items);
};

$('[data-dialog="guide"]').onclick = () =>
  dialog("How spoken approval works", [
    node(
      "p",
      "1. Tap the glowing mic and speak naturally in English or Hinglish, or tap a suggestion below.",
    ),
    node(
      "p",
      "2. Silky checks vendor quotes against your office spend limits. If any detail is missing, just reply naturally.",
    ),
    node(
      "p",
      "3. Once a quote is ready, the agent reads back the exact total aloud. Only spoken approval (“Confirm” or “Haan kar do”) recorded after the readback finishes can authorize booking.",
    ),
  ]);

async function connect() {
  if (!navigator.onLine) online = false;
  else {
    try {
      const health = await api("/api/health");
      online = health.status === "ok";
      vertexConfigured = health.vertex_project_configured;
    } catch {
      online = false;
    }
  }
  $("#reconnect").hidden = online;

  if (online) {
    try {
      settings = await api("/api/workspace");
    } catch {
      settings = null;
    }
    if (!preferenceReady) {
      let saved;
      try {
        saved = JSON.parse(sessionStorage.getItem(storeKey));
      } catch {
        /* Ignore storage read failures. */
      }
      const urlSid = new URLSearchParams(window.location.search).get("session_id");
      const restoreId = (urlSid && urlSid.trim()) || saved?.id;
      if (restoreId) {
        try {
          const snapshot = await api(sessionUrl(restoreId));
          const dbTurns = Array.isArray(snapshot.turns) && snapshot.turns.length
            ? snapshot.turns.map((t) => ({
                by: t.speaker === "user" ? "You" : "Silky",
                text: t.text,
                latency: Number.isFinite(t.latency_ms) ? t.latency_ms : undefined,
              }))
            : null;
          history = (dbTurns || (Array.isArray(saved?.history) ? saved.history : [])).slice(-80);
          renderMessages();
          apply(snapshot);
          notice(instructions());
          if (snapshot.state === "EXECUTING") watchExecution();
          preferenceReady = true;
        } catch (error) {
          if (error.status === 404) {
            clearSession();
            preferenceReady = true;
          }
        }
      } else {
        preferenceReady = true;
      }
    }
  } else {
    notice("API offline. Restart the backend or click Reconnect.", true);
  }
  if (phase === "loading") setPhase("idle");
  else controls();
}

$("#reconnect").onclick = async () => {
  $("#reconnect").disabled = true;
  await connect();
  $("#reconnect").disabled = false;
  if (online) notice(instructions());
};

window.addEventListener("online", connect);
window.addEventListener("offline", connect);
window.addEventListener("focus", () => {
  if (!online && phase === "idle") connect();
});
window.addEventListener("pagehide", () => {
  speechNumber++;
  micAttempt++;
  stopExecutionWatch();
  clearTimeout(dashboardReviewTimer);
  releaseAudio();
  clearTimeout(cutoff);
  clearTimeout(idleGuardTimer);
  dictation?.abort();
  capture?.device.dispose();
  live?.close();
});

renderMessages();
renderReceiptPanel(blank);
controls();
connect();
