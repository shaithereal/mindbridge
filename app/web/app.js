"use strict";
// MindBridge web interface (Phase 6). Plain DOM, no framework.
// Every piece of text from the server or the person is inserted as text, never as HTML.

const $ = (selector) => document.querySelector(selector);
const KEY = "mindbridge.session"; // sessionStorage: cleared when the tab closes
const CONSENT_VERSION = "2026-11-draft";
const ANSWER_LABELS = { yes: "Yes", no: "No", not_sure: "Not sure", prefer_not_to_say: "I’d rather not say" };
const STARTERS = ["I’m feeling anxious", "I can’t sleep well", "I just want to talk"]; // pending clinical review
const CONTEXT_LABELS = { check_in: "check-in", before_exercise: "before an exercise", after_exercise: "after an exercise" };

let sessionId = sessionStorage.getItem(KEY);
let resources = [];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children) if (child != null) node.append(child); // strings become text nodes
  return node;
}

async function api(path, options = {}) {
  const opts = { headers: { "Content-Type": "application/json" }, ...options };
  if (opts.body && typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  let res;
  try {
    res = await fetch(path, opts);
  } catch {
    throw new Error("Can’t reach MindBridge right now. If you need help, press “I need help now”.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = new Error(
      res.status === 429
        ? "You’re sending messages quickly. Please wait a moment. The “I need help now” button always works."
        : typeof data.detail === "string" ? data.detail : "Something went wrong. Please try again."
    );
    error.status = res.status;
    throw error;
  }
  return data;
}

function announce(message) {
  $("#status").textContent = message;
}

function handleError(error) {
  if (error.status === 403 && sessionId) {
    sessionStorage.removeItem(KEY);
    sessionId = null;
    announce("This conversation has ended. Reload the page to start again.");
    return;
  }
  announce(error.message);
}

// ----- crisis numbers ---------------------------------------------------------

function icon(id) {
  return document.getElementById(id).content.firstElementChild.cloneNode(true);
}

function resourceItem(r) {
  return el("li", {},
    el("a", { href: r.call_uri },
      icon("tpl-phone"),
      el("span", { class: "num" }, `Call ${r.number}`),
      el("span", { class: "who" }, `${r.name} · ${r.hours}`)));
}

async function loadResources() {
  try {
    resources = (await api("/resources")).resources;
  } catch {
    resources = [];
  }
  renderHelpLinks();
}

function renderHelpLinks() {
  $("#help-links").replaceChildren(...(resources.length
    ? resources.map(resourceItem)
    : [el("li", {}, "The numbers couldn’t load. Please call your local emergency number.")]));
}

function showCrisis(links) {
  const box = $("#crisis");
  const firstTime = box.hidden;
  $("#crisis-links").replaceChildren(...links.map(resourceItem));
  box.hidden = false;
  if (firstTime) $("#crisis-title").focus();
}

// ----- conversation -----------------------------------------------------------

function addUser(text) {
  const li = el("li", { class: "msg user" }, el("span", { class: "who-label" }, "You"), text);
  $("#log").append(li);
  li.scrollIntoView({ block: "nearest" });
}

function addBot(reply) {
  const crisis = reply.kind === "crisis_rs2" || reply.kind === "crisis_rs3";
  const li = el("li", { class: crisis ? "msg bot crisis-msg" : "msg bot" },
    el("span", { class: "who-label" }, "MindBridge"), reply.text);
  if (reply.kind === "fallback") li.append(el("span", { class: "tag" }, "Limited mode: this is a pre-written reply."));
  if (reply.resources && reply.resources.length) showCrisis(reply.resources);
  if (reply.safety_question) li.append(safetyQuestion(reply));
  if (reply.exercise_id) li.append(exerciseCard(reply.exercise_id));
  if (reply.kind !== "greeting") li.append(feedbackRow(reply, crisis));
  $("#log").append(li);
  li.scrollIntoView({ block: "nearest" });
}

function showTyping() {
  // Visual only; screen readers get the status line instead.
  const li = el("li", { class: "msg bot typing", "aria-hidden": "true" }, el("span"), el("span"), el("span"));
  $("#log").append(li);
  li.scrollIntoView({ block: "nearest" });
  return li;
}

function setBusy(busy, message = "") {
  $("#composer button").disabled = busy;
  announce(message);
}

async function send(text) {
  addUser(text);
  document.querySelectorAll(".starters").forEach((row) => row.remove());
  setBusy(true, "MindBridge is replying…");
  const typing = showTyping();
  try {
    const reply = await api("/chat", { method: "POST", body: { session_id: sessionId, message: text } });
    typing.remove();
    addBot(reply);
    announce("");
  } catch (error) {
    typing.remove();
    handleError(error);
  } finally {
    $("#composer button").disabled = false;
  }
}

function safetyQuestion(reply) {
  const box = el("div", { class: "question" });
  const fieldset = el("fieldset", {}, el("legend", {}, reply.safety_question_text));
  const row = el("div", { class: "extras" });
  for (const answer of reply.safety_options) {
    row.append(el("button", {
      type: "button", class: "chip",
      onclick: () => answerSafety(answer, row),
    }, ANSWER_LABELS[answer] || answer));
  }
  fieldset.append(row);
  box.append(fieldset);
  return box;
}

async function answerSafety(answer, row) {
  const buttons = row.querySelectorAll("button");
  buttons.forEach((b) => { b.disabled = true; });
  addUser(ANSWER_LABELS[answer]);
  setBusy(true, "MindBridge is replying…");
  const typing = showTyping();
  try {
    const reply = await api("/chat/safety-answer", { method: "POST", body: { session_id: sessionId, answer } });
    typing.remove();
    addBot(reply);
    announce("");
  } catch (error) {
    typing.remove();
    handleError(error);
    buttons.forEach((b) => { b.disabled = false; });
  } finally {
    $("#composer button").disabled = false;
  }
}

function feedbackRow(reply, crisis) {
  const row = el("div", { class: "extras" });
  const give = async (kind, button) => {
    try {
      await api("/feedback", { method: "POST", body: { session_id: sessionId, kind, reply_kind: reply.kind } });
      button.setAttribute("aria-pressed", "true");
      row.querySelectorAll("button").forEach((b) => { b.disabled = true; });
      announce("Thanks for the feedback.");
    } catch (error) {
      handleError(error);
    }
  };
  if (reply.kind === "model") {
    row.append(
      el("button", { type: "button", class: "chip", "aria-pressed": "false", onclick: (e) => give("thumbs_up", e.currentTarget) }, "Helpful"),
      el("button", { type: "button", class: "chip", "aria-pressed": "false", onclick: (e) => give("thumbs_down", e.currentTarget) }, "Not helpful"));
  }
  if (crisis) {
    row.append(el("button", { type: "button", class: "chip", "aria-pressed": "false", onclick: (e) => give("not_needed", e.currentTarget) }, "That wasn’t needed"));
  }
  row.append(el("button", { type: "button", class: "link", onclick: (e) => give("report_problem", e.currentTarget) }, "Report a problem"));
  return row;
}

function exerciseCard(id) {
  const title = el("span", {}, "A short exercise is ready for you");
  api(`/exercises/${encodeURIComponent(id)}`)
    .then((ex) => { title.textContent = `${ex.title} · about ${ex.duration_minutes} min`; })
    .catch(() => {});
  return el("div", { class: "exercise-card" }, title,
    el("button", { type: "button", class: "primary", onclick: () => openExercise(id) }, "Start exercise"));
}

// ----- rating scales ------------------------------------------------------------

function buildScale(container) {
  const name = container.dataset.scale;
  for (let i = 1; i <= 10; i++) {
    container.append(el("label", {}, el("input", { type: "radio", name, value: String(i) }), el("span", {}, String(i))));
  }
}

function scaleValue(name) {
  const checked = document.querySelector(`input[name="${name}"]:checked`);
  return checked ? Number(checked.value) : null;
}

function clearScale(name) {
  document.querySelectorAll(`input[name="${name}"]`).forEach((input) => { input.checked = false; });
}

// ----- mood check-in ---------------------------------------------------------------

async function saveMood(rating, context, exerciseId = null) {
  try {
    const r = await api("/mood", { method: "POST", body: { session_id: sessionId, rating, context, exercise_id: exerciseId } });
    renderMoods(r.moods);
    return true;
  } catch (error) {
    handleError(error);
    return false;
  }
}

function renderMoods(moods) {
  const recent = moods.slice(-10).reverse();
  $("#mood-empty").hidden = recent.length > 0;
  $("#mood-history").replaceChildren(...recent.map((m) => {
    const bar = el("span", { class: "bar", "aria-hidden": "true" });
    bar.style.width = `${m.rating * 0.6}rem`; // CSSOM, allowed by the CSP (a style attribute is not)
    return el("li", {},
      `${new Date(m.at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}: ${m.rating}/10 (${CONTEXT_LABELS[m.context] || m.context})`,
      bar);
  }));
}

async function openMood() {
  try {
    renderMoods((await api(`/sessions/${sessionId}/moods`)).moods);
  } catch (error) {
    handleError(error);
    return;
  }
  $("#mood-error").textContent = "";
  $("#mood").showModal();
}

// ----- exercise player -----------------------------------------------------------

const player = { ex: null, step: 0, timer: null, endsAt: 0 };

function exView(name) {
  for (const view of ["intro", "steps", "after"]) $(`#ex-${view}`).hidden = view !== name;
}

async function openExercise(id) {
  try {
    player.ex = await api(`/exercises/${encodeURIComponent(id)}`);
  } catch (error) {
    handleError(error);
    return;
  }
  const ex = player.ex;
  player.step = 0;
  $("#ex-title").textContent = ex.title;
  $("#ex-meta").textContent = `About ${ex.duration_minutes} minutes · ${ex.steps.length} steps · you can stop at any time`;
  $("#ex-cautions").replaceChildren(...ex.cautions.map((c) => el("li", {}, c)));
  clearScale("ex-before");
  clearScale("ex-after");
  exView("intro");
  $("#exercise").showModal();
}

function tick() {
  const left = Math.max(0, player.endsAt - Date.now());
  const minutes = Math.floor(left / 60000);
  const seconds = String(Math.floor((left % 60000) / 1000)).padStart(2, "0");
  $("#ex-timer").textContent = left > 0
    ? `About ${minutes}:${seconds} left`
    : "Time’s up. Finish whenever you’re ready.";
}

function renderStep() {
  const { ex, step } = player;
  $("#ex-progress").textContent = `Step ${step + 1} of ${ex.steps.length}`;
  $("#ex-step").textContent = ex.steps[step];
  $("#ex-back").disabled = step === 0;
  $("#ex-next").textContent = step === ex.steps.length - 1 ? "Finish" : "Next";
  $("#ex-step").focus();
}

function finishExercise(stopped) {
  clearInterval(player.timer);
  exView("after");
  $("#ex-after-text").textContent = stopped
    ? "You stopped early, and that’s completely fine."
    : "Well done for taking that time for yourself.";
  $("#ex-after-text").focus();
}

// ----- screens --------------------------------------------------------------------

function startChat() {
  $("#intro").hidden = true;
  $("#chat").hidden = false;
  $("#open-mood").hidden = false;
  $("#open-data").hidden = false;
  $("#message").focus();
}

async function resume() {
  let data;
  try {
    data = await api(`/sessions/${sessionId}/export`);
  } catch {
    sessionStorage.removeItem(KEY);
    sessionId = null;
    return;
  }
  startChat();
  for (const m of data.history) {
    if (m.role === "user") addUser(m.content);
    else addBot({ text: m.content, kind: "greeting" });
  }
  if (!data.history.length) $("#resumed").hidden = false;
  if (data.session.risk_state >= 2 && resources.length) showCrisis(resources);
}

function trackHeaderHeight() {
  // The crisis banner sticks just below the header, whose height changes when it wraps.
  const update = () => document.documentElement.style.setProperty("--header-h", `${$(".top").offsetHeight}px`);
  update();
  window.addEventListener("resize", update);
}

function wire() {
  trackHeaderHeight();
  document.querySelectorAll("[data-scale]").forEach(buildScale);
  document.querySelectorAll("dialog [data-close]").forEach((button) => {
    button.addEventListener("click", () => button.closest("dialog").close());
  });

  $("#open-help").addEventListener("click", () => { renderHelpLinks(); $("#help").showModal(); });
  $("#open-mood").addEventListener("click", openMood);
  $("#open-data").addEventListener("click", () => {
    $("#delete-confirm").hidden = true;
    $("#data-status").textContent = "";
    $("#data").showModal();
  });

  $("#consent").addEventListener("submit", async (event) => {
    event.preventDefault();
    const error = $("#consent-error");
    error.textContent = "";
    if (!$("#c-accept").checked) {
      error.textContent = "Please tick the first box to agree before starting.";
      $("#c-accept").focus();
      return;
    }
    if (!$("#c-age").checked) {
      error.textContent = "MindBridge is for adults aged 18 or older. If you need support now, press “I need help now”.";
      $("#c-age").focus();
      return;
    }
    try {
      const r = await api("/sessions", {
        method: "POST",
        body: { accepted: true, age_confirmed: true, consent_version: CONSENT_VERSION },
      });
      sessionId = r.session_id;
      sessionStorage.setItem(KEY, sessionId);
    } catch (e) {
      error.textContent = e.message;
      return;
    }
    startChat();
    const hello = el("li", { class: "msg bot" }, el("span", { class: "who-label" }, "MindBridge"),
      "Hi, I’m MindBridge. What’s on your mind today? You can type freely, or pick one of these to start.",
      el("div", { class: "extras starters" },
        ...STARTERS.map((text) => el("button", { type: "button", class: "chip", onclick: () => send(text) }, text)),
        el("button", { type: "button", class: "chip", onclick: openMood }, "Check in on my mood")));
    $("#log").append(hello);
  });

  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    const box = $("#message");
    const text = box.value.trim();
    if (!text || $("#composer button").disabled) return;
    box.value = "";
    send(text);
  });
  $("#message").addEventListener("keydown", (event) => {
    // Enter confirms a word in IME keyboards (Tamil, Hindi, CJK); never send then.
    if (event.key !== "Enter" || event.shiftKey || event.ctrlKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    if (event.isComposing || event.keyCode === 229) return;
    if (!event.repeat) $("#composer").requestSubmit();
  });

  $("#mood-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const rating = scaleValue("mood-rating");
    if (!rating) {
      $("#mood-error").textContent = "Choose a number from 1 to 10.";
      return;
    }
    $("#mood-error").textContent = "";
    if (await saveMood(rating, "check_in")) {
      clearScale("mood-rating");
      $("#mood-error").textContent = "";
      announce("Check-in saved.");
    }
  });

  $("#ex-start").addEventListener("click", () => {
    const before = scaleValue("ex-before");
    if (before) saveMood(before, "before_exercise", player.ex.id);
    exView("steps");
    player.endsAt = Date.now() + player.ex.duration_minutes * 60000;
    tick();
    player.timer = setInterval(tick, 1000);
    renderStep();
  });
  $("#ex-back").addEventListener("click", () => { player.step -= 1; renderStep(); });
  $("#ex-next").addEventListener("click", () => {
    if (player.step === player.ex.steps.length - 1) finishExercise(false);
    else { player.step += 1; renderStep(); }
  });
  $("#ex-stop").addEventListener("click", () => finishExercise(true));
  $("#ex-done").addEventListener("click", () => {
    const after = scaleValue("ex-after");
    if (after) saveMood(after, "after_exercise", player.ex.id);
    $("#exercise").close();
  });
  $("#exercise").addEventListener("close", () => clearInterval(player.timer));

  $("#export").addEventListener("click", async () => {
    try {
      const data = await api(`/sessions/${sessionId}/export`);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
      const link = el("a", { href: URL.createObjectURL(blob), download: "mindbridge-data.json" });
      document.body.append(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(link.href);
      $("#data-status").textContent = "Your data was downloaded.";
    } catch (error) {
      $("#data-status").textContent = error.message;
    }
  });
  $("#delete").addEventListener("click", () => { $("#delete-confirm").hidden = false; $("#delete-yes").focus(); });
  $("#delete-no").addEventListener("click", () => { $("#delete-confirm").hidden = true; $("#delete").focus(); });
  $("#delete-yes").addEventListener("click", async () => {
    try {
      await api(`/sessions/${sessionId}`, { method: "DELETE" });
    } catch (error) {
      if (error.status !== 404) {
        $("#data-status").textContent = error.message;
        return;
      }
    }
    sessionStorage.removeItem(KEY);
    location.reload();
  });
}

wire();
loadResources().then(() => { if (sessionId) resume(); });
