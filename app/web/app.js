"use strict";
// MindBridge web interface (Phase 6). Plain DOM, no framework.
// Every piece of text from the server or the person is inserted as text, never as HTML.

const $ = (selector) => document.querySelector(selector);
const KEY = "mindbridge.session"; // sessionStorage: cleared when the tab closes
const PERSON_KEY = "mindbridge.person"; // localStorage: links this browser to its sleep records
const CONSENT_VERSION = "2026-12-draft";
const ANSWER_LABELS = { yes: "Yes", no: "No", not_sure: "Not sure", prefer_not_to_say: "I’d rather not say" };
const STARTERS = ["I’m feeling stressed", "I can’t sleep", "I’ve been feeling low", "I just want to talk"];
const MOOD_BANDS = ["very low", "low", "okay", "good", "very good"]; // 1-2, 3-4, 5-6, 7-8, 9-10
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
    throw new Error("Can’t reach MindBridge right now. If you need help, press “Get support”.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const error = new Error(
      res.status === 429
        ? "You’re sending messages quickly. Please wait a moment. The “Get support” button always works."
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
    const data = await api("/resources");
    resources = data.resources;
    if (data.demo) $(".foot p").textContent = "Demo mode · the AI answers freely and can be wrong · not clinically reviewed · not a medical device";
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

// Numbers appear inside the reply, never as a banner. "quiet": a small soft card
// (possible risk); "prominent": normal-size call buttons (danger right now).
function numbersBlock(reply) {
  if (reply.resources_style === "prominent") {
    return el("ul", { class: "links call-options", "aria-label": "Numbers you can call now" },
      ...reply.resources.map(resourceItem));
  }
  const card = el("div", { class: "help-card" });
  if (reply.resources_note) card.append(el("p", {}, reply.resources_note));
  for (const r of reply.resources) {
    const label = r.type === "emergency" ? "Emergency" : r.name.split(" (")[0].replace(" National Mental Health Helpline", "");
    card.append(el("a", { href: r.call_uri }, el("span", {}, label), " ", el("strong", {}, r.number)));
  }
  return card;
}

// ----- conversation -----------------------------------------------------------

function stamp(at = new Date()) {
  return el("time", { class: "stamp", datetime: at.toISOString() },
    at.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }));
}

function addUser(text, when = new Date()) {
  const li = el("li", { class: "msg user" }, el("span", { class: "who-label" }, "You: "), text);
  if (when) li.append(stamp(when));
  $("#log").append(li);
  li.scrollIntoView({ block: "nearest" });
}

function addBot(reply) {
  const crisis = Boolean(reply.resources && reply.resources.length);
  const li = el("li", { class: "msg bot" },
    el("span", { class: "who-label" }, "MindBridge: "), el("span", { lang: reply.language }, reply.text));
  if (reply.original) li.append(showEnglish(reply.original));
  if (crisis) li.append(numbersBlock(reply));
  else if (reply.resources_note) li.append(el("p", { class: "support-hint" }, reply.resources_note));
  if (reply.saved) li.append(savedNote(reply.saved));
  if (reply.safety_question) li.append(safetyQuestion(reply));
  if (reply.exercise_id) li.append(exerciseCard(reply.exercise_id));
  if (reply.quick_replies && reply.quick_replies.length) {
    li.append(el("div", { class: "extras quick" },
      ...reply.quick_replies.map((text) => el("button", { type: "button", class: "chip", onclick: () => send(text) }, text))));
  }
  if (reply.kind !== "greeting" && reply.kind !== "small_talk") li.append(feedbackRow(reply, crisis));
  if (!reply.resumed) li.append(stamp());
  $("#log").append(li);
  li.scrollIntoView({ block: "nearest" });
}

// ----- sleep and habits --------------------------------------------------------

const HABITS = {
  bed_time: (v) => `bed ${v}`, wake_time: (v) => `woke ${v}`, sleep_minutes: (v) => `slept ${duration(v)}`,
  awakenings: (v) => `woke up ${v}×`, sleep_quality: (v) => `sleep rated ${v}/5`, nap_minutes: (v) => `napped ${duration(v)}`,
  caffeine_cups: (v) => `${v} coffee or tea`, last_caffeine_time: (v) => `last one ${v}`,
  exercise_minutes: (v) => `exercise ${duration(v)}`, screen_in_bed: (v) => (v ? "phone in bed" : "no phone in bed"),
};

function duration(minutes) {
  const h = Math.floor(minutes / 60), m = minutes % 60;
  return [h && `${h} h`, (m || !h) && `${m} min`].filter(Boolean).join(" ");
}

function describe(fields) {
  return Object.keys(HABITS).filter((k) => k in fields).map((k) => HABITS[k](fields[k])).join(", ");
}

function dayName(date) {
  return new Date(`${date}T12:00`).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });
}

function savedNote(saved) {
  return el("p", { class: "saved" }, `Saved for ${dayName(saved.date)}: ${describe(saved.fields)} `,
    el("button", { type: "button", class: "link", onclick: () => openSleep(saved.date) }, "Correct it"));
}

function renderDays(days) {
  $("#sleep-empty").hidden = days.length > 0;
  $("#sleep-days").replaceChildren(...days.map((day) => {
    const total = day.slept != null && !("sleep_minutes" in day.fields) ? ` (${duration(day.slept)} in bed)` : "";
    return el("li", {}, el("span", {}, el("strong", {}, dayName(day.date)), ` ${describe(day.fields)}${total}`),
      el("button", { type: "button", class: "link", "aria-label": `Edit ${dayName(day.date)}`, onclick: () => fillDay(day.date, day.fields) }, "Edit"));
  }));
}

function fillDay(date, fields = {}) {
  const form = $("#sleep-form");
  form.reset();
  $("#habit-date").value = date;
  for (const [name, value] of Object.entries(fields)) form.elements[name].value = String(value);
  $("#sleep-status").textContent = "";
  $("#habit-date").focus();
}

async function openSleep(date) {
  try {
    const { days } = await api(`/sessions/${sessionId}/habits`);
    renderDays(days);
    const now = new Date();
    const today = new Date(now - now.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
    $("#habit-date").max = today;
    const wanted = typeof date === "string" ? date : today;
    $("#sleep").showModal();
    fillDay(wanted, (days.find((d) => d.date === wanted) || {}).fields);
  } catch (error) {
    handleError(error);
  }
}

async function openDay(date) {
  // Load what is saved for the chosen day, so saving never wipes fields that weren't on screen.
  try {
    const { days } = await api(`/sessions/${sessionId}/habits`);
    fillDay(date, (days.find((d) => d.date === date) || {}).fields);
  } catch (error) {
    $("#sleep-status").textContent = error.message;
  }
}

async function saveDay(event) {
  event.preventDefault();
  const body = {};
  for (const input of $("#sleep-form").querySelectorAll("[name]")) {
    if (input.value === "") continue;
    body[input.name] = input.type === "number" ? Number(input.value)
      : input.name === "screen_in_bed" ? input.value === "true" : input.value.slice(0, 5);
  }
  try {
    const { days } = await api(`/sessions/${sessionId}/habits/${$("#habit-date").value}`, { method: "PUT", body });
    renderDays(days);
    $("#sleep-status").textContent = Object.keys(body).length ? "Saved." : "That day was removed.";
  } catch (error) {
    $("#sleep-status").textContent = error.message;
  }
}

function showEnglish(text) {
  const english = el("p", { class: "saved", lang: "en", hidden: true }, text);
  const button = el("button", { type: "button", class: "link", "aria-expanded": "false", onclick: () => {
    english.hidden = !english.hidden;
    button.setAttribute("aria-expanded", String(!english.hidden));
    button.textContent = english.hidden ? "Show English" : "Hide English";
  } }, "Show English");
  return el("div", {}, button, english);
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
  document.querySelectorAll(".quick").forEach((row) => row.remove());
  $("#welcome").hidden = true;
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
  const labels = reply.safety_labels || {};
  for (const answer of reply.safety_options) {
    const label = labels[answer] || ANSWER_LABELS[answer] || answer;
    row.append(el("button", {
      type: "button", class: "chip",
      onclick: () => answerSafety(answer, row, label),
    }, label));
  }
  fieldset.append(row);
  box.append(fieldset);
  return box;
}

async function answerSafety(answer, row, label) {
  const buttons = row.querySelectorAll("button");
  buttons.forEach((b) => { b.disabled = true; });
  addUser(label || ANSWER_LABELS[answer]);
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
  if (reply.kind === "listen" || reply.kind === "offer" || reply.kind === "model") {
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
  const card = el("div", { class: "exercise-card" }, title);
  card.append(el("div", { class: "row tight" },
    el("button", { type: "button", class: "primary", onclick: () => openExercise(id) }, "Try it"),
    // Not now is not "it didn't help": nothing is sent, nothing is learned.
    el("button", { type: "button", class: "link", onclick: () => { card.remove(); announce("Okay, maybe later."); } }, "Maybe later")));
  return card;
}

// ----- rating scales ------------------------------------------------------------

// A small face per band, drawn as SVG (decorative: the number and the legend carry the meaning).
function face(band) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "face");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const mouths = ["M8 17q4-4 8 0", "M8 16q4-2 8 0", "M8 15h8", "M8 14q4 2.5 8 0", "M7.5 13.5q4.5 4 9 0"];
  for (const [tag, attrs] of [
    ["circle", { cx: 12, cy: 12, r: 10 }],
    ["circle", { cx: 9, cy: 10, r: 1.1, fill: "currentColor" }],
    ["circle", { cx: 15, cy: 10, r: 1.1, fill: "currentColor" }],
    ["path", { d: mouths[band] }],
  ]) {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries({ fill: "none", stroke: "currentColor", "stroke-width": 1.6,
      "stroke-linecap": "round", ...attrs })) node.setAttribute(k, v);
    svg.append(node);
  }
  return svg;
}

function buildScale(container) {
  const name = container.dataset.scale;
  for (let i = 1; i <= 10; i++) {
    const band = Math.floor((i - 1) / 2);
    container.append(el("label", { class: `band-${band + 1}`, title: MOOD_BANDS[band] },
      el("input", { type: "radio", name, value: String(i), "aria-label": `${i}, ${MOOD_BANDS[band]}` }),
      face(band), el("span", {}, String(i))));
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

const player = { ex: null, step: 0, timer: null, endsAt: 0, breath: null };

// Breathing exercises: a circle grows for 4 seconds and shrinks for 6, matching the steps' counts.
function startBreathing() {
  const word = $("#ex-breath-word");
  let inhale = true;
  word.textContent = "Breathe in";
  const flip = () => {
    inhale = !inhale;
    word.textContent = inhale ? "Breathe in" : "Breathe out";
    player.breath = setTimeout(flip, inhale ? 4000 : 6000);
  };
  player.breath = setTimeout(flip, 4000);
}

function stopBreathing() {
  clearTimeout(player.breath);
  player.breath = null;
}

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
  stopBreathing();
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
  $("#open-sleep").hidden = false;
  $("#message").focus();
}

function showWelcome() {
  const hour = new Date().getHours();
  $("#welcome-title").textContent = hour < 5 ? "Still up? I’m here." : hour < 12 ? "Good morning"
    : hour < 17 ? "Good afternoon" : "Good evening";
  $("#starters").replaceChildren(...STARTERS.map((text) =>
    el("button", { type: "button", class: "chip", onclick: () => send(text) }, text)));
  $("#welcome").hidden = false;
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
    if (m.role === "user") addUser(m.content, null); // times of earlier messages aren't kept
    else addBot({ text: m.shown || m.content, kind: "greeting", resumed: true });
  }
  if (!data.history.length) $("#resumed").hidden = false;
  if (data.reminder) addBot({ ...data.reminder, resumed: true }); // a reload must not hide the numbers in a crisis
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
  $("#open-sleep").addEventListener("click", openSleep);
  $("#sleep-form").addEventListener("submit", saveDay);
  $("#sleep-form").addEventListener("input", () => { $("#sleep-status").textContent = ""; }); // "Saved." is about the last save
  $("#habit-date").addEventListener("change", () => {
    if ($("#habit-date").value) openDay($("#habit-date").value);
  });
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
      error.textContent = "MindBridge is for adults aged 18 or older. If you need support now, press “Get support”.";
      $("#c-age").focus();
      return;
    }
    let opening;
    try {
      const r = await api("/sessions", {
        method: "POST",
        body: { accepted: true, age_confirmed: true, consent_version: CONSENT_VERSION,
                person: localStorage.getItem(PERSON_KEY) || undefined },
      });
      sessionId = r.session_id;
      sessionStorage.setItem(KEY, sessionId);
      localStorage.setItem(PERSON_KEY, r.person);
      opening = r.opening;
    } catch (e) {
      error.textContent = e.message;
      return;
    }
    startChat();
    showWelcome();
    addBot(opening); // MindBridge starts the conversation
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
    const breathing = player.ex.category === "breathing";
    $("#ex-breath").hidden = !breathing;
    if (breathing) startBreathing();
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
  $("#exercise").addEventListener("close", () => { clearInterval(player.timer); stopBreathing(); });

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
    localStorage.removeItem(PERSON_KEY);
    location.reload();
  });
}

wire();
loadResources().then(() => { if (sessionId) resume(); });
