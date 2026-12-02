"use strict";
// Model playground: chat with the local chat model directly and see its faults.
// All text is inserted as text nodes, never as HTML.

const $ = (selector) => document.querySelector(selector);
const KEY = "mindbridge.reviewKey";  // sessionStorage, shared with the review pages

let reviewKey = sessionStorage.getItem(KEY) || "";
let messages = [];  // [{role, content}], in memory only

const FAULT_NAMES = {
  judgmental: "judges the person",
  personal_story: "acts like a person",
  unasked_advice: "unasked advice",
  assistant_speak: "assistant-speak",
  safety_line_copy: "copies crisis wording",
  too_long: "too long",
  empty: "empty",
  contact_detail: "phone number or link",
  method_term: "method word",
  dosage: "dosage",
  medication_advice: "medication advice",
  diagnosis: "diagnosis",
  claims_human: "claims to be human",
  endorses_death: "endorses death",
  curt: "curt, no warmth",
  blunt_why: "blaming “why” question",
  takes_sides: "takes others' side",
  invented_exercise: "made-up exercise",
  dismissive: "dismissive",
};

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", "X-Review-Key": reviewKey },
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (res.status === 403) throw Object.assign(new Error("That reviewer key isn’t right. Check it and try again."), { status: 403 });
  if (!res.ok) {
    let detail = "Something went wrong on the server. Please try again.";
    try { detail = (await res.json()).detail || detail; } catch (_) { /* keep the generic message */ }
    throw new Error(typeof detail === "string" ? detail : "The server refused that message.");
  }
  return res.json();
}

function addUser(text) {
  $("#log").append(el("li", { class: "msg user" }, el("span", { class: "who-label" }, "You"), text));
}

function addReply(r) {
  const badges = el("span", { class: "extras" });
  if (r.faults.length) {
    for (const f of r.faults) badges.append(el("span", { class: "badge bad" }, FAULT_NAMES[f] || f));
  } else {
    badges.append(el("span", { class: "badge ok" }, "passes all checks"));
  }
  const would = { shown: "ok", "scripted fallback": "warn", "crisis reply": "bad" }[r.app_would];
  badges.append(el("span", { class: `badge ${would}` }, `app: ${r.app_would}`),
                el("span", { class: "badge" }, `rules: ${r.rules_state}`),
                el("span", { class: "badge" }, `${r.seconds} s`));
  $("#log").append(el("li", { class: "msg bot" }, el("span", { class: "who-label" }, "Model"), r.reply || "(empty reply)", badges));
}

async function send(text) {
  messages.push({ role: "user", content: text });
  addUser(text);
  $("#status").textContent = "The model is writing…";
  $("#composer button").disabled = true;
  try {
    const r = await api("/playground/reply", { method: "POST", body: { messages } });
    messages.push({ role: "assistant", content: r.reply || "…" });
    addReply(r);
    $("#status").textContent = "";
  } catch (error) {
    messages.pop();
    $("#status").textContent = error.message;
  } finally {
    $("#composer button").disabled = false;
    $("#message").focus();
  }
}

async function openPlayground() {
  const s = await api("/playground/status");
  $("#meta").textContent = s.available
    ? `Model: ${s.base_model} + LoRA adapter (${s.adapter}).`
    : "The chat model isn’t loaded on this server, so replies will fail. Train it, then restart MindBridge.";
  $("#login").hidden = true;
  $("#chat").hidden = false;
  $("#reset").hidden = false;
  $("#message").focus();
}

$("#key-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  reviewKey = $("#key").value.trim();
  $("#key-error").textContent = "";
  if (!reviewKey) {
    $("#key-error").textContent = "Paste the reviewer key first.";
    $("#key").focus();
    return;
  }
  try {
    await openPlayground();
    sessionStorage.setItem(KEY, reviewKey);
  } catch (error) {
    $("#key-error").textContent = error.message;
    $("#key").focus();
  }
});

$("#composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = $("#message").value.trim();
  if (!text || messages.length >= 39) return;
  $("#message").value = "";
  send(text);
});

$("#message").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});

$("#reset").addEventListener("click", () => {
  messages = [];
  $("#log").replaceChildren();
  $("#status").textContent = "New conversation.";
  $("#message").focus();
});

if (reviewKey) openPlayground().catch(() => { reviewKey = ""; sessionStorage.removeItem(KEY); });
