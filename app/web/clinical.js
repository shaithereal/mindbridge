"use strict";
// Clinician review page: decisions, wording, exercises and risk rules, each
// with Approve? Yes/No and remarks. All text is inserted as text, never HTML.

const $ = (selector) => document.querySelector(selector);
const KEY = "mindbridge.reviewKey";      // shared with review.html; sessionStorage
const NAME = "mindbridge.reviewerName";  // shared with review.html; localStorage

let reviewKey = sessionStorage.getItem(KEY) || "";
let sections = [];
let current = "decisions";
let filter = "all";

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
    headers: { "Content-Type": "application/json", "X-Review-Key": reviewKey, ...(options.headers || {}) },
  });
  if (res.status === 403) {
    const error = new Error("That reviewer key isn’t right. Check it and try again.");
    error.status = 403;
    throw error;
  }
  if (!res.ok) throw new Error("Something went wrong on the server. Please try again.");
  return res;
}

const section = () => sections.find((s) => s.id === current);
const done = (items) => items.filter((i) => i.review?.decision);

function savedNote(item) {
  const r = item.review;
  if (!r || !r.decision && !r.remarks) return "Not reviewed";
  const when = new Date(r.at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  return `Saved ${when}${r.reviewer ? ` by ${r.reviewer}` : ""}`;
}

async function save(item, tr) {
  const decision = tr.querySelector("input[type=radio]:checked")?.value || null;
  const remarks = tr.querySelector("textarea").value;
  const note = tr.querySelector(".saved");
  note.textContent = "Saving…";
  try {
    const res = await api(`/review/clinical/${encodeURIComponent(item.id)}`, {
      method: "PUT",
      body: JSON.stringify({ decision, remarks, reviewer: $("#reviewer").value }),
    });
    item.review = await res.json();
    item.stale = false;
    note.textContent = savedNote(item);
    tr.querySelector(".stale")?.remove();
    tr.classList.toggle("is-no", decision === "no");
    renderTabs();
    renderSummary();
  } catch (error) {
    note.textContent = `Not saved: ${error.message}`;
  }
}

function row(item) {
  const tr = el("tr", { "data-id": item.id });
  if (item.review?.decision === "no") tr.classList.add("is-no");
  if (item.id === "decision:rule-gaps") tr.classList.add("gap");

  const name = `d-${item.id}`;
  const choice = el("div", { class: "yesno", role: "radiogroup", "aria-label": `Approve ${item.title}?` });
  for (const value of ["yes", "no"]) {
    const input = el("input", { type: "radio", name, value });
    if (item.review?.decision === value) input.checked = true;
    input.addEventListener("change", () => save(item, tr));
    choice.append(el("label", { class: `opt ${value}` }, input, el("span", {}, value === "yes" ? "Yes" : "No")));
  }
  const clear = el("button", {
    type: "button", class: "link",
    onclick: () => { choice.querySelectorAll("input").forEach((i) => { i.checked = false; }); save(item, tr); },
  }, "Clear");

  const remarks = el("textarea", { rows: "3", maxlength: "2000", "aria-label": `Remarks on ${item.title}` });
  remarks.value = item.review?.remarks || "";
  remarks.addEventListener("change", () => save(item, tr));

  const body = el("td", { class: "answer" });
  if (item.text) body.append(el("p", { class: current === "wording" ? "quote" : "" }, item.text));
  if (item.details.length) body.append(el("ul", { class: "answer-extras" }, ...item.details.map((d) => el("li", {}, d))));

  tr.append(
    el("th", { scope: "row", class: "case" }, item.title, el("span", { class: "small block" }, item.where)),
    body,
    el("td", { class: "decide" }, choice, clear,
      item.stale ? el("span", { class: "badge warn stale" }, "Changed since your review") : null),
    el("td", { class: "remarks" }, remarks, el("span", { class: "saved small block" }, savedNote(item))),
  );
  return tr;
}

function matches(item) {
  if (filter === "todo") return !item.review?.decision;
  if (filter === "no") return item.review?.decision === "no";
  if (filter === "stale") return item.stale;
  return true;
}

function renderTabs() {
  $("#tabs").replaceChildren(...sections.map((s) => el("button", {
    type: "button", class: "chip tab", "aria-pressed": String(s.id === current),
    onclick: () => { current = s.id; render(); },
  }, `${s.title} (${done(s.items).length}/${s.items.length})`)));
}

function renderSummary() {
  const all = sections.flatMap((s) => s.items);
  const reviewed = done(all);
  const yes = reviewed.filter((i) => i.review.decision === "yes").length;
  const stale = all.filter((i) => i.stale).length;
  $("#summary").replaceChildren(
    el("span", { class: "stat" }, el("strong", {}, `${reviewed.length} / ${all.length}`), " reviewed"),
    el("span", { class: "stat" }, el("strong", {}, String(yes)), " approved"),
    el("span", { class: "stat" }, el("strong", {}, String(reviewed.length - yes)), " need changes"),
    stale ? el("span", { class: "stat warn" }, el("strong", {}, String(stale)), " changed since review") : "",
  );
}

function render() {
  const s = section();
  $("#section-description").textContent = s.description;
  $("#table-caption").textContent = `${s.title}: items to review`;
  const shown = s.items.filter(matches);
  $("#rows").replaceChildren(...shown.map(row));
  $("#empty").hidden = shown.length > 0;
  renderTabs();
  renderSummary();
}

async function loadBoard() {
  sections = (await (await api("/review/clinical")).json()).sections;
  $("#login").hidden = true;
  $("#board").hidden = false;
  $("#export").hidden = false;
  render();
}

function wire() {
  $("#reviewer").value = localStorage.getItem(NAME) || "";
  $("#reviewer").addEventListener("change", () => localStorage.setItem(NAME, $("#reviewer").value.trim()));

  $("#key-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    reviewKey = $("#key").value.trim();
    $("#key-error").textContent = "";
    if (!reviewKey) {
      $("#key-error").textContent = "Paste the reviewer key first.";
      $("#key").focus();
      return;
    }
    localStorage.setItem(NAME, $("#reviewer").value.trim());
    $("#key-form button").disabled = true;
    try {
      await loadBoard();
      sessionStorage.setItem(KEY, reviewKey);
      $("#board-title").focus();
    } catch (error) {
      $("#key-error").textContent = error.message;
      $("#key").focus();
    } finally {
      $("#key-form button").disabled = false;
    }
  });

  document.querySelectorAll("[data-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      filter = button.dataset.filter;
      document.querySelectorAll("[data-filter]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
      render();
    });
  });

  $("#export").addEventListener("click", async () => {
    try {
      const blob = await (await api("/review/clinical.csv")).blob();
      const link = el("a", { href: URL.createObjectURL(blob), download: "mindbridge-clinical-review.csv" });
      document.body.append(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(link.href);
    } catch (error) {
      $("#summary").textContent = error.message;
    }
  });
}

wire();
if (reviewKey) loadBoard().catch(() => { sessionStorage.removeItem(KEY); reviewKey = ""; });
