"use strict";

const el = id => document.getElementById(id);
const form = el("brief");
const textFields = ["format", "topic", "target_words", "audience", "style", "context", "confidential_context", "preset", "round_policy", "mode", "reviewer", "research_llm"];
const viewButtons = [...document.querySelectorAll("[data-view]")];
let reviewerExplicit = false;
let researchLlmExplicit = false;
let run = null;
let result = null;
let resultId = null;
let resultRevision = 0;
let submitting = false;
let generation = 0;
let timer;
let downloadUrl;
let restored = false;
let pinnedResult = false;
let reconnectLive = false;
let selectionTicket = 0;
let currentWriting = null;
let lastHistory = [];
// An already running studio may still serve the previous asset manifest.
const room = typeof swarmRoom === "undefined" ? null : swarmRoom;
if (!room) {
  el("room-topic").textContent = "Swarm room";
  el("room-brief").textContent = "Restart the studio server to enable live activity.";
}

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function closeDraftPreview() {
  el("draft-preview").hidden = true;
  el("manuscript-original").hidden = false;
}
function openDraftPreview(lane, name) {
  openView("manuscript");
  const heading = lane.text.match(/^#\s+([^\n]+)(?:\n|$)/);
  el("draft-caption").textContent = "Round " + lane.round + " · " + name;
  el("draft-heading").textContent = heading?.[1] || (lane.id == null ? "Working draft" : "Draft " + (lane.id + 1));
  el("draft-body").replaceChildren(manuscriptBody(heading ? lane.text.slice(heading[0].length) : lane.text));
  el("manuscript-original").hidden = true;
  el("draft-preview").hidden = false;
  el("draft-return").focus();
}
el("draft-return").addEventListener("click", () => openView("swarm-room"));
function chooseView(view) {
  closeDraftPreview();
  for (const button of viewButtons) {
    const selected = button.dataset.view === view;
    button.setAttribute("aria-pressed", String(selected));
    el(button.dataset.view).hidden = !selected;
  }
  if (view === "swarm-room") room?.show();
}
function openView(view) {
  chooseView(view);
  history.replaceState(null, "", "#" + view);
}
function restoreView() {
  const view = location.hash.slice(1);
  chooseView(viewButtons.some(btn => btn.dataset.view === view) ? view : "manuscript");
}
viewButtons.forEach(button => button.addEventListener("click", () => openView(button.dataset.view)));
window.addEventListener("hashchange", restoreView);
restoreView();
el("read-more").addEventListener("click", event => {
  const expanded = el("ending").hidden;
  el("ending").hidden = !expanded;
  event.currentTarget.setAttribute("aria-expanded", String(expanded));
  event.currentTarget.textContent = expanded ? "Show less ↑" : "Read full essay ↓";
});
const exampleWords = [...el("body").querySelectorAll("p")].map(p => p.textContent).join(" ").trim().split(/\s+/).length;
el("metadata").textContent = `${exampleWords} words · Persuasive · For city residents`;

function briefPayload() {
  const values = Object.fromEntries(textFields.map(key => [key, form.elements[key] ? form.elements[key].value.trim() : ""]));
  if (!values.round_policy) delete values.round_policy;
  values.target_words = Number(values.target_words);
  values.research = Boolean(form.elements.research.checked);
  return values;
}
function loadBrief(values) {
  for (const key of textFields) {
    if (values[key] !== undefined && form.elements[key]) form.elements[key].value = values[key];
  }
  if (values.research !== undefined && form.elements.research) {
    form.elements.research.checked = Boolean(values.research);
  }
  if (values.reviewer !== undefined && form.elements.reviewer) reviewerExplicit = true;
  if (values.research_llm !== undefined && form.elements.research_llm) researchLlmExplicit = true;
}
try {
  const saved = JSON.parse(sessionStorage.getItem("conclave.brief"));
  if (saved) { loadBrief(saved); restored = true; }
} catch { /* Storage is optional. */ }
form.addEventListener("input", event => {
  event.target.setCustomValidity("");
  if (event.target.name === "reviewer") reviewerExplicit = true;
  if (event.target.name === "research_llm") researchLlmExplicit = true;
  try { sessionStorage.setItem("conclave.brief", JSON.stringify(briefPayload())); } catch { /* Private browsing. */ }
});

function appendInline(parent, text) {
  const tokens = /(\*\*[^*\n]+\*\*|\*[^*\n]+\*|`[^`\n]+`|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\))/g;
  for (const part of text.split(tokens)) {
    if (part.startsWith("**") && part.endsWith("**")) parent.append(node("strong", part.slice(2, -2)));
    else if (part.startsWith("*") && part.endsWith("*")) parent.append(node("em", part.slice(1, -1)));
    else if (part.startsWith("`") && part.endsWith("`")) parent.append(node("code", part.slice(1, -1)));
    else {
      const link = part.match(/^\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)$/);
      if (link) {
        const a = node("a", link[1]);
        a.href = link[2]; a.target = "_blank"; a.rel = "noopener noreferrer";
        parent.append(a);
      } else parent.append(document.createTextNode(part));
    }
  }
}

function parseTableRow(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
}

function manuscriptBody(text) {
  const fragment = document.createDocumentFragment();
  const lines = text.split(/\r?\n/);
  let paragraph = [], list = null, code = null;

  function flush() {
    if (paragraph.length) {
      const p = node("p"); appendInline(p, paragraph.join(" ")); fragment.append(p);
    }
    paragraph = []; list = null;
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.trimStart().startsWith("```")) {
      flush();
      if (code) code = null;
      else { code = node("pre"); fragment.append(code); }
      continue;
    }
    if (code) { code.append(document.createTextNode(line + "\n")); continue; }
    if (!line.trim()) { flush(); continue; }
    if (/^\s*(?:---+|===+|\*\*\*+)\s*$/.test(line)) {
      flush();
      fragment.append(node("hr"));
      continue;
    }
    // Pipe tables: header line followed by | --- | --- | separator.
    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1])) {
      flush();
      const table = node("table");
      const thead = node("thead");
      const trHead = node("tr");
      for (const h of parseTableRow(line)) {
        const th = node("th"); appendInline(th, h); trHead.append(th);
      }
      thead.append(trHead);
      table.append(thead);
      const tbody = node("tbody");
      i += 2;
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const tr = node("tr");
        for (const cell of parseTableRow(lines[i])) {
          const td = node("td"); appendInline(td, cell); tr.append(td);
        }
        tbody.append(tr);
        i++;
      }
      i--;
      table.append(tbody);
      fragment.append(table);
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)/);
    const item = line.match(/^\s*([-*+]\s+|\d+[.)]\s+)(.+)/);
    if (heading || line.startsWith("> ")) {
      flush();
      const block = node(heading ? "h" + Math.min(5, heading[1].length + 1) : "blockquote");
      appendInline(block, heading ? heading[2] : line.slice(2));
      fragment.append(block);
    } else if (item) {
      const tag = /^\d/.test(item[1]) ? "ol" : "ul";
      if (!list || list.localName !== tag) { flush(); list = node(tag); fragment.append(list); }
      const li = node("li"); appendInline(li, item[2]); list.append(li);
    } else {
      list = null;
      paragraph.push(line.trim());
    }
  }
  flush();
  return fragment;
}

function candidateRecordStats(data) {
  const wins = new Map(), played = new Map();
  for (const c of data.candidates) { wins.set(c.id, 0); played.set(c.id, 0); }
  for (const pair of data.comparisons || []) {
    played.set(pair.first, (played.get(pair.first) || 0) + 1);
    played.set(pair.second, (played.get(pair.second) || 0) + 1);
    if (pair.margin > 0) wins.set(pair.first, (wins.get(pair.first) || 0) + 1);
    else if (pair.margin < 0) wins.set(pair.second, (wins.get(pair.second) || 0) + 1);
  }
  return { wins, played };
}

function formatMem(bytes) {
  if (!bytes) return "";
  return `${(bytes / (1024 ** 3)).toFixed(1)} GB peak`;
}

function recordRound(rounds, event) {
  if (event.kind === "review" && event.matchups?.length) {
    rounds.set(event.round, startPairReview(event, id => ({id, name:"Draft " + (id + 1)})));
    return true;
  }
  const round = rounds.get(event.round);
  if (!round) return false;
  if (event.kind === "review_reads") applyReviewReads(round, event);
  else if (event.kind === "review_complete") {
    round.complete = true;
    round.selected = event.selected;
  } else if (event.kind === "round_decision") {
    round.decision = event;
  } else if (event.kind === "winner") round.selected = event.id;
  else return false;
  return true;
}

function showRounds(rounds) {
  const section = el("review-rounds");
  const openRounds = new Map([...section.children].map(item => [item.dataset.round, item.open]));
  const focusedRound = section.contains(document.activeElement) && document.activeElement.closest("details")?.dataset.round;
  section.replaceChildren(...Array.from(rounds, ([number, round]) => {
    const details = node("details");
    details.dataset.round = number;
    details.open = openRounds.get(String(number)) ?? (rounds.size === 1);
    const total = round.pairs.length * 2;
    const selection = Number.isInteger(round.selected) ? ` · Draft ${round.selected + 1} selected` : "";
    const decisionTag = round.decision
      ? (round.decision.action === "stop" ? " · Stopped" : ` · Continuing to round ${number + 1}`)
      : "";
    details.append(node("summary", `Round ${number}${selection}${decisionTag} · ${round.readCount} of ${total} reads complete`));
    const table = node("table"), head = table.createTHead().insertRow(), body = table.createTBody();
    table.setAttribute("aria-label", "Round " + number + " pair results");
    for (const title of ["Draft pair", "Result"]) {
      const th = node("th", title); th.scope = "col"; head.append(th);
    }
    for (const pair of round.pairs) {
      const row = body.insertRow();
      row.insertCell().textContent = pair.drafts.map(draft => draft.name).join(" × ");
      let verdict = pair.orders.every(order => order === "queued") ? "Queued" : "In progress";
      if (Number.isFinite(pair.margin)) {
        verdict = pair.margin === 0 ? "Tie" : pair.drafts[pair.margin > 0 ? 0 : 1].name + " preferred";
      } else if (round.complete) verdict = "No recorded preference";
      row.insertCell().textContent = verdict;
    }
    details.append(table);
    if (round.decision?.summary) {
      const note = node("p", round.decision.summary);
      note.className = "round-decision-note";
      details.append(note);
    }
    return details;
  }));
  if (focusedRound) [...section.children].find(item => item.dataset.round === focusedRound)?.firstElementChild.focus({preventScroll:true});
}

function showWritingRun(request, journal) {
  const topic = request.brief.topic.trim().split("\n")[0];
  const heading = topic.length > 120 ? topic.slice(0,117).trimEnd() + "…" : topic;
  const reset = currentWriting?.id !== request.id || (journal && journal.start !== currentWriting.after);
  if (reset) {
    closeDraftPreview();
    currentWriting = {id:request.id, after:0, draft:null, lanes:new Map(), candidates:new Map(), rounds:new Map(), selectedRound:null};
    result = resultId = null;
    resultRevision = 0;
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = null;
    el("copy").hidden = el("read-more").hidden = el("warning").hidden = true;
    el("copy-status").textContent = el("warning").textContent = "";
    el("body").replaceChildren();
    el("review-body").replaceChildren();
    el("review-rounds").replaceChildren();
    el("review-title").textContent = heading;
  }
  let draftChanged = reset, reviewChanged = false;
  const view = currentWriting;
  for (const event of journal?.events || []) {
    view.after++;
    if (event.kind === "text" || event.kind === "candidate") {
      const key = event.round + "/" + event.group;
      let lane = view.lanes.get(key);
      if (event.kind === "candidate") {
        if (lane && Number.isInteger(event.id)) {
          lane.id = event.id;
          view.candidates.set(event.id, lane);
        }
      } else {
        if (!lane) {
          lane = {round:event.round, group:event.group, text:""};
          view.lanes.set(key, lane);
        }
        lane.text = event.replace ? event.text : lane.text + event.text;
        if (!view.draft && lane.text) view.draft = lane;
        if (view.draft === lane) draftChanged = true;
      }
    } else if (event.kind.startsWith("review") || event.kind === "winner" || event.kind === "round_decision") {
      reviewChanged = recordRound(view.rounds, event) || reviewChanged;
      const selection = event.kind === "round_decision" ? null : view.candidates.get(event.kind === "winner" ? event.id : event.selected);
      if (selection) {
        view.draft = selection;
        view.selectedRound = event.round;
        draftChanged = true;
      }
    }
  }
  if (result) return;
  if (reviewChanged) showRounds(view.rounds);
  const {draft} = view;
  if (draftChanged) {
    const text = draft?.text.trim() || "";
    const title = text.match(/^#\s+([^\n]+)(?:\n|$)/);
    el("title").textContent = title?.[1] || heading;
    el("format-label").textContent = request.brief.format;
    el("body").replaceChildren(manuscriptBody(title ? text.slice(title[0].length) : text));
  }
  const stopped = request.status === "stopped" || request.status === "failed";
  const status = {stopped:"Run stopped", failed:"Run failed", stopping:"Stopping", complete:"Loading manuscript"}[request.status];
  el("badge").textContent = status || (view.selectedRound ? "Round selection" : draft ? "Working draft" : "Writing");
  el("metadata").textContent = view.selectedRound ? `Draft ${draft.id + 1} · Selected after round ${view.selectedRound}` : draft
    ? `Working draft · Round ${draft.round} · Writer ${draft.group + 1}`
    : stopped ? "This request ended before a manuscript was selected." : "Waiting for the first draft.";
  const reviewStatus = el("review-progress");
  reviewStatus.hidden = false;
  reviewStatus.textContent = stopped ? (request.error || status) :
    view.rounds.size ? request.progress : "Waiting for drafts to review.";
}

function showResult(data, badgeText = "Selected draft") {
  closeDraftPreview();
  const choice = data.candidates.find(c => c.id === data.winner) || data.candidates[0];
  const cfg = data.configuration || {};
  const inputs = cfg.writing_brief || { format: "Manuscript", topic: data.problem || "Result", style: "Direct", audience: "Readers", target_words: choice.body_words || 0 };
  const title = data.answer.trim().match(/^#\s+([^\n]+)(?:\n|$)/);
  el("format-label").textContent = inputs.format;
  el("title").replaceChildren();
  appendInline(el("title"), title ? title[1] : inputs.topic);
  const words = choice.body_words ?? data.answer.trim().split(/\s+/).length;
  el("metadata").textContent = `${words} words · ${inputs.style} · For ${inputs.audience}`;
  el("body").replaceChildren(manuscriptBody(title ? data.answer.trim().slice(title[0].length) : data.answer));
  el("badge").textContent = badgeText;

  const notices = [];
  if (choice.hit_limit) notices.push("This manuscript reached its output limit and may be incomplete.");
  if (inputs.target_words && Math.abs(words - inputs.target_words) > Math.max(1, Math.floor(inputs.target_words / 10))) {
    notices.push(`The brief requested ${inputs.target_words} body words. This draft has ${words}.`);
  }
  if ((choice.citation_errors || []).length) {
    notices.push(...choice.citation_errors);
  }
  const snaps = data.evidence_snapshots || [];
  const totalEvidenceRecords = snaps.reduce((sum, s) => sum + ((s.records || []).length), 0);
  if (cfg.research && snaps.length && totalEvidenceRecords === 0) {
    notices.push(
      "Public web research returned no sources for this run (search provider may be rate-limited or unavailable). " +
      "This manuscript was drafted without external evidence."
    );
  }
  el("warning").textContent = notices.join(" ");
  el("warning").hidden = !notices.length;
  el("copy").hidden = false;
  el("copy-status").textContent = "";
  el("read-more").hidden = true;

  // Build Editorial Review tab
  el("review-title").textContent = "Inside this draft";
  el("review-progress").hidden = true;
  const roundReviews = new Map();
  for (const event of data.activity || []) {
    if (event.kind.startsWith("review") || event.kind === "winner" || event.kind === "round_decision") recordRound(roundReviews, event);
  }
  showRounds(roundReviews);
  const notes = el("review-body");
  notes.className = "review-section";
  notes.replaceChildren();

  const tel = node("div");
  tel.className = "telemetry";
  const reviewerTag = cfg.reviewer === "judge"
    ? `Reviewer: ${cfg.review_model || "local-judge"} (local CoT)`
    : cfg.reviewer === "gemini"
      ? `Reviewer: ${cfg.review_model || "gemini-4-neon"}`
      : (cfg.reviewer ? "Reviewer: local self-review" : null);
  const roundsCompleted = cfg.rounds_completed || Math.max(0, ...(data.candidates || []).map(c => c.round || 0));
  const roundBudget = cfg.round_budget || {};
  const roundsTag = roundsCompleted
    ? (cfg.round_policy === "adaptive" && roundBudget.max_rounds
      ? `${roundsCompleted}/${roundBudget.max_rounds} rounds (adaptive)`
      : `${roundsCompleted} ${roundsCompleted === 1 ? "round" : "rounds"}`)
    : null;
  const parts = [
    cfg.backend ? `${cfg.backend}` : null,
    reviewerTag,
    roundsTag,
    data.seconds ? `${data.seconds.toFixed(1)}s total` : null,
    formatMem(data.peak_memory_bytes) || null,
    `${data.candidates.length} distinct drafts`,
    data.latent_agent_steps ? `${data.latent_agent_steps} latent steps` : null,
  ].filter(Boolean);
  for (const item of parts) tel.append(node("span", item));
  notes.append(tel);

  if (data.editorial_note) {
    notes.append(node("h3", "Editor's reading"), manuscriptBody(data.editorial_note));
  }

  const { wins, played } = candidateRecordStats(data);
  const wCount = wins.get(choice.id) || 0;
  const pCount = played.get(choice.id) || 0;
  const comparison = pCount
    ? `Preferred in ${wCount} of ${pCount} pairwise comparisons (each evaluated in both orders).`
    : "Only one distinct draft was available for selection.";
  const ancestry = choice.parents.length
    ? " Developed from " + choice.parents.map(id => `draft ${id + 1}`).join(" and ") + "."
    : " Written directly from the brief.";
  notes.append(
    node("h3", "Selection"),
    node("p", `Draft ${choice.id + 1} · Round ${choice.round} (${choice.strategy}).${ancestry} ${comparison}`)
  );

  const activeDecisions = (data.round_decisions || []).filter(d => !d.shadow);
  if (activeDecisions.length) {
    notes.append(node("h3", "Round progression"));
    const list = node("div"); list.className = "round-decisions";
    for (const dec of activeDecisions) {
      const row = node("div"); row.className = "round-decision-row";
      const badge = node("span", dec.action === "stop" ? `Round ${dec.round} · Stop` : `Round ${dec.round} · Continue`);
      badge.className = "tag";
      const code = node("span", (dec.reason_code || "").replaceAll("_", " "));
      code.className = "cand-sub";
      row.append(badge, code, node("span", dec.summary || ""));
      list.append(row);
    }
    notes.append(list);
  }

  if ((choice.arithmetic_errors || []).length) {
    notes.append(node("h3", "Arithmetic to revisit"), node("p", choice.arithmetic_errors.join(" ")));
  }

  if ((data.evidence_snapshots || []).length) {
    notes.append(node("h3", "Web research evidence"));
    for (const snap of data.evidence_snapshots) {
      const phaseLabel = snap.phase === "upfront" ? "Upfront research · " : "";
      notes.append(node("p", `${phaseLabel}Question tested: ${snap.claim} (Falsification test: ${snap.falsification})`));
      if (snap.finding) {
        notes.append(node("p", `Finding: ${snap.finding}`));
      }
      for (const rec of snap.records || []) {
        const card = node("div"); card.className = "evidence-card";
        const head = node("div"); head.className = "evidence-head";
        head.append(node("span", `[${rec.id}]`), node("span", rec.stance));
        head.lastChild.className = "tag";
        const linkText = rec.title ? `${rec.publisher || "Source"} — ${rec.title}` : (rec.publisher || rec.url || "Source");
        if (rec.url && /^https?:\/\//.test(rec.url)) {
          const a = node("a", linkText);
          a.href = rec.url; a.target = "_blank"; a.rel = "noopener noreferrer";
          head.append(a);
        } else {
          head.append(node("span", linkText));
        }
        const pass = node("p", `"${rec.passage}"`); pass.className = "evidence-passage";
        card.append(head, pass);
        if (rec.limitations) {
          const lim = node("p", `Caveat: ${rec.limitations}`);
          lim.className = "evidence-limitations";
          card.append(lim);
        }
        notes.append(card);
      }
      if ((snap.gaps || []).length) {
        notes.append(node("p", "Gaps: " + snap.gaps.join(" ")));
      }
    }
  }

  // Round-by-round candidate ancestry map + interactive inspector
  notes.append(node("h3", `Draft ancestry (${data.candidates.length})`));
  const roundsMap = new Map();
  for (const c of data.candidates) {
    if (!roundsMap.has(c.round)) roundsMap.set(c.round, []);
    roundsMap.get(c.round).push(c);
  }
  const grid = node("div"); grid.className = "ancestry-rounds";
  const inspector = node("div"); inspector.className = "inspector-box";
  const cardButtons = new Map();

  function inspectCandidate(cand) {
    for (const [id, btn] of cardButtons.entries()) {
      btn.setAttribute("aria-pressed", String(id === cand.id));
    }
    inspector.replaceChildren();
    const header = node("div"); header.className = "cand-top";
    const label = node("strong", `Draft ${cand.id + 1} · Round ${cand.round} · ${cand.strategy}`);
    const tag = node("span", cand.id === choice.id ? "Selected" : `${wins.get(cand.id) || 0}/${played.get(cand.id) || 0} wins`);
    tag.className = "tag";
    header.append(label, tag);
    const meta = node(
      "div",
      `${cand.body_words ?? "?"} words · ${cand.output_tokens} tok` +
        (cand.parents.length ? ` · parents: ${cand.parents.map(p => `#${p + 1}`).join(", ")}` : " · fresh from brief")
    );
    meta.className = "cand-sub";
    const body = node("div", cand.text); body.className = "draft-text";
    inspector.append(header, meta);
    if (Array.isArray(cand.research_requests) && cand.research_requests.length) {
      const qWrap = node("div"); qWrap.className = "cand-questions";
      qWrap.append(node("div", `Research questions raised (${cand.research_requests.length})`));
      qWrap.firstChild.className = "round-label";
      const ul = node("ul");
      for (const q of cand.research_requests) ul.append(node("li", q));
      qWrap.append(ul);
      inspector.append(qWrap);
    }
    inspector.append(body);
  }

  for (const [rnd, list] of [...roundsMap.entries()].sort((a, b) => a[0] - b[0])) {
    const col = node("div"); col.className = "round-col";
    col.append(node("div", rnd === 0 ? "Seed" : `Round ${rnd}`));
    col.firstChild.className = "round-label";
    for (const c of list) {
      const btn = node("button");
      btn.type = "button";
      btn.className = "cand-card";
      btn.setAttribute("aria-pressed", String(c.id === choice.id));
      const top = node("div"); top.className = "cand-top";
      top.append(node("span", `Draft ${c.id + 1}${c.id === choice.id ? " ★" : ""}`));
      const st = node("span", c.strategy); st.className = "tag";
      top.append(st);
      const qCount = Array.isArray(c.research_requests) ? c.research_requests.length : 0;
      const sub = node(
        "div",
        `${c.body_words ?? "?"}w · ${wins.get(c.id) || 0}/${played.get(c.id) || 0} wins` +
          (c.parents.length ? ` · ← ${c.parents.map(p => `#${p + 1}`).join(",")}` : "") +
          (qCount ? ` · ${qCount}Q` : "")
      );
      sub.className = "cand-sub";
      btn.append(top, sub);
      btn.addEventListener("click", () => inspectCandidate(c));
      cardButtons.set(c.id, btn);
      col.append(btn);
    }
    grid.append(col);
  }
  notes.append(grid, inspector);
  inspectCandidate(choice);

  if (downloadUrl) URL.revokeObjectURL(downloadUrl);
  downloadUrl = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
  const download = node("a", "Download run trace");
  download.className = "download"; download.href = downloadUrl; download.download = "conclave-trace.json";
  notes.append(download);
}

el("copy").addEventListener("click", async () => {
  const selected = result;
  if (!selected) return;
  try { await navigator.clipboard.writeText(selected.answer); if (result === selected) el("copy-status").textContent = "Copied"; }
  catch { if (result === selected) el("copy-status").textContent = "Select the manuscript to copy it."; }
});

el("import-trace").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  if (!file) return;
  const ticket = ++selectionTicket;
  try {
    const data = JSON.parse(await file.text());
    if (!data.answer || !Array.isArray(data.candidates)) throw new Error("Not a Conclave trace file.");
    if (ticket !== selectionTicket) return;
    result = data;
    resultId = null;
    currentWriting = null;
    pinnedResult = true;
    el("review-rounds").replaceChildren();
    showResult(data, "Imported trace");
    room?.saved("imported", data);
    reconnectLive = false;
  } catch (err) {
    el("status").textContent = err.message || "Could not open trace file.";
  } finally {
    event.target.value = "";
  }
});

el("history").addEventListener("change", async event => {
  const chosenId = event.target.value;
  if (!chosenId) return;
  const ticket = ++selectionTicket;
  if (chosenId === "@current" || chosenId === run?.id) {
    pinnedResult = false;
    reconnectLive = true;
    resultRevision = -1;
    await refresh();
    return;
  }
  try {
    const loaded = await request("/api/result/" + chosenId);
    if (ticket !== selectionTicket) return;
    pinnedResult = true;
    currentWriting = null;
    result = loaded; resultId = chosenId;
    if (loaded.configuration?.writing_brief) loadBrief(loaded.configuration.writing_brief);
    el("review-rounds").replaceChildren();
    showResult(loaded, "Saved draft");
    room?.saved(chosenId, loaded);
    reconnectLive = false;
  } catch (err) {
    el("status").textContent = err.message;
  }
});

async function request(path, data) {
  const response = await fetch(path, data === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data)
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || "The studio request failed.");
  return body;
}
function active() { return run && ["running", "stopping"].includes(run.status); }
function controls(connected) {
  const busy = active() || submitting;
  el("fields").disabled = Boolean(busy);
  el("write").disabled = !connected || Boolean(busy);
  el("write").firstElementChild.textContent = busy ? "Writing draft…" : "Write draft";
  el("stop").hidden = !active();
  el("stop").disabled = !connected || run?.status === "stopping";
  el("room-live").disabled = !room || !connected || !active();
  el("room-live").title = !connected ? "Studio disconnected" : active() ? "Follow the current run" : "No active run";
}
function updateHistory(items) {
  const select = el("history");
  if (!items || !items.length) { select.hidden = true; return; }
  const hasCurrent = run && !items.some(item => item.id === run.id);
  const current = resultId || (hasCurrent && !pinnedResult ? "@current" : "");
  const signature = JSON.stringify([items, hasCurrent && run.id, current]);
  if (!select.hidden && select.dataset.signature === signature) return;
  select.replaceChildren();
  select.dataset.signature = signature;
  if (hasCurrent) select.add(new Option("Current request", "@current"));
  if (!current) select.add(new Option("Saved manuscripts…", ""));
  const titles = items.map(item => item.format + " · " + (item.topic || item.id.slice(0, 8)));
  for (const [index, item] of items.entries()) {
    const repeated = titles.indexOf(titles[index]) !== titles.lastIndexOf(titles[index]);
    const date = new Date(item.created_at);
    const stamp = repeated && Number.isFinite(date.getTime()) ? date.toLocaleString() : "";
    const suffix = repeated ? " · " + [stamp, item.id.slice(0, 6)].filter(Boolean).join(" · ") : "";
    const opt = node("option", titles[index] + ` (${item.body_words ?? "?"}w)` + suffix);
    opt.value = item.id;
    select.append(opt);
  }
  select.value = current;
  select.hidden = false;
}
function schedule(delay) {
  clearTimeout(timer); timer = setTimeout(refresh, delay);
}
async function refresh() {
  const ticket = ++generation;
  try {
    const reconnectingToRequest = reconnectLive;
    const cursor = reconnectLive ? {id:"",after:0} : room?.cursor() || {id:currentWriting?.id || "",after:currentWriting?.after || 0};
    const query = pinnedResult ? "" : "?" + new URLSearchParams({run:cursor.id, after:cursor.after});
    const state = await request("/api/state" + query);
    if (ticket !== generation) return;
    const previous = run;
    run = state.run;
    const modelName = (state.model || "").split("/").filter(Boolean).pop() || "model";
    const statusTag = active() ? "working" : (state.worker_status || "idle");
    el("engine").textContent = `${state.backend || "Local"} · ${modelName} · ${statusTag}`;
    el("lamp").className = "lamp " + (active() ? "busy" : state.worker_status === "loading" ? "loading" : "");
    const reviewerSelect = form.elements.reviewer;
    if (reviewerSelect) {
      const judgeOpt = reviewerSelect.querySelector('option[value="judge"]');
      const judgeAvail = Boolean(state.local_judge_available);
      if (judgeOpt) {
        judgeOpt.disabled = !judgeAvail;
        const judgeModel = state.local_judge_model || "gemma-4-31b-qat";
        judgeOpt.textContent = judgeAvail
          ? `Local CoT judge · ${judgeModel} (private, on-demand)`
          : `Local CoT judge · ${judgeModel} (not configured)`;
      }
      const geminiOpt = reviewerSelect.querySelector('option[value="gemini"]');
      const gemAvail = Boolean(state.gemini_review_available);
      if (geminiOpt) {
        geminiOpt.disabled = !gemAvail;
        const revModel = state.gemini_review_model || "gemini-4-neon";
        geminiOpt.textContent = gemAvail
          ? `External · ${revModel} (fast)`
          : `External · ${revModel} (API key not set)`;
      }
      if (!judgeAvail && reviewerSelect.value === "judge") reviewerSelect.value = "local";
      if (!gemAvail && reviewerSelect.value === "gemini") reviewerSelect.value = judgeAvail ? "judge" : "local";
      if (!reviewerExplicit) reviewerSelect.value = judgeAvail ? "judge" : "local";
    }
    const researchSelect = form.elements.research_llm;
    if (researchSelect) {
      const judgeAvail = Boolean(state.local_judge_available);
      const gemAvail = Boolean(state.gemini_review_available);
      const gemOpt = researchSelect.querySelector('option[value="gemini"]');
      if (gemOpt) {
        gemOpt.disabled = !gemAvail;
        const revModel = state.gemini_review_model || "gemini-4-neon";
        gemOpt.textContent = gemAvail
          ? `External · ${revModel} (link check + extract)`
          : `External · ${revModel} (API key not set)`;
      }
      const judgeOpt = researchSelect.querySelector('option[value="judge"]');
      if (judgeOpt) {
        judgeOpt.disabled = !judgeAvail;
        const judgeModel = state.local_judge_model || "gemma-4-31b-qat";
        judgeOpt.textContent = judgeAvail
          ? `Local CoT judge · ${judgeModel} (private)`
          : `Local CoT judge · ${judgeModel} (not configured)`;
      }
      if (!gemAvail && researchSelect.value === "gemini") researchSelect.value = "local";
      if (!judgeAvail && researchSelect.value === "judge") researchSelect.value = "local";
      if (!researchLlmExplicit) researchSelect.value = gemAvail ? "gemini" : "local";
    }
    if (!pinnedResult && run) {
      showWritingRun(run, state.activity);
      room?.live(run, state.activity);
    }
    if (reconnectLive && !pinnedResult) {
      reconnectLive = false;
      if (active()) room?.resumeLive();
    }
    if (!pinnedResult && run && (!restored || reconnectingToRequest || (active() && run.id !== previous?.id))) {
      loadBrief(run.brief); restored = true;
    }
    const currentResultId = !run || state.result_id === run.id ? state.result_id : null;
    if (!pinnedResult && currentResultId && (currentResultId !== resultId || (state.result_revision || 0) !== resultRevision)) {
      const selection = selectionTicket;
      const next = await request("/api/result/" + currentResultId);
      if (ticket !== generation) return;
      if (pinnedResult || selection !== selectionTicket) { schedule(0); return; }
      result = next;
      resultId = currentResultId;
      resultRevision = state.result_revision || 0;
      showResult(result);
      if (!run || !state.activity) room?.saved(resultId, result);
    }
    if (!pinnedResult && result && run?.id === resultId && !result.editorial_note) {
      const pending = el("review-progress");
      pending.hidden = false;
      pending.textContent = active() ? "Writing editorial notes…" : (run.error || (run.status === "stopped" ? "Run stopped before editorial notes were ready." : "Editorial notes unavailable."));
    }
    if (room && active() && !previous && !location.hash && !pinnedResult) openView("swarm-room");
    lastHistory = state.history || [];
    updateHistory(lastHistory);
    const messages = {
      running: run?.progress, stopping: "Stopping the current run…", stopped: "Run stopped.",
      failed: run?.error, complete: "Manuscript ready."
    };
    el("status").textContent = run ? messages[run.status] : (state.worker_error || "");
    controls(true);
  } catch {
    if (ticket !== generation) return;
    el("lamp").className = "lamp offline";
    el("status").textContent = "Connection interrupted. Reconnecting to Conclave…";
    controls(false);
  }
  if (ticket === generation) schedule(active() ? 900 : 4000);
}
form.addEventListener("submit", async event => {
  event.preventDefault();
  if (submitting || active()) return;
  for (const key of ["topic", "format", "audience", "style"]) {
    if (!form.elements[key].value.trim()) {
      form.elements[key].setCustomValidity("Enter a " + key + "."); form.reportValidity(); return;
    }
  }
  const inputs = briefPayload();
  clearTimeout(timer); generation++; submitting = true; controls(true);
  try {
    const accepted = await request("/api/runs", inputs);
    pinnedResult = false;
    reconnectLive = false;
    selectionTicket++;
    run = {id:accepted.id, brief:inputs, status:"running", progress:"Preparing the brief"};
    const emptyJournal = {start:0, events:[], elapsed:0};
    showWritingRun(run, emptyJournal);
    room?.live(run, emptyJournal);
    updateHistory(lastHistory);
    openView(room ? "swarm-room" : "manuscript");
    if (room && matchMedia("(max-width:730px)").matches) el("swarm-room").scrollIntoView({block:"start"});
    submitting = false; await refresh();
  } catch (err) {
    submitting = false; controls(true); el("status").textContent = err.message; schedule(4000);
  }
});
el("room-live").addEventListener("click", () => {
  if (!active()) return;
  selectionTicket++;
  if (pinnedResult) {
    pinnedResult = false;
    reconnectLive = true;
    resultRevision = -1;
    refresh();
  } else {
    room?.resumeLive();
  }
});
el("stop").addEventListener("click", async () => {
  if (!active()) return;
  el("stop").disabled = true;
  try { await request("/api/stop", {id: run.id}); }
  catch (err) { el("status").textContent = err.message; }
  await refresh();
});
refresh();
