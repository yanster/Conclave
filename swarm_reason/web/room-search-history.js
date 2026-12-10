"use strict";

function createRoomSearchHistory(get, clock, jumpTo, findQuestion, openQuestion) {
  const panel = get("search-history"), groups = get("search-groups"), order = get("search-order");
  const searches = [], byId = new Map();
  let version = 0, rendered = "", lastView = null;

  function reset() {
    searches.length = 0;
    byId.clear();
    version++;
    lastView = null;
  }
  function apply(event, index, group) {
    if (event.stage === "search") {
      const row = {event, index, group, response: null};
      searches.push(row);
      if (event.query_id) byId.set(event.query_id, row);
      version++;
    } else if (event.stage === "search_response") {
      const row = byId.get(event.query_id);
      if (row) { row.response = event; version++; }
      return row?.event.query;
    }
  }
  function text(tag, value, className) {
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    return element;
  }
  function plural(n, one, many) { return n + " " + (n === 1 ? one : many); }
  function source(result) {
    const item = document.createElement("li");
    let url;
    try { url = new URL(result.url); } catch { /* A text result can still be displayed. */ }
    const title = result.title || result.url || "Search result";
    if (url && ["https:", "http:"].includes(url.protocol)) {
      const link = text("a", title + " ↗");
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      item.append(link);
    } else item.append(text("strong", title));
    if (result.snippet) item.append(text("p", result.snippet));
    if (url?.hostname) item.append(text("small", url.hostname));
    return item;
  }
  function searchRow(row, view) {
    const {event, index, response} = row;
    const tr = document.createElement("tr"), query = document.createElement("th");
    query.scope = "row";
    tr.classList.toggle("qr-current-search", index === view.index || (response && response === view.current));
    const meta = document.createElement("div");
    meta.className = "qr-search-meta";
    if (index != null) {
      const stamp = text("button", clock(event.at));
      stamp.type = "button";
      stamp.dataset.searchKey = "time-" + index;
      stamp.setAttribute("aria-label", "Inspect search at " + clock(event.at) + " in " + row.group);
      stamp.onclick = () => jumpTo(index);
      meta.append(stamp);
    }
    const purpose = {support:"Supporting evidence", counter:"Counterevidence", refinement:"Refined search"}[event.purpose];
    if (purpose) meta.append(text("span", purpose));
    if (event.page > 1) meta.append(text("span", "Page " + event.page));
    if (event.cache_hit || event.recorded) meta.append(text("span", event.cache_hit ? "Cached" : "Recorded"));
    query.append(meta, text("div", event.query, "qr-search-query"));
    for (const ref of event.writer_question_ids || []) {
      const origin = findQuestion(ref);
      if (!origin) continue;
      const link = text("button", origin.caption + " ↗", "qr-search-origin");
      link.type = "button";
      link.dataset.searchKey = index + "-" + ref;
      link.setAttribute("aria-label", origin.caption + " · " + origin.question);
      link.onclick = () => openQuestion(origin);
      query.append(link);
    }
    const answer = document.createElement("td");
    if (response?.results?.length) {
      const list = document.createElement("ul");
      list.append(...response.results.map(source));
      answer.append(list);
    } else {
      let message = "Response not recorded for this query.";
      if (response) message = response.error ? "Search failed · " + response.error : response.note || "No sources returned for this query.";
      else if (event.query_id) message = view.finished ? "Run ended before a response arrived." : "Awaiting response…";
      answer.append(text("p", message, "qr-search-status"));
    }
    tr.append(query, answer);
    return tr;
  }
  function render(view) {
    lastView = view;
    const rows = view.archive || searches;
    panel.hidden = !view.available;
    if (panel.hidden) return;
    get("search-cutoff").textContent = view.live ? " · Live" : view.archive ? "" : " · Through " + clock(view.time);
    const active = ["search", "search_response"].includes(view.current?.stage) ? view.index : -1;
    const key = [version, Boolean(view.archive), order.value, view.finished, active].join("/");
    if (key === rendered) return;
    rendered = key;
    const responded = rows.filter(s => s.response).length;
    const pending = view.finished ? 0 : rows.filter(s => s.event.query_id && !s.response).length;
    get("search-count").textContent = plural(rows.length, "query", "queries") + " · " + plural(responded, "response", "responses") +
      (pending ? " · " + pending + " pending" : "");
    get("search-sort").hidden = rows.length < 2;
    const grouped = new Map();
    for (const row of order.value === "newest" ? [...rows].reverse() : rows) {
      if (!grouped.has(row.group)) grouped.set(row.group, []);
      grouped.get(row.group).push(row);
    }
    const focusKey = document.activeElement?.dataset.searchKey;
    const sections = [];
    for (const [name, entries] of grouped) {
      const section = document.createElement("section"), header = document.createElement("header");
      const refs = new Set(entries.flatMap(r => r.event.writer_question_ids || []));
      const questions = [...refs].map(findQuestion).filter(Boolean);
      const context = questions.length ? " · " + plural(questions.length, "draft question", "draft questions") :
        name === "Before drafting" ? " · Writing brief" : "";
      header.append(text("h4", name), text("small", plural(entries.length, "query", "queries") + context));
      if (questions.length === 1 && refs.size === 1 && entries.every(r => r.event.writer_question_ids?.length)) {
        header.append(text("p", questions[0].question));
      }
      const table = document.createElement("table");
      table.setAttribute("aria-label", name + " search queries and responses");
      const head = table.createTHead().insertRow();
      for (const title of ["Search query", "Response"]) { const th = text("th", title); th.scope = "col"; head.append(th); }
      table.createTBody().append(...entries.map(row => searchRow(row, view)));
      section.append(header, table);
      sections.push(section);
    }
    groups.replaceChildren(...(sections.length ? sections : [text("p", "No searches recorded at this moment.", "qr-search-empty")]));
    if (focusKey) Array.from(groups.querySelectorAll("[data-search-key]")).find(b => b.dataset.searchKey === focusKey)?.focus({preventScroll: true});
  }
  order.onchange = () => { if (lastView) render(lastView); };
  return {apply, render, reset};
}
