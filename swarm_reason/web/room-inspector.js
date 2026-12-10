"use strict";

function createRoomInspector(get, locateDraft) {
  const panel = get("inspector"), body = get("detail");
  let previousEvent = null;
  let fan = null;
  function element(tag, className, text) {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text) result.textContent = text;
    return result;
  }
  function section(heading, text) {
    const column = element("div", "qr-detail-section");
    column.append(element("div", "qr-detail-label", heading));
    if (text) column.append(element("p", "", text));
    return column;
  }
  function webUrl(value) {
    try {
      const url = new URL(value);
      return ["https:", "http:"].includes(url.protocol) ? url : null;
    } catch { return null; }
  }
  function sourceLink(column, record) {
    const url = webUrl(record.url);
    if (!url) return;
    const name = record.title || (url.pathname === "/" ? url.hostname : url.hostname + url.pathname);
    const a = element("a", "qr-source-link", (record.id ? "[" + record.id + "] " : "") + name + " ↗");
    a.href = url.href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    column.append(a);
  }
  function research(event, check, origin, selected) {
    const stage = event.stage;
    const url = webUrl(event.url || event.record?.url);
    const site = event.record?.title || event.record?.publisher || url?.hostname || "a public source";
    const actions = {
      claim:"Preparing the public source check", search:"Searching for " +
        (event.purpose === "counter" ? "counterevidence" : "supporting evidence"),
      reading:"Opening " + site, passage:"Reading " + site, finding:"Public source check finished"
    };
    get("action").textContent = event.recorded && stage === "search" ? "Searching recorded public sources" :
      event.recorded && stage === "passage" ? "Reading a recorded passage · " + site :
      check.recorded && stage === "finding" ? "Recorded source check finished" : actions[stage] || "Identifying material claims";
    get("question").textContent = stage === "finding" ? event.finding || event.outcome : check.claim || event.query || (url ? "Open webpage · "+url.hostname : "Preparing the public source check.");
    const left = section(origin ? "Claim in the draft" : "Claim under review");
    const claimText = element("p");
    appendInline(claimText, origin ? check.quote : check.claim || "");
    left.append(claimText);
    if (origin) {
      const button = element("button", "qr-source-link", "Read manuscript · Draft " + (origin.id + 1) + " →");
      button.type = "button";
      button.addEventListener("click", () => locateDraft(origin, check.quote));
      left.append(button);
    }
    let right;
    if (selected) {
      right = section("Source passage · " + (selected.id || "Public source"), selected.passage);
      sourceLink(right, selected);
    } else if (stage === "search") {
      right = section("Current search", event.query);
      right.classList.add("qr-query");
    } else if (stage === "reading" || stage === "passage") {
      right = section(stage === "reading" ? "Current page" : "Source passage", event.record?.passage);
      sourceLink(right, event.record || event);
    } else if (stage === "finding") {
      right = section(event.revision ? "Suggested revision" : "Evidence", event.revision);
      const visible = check.records.filter(r => r.stance !== "irrelevant");
      const cited = event.sources?.length ? visible.filter(r => event.sources.includes(r.id)) : visible;
      for (const record of cited) {
        if (!event.revision) right.append(element("p","",record.passage));
        const tag = record.id ? `[${record.id}] · ${record.stance || "unresolved"}` : "";
        if (tag) right.append(element("small", "qr-gap", tag));
        sourceLink(right, record);
      }
      for (const gap of event.gaps || []) right.append(element("small", "qr-gap", gap));
      if (!cited.length && !event.gaps?.length) right.append(element("p", "", event.outcome));
    } else {
      right = check.claim ? section("What could change the claim?", check.question) : section("Drafts under review", "Checking the drafts for a claim that public sources can help verify.");
    }
    body.className = "qr-evidence";
    body.replaceChildren(...(check.claim ? [left,right] : [right]));
  }
  function drawFan() {
    if (!fan || !panel.open || panel.hidden) return;
    const {list,svg,kept,agents} = fan;
    const width = svg.clientWidth, height = list.offsetHeight;
    if (!width || !height) return;
    const top = list.getBoundingClientRect().top, middle = height / 2;
    svg.setAttribute("viewBox", "0 0 " + width + " " + height);
    svg.replaceChildren();
    function mark(tag, attributes) {
      const item=document.createElementNS("http://www.w3.org/2000/svg",tag);
      for (const [name,value] of Object.entries(attributes)) item.setAttribute(name,value);
      svg.append(item);
    }
    agents.forEach((agent,i)=>{
      const rect = list.children[i].getBoundingClientRect();
      const y = rect.top - top + rect.height / 2;
      const retained = kept.includes(agent.id);
      const d = retained ? "M 1 "+y+" C "+width*.40+" "+y+" "+width*.46+" "+middle+" "+width*.78+" "+middle+" H "+width :
        "M 1 "+y+" H "+width*.20;
      mark("path",{d,fill:"none",stroke:"currentColor","stroke-width":1.6,"stroke-dasharray":retained?"none":"3 3"});
      mark("circle",{cx:retained?3:width*.20,cy:y,r:3,stroke:"currentColor",fill:retained?"currentColor":"var(--wash)"});
    });
  }
  const observer = new ResizeObserver(drawFan);
  panel.addEventListener("toggle",drawFan);
  function selection(lane, name) {
    get("action").textContent = "Round " + lane.round + " · " + name + " writer inputs";
    get("question").textContent = lane.kept.length + " of " + lane.agents.length + " trajectories retained";
    const grid = element("div","qr-transfer"), list = element("ul","qr-focus-list");
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.classList.add("qr-fan");
    svg.setAttribute("aria-hidden","true");
    for (const agent of lane.agents) {
      const row = element("li");
      row.append(element("span","",agent.focus), element("small","",lane.kept.includes(agent.id)?"Retained":"Set aside"));
      list.append(row);
    }
    const writer = element("span","qr-endcap");
    writer.append(element("span","",name),element("span","","writer"));
    grid.append(list,svg,writer);
    body.className="qr-selection";
    body.replaceChildren(element("div","qr-detail-label","Agent assignments"),grid,
      element("small","qr-method","The swarm selects for diversity across the agents’ latent states."));
    fan = {list,svg,kept:lane.kept,agents:lane.agents};
    observer.observe(grid);
    drawFan();
  }
  let previousRecord;
  return function display(event, lane, laneName, check, origin, selected) {
    if (previousEvent === event && previousRecord === selected) return;
    previousRecord = selected;
    previousEvent = event;
    observer.disconnect();
    fan=null;
    panel.hidden=!event;
    if (!event) { body.replaceChildren(); return; }
    if (event.kind === "writer") selection(lane,laneName);
    else research(event,check,origin,selected);
  };
}
