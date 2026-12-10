"use strict";

function startPairReview(event, draftForId) {
  const drafts = new Map();
  for (const id of new Set(event.matchups.flat())) drafts.set(id, draftForId(id));
  const names = new Map();
  for (const draft of drafts.values()) names.set(draft.name, (names.get(draft.name) || 0) + 1);
  for (const draft of drafts.values()) {
    draft.label = names.get(draft.name) > 1 ? draft.name + " · " + (draft.id + 1) : draft.name;
  }
  return {
    plan:event, readCount:0, complete:false, current:0,
    pairs:event.matchups.map(ids => ({
      drafts:ids.map(id => drafts.get(id)), orders:["queued","queued"], margin:null
    }))
  };
}

function applyReviewReads(review, event) {
  let result = 0;
  review.current = event.start;
  for (let read = event.start; read < event.start + event.count; read++) {
    const pair = review.pairs[Math.floor(read / 2)], order = read % 2;
    if (!pair) continue;
    if (event.stage === "read" && pair.orders[order] !== "read") review.readCount++;
    pair.orders[order] = event.stage;
    if (order === 1 && event.stage === "read") pair.margin = event.margins[result++];
  }
}

function createPairReviewPanel(get, jumpTo, inspectRead) {
  const panel = get("review-panel"), orderButtons = [...get("review-orders").children];
  const marks = {queued:"○", reading:"◉", read:"✓"};
  let review = null, selectedRead = null, rows = [], nextIndex = -1;
  let lastDocuments = "", wasComplete = false, lastEvent = null, preview = false, following = false;

  function updateSelection() {
    const read = selectedRead ?? review.current;
    const index = Math.floor(read / 2), order = read % 2, pair = review.pairs[index];
    rows.forEach((row,i) => row.button.setAttribute("aria-pressed",String(i === index)));
    get("review-select").value = String(index);
    orderButtons.forEach((b,i) => b.setAttribute("aria-pressed",String(i === order)));
    const liveCaption = {reading:"Reviewer is reading", read:"Reviewed pair", queued:"Next pair"};
    get("pair-context").textContent = following ? liveCaption[pair.orders[order]] : "Selected pair";
    get("pair-title").textContent = pair.drafts.map(draft => "Draft " + (draft.id + 1)).join(" & ");
    const docKey = index + "/" + order;
    if (docKey !== lastDocuments) {
      lastDocuments = docKey;
      get("review-pages").replaceChildren(...[pair.drafts[order],pair.drafts[1-order]].map((draft,i) => {
        const article = node("article");
        article.className = "qr-review-doc";
        article.append(node("small",(i ? "Second" : "First") + " · " + draft.name + " · Draft " + (draft.id+1)),
          node("p",draft.excerpt || "No excerpt recorded."));
        return article;
      }));
    }
    let verdict = {queued:"This reading order is queued.", reading:following ? "Reading this order now." : "Reading this order at the selected moment.",
      read:"Read complete · awaiting the other order."}[pair.orders[order]];
    if (Number.isFinite(pair.margin)) {
      verdict = pair.margin === 0 ? "Combined result · tie" :
        "Combined result · " + pair.drafts[pair.margin > 0 ? 0 : 1].label + " preferred";
    }
    get("review-verdict").textContent = verdict;
  }

  function buildRows() {
    const select = get("review-select");
    select.replaceChildren();
    const buttons = new Map();
    rows = review.pairs.map((pair,index) => {
      const title = pair.drafts.map(d => "Draft " + (d.id + 1) + " · " + d.name).join(" × ");
      const button = node("button");
      button.type = "button";
      button.className = "qr-pair-cell";
      const symbols = [node("span"),node("span")];
      for (const s of symbols) { s.className="qr-review-mark";s.setAttribute("aria-hidden","true"); }
      button.append(...symbols);
      button.addEventListener("click",()=>pickPair(index));
      const [a,b] = pair.drafts.map(d=>d.id).sort((a,b)=>a-b);
      buttons.set(a+"/"+b,button);
      const option = new Option(title,String(index));
      select.add(option);
      return {button,symbols,title,option};
    });
    const ids = [...new Set(review.pairs.flatMap(pair=>pair.drafts.map(d=>d.id)))].sort((a,b)=>a-b);
    panel.dataset.compact = String(ids.length>8);
    const table=node("table"), head=table.createTHead().insertRow(), body=table.createTBody();
    table.setAttribute("aria-label","Pairs by draft number");
    for (const title of ["Draft",...ids.slice(1).map(id=>"#"+(id+1))]) {
      const th=node("th",title);th.scope="col";head.append(th);
    }
    if (ids.length<=8) for (const a of ids.slice(0,-1)) {
      const tr=body.insertRow(), th=node("th","#"+(a+1));th.scope="row";tr.append(th);
      for (const b of ids.slice(1)) {
        const td=tr.insertCell(), button=buttons.get(a+"/"+b);
        if (button) td.append(button);
      }
    }
    get("review-pairs").replaceChildren(table);
  }
  function pickPair(index) {
    const active = review.pairs[index].orders.indexOf("reading");
    inspectRead(index*2 + Math.max(0,active));
  }
  get("review-select").addEventListener("change",e=>pickPair(Number(e.target.value)));
  function showDraft(i) {
    [...get("reader-docs").children].forEach((doc,j)=>doc.dataset.selected=String(i===j));
    [...get("reader-tabs").children].forEach((b,j)=>b.setAttribute("aria-pressed",String(i===j)));
  }
  function fillReader() {
    const read=selectedRead ?? review.current;
    const drafts=review.pairs[Math.floor(read/2)].drafts;
    const ordered=[drafts[read%2],drafts[1-read%2]];
    get("reader-docs").replaceChildren(...ordered.map(d=>{
      const article=node("article"),name="Draft "+(d.id+1)+" · "+d.name;
      article.setAttribute("aria-label",name);
      article.append(node("small",name+(d.round?" · Round "+d.round:"")),manuscriptBody(d.text || "Draft text unavailable."));
      return article;
    }));
    get("reader-tabs").replaceChildren(...ordered.map((d,i)=>{
      const button=node("button","Draft "+(d.id+1));button.type="button";
      button.addEventListener("click",()=>showDraft(i));return button;
    }));
    showDraft(0);
  }
  get("preview").addEventListener("click",()=>{inspectRead(selectedRead ?? review.current,true);get("reader-back").focus();});
  function closeReader() {inspectRead(selectedRead ?? review.current);get("preview").focus();}
  get("reader-back").addEventListener("click",closeReader);
  panel.addEventListener("keydown",e=>{if (e.key==="Escape" && preview) {e.preventDefault();closeReader();}});
  orderButtons.forEach((button,order) => button.addEventListener("click",() => {
    inspectRead(2 * Math.floor((selectedRead ?? review.current) / 2) + order);
  }));
  get("review-step").addEventListener("click",() => {if (nextIndex >= 0) jumpTo(nextIndex);});

  return function display(state, event, reveal, stepIndex, pinnedRead, openReader, isLive) {
    panel.hidden = !state;
    if (!state) {
      review = null;
      get("review-step").hidden = true;
      return;
    }
    const changed = review !== state;
    if (!changed && event === lastEvent && !reveal && stepIndex === nextIndex && selectedRead === pinnedRead && preview === openReader && following === isLive) return;
    review = state;
    following = isLive;
    selectedRead = pinnedRead;
    lastEvent = event;
    if (changed) {
      lastDocuments = "";
      wasComplete = false;
      panel.open = true;
      buildRows();
    }
    if (review.complete && !wasComplete) panel.open = false;
    if (reveal) panel.open = true;
    wasComplete = review.complete;
    get("review-round").textContent = "Round " + review.plan.round + " · Editorial review";
    const count = review.pairs.length;
    get("review-heading").textContent = review.complete ? "Draft comparisons complete" :
      "Comparing " + count + (count === 1 ? " draft pair" : " draft pairs");
    get("review-count").textContent = review.readCount + " of " + (2*count) + " reads complete";
    const completedPairs = review.pairs.filter(pair => pair.orders.every(status => status === "read")).length;
    get("pair-count").textContent = completedPairs + " of " + count + " complete";
    rows.forEach(({button,symbols,title,option},i) => {
      const states = review.pairs[i].orders;
      states.forEach((status,order) => {
        symbols[order].textContent = marks[status];
        symbols[order].dataset.state = status;
      });
      button.setAttribute("aria-label",title + ". A then B " + states[0] + ". B then A " + states[1] + ".");
      button.title=button.getAttribute("aria-label");
      option.textContent=title+" · "+states.map(s=>marks[s]).join(" ");
    });
    nextIndex = stepIndex;
    get("review-step").hidden = nextIndex < 0 || openReader;
    get("review-step").textContent = review.complete ? "Replay reads" : "Next read →";
    updateSelection();
    panel.querySelector(".qr-review-layout").hidden = openReader;
    get("reader").hidden = !openReader;
    if (openReader && (!preview || changed)) fillReader();
    preview = openReader;
  };
}
