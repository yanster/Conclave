"use strict";

const swarmRoom = (() => {
  const root = document.getElementById("conclave-swarm-room");
  const get = name => document.getElementById("room-" + name);
  const field = root.querySelector(".qr-field");
  const svg = root.querySelector(".qr-network");
  const branches = root.querySelector(".qr-branches");
  const coarsePointer = matchMedia("(pointer: coarse)");
  const palette = ["#d5ec8a", "#f1b08d", "#8bdbcb", "#c8bcf0"];
  const terminal = {complete: "Complete", stopped: "Stopped", failed: "Failed"};
  const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  let source = null, status = "", historyOnly = false, events = [], elapsed = 0, position = 0;
  let following = true, replaying = false, tick = null, lastTick = 0;
  let roundChoice = null, groupChoice = null, applied = 0, rounds, winner, message, reviewingRound;
  let diagramKey = "", diagramRows = [], reviewNode, ideasKey = "", draftKey = "", rosterKey = "";
  let shownRound = null, dirty = true;
  let panelEvent = null, research = {}, through = null, momentCount = -1;
  const moments = new Set();
  let pinnedRead = null, previewOpen = false;
  let pairReview = null, revealReview = false;
  const momentPlans = new Map();
  let momentReview = null;
  const displayPairReview = createPairReviewPanel(get, jumpTo, (read, preview=false) => {
    pauseHere();
    pinnedRead = read;
    previewOpen = preview;
    paint();
  });
  let selectedSource = null, phaseKey = "";
  const displayInspector = createRoomInspector(get, readDraft);

  let questionDraft = null, questionPhase = "", questionKey = "";
  let checks=[], researchPhase="", selectedQuestion=null, library=false;
  const searchHistory = createRoomSearchHistory(get, clock, jumpTo, findWriterQuestion, openWriterQuestion);
  function sourceGroup(phase, round) {
    if (phase === "archive") return "Saved research";
    return phase === "upfront" || !round ? "Before drafting" : "After round " + round;
  }
  function resetModel() {
    searchHistory.reset();
    checks=[]; researchPhase=""; selectedQuestion=null; library=false;
    questionDraft = null;
    questionPhase = questionKey = diagramKey = "";
    selectedSource = null;
    phaseKey = "";
    applied = 0;
    rounds = new Map();
    winner = null;
    reviewingRound = null;
    pairReview = null;
    panelEvent = null;
    research = {records:[]};
    message = "Preparing the writing brief.";
    dirty = true;
  }
  function reset(id, brief, state) {
    source = id;
    get("search-order").value = "newest";
    status = state;
    events = [];
    elapsed = position = 0;
    roundChoice = groupChoice = null;
    through = null;
    pinnedRead = null;
    previewOpen = false;
    revealReview = false;
    momentCount = -1;
    following = true;
    replaying = historyOnly = false;
    clearInterval(tick);
    tick = null;
    resetModel();
    diagramKey = ideasKey = draftKey = rosterKey = "";
    const topic = brief?.topic?.trim() || "Swarm room";
    const first = topic.match(/^(.{8,80}?[.!?])\s+([\s\S]+)$/u);
    get("topic").textContent = first ? first[1] : topic;
    get("topic").classList.toggle("qr-long-brief", !first && topic.length > 120);
    get("brief").textContent = [first?.[2],brief?.format, brief?.audience, brief?.target_words && brief.target_words + " target words"].filter(Boolean).join(" · ");
    get("content").hidden = false;
  }
  function label(lane) {
    if (lane.name === "best-of") return "Sample " + (lane.group + 1);
    return lane.name.charAt(0).toUpperCase() + lane.name.slice(1);
  }
  function splitDraft(text) {
    const title = text.match(/^#\s+([^\n]+)(?:\n|$)/);
    return { title: title?.[1] || "", body: title ? text.slice(title[0].length).trimStart() : text };
  }
  function excerpt(text) {
    const body = splitDraft(text).body.trim();
    if (!body) return "";
    // Show the latest complete sentence, falling back to the first partial sentence.
    const tail = body.slice(-1800);
    const sentences = tail.match(/[^.!?。！？\n]+[.!?。！？]+(?:[”"’])?/gu);
    const hasWords = part => (part.match(/[\p{L}\p{N}]/gu) || []).length >= 12;
    const completed = sentences?.filter(hasWords).at(-1);
    const sentence = (completed || tail.split("\n").filter(hasWords).at(-1) || "").trim();
    return sentence.length > 205 ? sentence.slice(0, 202).trimEnd() + "…" : sentence;
  }
  function apply(event) {
    const r = event.round;
    const rows = rounds.get(r);
    const lane = rows?.get(event.group);
    // Only the current event occupies the inspector. Past selections are in History.
    panelEvent = null;
    switch (event.kind) {
      case "start": message = event.message; break;
      case "plan": {
        reviewingRound = null;
        researchPhase = "";
        if (!rows) rounds.set(r, new Map());
        const next = {...event, agents:event.agents || [], text:"", kept:null, id:null, idea:"", ideaAt:0,
          researchRequests:[], stage:event.agents?.length ? "Exploring" : "Queued"};
        rounds.get(r).set(event.group, next);
        message = "Round " + r + " · " + label(next) + (next.agents.length ? " received its agent assignments." : " is queued to write.");
        break;
      }
      case "writer":
        if (!lane) break;
        lane.kept = event.kept;
        lane.stage = "Waiting for writer";
        message = lane.agents.length ? label(lane) + " retained " + lane.kept.length + " of " + lane.agents.length + " trajectories." : label(lane) + " is ready to write.";
        if (lane.agents.length) panelEvent = event;
        break;
      case "text":
        if (!lane) break;
        lane.text = event.replace ? event.text : lane.text + event.text;
        lane.stage = event.finished ? "Draft written" : "Writing";
        const idea = excerpt(lane.text);
        if (idea !== lane.idea) { lane.idea = idea; lane.ideaAt = event.at; }
        message = label(lane) + (event.finished ? " finished writing." : " is drafting.");
        break;
      case "candidate":
        if (!lane) break;
        lane.id = event.id ?? null;
        lane.researchRequests = Array.isArray(event.research_requests) ? event.research_requests : [];
        lane.stage = {ready:"Ready for review",limit:"Output limit reached",duplicate:"Duplicate draft",empty:"Empty output"}[event.status];
        message = label(lane) + " · " + lane.stage + (lane.researchRequests.length ? " · " + lane.researchRequests.length + (lane.researchRequests.length === 1 ? " research question" : " research questions") : "");
        break;
      case "research":
        reviewingRound = null;
        const query = searchHistory.apply(event, applied - 1, sourceGroup(event.phase || researchPhase, [...rounds.keys()].at(-1)));
        if (!event.stage) {
          panelEvent = event;
          researchPhase=event.phase || (rounds.size ? "followup" : "upfront");
          research = {records:[]};
          message = event.phase === "upfront"
            ? "Planning upfront public web research from the brief."
            : "Identifying material claims and gaps in the preceding round’s drafts.";
          break;
        }
        if (event.stage === "claim") { selectedSource=null; research = {...event, records:[], writerRound:[...rounds.keys()].at(-1)}; checks.push(research); }
        if (event.recorded) research.recorded = true;
        if (event.stage === "passage") research.records.push({...event.record});
        if (event.stage === "finding" && event.stances && research?.records?.length) {
          research.records = research.records
            .map(rec => event.stances[rec.id] ? {...rec, stance:event.stances[rec.id]} : rec)
            .filter(rec => rec.stance !== "irrelevant");
        }
        if (event.stage==="finding") research.result=event;
        panelEvent = event.stage === "search_response" && !event.query ? {...event, query} : event;
        message = event.finding || event.outcome || research.claim || "Checking public sources.";
        break;
      case "review":
        reviewingRound = r;
        message = "Round " + r + " · Comparing " + event.pairs + " draft pairs in both orders.";
        pairReview = event.matchups?.length ? startPairReview(event, reviewDraft) : null;
        if (pairReview) panelEvent = event;
        break;
      case "review_reads":
        if (pairReview) { applyReviewReads(pairReview,event);panelEvent=event; }
        break;
      case "review_complete":
        reviewingRound = null;
        if (pairReview) { pairReview.complete=true;panelEvent=event; }
        message = "Round " + r + " · Draft comparisons complete.";
        break;
      case "round_decision":
        reviewingRound = null;
        if (pairReview) { pairReview.complete=true; panelEvent={kind:"review_complete",round:r}; }
        message = "Round " + r + " · " + (event.summary || (event.action === "stop" ? "Search converged." : "Continuing to round " + (r + 1) + "."));
        break;
      case "winner": reviewingRound = null; winner = event.id; message = "The reviewer selected draft " + (winner + 1) + "."; break;
      case "notes": message = "Draft " + (winner + 1) + " selected · Writing editorial notes."; break;
      case "complete": message = winner === null ? "Manuscript ready." : "Manuscript ready · Draft " + (winner + 1) + " selected."; break;
      case "stopping": message = "Stopping the run."; break;
      case "stopped": message = "Run stopped."; break;
      case "failed": message = event.message || "Run failed."; break;
    }
  }
  function choose(row) {
    pauseHere();
    groupChoice = row.group;
    roundChoice = row.round;
    dirty = true;
    paint();
  }
  function laneForDraft(id) {
    if (!Number.isInteger(id)) return null;
    for (const rows of rounds.values()) {
      for (const row of rows.values()) if (row.id === id) return row;
    }
    return null;
  }
  function findWriterQuestion(ref) {
    const match = /^D(\d+)Q(\d+)$/.exec(ref);
    if (!match) return null;
    const row = laneForDraft(Number(match[1]) - 1), index = Number(match[2]) - 1;
    const question = row?.researchRequests[index];
    return question ? {row, index, question, caption: "Draft " + match[1] + " · " + label(row)} : null;
  }
  function openWriterQuestion(origin) {
    pauseHere();
    questionDraft = origin.row;
    selectedQuestion = {row: origin.row, index: origin.index};
    library = false;
    dirty = true;
    paint();
    get("questions").open = true;
    const selected = get("question-list").querySelector('[aria-pressed="true"]');
    selected?.focus({preventScroll:true});
    selected?.scrollIntoView({block:"nearest"});
  }
  function reviewDraft(id) {
    const lane = laneForDraft(id);
    const name = lane ? label(lane) : "Draft " + (id+1);
    const body = splitDraft(lane?.text || "").body.trim();
    // Memo headers often fill the entire first paragraph. Keep the full document in the reader.
    const lines = body.split(/\r?\n/);
    const firstBodyLine = lines.findIndex(line => {
      const plain = line.trim().replace(/\*\*/g, "");
      return plain && !/^(?:(?:to|from|date|subject|cc|re)\s*:|#{1,6}\s|[-*_]{3,}$)/i.test(plain);
    });
    const first = (firstBodyLine >= 0 ? lines.slice(firstBodyLine).join("\n") : body).split(/\n\s*\n/u)[0];
    const plain = first ? manuscriptBody(first).textContent.trim() : "";
    const sentences = plain.split(/(?<=[.!?。！？])\s+|(?<=[.!?。！？][”"’])\s+/u);
    const opening = sentences.slice(0,2).join(" ");
    return {id,name,text:lane?.text || "",round:lane?.round,excerpt:opening.length > 230 ? opening.slice(0,227).trimEnd()+"…" : opening};
  }
  function highlight(container, quote) {
    if (!quote) return;
    const words = manuscriptBody(quote).textContent.trim().split(/\s+/);
    const pattern = words.map(word => word.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")).join("\\s+");
    const match = container.textContent.match(new RegExp(pattern,"iu"));
    if (!match || !match[0]) return;
    const walker = document.createTreeWalker(container,NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    let offset = 0;
    for (const item of nodes) {
      const start = Math.max(0,match.index-offset);
      const end = Math.min(item.length, match.index+match[0].length-offset);
      offset += item.length;
      if (end<=start) continue;
      const mark = node("mark",item.data.slice(start,end));
      item.replaceWith(item.data.slice(0,start),mark,item.data.slice(end));
    }
  }
  function shape(parent, tag, attrs, content) {
    const elem = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key,value] of Object.entries(attrs)) elem.setAttribute(key, value);
    if (content) elem.textContent = content;
    parent.append(elem);
    return elem;
  }
  function draw(rows, selected) {
    const width = field.clientWidth;
    const key = [shownRound,width,coarsePointer.matches,...rows.map(row => row.group + ":" + row.name + ":" + row.agents.length + ":" + row.researchRequests.length)].join("|");
    if (diagramKey !== key) {
      diagramKey = key;
      const compact = width < 430, tight = width < 340;
      const start = tight ? 85 : 101;
      const end = width - (compact ? 8 : 23);
      const x = t => start + t * (end - start);
      const pitch = coarsePointer.matches ? 44 : 32;
      const firstY = 20 + pitch / 2;
      const height = rows.length ? 22 + rows.length * pitch : 0;
      const mid = firstY + (rows.length - 1) * pitch / 2;
      field.style.height = height + "px";
      svg.replaceChildren();
      branches.replaceChildren();
      svg.setAttribute("viewBox","0 0 " + Math.max(width,1) + " " + Math.max(1,height));
      if (rows.length) {
        const cap = (text,px,anchor="middle") => shape(svg,"text",{x:px,y:14,"text-anchor":anchor},text);
        cap("Swarm",3,"start");
        if (rows.some(row=>row.agents.length)) cap(compact ? "Agents" : "Agent trajectories",x(.3));
        if (!tight) cap("Writer",x(.57));
        cap("Draft",x(.79));
        if (!compact) cap("Review",width,"end");
      }
      diagramRows = rows.map((row,i) => {
        const y = firstY+i*pitch, color = palette[i%palette.length];
        const button = document.createElement("button");
        button.type = "button";
        button.className = "qr-branch";
        button.style.top = y+"px";
        button.style.setProperty("--lane", color);
        button.textContent = label(row);
        button.setAttribute("aria-label","Inspect "+label(row)+" draft");
        button.addEventListener("click",()=>choose(row));
        branches.append(button);
        const line = (d,attrs={}) => shape(svg,"path",{d,fill:"none",stroke:color,"stroke-width":1.5,...attrs});
        const writerX = x(.57), draftX = x(.79);
        const agents = row.agents.map((agent,j) => {
          const ay = y + (j-(row.agents.length-1)/2)*Math.min(6,22/Math.max(1,row.agents.length-1));
          const ax = x(.3 + (j%3-1)*.017);
          const input = "M "+start+" "+y+" C "+x(.12)+" "+y+" "+x(.15)+" "+ay+" "+ax+" "+ay;
          const approach = line(input);
          const pulse = line(input,{class:"qr-ink-flow",pathLength:100,stroke:"#fffde8","stroke-width":2});
          const branch = line("M "+ax+" "+ay+" C "+x(.43)+" "+ay+" "+x(.49)+" "+y+" "+writerX+" "+y);
          const dot = shape(svg,"circle",{cx:ax,cy:ay,r:3.2,stroke:color,fill:color});
          shape(dot,"title",{},agent.focus);
          return {id:agent.id,approach,branch,dot,pulse};
        });
        if (!agents.length) line("M "+start+" "+y+" H "+writerX,{opacity:.6});
        const handoff = "M "+writerX+" "+y+" H "+(draftX-5);
        line(handoff);
        const pulse = line(handoff,{class:"qr-ink-flow",stroke:"#fffde8",pathLength:100,"stroke-width":2.5});
        shape(svg,"polygon",{points:[[writerX,y-5],[writerX+5,y],[writerX,y+5],[writerX-5,y]].map(p=>p.join(",")).join(" "),
          fill:"var(--field)",stroke:color,"stroke-width":1.5});
        const doc = line("M -5 -7 H 2 L 6 -3 V 7 H -5 Z M 2 -7 V -3 H 6 M -2 0 H 3 M -2 3 H 2",
          {transform:"translate("+draftX+" "+y+")",fill:"var(--field)"});
        const join = line("M "+(draftX+6)+" "+y+" C "+x(.90)+" "+y+" "+x(.88)+" "+mid+" "+end+" "+mid);
        if (row.researchRequests.length) {
          const badge = questionBadge(row, compact);
          badge.classList.add("qr-field-question");
          badge.style.left = draftX+"px";
          badge.style.top = y+"px";
          branches.append(badge);
        }
        return {agents, pulse, doc, join, button, color};
      });
      reviewNode = rows.length ? shape(svg,"circle",{cx:end,cy:mid,r:5.3,stroke:"var(--field-dim)"}) : null;
    }
    rows.forEach((row,i)=>{
      const view = diagramRows[i];
      view.button.setAttribute("aria-pressed",row===selected);
      view.agents.forEach(agent=>{
        const kept = row.kept?.includes(agent.id);
        agent.approach.setAttribute("stroke-dasharray",kept === false ? "3 3" : "none");
        agent.pulse.style.display = row.stage === "Exploring" ? "" : "none";
        agent.branch.setAttribute("opacity",row.kept === null ? .17 : kept ? .88 : 0);
        agent.dot.setAttribute("fill",kept ? view.color : "var(--field)");
      });
      view.pulse.style.display = row.stage === "Writing" ? "" : "none";
      view.doc.setAttribute("opacity",row.text ? 1 : .3);
      view.join.setAttribute("opacity",winner !== null && row.id===winner ? 1 : row.id !== null ? .66 : .17);
    });
    const running = following && !terminal[status] && !historyOnly;
    svg.classList.toggle("qr-flow-still",!running && !replaying);
    reviewNode?.setAttribute("fill",winner !== null ? "var(--field-ink)" : reviewingRound === shownRound ? "var(--field-dim)" : "var(--field)");
  }
  function questionBadge(row, compact=false) {
    const count = row.researchRequests.length;
    const caption = count + (count === 1 ? " question" : " questions");
    const button = node("button",compact ? count+"?" : caption);
    button.type="button";
    button.className="qr-question-badge";
    button.setAttribute("aria-label","Show "+caption+" from "+label(row)+" in round "+row.round);
    button.setAttribute("aria-controls","room-question-list");
    button.addEventListener("click",()=>{
      pauseHere();
      questionDraft=row; selectedQuestion=null; library=false;
      get("questions").open=true;
      paint();
      get("questions").scrollIntoView({block:"nearest"});
    });
    return button;
  }

  function showQuestions(phase) {
    const groups = [...rounds.values()].flatMap(rows=>[...rows.values()]).filter(row=>row.researchRequests.length);
    const panel=get("questions");
    panel.hidden=!groups.length;
    if (phase!==questionPhase) {
      questionPhase=phase;
      questionDraft=null; selectedQuestion=null; library=false;
      panel.open=phase==="Source check";
    }
    const visible=questionDraft ? groups.filter(row=>row===questionDraft) : groups;
    if (!selectedQuestion && visible.length) selectedQuestion={row:visible[0], index:0};
    const key=JSON.stringify([library,selectedQuestion?.row.group,selectedQuestion?.index,checks.map(c=>[c.claim,c.records.length,c.result]),questionDraft?.round,questionDraft?.group,groups.map(r=>[r.round,r.group,r.id,r.researchRequests])]);
    if (questionKey===key) return;
    questionKey=key;
    const count=groups.reduce((sum,row)=>sum+row.researchRequests.length,0);
    const roundNumbers=[...new Set(groups.map(row=>row.round))];
    const roundLabel=roundNumbers.length===1 ? "Round "+roundNumbers[0] : roundNumbers.length+" rounds";
    get("questions-summary").textContent=roundLabel+" · "+count+" raised · "+groups.length+(groups.length===1?" draft":" drafts");
    get("all-questions").hidden=visible.length===groups.length;
    get("question-list").replaceChildren(...visible.map(row=>{
      const section=node("section"), header=node("header"), list=node("ul");
      const name=row.id==null ? label(row) : "Draft "+(row.id+1)+" · "+label(row);
      header.append(node("strong",name+(roundNumbers.length>1?" · Round "+row.round:"")));
      if (row.text) {
        const read=node("button","Read draft →");
        read.type="button";
        read.addEventListener("click",()=>readDraft(row));
        header.append(read);
      }
      list.append(...row.researchRequests.map((text,index)=>{
        const li=node("li"), button=node("button",text);
        button.type="button";
        button.dataset.question=row.round+"-"+row.group+"-"+index;
        button.setAttribute("aria-pressed",String(selectedQuestion?.row===row && selectedQuestion.index===index));
        button.onclick=()=>{
          pauseHere(); selectedQuestion={row,index}; library=false; paint();
          get("question-list").querySelector('[data-question="'+button.dataset.question+'"]')?.focus();
        };
        li.append(button);return li;
      }));
      section.append(header,list);
      return section;
    }));
    const evidence=get("question-evidence");
    evidence.replaceChildren();
    if (!selectedQuestion) return;
    const {row,index}=selectedQuestion;
    const ref="D"+(row.id+1)+"Q"+(index+1);
    const linked=checks.filter(c=>row.id!=null && c.writer_question_ids?.includes(ref));
    if (!linked.length && !library) {
      evidence.append(node("p","No sources linked to this question."));
      const button=node("button","View this round’s sources →");
      button.type="button"; button.onclick=()=>{pauseHere(); library=true;paint();};
      evidence.append(button);return;
    }
    const evidenceChecks=library ? checks.filter(c=>c.writerRound===row.round) : linked;
    evidence.append(node("strong",library ? "Round "+row.round+" source library" : "Sources for this question"));
    if (!evidenceChecks.length) evidence.append(node("p","No source checks recorded for this round at this moment."));
    for (const check of evidenceChecks) {
      evidence.append(node("h4",check.claim));
      if(check.result) evidence.append(node("p",check.result.finding || check.result.outcome));
      if(!check.records.length) evidence.append(node("small","No passages recorded at this moment."));
      for (const rec of check.records) {
        const entry=node("details"), cited=check.result?.sources?.includes(rec.id);
        let url;
        try {url=new URL(rec.url);} catch {url=null;}
        entry.append(node("summary",[rec.id,rec.title || rec.publisher,url?.hostname,cited?"Cited in finding":"Read"].filter(Boolean).join(" · ")),node("blockquote",rec.passage));
        if (url && ["http:","https:"].includes(url.protocol)) {
          const a=node("a","Open webpage ↗");a.href=url.href;a.target="_blank";a.rel="noopener noreferrer";entry.append(a);
        }
        evidence.append(entry);
      }
    }
  }
  get("all-questions").addEventListener("click",()=>{
    questionDraft=null;
    dirty=true;
    paint();
    get("questions").querySelector("summary").focus();
  });

  function readDraft(row, quote) {
    pauseHere();
    paint();
    openDraftPreview(row, label(row));
    if (quote) {
      const body = document.getElementById("draft-body");
      highlight(body, quote);
      body.querySelector("mark")?.scrollIntoView({block:"center"});
    }
  }

  // Use the journal's draft IDs for edges, including pairs spanning two rounds.
  function drawPhase(rows, detail, origin, review, selected) {
    const graph = get("phase-map");
    const checking = detail?.kind === "research";
    const read = pinnedRead ?? review?.current ?? 0;
    const pair = review?.pairs[Math.floor(read / 2)];
    const lanes = [...rows];
    for (const draft of pair?.drafts || []) {
      const row = laneForDraft(draft.id);
      if (row && !lanes.includes(row)) lanes.push(row);
    }
    if (origin && checking && !lanes.includes(origin)) lanes.push(origin);
    const key = JSON.stringify([source,graph.clientWidth,checking,detail?.stage,detail?.url,detail?.query,
      checking && research.claim,checking && research.records, selected?.id, read, pair?.drafts.map(d=>d.id),
      winner,lanes.map(r=>[r.round,r.group,r.name,r.id,!!r.text,r.researchRequests.length]),origin?.id]);
    if (phaseKey === key) return;
    phaseKey = key;
    graph.replaceChildren();
    const lines = shape(graph,"svg",{"aria-hidden":"true"});
    function column(title) {
      const col = node("div");
      col.append(node("small",title));
      graph.append(col);
      return col;
    }
    const swarms = column("Swarm"), drafts = column("Drafts");
    const work = column(checking ? "Public sources" : winner !== null ? "Manuscript" : "Reviewer");
    const edges = [], documents = new Map();
    function chip(parent, title, action, active=false) {
      const item = node(action ? "button" : "span",title);
      if (action) {
        item.type="button";
        item.addEventListener("click",action);
      }
      if (active) item.classList.add("qr-active-node");
      parent.append(item);
      return item;
    }
    for (const row of lanes) {
      const active = checking ? row === origin : winner !== null ? row.id === winner : pair?.drafts.some(d=>d.id===row.id);
      const from = chip(swarms,label(row),null,active);
      const draftRow=node("div");
      draftRow.className="qr-draft-node";
      drafts.append(draftRow);
      const doc = chip(draftRow,row.id == null ? row.stage : "Draft "+(row.id+1),row.text ? ()=>readDraft(row) : null,active);
      if (row.researchRequests.length) draftRow.append(questionBadge(row));
      edges.push([from,doc,active]);
      documents.set(row.id,draftRow);
    }
    function connect(ids,target,active) {
      for (const id of ids) if (Number.isInteger(id) && documents.has(id)) edges.push([documents.get(id),target,active]);
    }
    if (checking) {
      const ids = [origin?.id];
      for (const record of research.records) {
        const title = [record.id,record.title || record.publisher || record.url].filter(Boolean).join(" · ");
        const target = chip(work,title,()=>{
          pauseHere();
          selectedSource = record;
          get("inspector").open=true;
          paint();
        },record === selected);
        target.setAttribute("aria-pressed",String(record === selected));
        connect(ids,target,record === selected);
      }
      if (!research.records.length || ["search","search_response","reading"].includes(detail.stage)) {
        const caption = {search:detail.query,search_response:detail.query,reading:detail.url,claim:"Claim selected",finding:"Finding recorded"};
        connect(ids,chip(work,caption[detail.stage] || "Identifying claims",null,true),true);
      }
    } else if (winner !== null) {
      connect([winner],chip(work,"Draft "+(winner+1)+" selected",null,true),true);
    } else if (pair) {
      const first = pair.drafts[read % 2], second = pair.drafts[1-read % 2];
      const target = chip(work,"Draft "+(first.id+1)+" → Draft "+(second.id+1),()=>{
        pauseHere(); pinnedRead=read; previewOpen=true; get("review-panel").open=true; paint();
      },true);
      connect(pair.drafts.map(d=>d.id),target,true);
    } else chip(work,"Comparing drafts");
    const bounds = graph.getBoundingClientRect();
    for (const [from,to,active] of edges) {
      const a=from.getBoundingClientRect(), b=to.getBoundingClientRect();
      const x=a.right-bounds.left, u=b.left-bounds.left, mid=(x+u)/2;
      const y=a.top+a.height/2-bounds.top, v=b.top+b.height/2-bounds.top;
      shape(lines,"path",{d:`M${x} ${y} C${mid} ${y} ${mid} ${v} ${u} ${v}`,fill:"none",
        stroke:active ? "#d5ec8a" : "#758e80","stroke-width":active ? 1.7 : 1});
    }
  }
  function desk(rows,lane) {
    const interrupted = position >= elapsed && ["failed","stopped"].includes(status);
    let stage = lane?.stage || "Waiting";
    if (lane && winner !== null && lane.id !== null) {
      stage = lane.id === winner ? "Selected manuscript" : "Alternative draft";
      if (lane.stage === "Output limit reached") stage += " · output limit";
    } else if (interrupted && lane?.id == null) {
      stage = terminal[status];
    }
    const prior = !lane?.text && lane && rounds.get(shownRound-1)?.get(lane.group);
    const manuscript = prior?.text && !["Empty output","Duplicate draft"].includes(lane.stage) ? prior : lane;
    if (manuscript !== lane) stage = "Previous draft · " + lane.stage;
    get("author").textContent = manuscript ? label(manuscript) + " · Round " + manuscript.round : "";
    get("draft-status").textContent = stage;
    const open = get("open-draft");
    open.hidden = !manuscript?.text;
    open.onclick = open.hidden ? null : () => readDraft(manuscript);
    const quote = panelEvent?.kind === "research" && Number.isInteger(research.draft) && research.draft===manuscript?.id ? research.quote : "";
    const key = [shownRound,lane?.group,manuscript?.text,quote].join("|");
    if (key !== draftKey) {
      draftKey = key;
      const {title,body} = splitDraft(manuscript?.text || "");
      get("title").textContent = title || (body ? label(lane) + " draft" : "Awaiting draft");
      get("words").textContent = (body.match(/\S+/gu) || []).length + " words";
      get("prose").replaceChildren(body ? manuscriptBody(body) : document.createTextNode(lane?.stage === "Empty output" ? "The writer returned an empty draft." : "The writer’s words will appear here."));
      highlight(get("title"),quote);
      highlight(get("prose"),quote);
    }
    const roster = [shownRound,lane?.group,lane?.agents.length,lane?.kept?.join(",")].join("|");
    if (roster !== rosterKey) {
      rosterKey = roster;
      get("assignments").hidden = !lane?.agents.length && !lane?.parents?.length;
      get("objective").textContent = [lane?.objective, lane?.parents?.length ? "Parent drafts: "+lane.parents.map(id=>id+1).join(", "):""].filter(Boolean).join(" ");
      get("roster").replaceChildren(...(lane?.agents || []).map(agent=>{
        const li=node("li",agent.focus);
        li.append(node("small",lane.kept===null ? "Assigned" : lane.kept.includes(agent.id) ? "● Retained" : "Set aside"));
        return li;
      }));
    }
    const ideas = rows.map(row => row.idea ? row : rounds.get(shownRound-1)?.get(row.group))
      .filter(row=>row?.idea).sort((a,b)=>b.ideaAt-a.ideaAt);
    const newKey = JSON.stringify([shownRound,...ideas.map(row=>[row.group,row.idea])]);
    if (newKey !== ideasKey) {
      ideasKey = newKey;
      const focus = get("ideas").contains(document.activeElement) ? document.activeElement.dataset.group : null;
      const items = ideas.map(row=>{
        const button = node("button"), meta=node("span",label(row));
        button.type="button";button.className="qr-note";button.dataset.group=row.group;
        button.style.setProperty("--lane",palette[row.group%palette.length]);
        meta.className="qr-note-meta";
        if (row.round !== shownRound) meta.append(" · Round " + row.round);
        if (!historyOnly) meta.append(node("time",clock(row.ideaAt)));
        const quote=node("span",row.idea);quote.className="qr-idea-title";
        button.append(meta,quote);button.addEventListener("click",()=>choose(row));
        return button;
      });
      const empty = node("p","Waiting for a draft excerpt.");empty.className="qr-empty";
      get("ideas").replaceChildren(...(items.length ? items : [empty]));
      if (focus !== null) [...get("ideas").children].find(b=>b.dataset.group===focus)?.focus({preventScroll:true});
    }
    for (const button of get("ideas").querySelectorAll("button")) button.setAttribute("aria-pressed",Number(button.dataset.group)===lane?.group);
  }
  function paint() {
    if (!source || !root.getClientRects().length) return;
    const end = through === null ? events.length : through+1;
    if (applied > end || (applied && events[applied-1].at > position)) resetModel();
    while (applied < end && events[applied].at <= position) {
      apply(events[applied++]);
      dirty = true;
    }
    const active = !terminal[status];
    const isLive = active && following;
    get("status").textContent = terminal[status] || (status==="stopping" ? "Stopping" : "Running");
    get("live").setAttribute("aria-pressed",String(isLive));
    get("history").setAttribute("aria-pressed",String(!isLive));
    get("play").textContent = replaying ? "Pause" : position>=elapsed ? "Replay" : "Play";
    get("play").disabled = elapsed===0;
    get("seek").max = elapsed;
    get("seek").value = position;
    get("seek").setAttribute("aria-valuetext",clock(position)+" of "+clock(elapsed));
    get("seek").style.setProperty("--pos",(elapsed ? 100*position/elapsed : 0)+"%");
    get("clock").textContent=clock(position);
    get("duration").textContent=clock(elapsed);
    root.querySelector(".qr-transport").hidden=isLive || historyOnly;
    const current = events[applied - 1];
    const detail = historyOnly && !current?.archivedSearches ? null : panelEvent;
    const logDetail = detail?.kind === "research" && !selectedSource &&
      ["search", "search_response", "archive"].includes(detail.stage);
    searchHistory.render({
      available: logDetail, archive: current?.archivedSearches,
      live: isLive, time: position, current, index: applied - 1,
      finished: Boolean(terminal[status]) && applied === events.length
    });
    if (!dirty) return;
    dirty = false;
    renderMoments();
    get("event").textContent = message;
    const owner = detail?.kind === "writer" ? rounds.get(detail.round)?.get(detail.group) : null;
    const origin = laneForDraft(research.draft);
    const reviewVisible = detail?.kind.startsWith("review") && pairReview;
    const selected = selectedSource || (detail?.stage === "passage" ? detail.record : null);
    displayInspector(reviewVisible || logDetail ? null : detail, owner, owner ? label(owner) : "", research, origin, selected);
    displayPairReview(reviewVisible, detail, revealReview, reviewVisible && !isLive ? nextReviewRead() : -1, pinnedRead, previewOpen, isLive);
    revealReview = false;
    root.querySelector(".qr-dispatch").hidden = Boolean(detail);
    const keys = [...rounds.keys()];
    let autoRound = keys.at(-1);
    if (winner!==null) {
      const winningRound = keys.find(r=>[...rounds.get(r).values()].some(row=>row.id===winner));
      autoRound = winningRound ?? autoRound;
    }
    shownRound = rounds.has(roundChoice) ? roundChoice : autoRound;
    const rows = [...(rounds.get(shownRound)?.values() || [])];
    const lane = rows.find(row=>row.group===groupChoice) || rows.find(row=>winner!==null && row.id===winner) ||
      rows.find(row=>row===owner || (detail?.kind==="research" && row===origin)) || rows[0];
    const agents=rows.reduce((sum,row)=>sum+row.agents.length,0);
    get("count").textContent = rows.length ? "Round "+shownRound+" · "+rows.length+(rows.length===1?" writer":" writers")+
      (agents ? " · "+agents+(historyOnly?" recorded":"")+" agents" : "") : "";
    const phase = reviewVisible || reviewingRound != null ? "Editorial review" : detail?.kind === "research" ? "Source check" :
      winner !== null ? "Result" : rows.length ? (shownRound > 1 ? "Revising" : "Drafting") : "Preparing";
    showQuestions(phase);
    const phaseRound = reviewVisible ? pairReview.plan.round : detail?.round ?? shownRound;
    const modeStatus = isLive && reviewVisible ? "Following reviewer" : replaying ? "Playing" :
      active && !following && stepAt.at(-1) ? "Live at " + stepAt.at(-1)[0] : "";
    get("location").textContent = [phase === "Source check" ? sourceGroup(detail.phase || researchPhase, keys.at(-1)) : phaseRound && "Round "+phaseRound, phase, modeStatus].filter(Boolean).join(" · ");
    const reviewing = Boolean(reviewVisible || reviewingRound != null);
    const checking = detail?.kind === "research";
    const phaseMap = reviewing || (checking && !current?.archivedSearches) || winner !== null;
    field.hidden = phaseMap || Boolean(current?.archivedSearches);
    get("phase-map").hidden = !phaseMap;
    root.querySelector(".qr-desk").hidden = reviewing || checking;
    if (phaseMap) drawPhase(rows,detail,origin,reviewing ? pairReview : null,selected);
    else if (!field.hidden) draw(rows,lane);
    if (!reviewing && !checking) desk(rows,lane);
  }
  function live(run,journal) {
    if (!run || !journal) return;
    if (source!==run.id || journal.start!==events.length) reset(run.id,run.brief,run.status);
    status=run.status;
    for (const event of journal.events) events.push(event);
    elapsed=journal.elapsed;
    if (following) {
      position=elapsed;
      if (terminal[status]) following=false;
    }
    dirty = true;
    paint();
  }
  function saved(id,data) {
    reset(id,data.configuration?.writing_brief,"complete");
    following=false;
    if (Array.isArray(data.activity) && data.activity.length) {
      events = [...data.activity];
      elapsed = events.at(-1).at;
    } else {
      historyOnly = true;
      const archivedSearches = (data.evidence_snapshots || []).flatMap(snap => (snap.queries || []).map(query => ({
        event: {query}, group: snap.phase === "upfront" ? "Before drafting" : "Between rounds"
      })));
      const groups = new Map();
      for (const c of data.candidates) {
        const round=c.round ?? 1, group=groups.get(round) || 0;
        groups.set(round,group+1);
        const base={at:0,round,group};
        const kept=c.kept_agents || [];
        events.push({...base,kind:"plan",name:c.strategy || "draft",parents:c.parents || [],
          agents:kept.map(id=>({id,focus:"Recorded agent "+(id+1)}))},
          {...base,kind:"writer",kept}, {...base,kind:"text",text:c.text || "",finished:true},
          {...base,kind:"candidate",id:c.id,status:c.hit_limit?"limit":"ready",
            ...(Array.isArray(c.research_requests) && c.research_requests.length ? {research_requests:c.research_requests} : {})});
      }
      if (archivedSearches.length) events.push({at:0,kind:"research",phase:"archive",stage:"archive",archivedSearches});
      events.push({at:0,kind:"winner",id:data.winner});
    }
    position=elapsed;
    paint();
  }
  function stopPlayback() {
    replaying=false;following=false;clearInterval(tick);tick=null;dirty=true;
  }
  function pauseHere() {
    stopPlayback();
    // Freeze the exact journal boundary even if the next poll has the same timestamp.
    through=applied-1;
  }
  function clearSelection() {
    questionDraft=null;
    questionPhase="";
    selectedSource = null;
    pinnedRead = roundChoice = groupChoice = null;
    previewOpen = false;
  }
  function jumpTo(index) {
    const event = events[index];
    if (!event) return;
    stopPlayback();
    clearSelection();
    // Batch events can share a timestamp. Restore exactly the selected event.
    through=index;
    position=event.at;
    if (event.kind === "writer" || event.kind === "candidate") {
      roundChoice = event.round;
      groupChoice = event.group;
    }
    get("inspector").open=true;
    revealReview=event.kind.startsWith("review");
    paint();
  }
  function nextReviewRead() {
    const start = pairReview.complete ? events.indexOf(pairReview.plan)+1 : applied;
    for (let i=start; i<events.length; i++) {
      const e=events[i];
      if (e.round!==pairReview.plan.round) break;
      if (e.kind==="review_complete") return pairReview.complete ? -1 : i;
      if (e.kind==="review_reads" && e.stage==="reading") return i;
      if (e.kind!=="review_reads") break;
    }
    return -1;
  }
  function momentTitle(e) {
    const key = e.round + "/" + e.group;
    if (e.kind === "plan") {
      momentPlans.set(key,e);
      return e.group === 0 && !historyOnly ? "Writing begins" : "";
    }
    const plan = momentPlans.get(key);
    if (e.kind === "writer" && plan?.agents?.length && !historyOnly) return label(plan)+" selection";
    if (e.kind === "candidate" && e.id != null) return "Draft "+(e.id+1)+(plan ? " · "+label(plan) : "");
    if (e.kind === "review") {
      momentReview = e;
      return "Review comparisons";
    }
    if (e.kind === "review_reads" && e.stage === "reading" && momentReview?.round === e.round) {
      const pairs = momentReview.matchups;
      const pair = pairs?.[Math.floor(e.start / 2)];
      if (!pair) return "";
      const total = 2 * pairs.length, first = e.start + 1;
      if (e.count > 1) return "Reads " + first + "–" + (e.start + e.count) + " of " + total + " · Batch";
      const order = e.start % 2;
      return "Read " + first + " of " + total + " · Draft " + (pair[order]+1) + " → Draft " + (pair[1-order]+1);
    }
    if (e.kind === "review_complete") return "Comparison results";
    if (e.kind === "round_decision") {
      return e.action === "stop"
        ? "Stop · " + (e.reason_code || "converged").replaceAll("_", " ")
        : "Continue to Round " + (e.round + 1);
    }
    if (e.kind === "research") {
      switch (e.stage) {
        case "archive": return "Search history";
        case "claim": return "Claim · "+e.claim;
        case "search": return "Search · "+e.query;
        case "search_response": return [e.error ? "Search failed" : "Search response", e.query].filter(Boolean).join(" · ");
        case "reading": return "Open webpage · "+e.url;
        case "passage": return "Read source · "+(e.record?.title || e.record?.publisher || e.record?.url);
        case "finding": return "Finding · "+(e.finding || e.outcome);
      }
    }
    if (e.kind === "winner") return "Selected draft "+(e.id+1);
    return {start:"Run started", complete:"Run complete", stopped:"Run stopped", failed:"Run failed"}[e.kind] || "";
  }

  const stepGroups=new Map(), stepAt=[];
  let latestRound=0, researchGroup="", stepsKey="", phaseListKey="";
  const stageNames={start:"Writing brief",plan:"Assign agents",writer:"Select trajectories",text:"Write drafts",
    candidate:"Draft ready",review:"Compare pairs",review_reads:"Read pairs",review_complete:"Review result",
    round_decision:"Next round decision",winner:"Select manuscript",notes:"Editorial notes",complete:"Run complete",
    stopping:"Stopping",stopped:"Stopped",failed:"Failed"};
  const sourceNames={claim:"Identify claim",search:"Search",search_response:"Search response",archive:"Search history",reading:"Open webpage",passage:"Read passages",finding:"Record finding"};
  function indexStep(event,index) {
    if(event.kind==="plan") latestRound=event.round;
    let group, name=stageNames[event.kind];
    if(event.kind==="research"){
      if(!event.stage || !researchGroup) researchGroup=sourceGroup(event.phase, latestRound);
      group=researchGroup;
      name=sourceNames[event.stage] || (latestRound ? "Research handoff" : "Plan research");
    } else {
      if (event.kind==="plan") researchGroup="";
      group=event.kind==="start"?"Start":["winner","notes","complete","failed","stopped","stopping"].includes(event.kind)?"Outcome":"Round "+(event.round ?? latestRound);
      if(event.kind==="text" && (event.round ?? latestRound)>1) name="Revise drafts";
    }
    if (!name) {stepAt[index]=stepAt[index-1];return;}
    if (!stepGroups.has(group)) stepGroups.set(group,new Map());
    const stages=stepGroups.get(group);
    if(!stages.has(name)) stages.set(name,index);
    if(event.research_requests?.length){name="Writer questions";if(!stages.has(name))stages.set(name,index);}
    const previous=stepAt[index-1];
    stepAt[index]=previous?.[0]===group && previous[1]===name ? previous : [group,name];
  }
  const phaseSelect = get("phase");
  function jumpToPhase(group) {
    jumpTo(stepGroups.get(group)?.values().next().value);
  }
  phaseSelect.addEventListener("change", () => jumpToPhase(phaseSelect.value));
  get("prev-phase").onclick = () => jumpToPhase(phaseSelect.options[phaseSelect.selectedIndex - 1]?.value);
  get("next-phase").onclick = () => jumpToPhase(phaseSelect.options[phaseSelect.selectedIndex + 1]?.value);

  function renderSteps() {
    const current = stepAt[applied - 1], liveEdge = stepAt.at(-1);
    const group = current?.[0] ?? stepGroups.keys().next().value;
    get("run-steps").hidden = !group;
    if (!group) return;
    const pendingOutcome = !terminal[status] && !stepGroups.has("Outcome");
    const listKey = stepGroups.size + "/" + pendingOutcome;
    if (listKey !== phaseListKey) {
      phaseListKey = listKey;
      const options = Array.from(stepGroups.keys(), name => new Option(name, name));
      if (pendingOutcome) {
        const outcome = new Option("Outcome", "Outcome");
        outcome.disabled = true;
        options.push(outcome);
      }
      phaseSelect.replaceChildren(...options);
    }
    if (phaseSelect.value !== group) phaseSelect.value = group;
    get("prev-phase").disabled = phaseSelect.selectedIndex === 0;
    const next = phaseSelect.options[phaseSelect.selectedIndex + 1];
    get("next-phase").disabled = !next || next.disabled;

    const items = new Map(stepGroups.get(group));
    if (!terminal[status]) {
      const pending = group === "Outcome" ? ["Select manuscript","Run complete"] :
        group.startsWith("Round ") ? ["Compare pairs","Review result"] : [];
      for (const name of pending) if (!items.has(name)) items.set(name, null);
    }
    const key = JSON.stringify([group, [...items]]);
    const container = get("phase-steps");
    if (key !== stepsKey) {
      stepsKey = key;
      const focusedStep = container.contains(document.activeElement) ? document.activeElement.dataset.step : null;
      container.replaceChildren(...Array.from(items, ([name, index]) => {
        const button = node("button");
        button.type = "button";
        button.dataset.step = name;
        button.disabled = index === null;
        button.onclick = () => {
          jumpTo(index);
          if (name === "Writer questions" || name === "Research handoff") get("questions").open = true;
        };
        return button;
      }));
      if (focusedStep) Array.from(container.children).find(b => b.dataset.step === focusedStep)?.focus({preventScroll:true});
    }
    for (const button of container.children) {
      const name = button.dataset.step;
      const latest = !terminal[status] && group === liveEdge?.[0] && name === liveEdge[1];
      const caption = (button.disabled ? "○ " : latest ? "● " : "✓ ") + name;
      if (button.textContent !== caption) button.textContent = caption;
      if (name === current?.[1]) button.setAttribute("aria-current","step");
      else button.removeAttribute("aria-current");
    }
  }

  function renderMoments() {
    const select = get("all-moments");
    if (momentCount < 0) {
      select.replaceChildren(new Option("Choose a moment…",""));
      stepGroups.clear();stepAt.length=0;latestRound=0;researchGroup=stepsKey=phaseListKey="";
      moments.clear();
      momentPlans.clear();
      momentReview = null;
    }
    for (let i=Math.max(0,momentCount); i<events.length; i++) {
      const event = events[i], title = momentTitle(event);
      indexStep(event,i);
      if (!title) continue;
      const section = stepAt[i]?.[0] || "Outcome";
      let group = select.lastElementChild;
      if (!group || group.label !== section) {
        group = document.createElement("optgroup");
        group.label = section;
        select.append(group);
      }
      group.append(new Option((historyOnly ? "" : clock(event.at)+" · ")+title,i));
      moments.add(i);
    }
    momentCount=events.length;
    renderSteps();
    const selected = moments.has(applied-1) ? String(applied-1) : "";
    if (select.value !== selected) select.value=selected;
    get("moments").hidden = following || !moments.size;
  }
  get("all-moments").addEventListener("change",event=>{
    if (event.target.value!=="") jumpTo(Number(event.target.value));
  });
  function resumeLive() {
    stopPlayback();
    clearSelection();
    through=null;
    following=true;
    position=elapsed;
    if (pairReview && !pairReview.complete) revealReview=true;
    paint();
  }
  get("history").addEventListener("click",()=>{
    if (following || replaying) { pauseHere();paint(); }
  });
  get("seek").addEventListener("input",()=>{
    stopPlayback();clearSelection();through=null;
    position=Number(get("seek").value);paint();
  });
  get("play").addEventListener("click",()=>{
    if (replaying) {pauseHere();paint();return;}
    clearSelection();
    through=null;
    if (position>=elapsed) {
      position=0;
      resetModel();
    }
    following=false;replaying=true;lastTick=performance.now();dirty=true;paint();
    tick=setInterval(()=>{
      const now=performance.now();
      position=Math.min(elapsed,position+(now-lastTick)/1000);
      lastTick=now;
      if (position>=elapsed) stopPlayback();
      paint();
    },125);
  });
  new ResizeObserver(()=>{dirty=true;paint();}).observe(root.querySelector(".qr-map"));
  coarsePointer.addEventListener("change",()=>{dirty=true;paint();});
  return {
    live,saved,resumeLive,
    cursor:()=>({id:source || "",after:events.length}),
    show:()=>{dirty=true;paint();}
  };
})();
