import {colors, createPressroom} from "./pressroom.js";

// Authored briefs let players replay the same decision and see what their choices changed.
const briefs = {
  bench: {
    detail: "For the city council. Keep a rest stop and address the neighbors’ concern.",
    angles: [
      ["A shorter walk", "Who needs a break?", "access", "A seat halfway to the market puts the walk within reach for someone with a sore knee."],
      ["Trace the route", "Where is the next seat?", "evidence", "Walk the route with a resident and mark the longest stretch without a seat."],
      ["After dark", "Who loses sleep?", "objection", "Late conversations can carry through the windows directly above a bench."],
      ["Time to rest", "Who needs to pause?", "access", "A place to catch your breath can make the return trip possible."]
    ],
    lead: "A bench changes how far a neighborhood extends on foot.",
    ending: "Keep a public seat on this route.",
    task: "An upstairs neighbor objects to late-night noise. Which group would test the draft against that objection?",
    strategy: 1,
    edits: [
      "Build another row of seats in the same spot so everyone has room.",
      "Try moving the seat toward the lit bus stop, then ask walkers and upstairs residents how the move worked.",
      "Treat every letter about a bench as a vote and follow the majority.",
      "Set the question of seating aside and commission a mural instead."
    ],
    verdict: "The trial preserves a rest stop and gives the neighbors a way to test the change."
  },
  library: {
    detail: "For a library director. Combine two volunteers’ plans into one affordable pilot.",
    angles: [
      ["One shelf", "Limit the footprint.", "space", "Use one shelf near the entrance for the book exchange."],
      ["Sort returns", "Who does the work?", "staff", "A volunteer can check incoming books during the existing Saturday shift."],
      ["A small corner", "Limit the floor space.", "space", "A compact display leaves room for the entrance queue."],
      ["Count the books", "Will anyone use it?", "measure", "Count books taken and books left over each week."]
    ],
    lead: "A book exchange could reach readers who rarely borrow from the collection.",
    ending: "Try a short pilot before committing more space.",
    task: "One volunteer offers shelf space. Another offers Saturday staffing. Which group can turn both proposals into one plan?",
    strategy: 2,
    edits: [
      "Give each branch its own permanent exchange this month.",
      "Defer a decision until every volunteer agrees on how to staff it.",
      "Pair the donated shelf with the Saturday shift for four weeks, then use the weekly counts to decide whether to continue.",
      "Replace the exchange with an online book club."
    ],
    verdict: "The four-week pilot combines both offers and gives the director a decision point."
  },
  garden: {
    detail: "For first-time gardeners. Give a reader one practical test before watering.",
    angles: [
      ["Beneath the surface", "Check the root zone.", "method", "Feel the soil a little below the surface before picking up the watering can."],
      ["A shaded pot", "Compare two locations.", "example", "A pot in shade can stay damp while its neighbor in the sun dries out."],
      ["Dry-looking soil", "Question appearances.", "caveat", "A pale crust can hide damp soil underneath."],
      ["The finger test", "Check below the topsoil.", "method", "A fingertip in the soil tells you more than a glance at the top."]
    ],
    lead: "A watering schedule is an awkward fit for a row of different pots.",
    ending: "Let the condition of each pot guide the next watering.",
    task: "Every earlier draft opens with a calendar. Which group can set those drafts aside and find a genuinely fresh opening?",
    strategy: 3,
    edits: [
      "Print a calendar and put every pot on the same schedule.",
      "Wait for the leaves to wilt before making any decision.",
      "Average last week’s watering times and use that for every pot.",
      "Tomorrow morning, compare two pots with a fingertip. If one is still damp below the surface, leave that one for another day."
    ],
    verdict: "The new opening gives a beginner a test they can try on two pots."
  }
};
const strategies = [
  ["Develop", "Build out a promising draft."], ["Challenge", "Probe an objection and repair the argument."],
  ["Synthesize", "Combine ideas from earlier drafts."], ["Explore", "Start again from the original brief."]
];
const explanations = {
  gather: "This is a scripted, one-group simulation. In a real run, four agents follow different prompts through the same model. Conclave keeps three diverse internal trajectories using cosine distance. The angle cards stand in for those trajectories.",
  revise: "In the default solver, four groups develop, challenge, synthesize and explore across two rounds. The writer receives the shared brief, selected agents’ cached states and any parent drafts. Here you direct one group and see an authored revision.",
  review: "Conclave presents each pair of distinct drafts in both orders. It combines the two preference margins to reduce the advantage of appearing first. Here you play the reviewer and cast both votes.",
  finish: "Your points measure the editorial decisions in this game. Conclave ranks actual manuscripts using pairwise preference and length fit, and favors a completed draft. An earlier draft can still win after revision."
};
const $ = id => document.getElementById(id);
const make = (tag, text, cls) => {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (cls) element.className = cls;
  return element;
};
let game, best = 0;
try { best = Number(localStorage.getItem("conclave.arcade.best")) || 0; } catch { /* Optional. */ }
const room = createPressroom($("room"), pick);
const number = n => String(n).padStart(3, "0");
const letter = n => "ABCD"[n];
const phaseOrder = ["gather", "revise", "review", "finish"];

function reset() {
  game = {brief: briefs[$("brief-select").value], phase: "gather", angles: [], strategy: null,
          score: 0, drafts: [], order: [0, 1], votes: [], vote: null, winner: 0, feedback: ""};
  render();
}
function option(i, title, description, badge) {
  const button = make("button", undefined, "option");
  button.type = "button"; button.setAttribute("aria-pressed", "false");
  button.style.setProperty("--swatch", colors[badge]);
  const icon = make("span", letter(badge), "letter");
  icon.setAttribute("aria-hidden", "true");
  const label = make("span");
  label.append(make("span", title, "option-title"), make("span", description, "option-detail"));
  button.append(icon, label);
  button.addEventListener("click", () => pick(i));
  return button;
}
function render(focusHeading = false) {
  const {phase, brief} = game;
  const choices = $("choices");
  choices.replaceChildren();
  choices.className = phase === "review" ? "pair" : phase === "finish" ? "finish" : "";
  $("brief-detail").textContent = brief.detail;
  $("explain").textContent = explanations[phase];
  $("score").textContent = number(game.score); $("best").textContent = number(best);
  $("seed").hidden = phase !== "revise";
  [...$("steps").children].forEach((item, i) => {
    const index = phaseOrder.indexOf(phase);
    if (i === index) item.setAttribute("aria-current", "step"); else item.removeAttribute("aria-current");
    item.classList.toggle("done", i < index);
  });
  if (phase === "gather") {
    $("stage-title").textContent = "Gather three perspectives";
    $("instruction").textContent = "Route three agents to the writer. Look for angles that add something different.";
    brief.angles.forEach(([title, desc], i) => choices.append(option(i, title, desc, i)));
    $("advance").textContent = "Send to writer →";
  } else if (phase === "revise") {
    $("stage-title").textContent = "Choose a revision strategy";
    $("instruction").textContent = brief.task;
    $("seed").textContent = game.drafts[0];
    strategies.forEach(([title, desc], i) => choices.append(option(i, title, desc, i)));
    $("advance").textContent = "Run revision →";
  } else if (phase === "review") {
    $("stage-title").textContent = game.votes.length ? "Judge them in reverse order" : "Which draft serves the brief?";
    $("instruction").textContent = game.votes.length ? "The manuscripts have traded places. Read them again and cast your second vote." : "Read both manuscripts against the brief above. Choose the one you would send to the reader.";
    game.order.forEach((id, i) => choices.append(option(i, "Draft " + letter(id), game.drafts[id], id)));
    $("advance").textContent = game.votes.length ? "Print the winner →" : "Vote and swap →";
  } else {
    $("stage-title").textContent = "Your manuscript is in print";
    $("instruction").textContent = `Draft ${letter(game.winner)} · ${game.score} of 300 points`;
    choices.append(make("p", game.drafts[game.winner], "result-text"));
    $("advance").textContent = "Play again ↻";
  }
  updateControls();
  if (focusHeading) $("stage-title").focus({preventScroll:true});
}
function updateControls() {
  const {phase, angles, strategy, order, votes, vote, winner} = game;
  const picks = phase === "gather" ? angles : phase === "revise" && strategy !== null ? [strategy] : [];
  [...$("choices").querySelectorAll("button")].forEach((button,i) => {
    button.setAttribute("aria-pressed", String(phase === "review" ? vote === order[i] : picks.includes(i)));
  });
  let ready = true, counter = "";
  if (phase === "gather") { ready = angles.length === 3; counter = `${angles.length} / 3 routed`; }
  if (phase === "revise") { ready = strategy !== null; counter = "Draft A"; }
  if (phase === "review") { ready = vote !== null; counter = `Pass ${votes.length+1} / 2`; }
  $("counter").textContent = counter;
  $("advance").disabled = !ready;
  $("feedback").textContent = game.feedback;
  room.update(phase, picks, order, winner, votes.length === 1);
}
function pick(i) {
  if (game.phase === "gather") {
    if (game.angles.includes(i)) game.angles = game.angles.filter(id => id !== i);
    else if (game.angles.length < 3) game.angles.push(i);
    else { game.feedback = "All three routes are full. Release one agent to swap it."; updateControls(); return; }
    game.feedback = game.angles.length === 3 ? "Three routes connected. Send your selection to the writer." : "";
  } else if (game.phase === "revise") game.strategy = i;
  else if (game.phase === "review") game.vote = game.order[i];
  updateControls();
}
function advance() {
  if ($("advance").disabled) return;
  const {brief, phase} = game;
  if (phase === "gather") {
    const notes = game.angles.map(i => brief.angles[i]);
    const diversity = new Set(notes.map(a => a[2])).size;
    const points = diversity === 3 ? 100 : 60;
    game.score += points;
    game.feedback = diversity === 3 ? "+100 · Each retained angle added a different perspective." : "+60 · Two agents covered similar ground. Another angle would have broadened the draft.";
    game.drafts.push([brief.lead, ...notes.map(a => a[3]), brief.ending].join(" "));
    game.phase = "revise";
  } else if (phase === "revise") {
    const matched = game.strategy === brief.strategy;
    game.score += matched ? 100 : 40;
    game.feedback = matched ? "+100 · That strategy addresses the editor’s request." : `+40 · This edit takes another direction. ${strategies[brief.strategy][0]} fits the requested change.`;
    const notes = game.angles.map(i => brief.angles[i][3]);
    const edit = brief.edits[game.strategy];
    game.drafts.push(game.strategy === 3 ? [edit, ...notes, brief.ending].join(" ") : [brief.lead, ...notes, edit].join(" "));
    // Keep A/B labels blind to the parent/revision assignment as well as display order.
    game.bestDraft = matched ? 1 : 0;
    game.parent = 0;
    if (Math.random() < .5) {
      game.drafts.reverse(); game.bestDraft = 1 - game.bestDraft; game.parent = 1;
    }
    if (Math.random() < .5) game.order.reverse();
    game.phase = "review";
  } else if (phase === "review") {
    game.votes.push(game.vote);
    game.vote = null;
    if (game.votes.length === 1) {
      game.order.reverse();
      game.feedback = "First vote recorded. The draft letters travel with their manuscripts.";
    } else {
      const goodVotes = game.votes.filter(id => id === game.bestDraft).length;
      game.score += goodVotes * 50;
      const split = game.votes[0] !== game.votes[1];
      game.winner = split ? game.parent : game.votes[0];
      const reason = game.strategy === brief.strategy ? brief.verdict : "The earlier draft stays closer to the brief than the proposed edit.";
      game.feedback = `+${goodVotes*50} for review. ${split ? "Your votes split, so the game kept the earlier draft." : "Both votes went to the same manuscript."} Draft ${letter(game.bestDraft)} best met this brief. ${reason}`;
      best = Math.max(game.score, best);
      try { localStorage.setItem("conclave.arcade.best", String(best)); } catch { /* Optional. */ }
      game.phase = "finish";
    }
  } else { reset(); $("stage-title").focus(); return; }
  render(true);
}
$("advance").addEventListener("click", advance);
$("brief-select").addEventListener("change", reset);
function motionLabel() {
  $("motion").textContent = room.paused ? "Resume motion" : "Pause motion";
  $("motion").setAttribute("aria-pressed", String(room.paused));
}
$("motion").addEventListener("click", () => { room.toggle(); motionLabel(); });
motionLabel();
reset();
