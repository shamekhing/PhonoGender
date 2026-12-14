import { ARTICLES } from "./core.mjs";

const $ = (id) => document.getElementById(id);
const descriptions = [
  "Each token starts as a learned sound vector plus its positional encoding.",
  "The first encoder mixes sound information with two attention heads, then updates each token through a feed-forward network.",
  "The second encoder repeats that process using the contextual states from the first layer.",
  "Mean pooling averages all contextual token states, including the boundary markers.",
  "A linear classifier maps the pooled vector to three raw logits. The Contributions view shows each channel's weighted share before the bias is added.",
];

let tour = null;
let stageIndex = 0;
let headIndex = 0;
let queryIndex = 0;
let viewName = "Output";
let timer = null;

function stopPlayback() {
  if (timer) clearInterval(timer);
  timer = null;
  $("play-tour").querySelector(".control-label").textContent = "Play steps";
  $("play-tour").dataset.playing = "false";
}

function stageData() {
  if (stageIndex < tour.trace.stages.length) return tour.trace.stages[stageIndex];
  if (stageIndex === tour.trace.stages.length) {
    return { name: "Mean pool", states: [tour.trace.pooled], attention: null };
  }
  return {
    name: "Classifier",
    states: [tour.trace.logits],
    contributions: tour.trace.classifierContributions,
    attention: null,
  };
}

function matrixFor(stage) {
  if (stageIndex === 0) {
    if (viewName === "Embedding") return stage.embedded;
    if (viewName === "Position") return stage.positionVectors;
    return stage.states;
  }
  if (viewName === "Contributions" && stage.contributions) return stage.contributions;
  if (!stage.attention) return stage.states;
  if (viewName === "Q" || viewName === "K" || viewName === "V") {
    return stage.projected[viewName.toLowerCase()];
  }
  if (viewName === "After attention") return stage.afterAttentionStates;
  if (viewName === "Feed-forward") return stage.hiddenStates;
  return stage.states;
}

function color(value, maximum) {
  const intensity = Math.min(Math.abs(value) / maximum, 1);
  return value >= 0
    ? `rgba(131, 223, 197, ${0.08 + 0.88 * intensity})`
    : `rgba(238, 164, 127, ${0.08 + 0.88 * intensity})`;
}

function fitCanvas(canvas) {
  const frame = canvas.parentElement;
  frame.classList.toggle("compact", canvas.height < 260 && canvas.width <= frame.clientWidth);
}

function drawStates(stage) {
  const values = matrixFor(stage);
  const canvas = $("state-canvas");
  const context = canvas.getContext("2d");
  const left = 70;
  const top = 29;
  const available = canvas.parentElement.clientWidth || 460;
  const cell = Math.max(23, Math.min(34, Math.floor((available - left - 12) / values[0].length)));
  canvas.width = left + values[0].length * cell + 9;
  canvas.height = top + values.length * cell + 9;
  fitCanvas(canvas);
  context.fillStyle = "#10212e";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.font = "11px system-ui";
  context.textAlign = "center";
  const maximum = Math.max(...values.flat().map(Math.abs), 0.001);

  values.forEach((row, tokenIndex) => {
    context.fillStyle = "#afc4ce";
    context.textAlign = "right";
    const label = stage.contributions && viewName === "Contributions"
      ? ARTICLES[tokenIndex]
      : stageIndex < tour.trace.stages.length
      ? tour.tokens[tokenIndex]
      : stageIndex === tour.trace.stages.length ? "mean" : "logits";
    context.fillText(label, left - 11, top + tokenIndex * cell + 16);
    context.textAlign = "center";
    row.forEach((value, channel) => {
      const x = left + channel * cell;
      const y = top + tokenIndex * cell;
      context.fillStyle = color(value, maximum);
      context.fillRect(x + 1, y + 1, cell - 2, cell - 2);
      if (tokenIndex === 0) {
        context.fillStyle = "#829ba8";
        context.fillText(String(channel + 1), x + cell / 2, 20);
      }
    });
  });
}

function drawAttention(stage) {
  const weights = stage.attention[headIndex];
  const canvas = $("attention-canvas");
  const context = canvas.getContext("2d");
  const pad = 32;
  const available = canvas.parentElement.clientWidth || 460;
  const cell = Math.max(23, Math.min(58, Math.floor((available - pad - 12) / weights.length)));
  canvas.width = pad + weights.length * cell + 7;
  canvas.height = pad + weights.length * cell + 7;
  fitCanvas(canvas);
  context.fillStyle = "#10212e";
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.font = "10px system-ui";
  context.textAlign = "center";
  weights.forEach((row, query) => {
    context.fillStyle = "#839da8";
    context.fillText(String(query + 1), 17, pad + query * cell + 15);
    row.forEach((weight, key) => {
      context.fillStyle = `rgba(131, 223, 197, ${0.06 + weight * 0.94})`;
      context.fillRect(pad + key * cell + 1, pad + query * cell + 1, cell - 2, cell - 2);
      if (query === 0) {
        context.fillStyle = "#839da8";
        context.fillText(String(key + 1), pad + key * cell + cell / 2, 21);
      }
    });
  });
  context.strokeStyle = "#f2b48a";
  context.lineWidth = 2;
  context.strokeRect(pad, pad + queryIndex * cell, weights.length * cell, cell);
  canvas.dataset.cell = String(cell);
  canvas.dataset.pad = String(pad);
}

function renderAttentionLinks(stage) {
  const row = stage.attention[headIndex][queryIndex];
  $("query-label").textContent =
    `Query ${queryIndex + 1}: ${tour.tokens[queryIndex]} looks toward these tokens in head ${headIndex + 1}.`;
  const target = $("attention-links");
  target.replaceChildren();
  row.forEach((weight, key) => {
    const item = document.createElement("div");
    item.className = "link-row";
    const token = document.createElement("span");
    token.textContent = tour.tokens[key];
    const track = document.createElement("span");
    track.className = "link-track";
    const fill = document.createElement("span");
    fill.style.width = `${weight * 100}%`;
    track.append(fill);
    const number = document.createElement("span");
    number.textContent = weight.toFixed(2);
    item.append(token, track, number);
    target.append(item);
  });
}

function renderTokenButtons(stage) {
  const target = $("layer-token-strip");
  target.replaceChildren();
  target.hidden = !stage.attention;
  if (!stage.attention) return;
  tour.tokens.forEach((token, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "layer-token";
    button.textContent = token;
    button.setAttribute("aria-label", `Inspect query token ${index + 1}: ${token}`);
    button.setAttribute("aria-pressed", String(index === queryIndex));
    button.addEventListener("click", () => {
      queryIndex = index;
      renderStage();
    });
    target.append(button);
  });
}

function renderHeadButtons(stage) {
  const target = $("head-buttons");
  target.replaceChildren();
  if (!stage.attention) return;
  stage.attention.forEach((_, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `Head ${index + 1}`;
    button.setAttribute("aria-pressed", String(index === headIndex));
    button.addEventListener("click", () => {
      headIndex = index;
      renderStage();
    });
    target.append(button);
  });
}

function renderViewButtons(stage) {
  const target = $("vector-buttons");
  target.replaceChildren();
  const names = stageIndex === 0
    ? ["Output", "Embedding", "Position"]
    : stage.attention
      ? ["Output", "Q", "K", "V", "After attention", "Feed-forward"]
      : stage.contributions ? ["Output", "Contributions"] : ["Output"];
  names.forEach((name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-pressed", String(name === viewName));
    button.addEventListener("click", () => {
      viewName = name;
      renderStage();
    });
    target.append(button);
  });
}

function renderSteps() {
  const target = $("layer-steps");
  target.replaceChildren();
  const names = [...tour.trace.stages.map((stage) => stage.name), "Mean pool", "Classifier"];
  names.forEach((name, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "stage-button";
    button.textContent = name;
    button.setAttribute("aria-current", index === stageIndex ? "step" : "false");
    button.addEventListener("click", () => {
      stopPlayback();
      stageIndex = index;
      viewName = "Output";
      renderStage();
    });
    target.append(button);
  });
}

function renderStage() {
  if (!tour) return;
  const stage = stageData();
  if (!stage.attention && stageIndex !== 0 && !stage.contributions) viewName = "Output";
  queryIndex = Math.min(queryIndex, tour.tokens.length - 1);
  headIndex = stage.attention ? Math.min(headIndex, stage.attention.length - 1) : 0;
  $("layer-counter").textContent = `${String(stageIndex + 1).padStart(2, "0")} / ${tour.trace.stages.length + 2}`;
  $("layer-name").textContent = stage.name;
  $("layer-description").textContent = descriptions[Math.min(stageIndex, descriptions.length - 1)];
  $("step-back").disabled = stageIndex === 0;
  $("step-forward").disabled = stageIndex === tour.trace.stages.length + 1;
  renderSteps();
  renderTokenButtons(stage);
  renderHeadButtons(stage);
  renderViewButtons(stage);
  drawStates(stage);
  const panels = document.querySelector(".layer-panels");
  panels.classList.remove("stage-enter");
  void panels.offsetWidth;
  panels.classList.add("stage-enter");
  $("attention-view").hidden = !stage.attention;
  $("attention-placeholder").hidden = Boolean(stage.attention);
  if (stage.attention) {
    drawAttention(stage);
    renderAttentionLinks(stage);
  }
}

export function setLayerTrace(trace, tokens) {
  stopPlayback();
  tour = { trace, tokens };
  stageIndex = 0;
  headIndex = 0;
  queryIndex = 0;
  viewName = "Output";
  $("layer-empty").hidden = true;
  $("layer-content").hidden = false;
  $("play-tour").disabled = false;
  renderStage();
}

$("step-back").addEventListener("click", () => {
  stopPlayback();
  stageIndex = Math.max(0, stageIndex - 1);
  viewName = "Output";
  renderStage();
});
$("step-forward").addEventListener("click", () => {
  stopPlayback();
  stageIndex = Math.min(tour.trace.stages.length + 1, stageIndex + 1);
  viewName = "Output";
  renderStage();
});
$("play-tour").addEventListener("click", () => {
  if (timer) {
    stopPlayback();
    return;
  }
  if (stageIndex >= tour.trace.stages.length + 1) stageIndex = 0;
  $("play-tour").querySelector(".control-label").textContent = "Pause";
  $("play-tour").dataset.playing = "true";
  renderStage();
  timer = setInterval(() => {
    if (stageIndex >= tour.trace.stages.length + 1) {
      stopPlayback();
      return;
    }
    stageIndex += 1;
    viewName = "Output";
    renderStage();
  }, 1800);
});
$("attention-canvas").addEventListener("click", (event) => {
  if (!tour) return;
  const canvas = event.currentTarget;
  const rect = canvas.getBoundingClientRect();
  const y = (event.clientY - rect.top) * canvas.height / rect.height;
  const row = Math.floor((y - Number(canvas.dataset.pad)) / Number(canvas.dataset.cell));
  if (row >= 0 && row < tour.tokens.length) {
    queryIndex = row;
    renderStage();
  }
});

window.addEventListener("resize", () => {
  if (!tour) return;
  const stage = stageData();
  drawStates(stage);
  if (stage.attention) drawAttention(stage);
});
