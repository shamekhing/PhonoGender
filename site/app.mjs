import {
  ARTICLES,
  calibratedProbabilities,
  encodePhones,
  logitEffects,
  maskedInputs,
  pronunciationFor,
} from "./core.mjs";
import { traceModel } from "./model-trace.mjs";
import { setLayerTrace } from "./layer-view.mjs";
import { highlightWord, setEmbeddingModel } from "./embedding-space.mjs";

const element = (id) => document.getElementById(id);
const asset = (name) => new URL(`./assets/${name}`, import.meta.url);
const state = {
  session: null,
  manifest: null,
  dictionary: null,
  exportData: null,
  lastPrediction: null,
  focus: 0,
};

function setStatus(message, ready = false) {
  element("model-status").textContent = message;
  element("model-status").parentElement.classList.toggle("ready", ready);
  element("run-button").disabled = !ready;
}

async function loadJson(name) {
  const response = await fetch(asset(name));
  if (!response.ok) throw new Error(`${name} is unavailable (${response.status}).`);
  return response.json();
}

async function initialize() {
  if (!globalThis.ort) {
    setStatus("ONNX Runtime Web could not load");
    return;
  }

  try {
    const exportData = await loadJson("model.json");
    const { manifest } = exportData;
    if (!Array.isArray(manifest?.vocab) || !manifest.vocab.length) {
      throw new Error("Export vocabulary is missing.");
    }
    if (JSON.stringify(manifest.articles) !== JSON.stringify(ARTICLES)) {
      throw new Error("Unexpected class order in export.");
    }
    state.manifest = manifest;
    state.exportData = exportData;
    setEmbeddingModel(exportData);

    try {
      state.dictionary = await loadJson("pronunciations.json");
    } catch {
      state.dictionary = null;
    }

    ort.env.wasm.wasmPaths =
      "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    state.session = await ort.InferenceSession.create(asset("model.onnx").href, {
      executionProviders: ["wasm"],
    });
    setStatus(
      state.dictionary ? "Model ready · dictionary loaded" : "Model ready · direct tokens only",
      true,
    );
  } catch (error) {
    setStatus("Model unavailable");
    element("input-message").textContent = error.message;
  }
}

function showChips(target, items) {
  target.replaceChildren();
  target.classList.remove("muted");
  for (const item of items) {
    const chip = document.createElement("span");
    chip.textContent = String(item);
    target.append(chip);
  }
}

async function runRows(rows) {
  const width = rows[0].length;
  const flat = rows.flat();
  const input = new ort.Tensor(
    "int64",
    BigInt64Array.from(flat, BigInt),
    [rows.length, width],
  );
  const output = await state.session.run({ [state.session.inputNames[0]]: input });
  const values = output[state.session.outputNames[0]].data;
  return Array.from({ length: rows.length }, (_, index) =>
    Array.from(values.slice(index * ARTICLES.length, (index + 1) * ARTICLES.length)),
  );
}

function showProbabilities(probabilities) {
  const leading = probabilities.indexOf(Math.max(...probabilities));
  element("empty-result").hidden = true;
  element("results").hidden = false;

  const winner = element("winner");
  winner.replaceChildren("Most likely: ");
  const article = document.createElement("strong");
  article.textContent = ARTICLES[leading];
  winner.append(article);

  const rows = element("probabilities");
  rows.replaceChildren();
  probabilities.forEach((probability, index) => {
    const row = document.createElement("div");
    row.className = `prob-row${index === leading ? " leading" : ""}`;
    const line = document.createElement("div");
    line.className = "prob-line";
    const label = document.createElement("span");
    label.textContent = ARTICLES[index];
    const percent = document.createElement("span");
    percent.textContent = `${(probability * 100).toFixed(1)}%`;
    line.append(label, percent);

    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${probability * 100}%`;
    bar.append(fill);
    row.append(line, bar);
    rows.append(row);
  });
  return leading;
}

function showFocusButtons() {
  const group = element("focus-buttons");
  group.replaceChildren();
  ARTICLES.forEach((article, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "focus-button";
    button.textContent = article;
    button.setAttribute("aria-pressed", String(index === state.focus));
    button.addEventListener("click", () => {
      state.focus = index;
      showFocusButtons();
      showInfluence();
    });
    group.append(button);
  });
}

function showInfluence() {
  const { phones, logits, maskedLogits } = state.lastPrediction;
  const effects = logitEffects(logits, maskedLogits, state.focus);
  const scale = Math.max(...effects.map(Math.abs), 0.001);
  const chart = element("influence-chart");
  chart.replaceChildren();

  effects.forEach((effect, index) => {
    const row = document.createElement("div");
    row.className = "effect-row";
    row.setAttribute(
      "aria-label",
      `${phones[index]}: ${effect >= 0 ? "supports" : "opposes"} ${ARTICLES[state.focus]} by ${Math.abs(effect).toFixed(3)} logit units`,
    );

    const number = document.createElement("span");
    number.className = "effect-index";
    number.textContent = String(index + 1).padStart(2, "0");
    const token = document.createElement("span");
    token.className = "effect-token";
    token.textContent = phones[index];
    const axis = document.createElement("div");
    axis.className = "effect-axis";
    const zero = document.createElement("span");
    zero.className = "effect-zero";
    const bar = document.createElement("span");
    bar.className = `effect-bar ${effect >= 0 ? "supports" : "opposes"}`;
    bar.style.width = `${(Math.abs(effect) / scale) * 47}%`;
    axis.append(zero, bar);
    const value = document.createElement("span");
    value.className = "effect-value";
    value.textContent = `${effect >= 0 ? "+" : ""}${effect.toFixed(3)}`;
    row.append(number, token, axis, value);
    chart.append(row);
  });

  element("influence-empty").hidden = true;
  chart.hidden = false;
  element("influence-note").hidden = false;
}

function showTrace(tokens, ids, logits) {
  showChips(element("token-list"), tokens);
  showChips(element("id-list"), ids);
  showChips(
    element("logit-list"),
    logits.map((value, index) => `${ARTICLES[index]} ${value.toFixed(3)}`),
  );
}

function inputPhones() {
  const direct = element("phones").value.trim();
  if (direct) return direct.split("|").map((token) => token.trim()).filter(Boolean);
  const word = element("word").value.trim();
  const phones = pronunciationFor(word, state.dictionary ?? {});
  if (phones) return phones;
  throw new Error(
    state.dictionary
      ? "Word not in the pronunciation dictionary. Enter sound tokens instead."
      : "Pronunciation dictionary unavailable. Enter sound tokens instead.",
  );
}

element("inference-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.session) return;
  element("input-message").textContent = "";
  element("run-button").disabled = true;
  element("run-button").firstChild.textContent = "Running inference ";

  try {
    const phones = inputPhones();
    const { tokens, ids, unknown } = encodePhones(
      phones, state.manifest.vocab, state.manifest.max_len,
    );
    const [logits] = await runRows([ids]);
    const maskedLogits = await runRows(maskedInputs(ids));
    const probabilities = calibratedProbabilities(logits, state.manifest.temperature);
    const trace = traceModel(ids, state.exportData);
    const largestDifference = Math.max(...logits.map((value, index) =>
      Math.abs(value - trace.logits[index]),
    ));
    if (largestDifference > 1e-3) {
      throw new Error("Layer reconstruction disagrees with ONNX; inspection was stopped.");
    }

    state.focus = showProbabilities(probabilities);
    state.lastPrediction = { phones, logits, maskedLogits };
    showFocusButtons();
    showInfluence();
    showTrace(tokens, ids, logits);
    setLayerTrace(trace, tokens);
    highlightWord(tokens);
    if (unknown.length) {
      element("input-message").textContent =
        `Unknown tokens mapped to <UNK>: ${unknown.join(", ")}`;
    }
  } catch (error) {
    element("input-message").textContent = error.message;
  } finally {
    element("run-button").disabled = false;
    element("run-button").firstChild.textContent = "Run inference ";
  }
});

initialize();
