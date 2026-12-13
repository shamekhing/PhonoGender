import { ARTICLES, encodePhones, calibratedProbabilities, pronunciationFor } from "./core.mjs";

const $ = (id) => document.getElementById(id);
const asset = (name) => new URL(`./assets/${name}`, import.meta.url);
const state = { session: null, manifest: null, dictionary: null };

function status(message, ready = false) {
  $("model-status").textContent = message;
  $("model-status").parentElement.classList.toggle("ready", ready);
  $("run-button").disabled = !ready;
}

async function jsonAsset(name) {
  const response = await fetch(asset(name));
  if (!response.ok) throw new Error(`${name} is unavailable (${response.status}).`);
  return response.json();
}

async function initialize() {
  if (!globalThis.ort) {
    status("ONNX Runtime Web could not load");
    return;
  }
  try {
    const model = await jsonAsset("model.json");
    const manifest = model.manifest;
    if (!Array.isArray(manifest?.vocab) || !manifest.vocab.length) throw new Error("Export vocabulary is missing.");
    if (manifest.articles && JSON.stringify(manifest.articles) !== JSON.stringify(ARTICLES)) throw new Error("Unexpected class order in export.");
    state.manifest = manifest;
    try { state.dictionary = await jsonAsset("pronunciations.json"); }
    catch { state.dictionary = null; }
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
    state.session = await ort.InferenceSession.create(asset("model.onnx").href, { executionProviders: ["wasm"] });
    status(state.dictionary ? "Model ready · dictionary loaded" : "Model ready · direct tokens only", true);
  } catch (error) {
    status("Waiting for ONNX export");
    $("input-message").textContent = `${error.message} Add the export files to site/assets/ after training.`;
  }
}

function showTokens(element, items) {
  element.replaceChildren();
  element.classList.remove("muted");
  for (const item of items) {
    const chip = document.createElement("span");
    chip.textContent = String(item);
    element.append(chip);
  }
}

function showResult(tokens, ids, logits, probabilities) {
  $("empty-result").hidden = true;
  $("results").hidden = false;
  const leading = probabilities.indexOf(Math.max(...probabilities));
  $("winner").replaceChildren();
  $("winner").append("Most likely: ");
  const bold = document.createElement("strong");
  bold.textContent = ARTICLES[leading];
  $("winner").append(bold);
  const rows = $("probabilities");
  rows.replaceChildren();
  probabilities.forEach((probability, index) => {
    const row = document.createElement("div");
    row.className = `prob-row${index === leading ? " leading" : ""}`;
    const line = document.createElement("div");
    line.className = "prob-line";
    const article = document.createElement("span");
    article.textContent = ARTICLES[index];
    const percent = document.createElement("span");
    percent.textContent = `${(probability * 100).toFixed(1)}%`;
    line.append(article, percent);
    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("div");
    fill.className = "bar-fill";
    fill.style.width = `${probability * 100}%`;
    bar.append(fill);
    row.append(line, bar);
    rows.append(row);
  });
  showTokens($("token-list"), tokens);
  showTokens($("id-list"), ids);
  showTokens($("logit-list"), Array.from(logits, (value, index) => `${ARTICLES[index]} ${value.toFixed(3)}`));
}

$("inference-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.session) return;
  $("input-message").textContent = "";
  try {
    const direct = $("phones").value.trim();
    const word = $("word").value.trim();
    const phones = direct ? direct.split("|").map((token) => token.trim()).filter(Boolean) : pronunciationFor(word, state.dictionary ?? {});
    if (!phones) throw new Error(state.dictionary ? "Word not in the pronunciation dictionary. Enter sound tokens instead." : "Pronunciation dictionary is unavailable. Enter sound tokens instead.");
    const { tokens, ids, unknown } = encodePhones(phones, state.manifest.vocab, state.manifest.max_len);
    const input = new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const output = await state.session.run({ [state.session.inputNames[0]]: input });
    const logits = output[state.session.outputNames[0]].data;
    const probabilities = calibratedProbabilities(logits, state.manifest.temperature);
    showResult(tokens, ids, logits, probabilities);
    if (unknown.length) $("input-message").textContent = `Unknown tokens mapped to <UNK>: ${unknown.join(", ")}`;
  } catch (error) { $("input-message").textContent = error.message; }
});

initialize();
