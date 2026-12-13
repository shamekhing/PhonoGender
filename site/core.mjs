export const ARTICLES = ["der", "die", "das"];

export function encodePhones(phones, vocabulary, maxLength) {
  if (!Array.isArray(phones) || !phones.length) throw new Error("Enter at least one sound token.");
  const tokens = ["<BOS>", ...phones, "<EOS>"];
  if (tokens.length > maxLength) throw new Error(`Input exceeds ${maxLength} tokens including boundaries.`);
  const idsByToken = new Map(vocabulary.map((token, index) => [token, index]));
  const ids = tokens.map((token) => idsByToken.get(token) ?? 1);
  return { tokens, ids, unknown: phones.filter((token) => !idsByToken.has(token)) };
}

export function calibratedProbabilities(logits, temperature) {
  if (!Number.isFinite(temperature) || temperature <= 0) throw new Error("Invalid export temperature.");
  if (logits.length !== ARTICLES.length) throw new Error("Expected three model logits.");
  const scaled = Array.from(logits, (value) => value / temperature);
  const offset = Math.max(...scaled);
  const powers = scaled.map((value) => Math.exp(value - offset));
  const sum = powers.reduce((a, b) => a + b, 0);
  return powers.map((value) => value / sum);
}

export function pronunciationFor(word, dictionary) {
  const normalized = word.trim().normalize("NFC").toLocaleLowerCase("de");
  const key = Object.keys(dictionary).find((candidate) => candidate.normalize("NFC").toLocaleLowerCase("de") === normalized);
  return key ? dictionary[key] : null;
}

export function maskedInputs(ids, maskId = 4) {
  if (ids.length < 3) throw new Error("A noun needs at least one sound token.");
  const rows = [];
  for (let position = 1; position < ids.length - 1; position += 1) {
    const row = [...ids];
    row[position] = maskId;
    rows.push(row);
  }
  return rows;
}

export function logitEffects(original, masked, classIndex) {
  if (classIndex < 0 || classIndex >= ARTICLES.length) throw new Error("Invalid article index.");
  return masked.map((row) => original[classIndex] - row[classIndex]);
}
