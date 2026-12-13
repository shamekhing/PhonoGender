// A small, readable inference replica for layer inspection. ONNX remains the
// prediction source; this module exposes the intermediate values it omits.

function linear(vector, weight, bias) {
  return weight.map((row, output) =>
    row.reduce((sum, value, input) => sum + value * vector[input], bias[output]),
  );
}

function layerNorm(vector, weight, bias, epsilon) {
  const mean = vector.reduce((sum, value) => sum + value, 0) / vector.length;
  const variance = vector.reduce((sum, value) => sum + (value - mean) ** 2, 0) / vector.length;
  const scale = 1 / Math.sqrt(variance + epsilon);
  return vector.map((value, index) =>
    (value - mean) * scale * weight[index] + bias[index],
  );
}

// Abramowitz and Stegun 7.1.26 gives enough precision for visualization parity.
function erf(value) {
  const sign = Math.sign(value);
  const x = Math.abs(value);
  const t = 1 / (1 + 0.3275911 * x);
  const polynomial = (((((1.061405429 * t - 1.453152027) * t)
    + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return sign * (1 - polynomial * Math.exp(-x * x));
}

function gelu(value) {
  return 0.5 * value * (1 + erf(value / Math.SQRT2));
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponents = values.map((value) => Math.exp(value - maximum));
  const sum = exponents.reduce((a, b) => a + b, 0);
  return exponents.map((value) => value / sum);
}

function positionVector(index, length, dimension, mode) {
  if (mode === "none") return Array(dimension).fill(0);
  const position = mode === "end" ? length - 1 - index : index;
  const vector = [];
  for (let channel = 0; channel < dimension; channel += 2) {
    const frequency = Math.exp(channel * (-Math.log(10000) / dimension));
    vector.push(Math.sin(position * frequency), Math.cos(position * frequency));
  }
  return vector;
}

function blockForward(states, weights, prefix, width, headCount, epsilon) {
  const length = states.length;
  const headWidth = width / headCount;
  const projected = {};
  for (const kind of ["q", "k", "v"]) {
    projected[kind] = states.map((state) => linear(
      state, weights[`${prefix}.attn.${kind}.weight`], weights[`${prefix}.attn.${kind}.bias`],
    ));
  }

  const attention = [];
  const context = Array.from({ length }, () => Array(width).fill(0));
  for (let head = 0; head < headCount; head += 1) {
    const offset = head * headWidth;
    const rows = [];
    for (let query = 0; query < length; query += 1) {
      const scores = [];
      for (let key = 0; key < length; key += 1) {
        let dot = 0;
        for (let channel = 0; channel < headWidth; channel += 1) {
          dot += projected.q[query][offset + channel] * projected.k[key][offset + channel];
        }
        scores.push(dot / Math.sqrt(headWidth));
      }
      const probabilities = softmax(scores);
      rows.push(probabilities);
      for (let key = 0; key < length; key += 1) {
        for (let channel = 0; channel < headWidth; channel += 1) {
          context[query][offset + channel] +=
            probabilities[key] * projected.v[key][offset + channel];
        }
      }
    }
    attention.push(rows);
  }

  const afterAttentionStates = [];
  const hiddenStates = [];
  const output = states.map((state, index) => {
    const attended = linear(
      context[index], weights[`${prefix}.attn.out.weight`], weights[`${prefix}.attn.out.bias`],
    );
    const afterAttention = layerNorm(
      state.map((value, channel) => value + attended[channel]),
      weights[`${prefix}.norm1.weight`], weights[`${prefix}.norm1.bias`], epsilon,
    );
    afterAttentionStates.push(afterAttention);
    const hidden = linear(
      afterAttention, weights[`${prefix}.ff.0.weight`], weights[`${prefix}.ff.0.bias`],
    ).map(gelu);
    hiddenStates.push(hidden);
    const feedForward = linear(
      hidden, weights[`${prefix}.ff.2.weight`], weights[`${prefix}.ff.2.bias`],
    );
    return layerNorm(
      afterAttention.map((value, channel) => value + feedForward[channel]),
      weights[`${prefix}.norm2.weight`], weights[`${prefix}.norm2.bias`], epsilon,
    );
  });

  return {
    states: output,
    attention,
    projected,
    afterAttentionStates,
    hiddenStates,
  };
}

export function traceModel(ids, exportData) {
  const { manifest, weights } = exportData;
  const { config } = manifest;
  if (config.embedding !== "learned") {
    throw new Error("Layer inspection currently supports the learned-embedding export.");
  }
  if (ids.length > manifest.max_len) throw new Error("Input exceeds the model limit.");
  const width = config.d;
  const epsilon = manifest.layer_norm_eps;
  const embedded = ids.map((id) => [...weights["embedding.weight"][id]]);
  const positionVectors = ids.map((_, index) =>
    positionVector(index, ids.length, width, config.position),
  );
  let states = embedded.map((vector, index) =>
    vector.map((value, channel) =>
      value + positionVectors[index][channel],
    ),
  );
  const stages = [{
    name: "Input + position",
    states: states.map((row) => [...row]),
    embedded,
    positionVectors,
    attention: null,
  }];

  for (let layer = 0; layer < config.layers; layer += 1) {
    const result = blockForward(
      states, weights, `blocks.${layer}`, width, config.heads, epsilon,
    );
    states = result.states;
    stages.push({ name: `Encoder ${layer + 1}`, ...result });
  }

  const pooled = Array.from({ length: width }, (_, channel) =>
    states.reduce((sum, row) => sum + row[channel], 0) / states.length,
  );
  const logits = linear(pooled, weights["classifier.weight"], weights["classifier.bias"]);
  const classifierContributions = weights["classifier.weight"].map((row) =>
    row.map((weight, channel) => weight * pooled[channel]),
  );
  return { stages, pooled, logits, classifierContributions, embedded };
}
