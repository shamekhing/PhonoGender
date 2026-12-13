const $ = (id) => document.getElementById(id);
const canvas = $("embedding-canvas");
const context = canvas.getContext("2d");
let model = null;
let positions = [];
let rawPoints = [];
let plotScale = 1;
let axisLength = 1;
let yaw = 0;
let pitch = 0;
let drag = null;
let suppressClick = false;
let wordIds = new Set();
let selected = null;
let hovered = null;

function dot(a, b) {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}

function normalize(vector) {
  const norm = Math.sqrt(dot(vector, vector)) || 1;
  return vector.map((value) => value / norm);
}

function principalComponents(vectors) {
  const dimension = vectors[0].length;
  const means = Array.from({ length: dimension }, (_, channel) =>
    vectors.reduce((sum, row) => sum + row[channel], 0) / vectors.length,
  );
  const centered = vectors.map((row) => row.map((value, channel) => value - means[channel]));
  const covariance = Array.from({ length: dimension }, (_, i) =>
    Array.from({ length: dimension }, (_, j) =>
      centered.reduce((sum, row) => sum + row[i] * row[j], 0) / vectors.length,
    ),
  );
  const multiply = (vector) => covariance.map((row) => dot(row, vector));
  const components = [];
  for (let component = 0; component < 3; component += 1) {
    let direction = normalize(Array.from({ length: dimension }, (_, index) =>
      Math.sin((index + 1) * (component + 1) * 1.7),
    ));
    for (let iteration = 0; iteration < 120; iteration += 1) {
      let next = multiply(direction);
      for (const previous of components) {
        const overlap = dot(next, previous);
        next = next.map((value, index) => value - overlap * previous[index]);
      }
      direction = normalize(next);
    }
    components.push(direction);
  }
  return centered.map((row) => components.map((axis) => dot(row, axis)));
}

function rotatePoint([x, y, z]) {
  const horizontal = x * Math.cos(yaw) + z * Math.sin(yaw);
  const depth = -x * Math.sin(yaw) + z * Math.cos(yaw);
  const vertical = y * Math.cos(pitch) - depth * Math.sin(pitch);
  return [horizontal, vertical];
}

function projectPoint(point) {
  const [horizontal, vertical] = rotatePoint(point);
  return {
    x: canvas.width / 2 + horizontal * plotScale,
    y: canvas.height / 2 - vertical * plotScale,
  };
}

function projectToCanvas(points) {
  return points.map(projectPoint);
}

function drawAxes() {
  const axes = [
    { vector: [axisLength, 0, 0], label: "PC1", color: "#87ddc5" },
    { vector: [0, axisLength, 0], label: "PC2", color: "#efa985" },
    { vector: [0, 0, axisLength], label: "PC3", color: "#95b9ef" },
  ];
  context.font = "12px system-ui";
  for (const axis of axes) {
    const end = projectPoint(axis.vector);
    const start = projectPoint(axis.vector.map((value) => -value));
    context.strokeStyle = axis.color;
    context.lineWidth = 1.5;
    context.beginPath();
    context.moveTo(start.x, start.y);
    context.lineTo(end.x, end.y);
    context.stroke();
    context.fillStyle = axis.color;
    context.fillText(axis.label, end.x + 7, end.y - 7);
  }
}

function draw() {
  if (!model) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#10212e";
  context.fillRect(0, 0, canvas.width, canvas.height);
  drawAxes();

  positions.forEach(({ x, y }, index) => {
    const active = wordIds.has(index);
    const chosen = index === selected;
    const hoveredHere = index === hovered;
    context.beginPath();
    context.arc(x, y, chosen ? 9 : active ? 6.5 : 4.3, 0, Math.PI * 2);
    context.fillStyle = chosen ? "#f6c18a" : active ? "#84e4c9" : "#6e91a4";
    context.fill();
    if (chosen || hoveredHere) {
      context.strokeStyle = "#e9f4f4";
      context.lineWidth = 2;
      context.stroke();
      context.fillStyle = "#eff7f7";
      context.font = "14px Georgia";
      context.fillText(model.manifest.vocab[index], x + 12, y - 10);
    }
  });
}

function cosine(a, b) {
  return dot(a, b) / ((Math.sqrt(dot(a, a)) * Math.sqrt(dot(b, b))) || 1);
}

function select(index) {
  selected = index;
  const token = model.manifest.vocab[index];
  $("embedding-selected").textContent = token;
  const neighbors = model.weights["embedding.weight"]
    .map((vector, candidate) => ({
      index: candidate,
      similarity: cosine(model.weights["embedding.weight"][index], vector),
    }))
    .filter((entry) => entry.index !== index)
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, 8);
  const target = $("embedding-neighbors");
  target.replaceChildren();
  for (const neighbor of neighbors) {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "neighbor-row";
    const name = document.createElement("span");
    name.textContent = model.manifest.vocab[neighbor.index];
    const value = document.createElement("span");
    value.textContent = neighbor.similarity.toFixed(2);
    row.append(name, value);
    row.addEventListener("click", () => select(neighbor.index));
    target.append(row);
  }
  draw();
}

function nearestPoint(event) {
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * canvas.width / rect.width;
  const y = (event.clientY - rect.top) * canvas.height / rect.height;
  let nearest = null;
  let distance = 15 ** 2;
  positions.forEach((point, index) => {
    const squared = (point.x - x) ** 2 + (point.y - y) ** 2;
    if (squared < distance) {
      nearest = index;
      distance = squared;
    }
  });
  return nearest;
}

export function setEmbeddingModel(exportData) {
  model = exportData;
  rawPoints = principalComponents(model.weights["embedding.weight"]);
  const radius = Math.max(...rawPoints.map((point) => Math.sqrt(dot(point, point))), 0.001);
  plotScale = Math.min(canvas.width, canvas.height) * 0.38 / radius;
  axisLength = radius * 0.9;
  positions = projectToCanvas(rawPoints);
  select(2);
}

export function highlightWord(tokens) {
  if (!model) return;
  wordIds = new Set(tokens.map((token) => model.manifest.vocab.indexOf(token)).filter((id) => id >= 0));
  const firstSound = tokens.find((token) =>
    !token.startsWith("<") && model.manifest.vocab.includes(token),
  );
  if (firstSound) select(model.manifest.vocab.indexOf(firstSound));
  else draw();
}

function updateRotation() {
  positions = projectToCanvas(rawPoints);
  draw();
}

function syncSliders() {
  $("embedding-yaw").value = String(Math.round(yaw * 180 / Math.PI));
  $("embedding-pitch").value = String(Math.round(pitch * 180 / Math.PI));
}

canvas.addEventListener("pointerdown", (event) => {
  drag = { x: event.clientX, y: event.clientY, moved: false };
  canvas.setPointerCapture(event.pointerId);
  canvas.style.cursor = "grabbing";
});
canvas.addEventListener("pointermove", (event) => {
  if (drag) {
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 2) drag.moved = true;
    yaw = Math.max(-Math.PI, Math.min(Math.PI, yaw + dx * 0.008));
    pitch = Math.max(-Math.PI, Math.min(Math.PI, pitch - dy * 0.008));
    drag.x = event.clientX;
    drag.y = event.clientY;
    syncSliders();
    updateRotation();
    return;
  }
  const next = nearestPoint(event);
  if (next !== hovered) {
    hovered = next;
    canvas.style.cursor = hovered === null ? "grab" : "pointer";
    draw();
  }
});
canvas.addEventListener("pointerup", (event) => {
  if (!drag) return;
  suppressClick = drag.moved;
  drag = null;
  canvas.releasePointerCapture(event.pointerId);
  canvas.style.cursor = "grab";
});
canvas.addEventListener("pointercancel", () => {
  drag = null;
  canvas.style.cursor = "grab";
});
canvas.addEventListener("pointerleave", () => {
  if (drag) return;
  hovered = null;
  draw();
});
canvas.addEventListener("click", (event) => {
  if (suppressClick) { suppressClick = false; return; }
  const index = nearestPoint(event);
  if (index !== null) select(index);
});
$("embedding-search").addEventListener("input", (event) => {
  if (!model) return;
  const query = event.target.value.trim().normalize("NFC").toLocaleLowerCase();
  if (!query) return;
  const index = model.manifest.vocab.findIndex((token) =>
    token.normalize("NFC").toLocaleLowerCase().includes(query),
  );
  if (index >= 0) select(index);
});
$("embedding-yaw").addEventListener("input", (event) => {
  yaw = Number(event.target.value) * Math.PI / 180;
  updateRotation();
});
$("embedding-pitch").addEventListener("input", (event) => {
  pitch = Number(event.target.value) * Math.PI / 180;
  updateRotation();
});
