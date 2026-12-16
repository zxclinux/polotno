import { masonry } from "./masonry.js";
import { bindReactions } from "./reactions.js";

const root = document.querySelector(".cl");
const canvas = root.querySelector(".cl-map");
const tip = root.querySelector(".cl-tip");
const legend = root.querySelector(".cl-legend");
const reset = root.querySelector("[data-zoom-reset]");
const context = canvas.getContext("2d");
const styles = getComputedStyle(document.documentElement);
const palette = Array.from({ length: 16 }, (_, i) => styles.getPropertyValue(`--c${i + 1}`).trim());
const noiseColour = styles.getPropertyValue("--muted-2").trim();
const RADIUS = 1.6;
const HIT = 6;
const CELL = 16;
const MAX_ZOOM = 16;

const state = {
  algo: root.dataset.algo,
  k: Number(root.dataset.k),
  cluster: root.dataset.cluster === undefined ? null : Number(root.dataset.cluster),
};
let points = null;
let labels = [];
let buckets = new Map();
let hovered = null;
let request = 0;
let observe = null;
const view = { scale: 1, x: 0, y: 0 };

const query = (extra = {}) => {
  const params = new URLSearchParams({ algo: state.algo, k: state.k, ...extra });
  if (state.cluster !== null) params.set("cluster", state.cluster);
  return params;
};

function pageUrl() {
  const params = query();
  if (state.algo === "kmeans") params.delete("algo");
  if (state.algo === "hdbscan" || state.k === 8) params.delete("k");
  const text = params.toString();
  return `/clusters${text ? `?${text}` : ""}`;
}

function size() {
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvas.clientWidth * ratio);
  canvas.height = Math.round(canvas.clientHeight * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
}

function position(i) {
  const pad = 12;
  const x = pad + points.x[i] * (canvas.clientWidth - 2 * pad);
  const y = pad + points.y[i] * (canvas.clientHeight - 2 * pad);
  return [view.x + x * view.scale, view.y + y * view.scale];
}

function draw() {
  if (!points) return;
  context.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  buckets = new Map();
  const layers = [[], []];
  for (let i = 0; i < points.ids.length; i += 1) {
    const label = labels[points.row[i]];
    layers[label < 0 || (state.cluster !== null && label !== state.cluster) ? 0 : 1].push(i);
  }
  for (const [layer, members] of layers.entries()) {
    for (const i of members) {
      const label = labels[points.row[i]];
      const [x, y] = position(i);
      if (x < -4 || y < -4 || x > canvas.clientWidth + 4 || y > canvas.clientHeight + 4) continue;
      const dimmed = state.cluster !== null && label !== state.cluster;
      context.globalAlpha = label < 0 ? (dimmed ? 0.12 : 0.35) : dimmed ? 0.15 : 0.9;
      context.fillStyle = label < 0 ? noiseColour : palette[label % palette.length];
      context.beginPath();
      const radius = (layer && state.cluster !== null ? RADIUS + 0.6 : RADIUS) * Math.min(1 + (view.scale - 1) * 0.15, 3);
      context.arc(x, y, radius, 0, Math.PI * 2);
      context.fill();
      const key = `${Math.floor(x / CELL)}:${Math.floor(y / CELL)}`;
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(i);
    }
  }
  context.globalAlpha = 1;
}

function nearest(x, y) {
  let best = null;
  let bestDistance = HIT * HIT;
  const cx = Math.floor(x / CELL);
  const cy = Math.floor(y / CELL);
  for (let dx = -1; dx <= 1; dx += 1) {
    for (let dy = -1; dy <= 1; dy += 1) {
      for (const i of buckets.get(`${cx + dx}:${cy + dy}`) ?? []) {
        const [px, py] = position(i);
        const distance = (px - x) ** 2 + (py - y) ** 2;
        if (distance < bestDistance) {
          best = i;
          bestDistance = distance;
        }
      }
    }
  }
  return best;
}

function showTip(i, x, y) {
  const image = tip.querySelector("img");
  image.hidden = !points.thumb[i];
  if (points.thumb[i]) image.src = points.thumb[i];
  tip.querySelector("span").textContent = points.title[i];
  tip.hidden = false;
  const left = Math.min(x + 14, canvas.clientWidth - tip.offsetWidth);
  tip.style.transform = `translate(${Math.max(left, 0)}px, ${Math.max(y - tip.offsetHeight - 10, 0)}px)`;
}

function markLegend() {
  for (const link of legend.querySelectorAll("[data-cluster]")) {
    if (Number(link.dataset.cluster) === state.cluster) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
}

async function loadWorks(url, append) {
  const ticket = append ? request : ++request;
  const response = await fetch(url);
  if (!response.ok || ticket !== request) return;
  const html = await response.text();
  if (ticket !== request) return;
  let hall = root.querySelector(".hall");
  if (!append) {
    hall?.remove();
    const row = legend.querySelector(`[data-cluster="${state.cluster}"]`);
    hall = document.createElement("section");
    hall.className = "hall";
    hall.setAttribute("aria-labelledby", "hall-title");
    const head = document.createElement("div");
    head.className = "sec-head";
    const title = document.createElement("h2");
    title.className = "h-sec";
    title.id = "hall-title";
    title.textContent = row.querySelector(".leg-name").textContent;
    const note = document.createElement("p");
    note.className = "sec-note";
    note.textContent = row.dataset.label;
    head.append(title, note);
    const grid = document.createElement("div");
    grid.className = "grid";
    hall.append(head, grid);
    root.append(hall);
    observe = masonry(grid);
  }
  const grid = hall.querySelector(".grid");
  grid.querySelector("[data-more]")?.remove();
  const fragment = document.createElement("template");
  fragment.innerHTML = html;
  const added = fragment.content;
  bindReactions(added);
  const fresh = [...added.children];
  grid.append(added);
  observe(fresh);
  if (!append) hall.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
}

function select(cluster) {
  state.cluster = cluster;
  history.replaceState(null, "", pageUrl());
  markLegend();
  draw();
  if (cluster === null) {
    request += 1;
    root.querySelector(".hall")?.remove();
  } else loadWorks(`/clusters/works?${query()}`, false);
}

async function configure(href, focus) {
  const ticket = ++request;
  const url = new URL(href, location.href);
  const [pageResponse, labelsResponse] = await Promise.all([
    fetch(url),
    fetch(`/api/clusters/labels?${url.searchParams}`),
  ]);
  if (!pageResponse.ok || !labelsResponse.ok || pageResponse.redirected) {
    location.assign(href);
    return;
  }
  const [page, body] = await Promise.all([pageResponse.text(), labelsResponse.json()]);
  if (ticket !== request) return;
  const fresh = new DOMParser().parseFromString(page, "text/html").querySelector(".cl");
  state.algo = fresh.dataset.algo;
  state.k = Number(fresh.dataset.k);
  state.cluster = null;
  labels = body.labels;
  root.querySelector(".cl-controls").replaceWith(fresh.querySelector(".cl-controls"));
  legend.replaceChildren(...fresh.querySelector(".cl-legend").children);
  root.querySelector(".hall")?.remove();
  history.replaceState(null, "", pageUrl());
  draw();
  (root.querySelector(focus) ?? root.querySelector('.cl-algo[aria-current="true"]')).focus();
}

root.addEventListener("click", (event) => {
  const more = event.target.closest(".hall-more");
  if (more) {
    event.preventDefault();
    if (more.getAttribute("aria-disabled") === "true") return;
    more.setAttribute("aria-disabled", "true");
    loadWorks(more.href.replace("/clusters?", "/clusters/works?"), true);
    return;
  }
  const row = event.target.closest(".leg[data-cluster]");
  if (row) {
    event.preventDefault();
    const cluster = Number(row.dataset.cluster);
    select(state.cluster === cluster ? null : cluster);
    return;
  }
  const control = event.target.closest("a.cl-algo, a.cl-step");
  if (control) {
    event.preventDefault();
    const focus = control.classList.contains("cl-algo")
      ? '.cl-algo[aria-current="true"]'
      : `a.cl-step[aria-label="${control.getAttribute("aria-label")}"]`;
    configure(control.href, focus);
  }
});

function local(event) {
  const box = canvas.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

function setView(scale, x, y) {
  view.scale = Math.min(Math.max(scale, 1), MAX_ZOOM);
  const minX = canvas.clientWidth * (1 - view.scale);
  const minY = canvas.clientHeight * (1 - view.scale);
  view.x = Math.min(Math.max(x, minX), 0);
  view.y = Math.min(Math.max(y, minY), 0);
  const zoomed = view.scale > 1;
  canvas.classList.toggle("zoomed", zoomed);
  reset.hidden = !zoomed;
  tip.hidden = true;
  draw();
}

function zoomAt(x, y, factor) {
  const scale = Math.min(Math.max(view.scale * factor, 1), MAX_ZOOM);
  const k = scale / view.scale;
  setView(scale, x - (x - view.x) * k, y - (y - view.y) * k);
}

const pointers = new Map();
let gesture = null;

canvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    zoomAt(...local(event), Math.exp(-event.deltaY * 0.0015));
  },
  { passive: false },
);

canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  pointers.set(event.pointerId, local(event));
  gesture = { moved: false, start: local(event) };
});

canvas.addEventListener("pointermove", (event) => {
  const [x, y] = local(event);
  if (pointers.size === 2 && pointers.has(event.pointerId)) {
    const [a, b] = [...pointers.values()];
    pointers.set(event.pointerId, [x, y]);
    const [c, d] = [...pointers.values()];
    const before = Math.hypot(a[0] - b[0], a[1] - b[1]);
    const after = Math.hypot(c[0] - d[0], c[1] - d[1]);
    gesture.moved = true;
    if (before > 0) zoomAt((c[0] + d[0]) / 2, (c[1] + d[1]) / 2, after / before);
    return;
  }
  if (pointers.has(event.pointerId)) {
    const [px, py] = pointers.get(event.pointerId);
    pointers.set(event.pointerId, [x, y]);
    if (Math.hypot(x - gesture.start[0], y - gesture.start[1]) > 4) gesture.moved = true;
    if (view.scale > 1) setView(view.scale, view.x + x - px, view.y + y - py);
    return;
  }
  hovered = nearest(x, y);
  canvas.style.cursor = hovered === null ? "" : "pointer";
  if (hovered === null) tip.hidden = true;
  else showTip(hovered, x, y);
});

canvas.addEventListener("pointerup", (event) => {
  const tapped = pointers.size === 1 && gesture && !gesture.moved;
  pointers.delete(event.pointerId);
  if (!tapped) return;
  const target = nearest(...local(event));
  if (target !== null) location.assign(`/artworks/${points.ids[target]}`);
  else select(null);
});
canvas.addEventListener("pointercancel", (event) => pointers.delete(event.pointerId));
canvas.addEventListener("pointerleave", () => {
  tip.hidden = true;
});
reset.addEventListener("click", () => setView(1, 0, 0));

new ResizeObserver(() => {
  size();
  draw();
}).observe(canvas);

const hall = root.querySelector(".hall .grid");
if (hall) {
  observe = masonry(hall);
  bindReactions(hall);
}

const [map, initial] = await Promise.all([
  fetch("/api/clusters/map").then((response) => response.json()),
  fetch(`/api/clusters/labels?${new URLSearchParams({ algo: state.algo, k: state.k })}`).then((response) => response.json()),
]);
points = map;
labels = initial.labels;
size();
draw();
