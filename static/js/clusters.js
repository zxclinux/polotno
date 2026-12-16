import { masonry } from "./masonry.js";
import { bindReactions } from "./reactions.js";

const root = document.querySelector(".cl");
const canvas = root.querySelector(".cl-map");
const tip = root.querySelector(".cl-tip");
const legend = root.querySelector(".cl-legend");
const context = canvas.getContext("2d");
const styles = getComputedStyle(document.documentElement);
const palette = Array.from({ length: 16 }, (_, i) => styles.getPropertyValue(`--c${i + 1}`).trim());
const noiseColour = styles.getPropertyValue("--muted-2").trim();
const RADIUS = 1.6;
const HIT = 6;
const CELL = 16;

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
  return [pad + points.x[i] * (canvas.clientWidth - 2 * pad), pad + points.y[i] * (canvas.clientHeight - 2 * pad)];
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
      const dimmed = state.cluster !== null && label !== state.cluster;
      context.globalAlpha = label < 0 ? (dimmed ? 0.12 : 0.35) : dimmed ? 0.15 : 0.9;
      context.fillStyle = label < 0 ? noiseColour : palette[label % palette.length];
      context.beginPath();
      context.arc(x, y, layer && state.cluster !== null ? RADIUS + 0.6 : RADIUS, 0, Math.PI * 2);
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

canvas.addEventListener("mousemove", (event) => {
  const box = canvas.getBoundingClientRect();
  const x = event.clientX - box.left;
  const y = event.clientY - box.top;
  hovered = nearest(x, y);
  canvas.style.cursor = hovered === null ? "default" : "pointer";
  if (hovered === null) tip.hidden = true;
  else showTip(hovered, x, y);
});
canvas.addEventListener("mouseleave", () => {
  tip.hidden = true;
});
canvas.addEventListener("click", () => {
  if (hovered !== null) {
    location.assign(`/artworks/${points.ids[hovered]}`);
    return;
  }
  select(null);
});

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
