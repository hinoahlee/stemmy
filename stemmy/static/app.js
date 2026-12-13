"use strict";

const COLORS = {
  vocals: "#bb9af7", drums: "#f7768e", bass: "#7aa2f7",
  guitar: "#e0af68", piano: "#9ece6a", other: "#7dcfff",
};
const $ = (s) => document.querySelector(s);
const fmt = (t) => {
  t = Math.max(0, t || 0);
  return `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, "0")}`;
};

// ------------------------------------------------------------------ upload + jobs

const drop = $("#drop"), fileInput = $("#file");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  [...e.dataTransfer.files].forEach(upload);
});
drop.addEventListener("keydown", (e) => { if (e.key === "Enter") fileInput.click(); });
fileInput.addEventListener("change", () => { [...fileInput.files].forEach(upload); fileInput.value = ""; });

async function upload(file) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("overlap", $("#overlap").value);
  const res = await fetch("/api/jobs", { method: "POST", body: fd });
  if (!res.ok) { alert(`Upload failed: ${await res.text()}`); return; }
  pollJobs();
}

let polling = null;
const openedJobs = new Set();
async function pollJobs() {
  clearTimeout(polling);
  const jobs = await (await fetch("/api/jobs")).json();
  $("#jobs").innerHTML = "";
  let active = false;
  for (const j of jobs.reverse()) {
    if (j.status === "done" && openedJobs.has(j.id)) continue;
    const el = document.createElement("div");
    el.className = `job ${j.status}`;
    el.innerHTML = `<div class="t"></div><div class="bar"><i></i></div><div class="m muted"></div>`;
    el.querySelector(".t").textContent = j.title;
    el.querySelector("i").style.width = `${Math.round(j.progress * 100)}%`;
    el.querySelector(".m").textContent = j.error || `${Math.round(j.progress * 100)}% · ${j.message}`;
    $("#jobs").append(el);
    if (j.status === "queued" || j.status === "running") active = true;
    if (j.status === "done" && !openedJobs.has(j.id)) {
      openedJobs.add(j.id);
      await loadLibrary();
      openTrack(j.track);
      el.remove();
    }
  }
  if (active) polling = setTimeout(pollJobs, 1000);
}

// ------------------------------------------------------------------ library

let currentId = null;
async function loadLibrary() {
  const tracks = await (await fetch("/api/tracks")).json();
  const ul = $("#library");
  ul.innerHTML = "";
  for (const t of tracks) {
    const li = document.createElement("li");
    li.dataset.id = t.id;
    li.innerHTML = `<span></span><span class="muted">${fmt(t.duration)}</span>`;
    li.firstChild.textContent = t.title;
    li.title = t.title;
    li.onclick = () => openTrack(t.id);
    if (t.id === currentId) li.classList.add("active");
    ul.append(li);
  }
}

// ------------------------------------------------------------------ player

let ctx = null;
const P = { stems: [], master: null, duration: 0, loop: null, playing: false, rate: 1 };

function stopAndClear() {
  for (const s of P.stems) {
    s.audio.pause(); s.audio.removeAttribute("src"); s.audio.load();
    s.node.disconnect(); s.gain.disconnect();
  }
  P.stems = []; P.master = null; P.loop = null; P.playing = false;
  $("#stems").innerHTML = "";
  updateLoopUI(); setPlayIcon();
}

async function openTrack(id) {
  if (!id) return;
  const meta = await (await fetch(`/api/tracks/${encodeURIComponent(id)}`)).json();
  ctx ??= new AudioContext();
  stopAndClear();
  currentId = id;
  document.querySelectorAll("#library li").forEach((li) => li.classList.toggle("active", li.dataset.id === id));

  $("#empty").hidden = true;
  $("#player").hidden = false;
  $("#title").textContent = meta.title;
  $("#meta").textContent = `${fmt(meta.duration)} · ${meta.model} · ${meta.device} · separated in ${Math.round(meta.seconds)}s`;
  $("#zip").href = `/api/tracks/${encodeURIComponent(id)}/zip`;
  P.duration = meta.duration;

  const tpl = $("#stem-row");
  meta.stems.forEach((name, i) => {
    const row = tpl.content.firstElementChild.cloneNode(true);
    row.style.setProperty("--c", COLORS[name] || "#aaa");
    row.querySelector(".name").textContent = `${i + 1}  ${name}`;
    const audio = new Audio(`/api/tracks/${encodeURIComponent(id)}/stems/${name}.wav`);
    audio.preload = "auto";
    audio.preservesPitch = true;
    audio.playbackRate = P.rate;
    const node = ctx.createMediaElementSource(audio);
    const gain = ctx.createGain();
    node.connect(gain).connect(ctx.destination);
    const s = { name, row, audio, node, gain, vol: 1, solo: false, mute: false,
                peaks: meta.peaks[name], canvas: row.querySelector(".wave"), color: COLORS[name] || "#aaa" };
    row.querySelector(".solo").onclick = () => { s.solo = !s.solo; applyMix(); };
    row.querySelector(".mute").onclick = () => { s.mute = !s.mute; applyMix(); };
    row.querySelector(".vol").oninput = (e) => { s.vol = +e.target.value; applyMix(); };
    attachWaveEvents(s.canvas);
    audio.addEventListener("ended", () => { if (s === P.master) { P.playing = false; setPlayIcon(); } });
    $("#stems").append(row);
    P.stems.push(s);
  });
  P.master = P.stems[0];
  applyMix();
}

function applyMix() {
  const anySolo = P.stems.some((s) => s.solo);
  for (const s of P.stems) {
    const audible = !s.mute && (!anySolo || s.solo);
    s.gain.gain.setTargetAtTime(audible ? s.vol : 0, ctx.currentTime, 0.01);
    s.row.querySelector(".solo").classList.toggle("on", s.solo);
    s.row.querySelector(".mute").classList.toggle("on", s.mute);
    s.row.classList.toggle("silent", !audible);
  }
}

function now() { return P.master ? P.master.audio.currentTime : 0; }

function seek(t) {
  t = Math.min(Math.max(0, t), P.duration);
  for (const s of P.stems) s.audio.currentTime = t;
}

async function play() {
  if (!P.master) return;
  await ctx.resume();
  const t = now();
  if (P.loop && (t < P.loop[0] || t >= P.loop[1])) seek(P.loop[0]);
  else seek(t);
  await Promise.all(P.stems.map((s) => s.audio.play()));
  P.playing = true; setPlayIcon();
}

function pause() {
  for (const s of P.stems) s.audio.pause();
  P.playing = false; setPlayIcon();
}

function togglePlay() { P.playing ? pause() : play(); }
function setPlayIcon() { $("#play").textContent = P.playing ? "❚❚" : "▶"; }

$("#play").onclick = togglePlay;
$("#rate").onchange = (e) => {
  P.rate = +e.target.value;
  for (const s of P.stems) { s.audio.playbackRate = P.rate; s.audio.preservesPitch = true; }
};
$("#clearloop").onclick = () => { P.loop = null; updateLoopUI(); };
$("#reset").onclick = () => {
  for (const s of P.stems) { s.solo = s.mute = false; s.vol = 1; s.row.querySelector(".vol").value = 1; }
  applyMix();
};
$("#open").onclick = () => fetch(`/api/tracks/${encodeURIComponent(currentId)}/open`, { method: "POST" });

function updateLoopUI() {
  $("#loopinfo").textContent = P.loop ? `Loop ${fmt(P.loop[0])}–${fmt(P.loop[1])}` : "";
  $("#clearloop").hidden = !P.loop;
}

// Waveform interaction: click = seek, drag = set loop.
function attachWaveEvents(canvas) {
  canvas.addEventListener("mousedown", (e) => {
    const rect = canvas.getBoundingClientRect();
    const toT = (x) => Math.min(Math.max(0, (x - rect.left) / rect.width), 1) * P.duration;
    const startX = e.clientX, t0 = toT(e.clientX);
    let dragging = false;
    const move = (ev) => {
      if (Math.abs(ev.clientX - startX) > 4) dragging = true;
      if (dragging) {
        const t1 = toT(ev.clientX);
        P.loop = [Math.min(t0, t1), Math.max(t0, t1)];
        updateLoopUI();
      }
    };
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      if (!dragging) seek(t0);
      else if (P.loop && P.loop[1] - P.loop[0] > 0.1) seek(P.loop[0]);
      else { P.loop = null; updateLoopUI(); }
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  });
}

function drawWave(s, t) {
  const c = s.canvas, dpr = window.devicePixelRatio || 1;
  const w = Math.round(c.clientWidth * dpr), h = Math.round(c.clientHeight * dpr);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; s.cache = null; }
  const g = c.getContext("2d");
  if (!s.cache) {
    // render static waveform once per size into an offscreen canvas
    const off = document.createElement("canvas");
    off.width = w; off.height = h;
    const o = off.getContext("2d");
    const peaks = s.peaks || [];
    const max = Math.max(0.05, ...peaks);
    o.fillStyle = s.color;
    for (let x = 0; x < w; x++) {
      const i0 = Math.floor((x / w) * peaks.length), i1 = Math.max(i0 + 1, Math.floor(((x + 1) / w) * peaks.length));
      let p = 0;
      for (let i = i0; i < i1; i++) p = Math.max(p, peaks[i] || 0);
      const bh = Math.max(1, (p / max) * (h * 0.9));
      o.fillRect(x, (h - bh) / 2, 1, bh);
    }
    s.cache = off;
  }
  g.clearRect(0, 0, w, h);
  g.drawImage(s.cache, 0, 0);
  if (P.loop) {
    g.fillStyle = "rgba(255,255,255,0.10)";
    const a = (P.loop[0] / P.duration) * w, b = (P.loop[1] / P.duration) * w;
    g.fillRect(a, 0, b - a, h);
    g.fillStyle = "rgba(255,255,255,0.5)";
    g.fillRect(a, 0, dpr, h); g.fillRect(b, 0, dpr, h);
  }
  // dim played portion slightly less than unplayed for orientation
  const px = (t / P.duration) * w;
  g.fillStyle = "rgba(17,19,22,0.35)";
  g.fillRect(px, 0, w - px, h);
  g.fillStyle = "#fff";
  g.fillRect(px, 0, Math.max(1, dpr), h);
}

// Main loop: draw, enforce loop, keep stems in sync with the master stem.
let lastSync = 0;
function frame(ts) {
  if (P.master) {
    let t = now();
    if (P.playing && P.loop && t >= P.loop[1]) { seek(P.loop[0]); t = P.loop[0]; }
    if (P.playing && ts - lastSync > 500) {
      lastSync = ts;
      for (const s of P.stems) {
        if (s !== P.master && Math.abs(s.audio.currentTime - t) > 0.04) s.audio.currentTime = t;
      }
    }
    $("#time").textContent = `${fmt(t)} / ${fmt(P.duration)}`;
    for (const s of P.stems) drawWave(s, t);
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// ------------------------------------------------------------------ keyboard

document.addEventListener("keydown", (e) => {
  if (e.target.matches("input, select, textarea") || !P.master) return;
  if (e.code === "Space") { e.preventDefault(); togglePlay(); }
  else if (e.key === "Escape") { P.loop = null; updateLoopUI(); }
  else if (e.key === "ArrowLeft") seek(now() - 5);
  else if (e.key === "ArrowRight") seek(now() + 5);
  else {
    const n = parseInt(e.code.replace("Digit", ""), 10);
    const s = P.stems[n - 1];
    if (!s) return;
    if (e.shiftKey) s.mute = !s.mute; else s.solo = !s.solo;
    applyMix();
  }
});

loadLibrary();
pollJobs();
