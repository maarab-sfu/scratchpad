// The page: collects handwriting, plays the sound, and shows the guess. The work is in worker.js.

import { BANDS, RATE, steadyPoints } from "./engine.js";

const $ = (id) => document.getElementById(id);
const pad = $("pad");
const HEIGHT = 7; // mm. Writing is scaled to this, about the height of a handwritten word
const PACE = 22; // mm/s. Slower writing, as with a mouse, is played faster
const WAIT = 1100; // ms without writing before the model listens

const worker = new Worker("worker.js", { type: "module" });
let strokes = []; // what is on the pad: lists of {x, y, t} in pixels and seconds
let request = null; // the last question to the worker
let sound = null; // {audio, picture} of the last answer
let pen = 11; // which random pen, paper and microphone to use
let timer, player, context, animation;

// ---- The pad ------------------------------------------------------------------------------------

function sizeOf(canvas) {
  const scale = window.devicePixelRatio || 1;
  const box = canvas.getBoundingClientRect();
  const [width, height] = [Math.round(box.width * scale), Math.round(box.height * scale)];
  if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
  const brush = canvas.getContext("2d");
  brush.setTransform(scale, 0, 0, scale, 0, 0);
  return [brush, box.width, box.height];
}

const colour = (name) => {
  const probe = document.createElement("span");
  probe.style.color = `var(${name})`;
  document.body.append(probe);
  const found = getComputedStyle(probe).color;
  probe.remove();
  return found;
};

function drawInk() {
  const [brush, width, height] = sizeOf(pad);
  brush.clearRect(0, 0, width, height);
  Object.assign(brush, { strokeStyle: colour("--ink"), lineWidth: 3.5, lineCap: "round", lineJoin: "round" });
  for (const stroke of strokes) {
    brush.beginPath();
    stroke.forEach(({ x, y }, i) => (i ? brush.lineTo(x, y) : brush.moveTo(x, y)));
    if (stroke.length === 1) brush.lineTo(stroke[0].x + 0.1, stroke[0].y);
    brush.stroke();
  }
}

function clear() {
  clearTimeout(timer);
  cancelAnimationFrame(animation);
  stop();
  strokes = [];
  request = sound = null;
  $("hint").hidden = false;
  for (const name of ["clear", "play", "pen"]) $(name).disabled = true;
  $("answer").innerHTML = '<p class="note">Nothing heard yet.</p>';
  drawInk();
  drawPicture();
}

const point = (event) => {
  const box = pad.getBoundingClientRect();
  return { x: event.clientX - box.left, y: event.clientY - box.top, t: event.timeStamp / 1000 };
};

pad.addEventListener("pointerdown", (event) => {
  if (event.button > 0 || !event.isPrimary) return;
  if (request) clear(); // a new word starts on a clean page
  clearTimeout(timer);
  pad.setPointerCapture(event.pointerId);
  $("hint").hidden = true;
  $("clear").disabled = false;
  context ??= new AudioContext();
  strokes.push([point(event)]);
  drawInk();
});

pad.addEventListener("pointermove", (event) => {
  if (!pad.hasPointerCapture(event.pointerId)) return;
  const events = event.getCoalescedEvents?.() ?? [];
  strokes.at(-1).push(...(events.length ? events : [event]).map(point));
  drawInk();
});

for (const name of ["pointerup", "pointercancel"])
  pad.addEventListener(name, (event) => {
    if (!pad.hasPointerCapture(event.pointerId)) return;
    strokes.at(-1).push(point(event));
    timer = setTimeout(() => ask(fromPad()), WAIT);
  });

/** The writing on the pad in millimetres, with a steady 100 points per second. */
function fromPad() {
  const all = strokes.flat();
  const ys = all.map((p) => p.y);
  const scale = HEIGHT / Math.max(Math.max(...ys) - Math.min(...ys), 40);
  let [distance, time] = [0, 0];
  for (const stroke of strokes) {
    time += stroke.at(-1).t - stroke[0].t;
    for (let i = 1; i < stroke.length; i++)
      distance += scale * Math.hypot(stroke[i].x - stroke[i - 1].x, stroke[i].y - stroke[i - 1].y);
  }
  const faster = Math.min(6, Math.max(1, (PACE * time) / Math.max(distance, 1)));
  const scaled = strokes.map((s) => s.map(({ x, y, t }) => ({ x: x * scale, y: y * scale, t: t / faster })));
  const pauses = scaled.map((s, i) => (i ? Math.min(1.5, s[0].t - scaled[i - 1].at(-1).t) : 0.6));
  return { strokes: scaled.map(steadyPoints), pauses, faster };
}

// ---- Asking the model ---------------------------------------------------------------------------

function ask(writing) {
  const mode = document.querySelector("input[name=mode]:checked").value;
  request = { ...writing, id: (request?.id ?? 0) + 1, mode, pen };
  $("answer").innerHTML = '<p class="note">Listening…</p>';
  worker.postMessage(request);
}

worker.onmessage = ({ data }) => {
  if (data.id !== request?.id) return; // an answer to an old question
  if (data.audio) {
    sound = data;
    $("play").disabled = $("pen").disabled = false;
    drawPicture();
    play();
    const { faster } = request;
    $("soundnote").textContent =
      "Each dark band is a stroke. High sounds are at the top." +
      (faster > 1.3 ? ` You wrote slowly, so this plays ${faster.toFixed(1)} times faster.` : "");
  } else {
    showAnswer(data);
  }
};

worker.onerror = () => {
  $("answer").innerHTML = '<p class="note">Something went wrong while loading the model. Please reload the page.</p>';
};

function showAnswer({ guesses, heard }) {
  const answer = $("answer");
  answer.replaceChildren();
  const best = Object.assign(document.createElement("p"), { className: "best", textContent: guesses[0].text });
  const table = document.createElement("table");
  for (const { text, chance } of guesses) {
    const row = table.insertRow();
    row.insertCell().textContent = text;
    const bar = Object.assign(document.createElement("span"), { className: "share" });
    bar.style.width = `${Math.max(1, 100 * chance)}%`;
    row.insertCell().append(bar);
    row.insertCell().textContent = chance < 0.005 ? "<1%" : `${Math.round(100 * chance)}%`;
  }
  const note = Object.assign(document.createElement("p"), { className: "note" });
  note.textContent =
    request.mode === "letter"
      ? "The five most likely letters."
      : `The five most likely of 2,500 common words. Without that list, the model hears: ${heard || "nothing"}`;
  answer.append(best, table, note);
}

// ---- Sound and picture --------------------------------------------------------------------------

function drawPicture() {
  const [brush, width, height] = sizeOf($("picture"));
  brush.clearRect(0, 0, width, height);
  if (!sound) return;
  const { data, frames } = sound.picture;
  const image = new ImageData(frames, BANDS);
  const [r, g, b] = colour("--ink").match(/[\d.]+/g).map(Number);
  for (let band = 0; band < BANDS; band++)
    for (let t = 0; t < frames; t++) {
      const at = 4 * ((BANDS - 1 - band) * frames + t);
      image.data.set([r, g, b, 255 * Math.min(1, Math.max(0, (data[band * frames + t] - 0.2) / 0.8))], at);
    }
  const small = Object.assign(document.createElement("canvas"), { width: frames, height: BANDS });
  small.getContext("2d").putImageData(image, 0, 0);
  brush.imageSmoothingEnabled = false;
  brush.drawImage(small, 0, 0, width, height);
}

function stop() {
  player?.stop();
  player = null;
  $("playhead").hidden = true;
}

function play() {
  if (!sound || !context) return;
  stop();
  context.resume();
  const buffer = context.createBuffer(1, sound.audio.length, RATE);
  buffer.copyToChannel(sound.audio, 0);
  const volume = context.createGain();
  volume.gain.value = 0.5;
  const mine = (player = new AudioBufferSourceNode(context, { buffer }));
  mine.connect(volume).connect(context.destination);
  const start = context.currentTime;
  mine.start();
  const follow = () => {
    if (player !== mine) return;
    const share = (context.currentTime - start) / buffer.duration;
    $("playhead").hidden = share >= 1;
    $("playhead").style.left = `${100 * share}%`;
    if (share < 1) requestAnimationFrame(follow);
  };
  follow();
}

// ---- Buttons ------------------------------------------------------------------------------------

const examples = fetch("examples.json").then((r) => r.json());
let turn = 0;

/** Writes an example on the pad at its real speed, then reads it. */
async function example() {
  clear();
  context ??= new AudioContext();
  document.querySelector("input[value=word]").checked = true;
  $("hint").hidden = true;
  $("clear").disabled = false;
  const list = await examples;
  const { strokes: lines, pauses } = list[turn++ % list.length];
  const all = lines.flat();
  const [xs, ys] = [all.map((p) => p[0]), all.map((p) => p[1])];
  const [left, top] = [Math.min(...xs), Math.min(...ys)];
  const [width, height] = [Math.max(...xs) - left, Math.max(...ys) - top];
  const box = pad.getBoundingClientRect();
  const scale = Math.min((0.75 * box.width) / width, (0.6 * box.height) / height);
  const place = ([x, y]) => ({
    x: (box.width - scale * width) / 2 + (x - left) * scale,
    y: (box.height - scale * height) / 2 + (y - top) * scale,
  });
  const begin = performance.now();
  const step = (now) => {
    let time = (now - begin) / 1000;
    strokes = [];
    for (const [i, line] of lines.entries()) {
      time -= i ? pauses[i] : 0;
      if (time <= 0) break;
      strokes.push(line.slice(0, Math.ceil(time * 100)).map(place));
      time -= line.length / 100;
    }
    drawInk();
    if (time < 0.3) animation = requestAnimationFrame(step);
    else ask({ strokes: lines, pauses, faster: 1 });
  };
  animation = requestAnimationFrame(step);
}

$("example").onclick = example;
$("clear").onclick = clear;
$("play").onclick = play;
$("pen").onclick = () => {
  pen += 1;
  ask(request);
};
for (const input of document.querySelectorAll("input[name=mode]"))
  input.onchange = () => request && ask(request);
new ResizeObserver(() => (drawInk(), drawPicture())).observe(pad);
matchMedia("(prefers-color-scheme: dark)").onchange = () => (drawInk(), drawPicture());
