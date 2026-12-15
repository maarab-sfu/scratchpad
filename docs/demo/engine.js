// The simulator and the listening steps of ScratchPad in plain JavaScript, without dependencies.
//
// This follows src/scratchpad/movement.py, sound.py, features.py and wordlist.py line by line.
// tests/test_demo.py runs both versions on the same input and checks that they agree.

export const RATE = 32000; // samples per second
export const FRAME_RATE = 200;
export const HOP = RATE / FRAME_RATE;
export const BANDS = 40;
export const LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
export const BLANK = LETTERS.length;

const FFT = 512;
const BINS = FFT / 2 + 1;
const REFERENCE_SPEED = 50; // mm/s
const POINTS = 48; // the physics runs on this many frequencies, evenly spaced in octaves
const LOWEST_OCTAVE = -5;
const HIGHEST_OCTAVE = 4;
const [LOWEST, HIGHEST] = [150, 14000]; // Hz, the range the model hears
const PEN_RATE = 100; // points per second, as in the UJI dataset

const clamp = (x, low, high) => Math.min(high, Math.max(low, x));

// ---- Random numbers -----------------------------------------------------------------------------

/** A small random generator that gives the same numbers for the same seed. */
export function randomizer(seed) {
  let state = seed >>> 0;
  const next = () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    uniform: (low, high) => low + (high - low) * next(),
    normal: () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()),
  };
}

// ---- From pen strokes to movement (movement.py) -------------------------------------------------

function smooth(values) {
  // Gaussian with a width of one point, repeating the first and last value beyond the ends.
  const weights = [-4, -3, -2, -1, 0, 1, 2, 3, 4].map((d) => Math.exp((-d * d) / 2));
  const total = weights.reduce((a, b) => a + b);
  return values.map((_, i) =>
    weights.reduce((sum, w, k) => sum + w * values[clamp(i + k - 4, 0, values.length - 1)], 0) / total,
  );
}

function gradient(values) {
  const last = values.length - 1;
  return values.map((_, i) => {
    if (i === 0) return values[1] - values[0];
    if (i === last) return values[last] - values[last - 1];
    return (values[i + 1] - values[i - 1]) / 2;
  });
}

function between(values, at) {
  const i = Math.min(Math.floor(at), values.length - 2);
  return values[i] + (values[i + 1] - values[i]) * (at - i);
}

/** Points at a steady PEN_RATE from pen events with uneven times. Events are {x, y, t} in seconds. */
export function steadyPoints(events) {
  const start = events[0].t;
  const count = Math.max(1, Math.round((events[events.length - 1].t - start) * PEN_RATE) + 1);
  const points = [];
  for (let i = 0, k = 0; i < count; i++) {
    const t = start + i / PEN_RATE;
    while (k < events.length - 2 && events[k + 1].t < t) k++;
    const [a, b] = [events[k], events[Math.min(k + 1, events.length - 1)]];
    const share = b.t > a.t ? clamp((t - a.t) / (b.t - a.t), 0, 1) : 0;
    points.push([a.x + share * (b.x - a.x), a.y + share * (b.y - a.y)]);
  }
  return points;
}

/**
 * Movement over time, one value per 5 ms frame.
 * strokes: arrays of [x, y] points in mm, PEN_RATE per second.
 * pauses: seconds in the air before each stroke. The first one is the silence at the start.
 */
export function movementOf(strokes, pauses, silence = 0.5) {
  const lengths = strokes.map((s) => Math.max(2, Math.round((s.length / PEN_RATE) * FRAME_RATE)));
  const gaps = pauses.map((p) => Math.max(2, Math.round(p * FRAME_RATE)));
  const sum = (list) => list.reduce((a, b) => a + b, 0);
  const frames = sum(lengths) + sum(gaps) + Math.round(silence * FRAME_RATE);
  const m = { frames };
  for (const column of ["speed", "touch", "cos", "sin", "land", "lift", "press"])
    m[column] = new Float64Array(frames);
  let at = 0;
  strokes.forEach((stroke, i) => {
    at += gaps[i];
    const n = lengths[i];
    m.touch.fill(1, at, at + n);
    m.land[at] = m.lift[at + n - 1] = 1;
    if (stroke.length >= 3) {
      const vx = gradient(smooth(stroke.map((p) => p[0])));
      const vy = gradient(smooth(stroke.map((p) => p[1])));
      for (let f = 0; f < n; f++) {
        const source = (f * (stroke.length - 1)) / (n - 1);
        const [x, y] = [between(vx, source) * PEN_RATE, between(vy, source) * PEN_RATE];
        const speed = Math.hypot(x, y);
        m.speed[at + f] = speed;
        m.cos[at + f] = x / Math.max(speed, 1e-3);
        m.sin[at + f] = y / Math.max(speed, 1e-3);
      }
    }
    at += n;
  });
  return m;
}

// ---- From movement to sound (sound.py) ----------------------------------------------------------

const octaves = Float64Array.from(
  { length: POINTS },
  (_, i) => LOWEST_OCTAVE + ((HIGHEST_OCTAVE - LOWEST_OCTAVE) * i) / (POINTS - 1),
);

/** For every spectrogram bin, where it lies between two of the physics frequencies. */
const binPosition = Float64Array.from({ length: BINS }, (_, k) => {
  const octave = Math.log2(Math.max((k * RATE) / FFT, 1) / 1000) - LOWEST_OCTAVE;
  return clamp((octave / (HIGHEST_OCTAVE - LOWEST_OCTAVE)) * (POINTS - 1), 0, POINTS - 1);
});

function wobble(strength, rng, bumps = 6) {
  const out = new Float64Array(POINTS);
  for (let b = 0; b < bumps; b++) {
    const [centre, width] = [rng.uniform(-4.5, 4), rng.uniform(0.3, 1.5)];
    const height = strength * rng.normal();
    for (let p = 0; p < POINTS; p++) out[p] += height * Math.exp(-0.5 * ((octaves[p] - centre) / width) ** 2);
  }
  return out;
}

/** A random pen, paper, desk and microphone. */
export function randomSettings(rng) {
  const [tilt, friction] = [rng.uniform(-9, 4), wobble(5, rng)];
  friction.forEach((w, p) => (friction[p] = w + tilt * Math.max(octaves[p], -1)));
  const loudest = Math.max(...friction);
  const [dull, knee, level, tap] = [rng.uniform(4, 16), rng.uniform(-2.5, 0), rng.uniform(-25, 5), wobble(4, rng)];
  const silent = rng.uniform(0, 1) < 0.5 ? 200 : 0; // half of all people put the pen down softly
  const [rumble, background] = [rng.uniform(1, 10), wobble(4, rng)];
  return {
    friction: friction.map((x) => x - loudest),
    tap: tap.map((w, p) => w + level + dull * (1.5 - Math.max(octaves[p], knee)) - silent),
    background: background.map((w, p) => w - rumble * octaves[p]),
    clarity: rng.uniform(8, 45),
    cutoff: HIGHEST_OCTAVE + 1,
    loudnessPower: rng.uniform(0.1, 1.1),
    brightening: rng.uniform(0, 0.6),
    grain: rng.uniform(0, 0.5),
    grainAngle: rng.uniform(0, 2 * Math.PI),
    flutter: rng.uniform(0, 5),
    shimmer: rng.uniform(0, 6),
    lasting: rng.uniform(0.04, 0.12),
    tapDecay: rng.uniform(0.03, 0.2),
    liftLevel: rng.uniform(-40, -10),
    echoLevel: rng.uniform(-35, -12),
    echoDecay: rng.uniform(0.1, 0.5),
  };
}

const decibels = (db) => 10 ** (db / 10);

/** Random ups and downs with a spread of 1, which last this many seconds each. One array per row. */
function waver(rows, frames, lasting, rng) {
  const step = lasting * FRAME_RATE;
  const count = Math.floor((frames - 1) / step) + 2;
  return Array.from({ length: rows }, () => {
    const levels = Array.from({ length: count }, () => rng.normal());
    return Float64Array.from({ length: frames }, (_, t) => Math.sqrt(1.5) * between(levels, t / step));
  });
}

/** Changes in loudness and tone colour that the movement doesn't explain, in dB. */
function unevenness(frames, s, rng) {
  const [loudness] = waver(1, frames, s.lasting, rng);
  const colour = waver(POINTS, frames, s.lasting, rng);
  return colour.map((row) => row.map((x, t) => s.flutter * loudness[t] + s.shimmer * x));
}

/**
 * Expected sound power for each frequency (rows of length `frames`), before the noise.
 * `uneven` is added to the level of the friction, in dB.
 */
export function power(m, s, uneven) {
  const { frames } = m;
  const out = Array.from({ length: POINTS }, () => new Float64Array(frames));
  const perOctave = (POINTS - 1) / (HIGHEST_OCTAVE - LOWEST_OCTAVE);
  let moving = 0;
  for (let t = 0; t < frames; t++) {
    const speed = m.speed[t] * m.touch[t];
    if (speed <= 0.5) continue;
    moving++;
    const doublings = Math.log2(speed / REFERENCE_SPEED);
    const direction = m.cos[t] * Math.cos(s.grainAngle) + m.sin[t] * Math.sin(s.grainAngle);
    const loudness =
      20 * Math.log10(1 + s.grain * direction) + m.press[t] + 20 * Math.log10(2) * s.loudnessPower * doublings;
    const shift = s.brightening * doublings * perOctave;
    for (let p = 0; p < POINTS; p++) {
      const position = clamp(p - shift, 0, POINTS - 1.001);
      const below = Math.floor(position);
      const share = position - below;
      const level = s.friction[below] * (1 - share) + s.friction[below + 1] * share;
      out[p][t] = decibels(level + loudness + uneven[p][t]);
    }
  }

  // Set the background so that writing stands out by `clarity` in its clearest frequency.
  let clearest = -Infinity;
  out.forEach((row, p) => {
    if (octaves[p] <= -1) return;
    const average = row.reduce((a, b) => a + b, 0) / Math.max(moving, 1);
    clearest = Math.max(clearest, 10 * Math.log10(Math.max(average, 1e-12)) - s.background[p]);
  });

  const tapFade = decibels(-60 / (FRAME_RATE * s.tapDecay));
  const echoFade = decibels(-60 / (FRAME_RATE * s.echoDecay));
  const echoLevel = (decibels(s.echoLevel) * 6 * Math.log(10)) / FRAME_RATE / s.echoDecay;
  out.forEach((row, p) => {
    const cut = octaves[p] > s.cutoff ? 60 : 0;
    const background = decibels(s.background[p] + clearest - s.clarity - cut);
    const tap = decibels(s.tap[p]);
    let [hit, echo] = [0, 0];
    for (let t = 0; t < frames; t++) {
      hit = hit * tapFade + m.land[t] + m.lift[t] * decibels(s.liftLevel);
      const direct = row[t] + tap * hit;
      echo = echo * echoFade + direct;
      row[t] = direct + echoLevel * echo + background;
    }
  });
  return out;
}

const hann = Float64Array.from({ length: FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / FFT));

/** In-place fast Fourier transform of FFT complex values. */
function transform(re, im, inverse = false) {
  for (let i = 1, j = 0; i < FFT; i++) {
    let bit = FFT >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= FFT; size <<= 1) {
    const angle = ((inverse ? 2 : -2) * Math.PI) / size;
    for (let k = 0; k < size / 2; k++) {
      const [c, s] = [Math.cos(angle * k), Math.sin(angle * k)];
      for (let a = k; a < FFT; a += size) {
        const b = a + size / 2;
        const [x, y] = [re[b] * c - im[b] * s, re[b] * s + im[b] * c];
        re[b] = re[a] - x;
        im[b] = im[a] - y;
        re[a] += x;
        im[a] += y;
      }
    }
  }
}

/** Calls visit(re, im, frame) with the spectrum around every HOP-th sample. */
function shortTime(audio, frames, visit) {
  const [re, im] = [new Float64Array(FFT), new Float64Array(FFT)];
  const last = audio.length - 1;
  for (let t = 0; t < frames; t++) {
    for (let i = 0; i < FFT; i++) {
      let at = t * HOP + i - FFT / 2;
      if (at < 0) at = -at; // beyond the ends, the sound continues as in a mirror
      if (at > last) at = 2 * last - at;
      re[i] = audio[at] * hann[i];
      im[i] = 0;
    }
    transform(re, im);
    visit(re, im, t);
  }
}

/** The sound of a movement, as samples between -1 and 1. */
export function render(m, s, rng) {
  const length = m.frames * HOP;
  const noise = Float64Array.from({ length }, () => rng.normal());
  const levels = power(m, s, unevenness(m.frames, s, rng));
  const [sound, weight] = [new Float64Array(length), new Float64Array(length)];
  shortTime(noise, m.frames + 1, (re, im, t) => {
    const column = Math.min(t, m.frames - 1);
    for (let k = 0; k < BINS; k++) {
      const below = Math.min(Math.floor(binPosition[k]), POINTS - 2);
      const share = binPosition[k] - below;
      const gain = Math.sqrt(levels[below][column] * (1 - share) + levels[below + 1][column] * share);
      re[k] *= gain;
      im[k] *= gain;
      if (k > 0 && k < BINS - 1) {
        re[FFT - k] = re[k];
        im[FFT - k] = -im[k];
      }
    }
    transform(re, im, true);
    for (let i = 0; i < FFT; i++) {
      const at = t * HOP + i - FFT / 2;
      if (at < 0 || at >= length) continue;
      sound[at] += (re[i] / FFT) * hann[i];
      weight[at] += hann[i] ** 2;
    }
  });
  let peak = 1e-8;
  for (let i = 0; i < length; i++) {
    sound[i] /= weight[i];
    peak = Math.max(peak, Math.abs(sound[i]));
  }
  return Float32Array.from(sound, (x) => x / peak);
}

// ---- What the model sees (features.py) ----------------------------------------------------------

const mel = (hertz) => 2595 * Math.log10(1 + hertz / 700);

const bandFilters = (() => {
  const edges = Array.from({ length: BANDS + 2 }, (_, i) => {
    const at = mel(LOWEST) + ((mel(HIGHEST) - mel(LOWEST)) * i) / (BANDS + 1);
    return 700 * (10 ** (at / 2595) - 1);
  });
  return Array.from({ length: BANDS }, (_, b) => {
    const [low, centre, high] = edges.slice(b, b + 3);
    const filter = Array.from({ length: BINS }, (_, k) => {
      const hertz = (k * RATE) / FFT;
      return Math.max(0, Math.min((hertz - low) / (centre - low), (high - hertz) / (high - centre)));
    });
    const nearest = Math.round((centre * FFT) / RATE);
    filter[nearest] = Math.max(filter[nearest], 0.5);
    const total = filter.reduce((a, b) => a + b);
    return filter.map((w, k) => [k, w / total]).filter(([, w]) => w > 0);
  });
})();

function quantile(sorted, q) {
  return between(sorted, q * (sorted.length - 1));
}

/** Loudness over time in 40 bands, about 0 when quiet and 1 when loud. Returns {data, frames}. */
export function features(audio) {
  const frames = Math.floor(audio.length / HOP);
  const data = new Float32Array(BANDS * frames);
  shortTime(audio, frames, (re, im, t) => {
    for (let b = 0; b < BANDS; b++) {
      let sum = 0;
      for (const [k, w] of bandFilters[b]) sum += w * (re[k] ** 2 + im[k] ** 2);
      data[b * frames + t] = 10 * Math.log10(sum + 1e-10);
    }
  });
  for (let b = 0; b < BANDS; b++) {
    const row = data.subarray(b * frames, (b + 1) * frames);
    const sorted = Float32Array.from(row).sort();
    const [quiet, loud] = [quantile(sorted, 0.1), quantile(sorted, 0.98)];
    for (let t = 0; t < frames; t++)
      row[t] = clamp((row[t] - quiet) / Math.max(loud - quiet, 12), -0.5, 1.5);
  }
  return { data, frames };
}

// ---- From what was heard to words (wordlist.py) -------------------------------------------------

/** Turns the model's scores into log-probabilities, allowing only some letters. */
export function logChances(scores, alphabet = LETTERS) {
  const size = BLANK + 1;
  const allowed = Array.from({ length: size }, (_, i) => i === BLANK || alphabet.includes(LETTERS[i]));
  const steps = [];
  for (let start = 0; start < scores.length; start += size) {
    const row = Array.from(scores.subarray(start, start + size), (x, i) => (allowed[i] ? x : -Infinity));
    const top = Math.max(...row);
    const total = top + Math.log(row.reduce((sum, x) => sum + Math.exp(x - top), 0));
    steps.push(row.map((x) => x - total));
  }
  return steps;
}

function logAdd(a, b) {
  if (a < b) [a, b] = [b, a];
  return b === -Infinity ? a : a + Math.log1p(Math.exp(b - a));
}

/** The letters the model heard, without any help from the word list. */
export function lettersHeard(steps) {
  let [text, before] = ["", BLANK];
  for (const row of steps) {
    const best = row.indexOf(Math.max(...row));
    if (best !== BLANK && best !== before) text += LETTERS[best];
    before = best;
  }
  return text;
}

/** Scores every word in a list at once. Words that begin the same way share the work. */
export class WordTree {
  constructor(words) {
    this.words = words;
    const nodes = new Map([["", 0]]);
    [this.parent, this.letter] = [[0], [0]];
    for (const word of words)
      for (let end = 1; end <= word.length; end++) {
        const start = word.slice(0, end);
        if (nodes.has(start)) continue;
        nodes.set(start, nodes.size);
        this.parent.push(nodes.get(word.slice(0, end - 1)));
        this.letter.push(LETTERS.indexOf(word[end - 1]));
      }
    this.ends = words.map((word) => nodes.get(word));
  }

  /** Log-likelihood of every word. */
  score(steps) {
    const { parent, letter } = this;
    const size = parent.length;
    let [letterLast, blankLast] = [new Float64Array(size).fill(-Infinity), new Float64Array(size).fill(-Infinity)];
    blankLast[0] = 0;
    for (const now of steps) {
      const [nextLetter, nextBlank] = [new Float64Array(size).fill(-Infinity), new Float64Array(size)];
      for (let n = 0; n < size; n++) {
        nextBlank[n] = now[BLANK] + logAdd(blankLast[n], letterLast[n]);
        if (n === 0) continue;
        const from = parent[n];
        const twice = from !== 0 && letter[from] === letter[n];
        const arrive = twice ? blankLast[from] : logAdd(blankLast[from], letterLast[from]);
        nextLetter[n] = now[letter[n]] + logAdd(letterLast[n], arrive);
      }
      [letterLast, blankLast] = [nextLetter, nextBlank];
    }
    return this.ends.map((n) => logAdd(letterLast[n], blankLast[n]));
  }

  /**
   * Probability of every word. `trust` is how much to believe the ears over the word list, and
   * `bonus` makes up for letters the ears missed. It is added to a word's score for each letter.
   */
  chances(scores, trust, length = null, bonus = 0) {
    const count = new Map();
    for (const word of this.words) count.set(word.length, (count.get(word.length) ?? 0) + 1);
    const levels = scores.map((score, i) => {
      const own = this.words[i].length;
      if (length !== null) return own === length ? trust * score : -Infinity;
      return trust * (score + bonus * own) - Math.log(count.get(own));
    });
    const top = levels.reduce((a, b) => Math.max(a, b), -Infinity);
    const raw = levels.map((x) => Math.exp(x - top));
    const total = raw.reduce((a, b) => a + b, 0);
    return raw.map((x) => x / total);
  }
}
