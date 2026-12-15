// Runs the word model (WordNet in src/scratchpad/model.py) in plain JavaScript.
// The weights come from src/scratchpad/export.py. tests/test_demo.py compares it with PyTorch.

function fromHalf(h) {
  const sign = h & 0x8000 ? -1 : 1;
  const [exponent, fraction] = [(h >> 10) & 31, h & 1023];
  if (exponent === 0) return sign * 2 ** -24 * fraction;
  return sign * 2 ** (exponent - 25) * (1024 + fraction);
}

/** Reads the weights: `index` names each tensor and its shape, `buffer` holds 16-bit numbers. */
export function unpack(index, buffer) {
  const packed = new Uint16Array(buffer);
  const tensors = {};
  let start = 0;
  for (const [name, shape] of Object.entries(index)) {
    const size = shape.reduce((a, b) => a * b, 1);
    tensors[name] = { shape, data: Float32Array.from(packed.subarray(start, start + size), fromHalf) };
    start += size;
  }
  return tensors;
}

function gelu(x) {
  // x times the share of a bell curve below x (Abramowitz and Stegun, formula 7.1.26).
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const tail =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * Math.exp(-z * z);
  return x >= 0 ? x * (1 - tail / 2) : (x * tail) / 2;
}

/** One layer of small filters that slide over the picture, followed by GELU. */
function convolve(input, [channels, height, width], weight, bias, [down, along]) {
  const [outputs, , size] = weight.shape;
  const pad = (size - 1) / 2;
  const newHeight = Math.floor((height + 2 * pad - size) / down) + 1;
  const newWidth = Math.floor((width + 2 * pad - size) / along) + 1;
  const out = new Float32Array(outputs * newHeight * newWidth);
  for (let o = 0; o < outputs; o++) {
    for (let c = 0; c < channels; c++)
      for (let ky = 0; ky < size; ky++)
        for (let kx = 0; kx < size; kx++) {
          const w = weight.data[((o * channels + c) * size + ky) * size + kx];
          const first = Math.max(0, Math.ceil((pad - kx) / along));
          const last = Math.min(newWidth - 1, Math.floor((width - 1 + pad - kx) / along));
          for (let y = 0; y < newHeight; y++) {
            const row = y * down + ky - pad;
            if (row < 0 || row >= height) continue;
            const from = (c * height + row) * width + kx - pad;
            const to = (o * newHeight + y) * newWidth;
            for (let x = first; x <= last; x++) out[to + x] += w * input[from + x * along];
          }
        }
    const start = o * newHeight * newWidth;
    for (let i = start; i < start + newHeight * newWidth; i++) out[i] = gelu(out[i] + bias.data[o]);
  }
  return [out, [outputs, newHeight, newWidth]];
}

/** Multiplies a matrix with one vector and adds the bias. */
function apply(weight, bias, vector, out) {
  const [rows, columns] = weight.shape;
  for (let r = 0, i = 0; r < rows; r++) {
    let sum = bias.data[r];
    for (let c = 0; c < columns; c++, i++) sum += weight.data[i] * vector[c];
    out[r] = sum;
  }
  return out;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** A gated recurrent unit reading in one direction. Writes its memory into `out` at every step. */
function read(steps, tensors, name, backwards, out, offset) {
  const part = (kind) => tensors[`${name}.${kind}_l0${backwards ? "_reverse" : ""}`];
  const [fromInput, fromMemory] = [part("weight_ih"), part("weight_hh")];
  const size = fromMemory.shape[1];
  let memory = new Float32Array(size);
  const [a, b] = [new Float32Array(3 * size), new Float32Array(3 * size)];
  for (let k = 0; k < steps.length; k++) {
    const at = backwards ? steps.length - 1 - k : k;
    apply(fromInput, part("bias_ih"), steps[at], a);
    apply(fromMemory, part("bias_hh"), memory, b);
    const next = new Float32Array(size);
    for (let i = 0; i < size; i++) {
      const reset = sigmoid(a[i] + b[i]);
      const keep = sigmoid(a[size + i] + b[size + i]);
      const fresh = Math.tanh(a[2 * size + i] + reset * b[2 * size + i]);
      next[i] = (1 - keep) * fresh + keep * memory[i];
    }
    memory = next;
    out[at].set(memory, offset);
  }
  return size;
}

function readBothWays(steps, tensors, name) {
  const size = tensors[`${name}.weight_hh_l0`].shape[1];
  const out = steps.map(() => new Float32Array(2 * size));
  read(steps, tensors, name, false, out, 0);
  read(steps, tensors, name, true, out, size);
  return out;
}

/** Scores for every letter and "nothing yet", one row per 40 ms, from `features` in engine.js. */
export function listen(tensors, { data, frames }) {
  let [picture, shape] = [data, [1, data.length / frames, frames]];
  for (let layer = 0; `look.${layer}.weight` in tensors; layer++) {
    const stride = layer < 3 ? [2, 2] : [2, 1];
    const [weight, bias] = [tensors[`look.${layer}.weight`], tensors[`look.${layer}.bias`]];
    [picture, shape] = convolve(picture, shape, weight, bias, stride);
  }
  const [channels, height, width] = shape;
  const squeeze = tensors["squeeze.weight"];
  let steps = Array.from({ length: width }, (_, t) => {
    const column = new Float32Array(channels * height);
    for (let i = 0; i < column.length; i++) column[i] = picture[i * width + t];
    return apply(squeeze, tensors["squeeze.bias"], column, new Float32Array(squeeze.shape[0])).map(gelu);
  });
  steps = readBothWays(steps, tensors, "read");
  steps = readBothWays(steps, tensors, "read_again");
  const names = tensors["name.weight"];
  const scores = new Float32Array(width * names.shape[0]);
  steps.forEach((step, t) =>
    apply(names, tensors["name.bias"], step, scores.subarray(t * names.shape[0], (t + 1) * names.shape[0])),
  );
  return scores;
}
