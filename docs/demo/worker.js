// Makes the pen sound, listens to it, and guesses the word. Runs beside the page to keep it smooth.

import * as engine from "./engine.js";
import { listen, unpack } from "./network.js";

const load = async (name, kind) => (await fetch(name))[kind]();

const ready = Promise.all([load("model.json", "json"), load("model.bin", "arrayBuffer"), load("words.json", "json")]).then(
  ([index, weights, words]) => ({
    tensors: unpack(index, weights),
    word: new engine.WordTree(words),
    letter: new engine.WordTree([...engine.LETTERS]),
  }),
);

self.onmessage = async ({ data: { id, strokes, pauses, pen, mode } }) => {
  const rng = engine.randomizer(pen);
  const settings = engine.randomSettings(rng);
  settings.clarity = Math.max(settings.clarity, 22); // no very noisy rooms, for the visitor's ears
  const audio = engine.render(engine.movementOf(strokes, pauses), settings, rng);
  const picture = engine.features(audio);
  self.postMessage({ id, audio, picture });

  const { tensors, [mode]: tree } = await ready;
  const alphabet = mode === "word" ? engine.LETTERS.slice(0, 26) : engine.LETTERS;
  const steps = engine.logChances(listen(tensors, picture), alphabet);
  const chances = tree.chances(tree.score(steps), 1);
  const guesses = tree.words
    .map((text, i) => ({ text, chance: chances[i] }))
    .sort((a, b) => b.chance - a.chance)
    .slice(0, 5);
  self.postMessage({ id, guesses, heard: engine.lettersHeard(steps) });
};
