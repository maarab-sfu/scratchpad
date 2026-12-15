"""The browser demo has its own copy of the simulator, in JavaScript. Both must agree."""

import functools
import http.server
import json
import math
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch

from scratchpad.export import pack
from scratchpad.features import features
from scratchpad.model import LETTERS, WordNet
from scratchpad.movement import COLUMNS, FRAME_RATE, stroke_movement
from scratchpad.sound import HOP, POINTS, power, random_settings, render
from scratchpad.wordlist import WordTree

DEMO = Path(__file__).parents[1] / "docs" / "demo"
BROWSERS = [
    "google-chrome",
    "chromium",
    "chrome",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]
BROWSER = next(filter(None, map(shutil.which, BROWSERS)), None)
WORDS = ["as", "see", "sees", "pen", "open"]
PAGE = """<!doctype html><meta charset="utf-8"><body><script type="module">
import * as engine from "./engine.js";
import { listen, unpack } from "./network.js";
const given = await (await fetch("given.json")).json();
const m = engine.movementOf(given.strokes, given.pauses, given.silence);
let next = 0;
const rng = { normal: () => given.noise[next++] };
const audio = engine.render(m, given.settings, rng);
const picture = engine.features(audio);
const steps = engine.logChances(Float32Array.from(given.scores), "abcdefghijklmnopqrstuvwxyz");
const tree = new engine.WordTree(given.words);
const scores = tree.score(steps);
const tensors = unpack(given.index, await (await fetch("model.bin")).arrayBuffer());
const network = listen(tensors, { data: Float32Array.from(given.picture), frames: given.width });
document.body.textContent = "RESULT" + JSON.stringify({
  speed: [...m.speed], land: [...m.land],
  power: engine.power(m, given.settings, given.uneven).map((row) => [...row]),
  left: given.noise.length - next,
  audio: [...audio], features: [...picture.data], scores,
  known: tree.chances(scores, 0.5, 4), unknown: tree.chances(scores, 0.5, null, 3),
  heard: engine.lettersHeard(steps), network: [...network],
}) + "END";
</script>"""


class Quiet(http.server.SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {**http.server.SimpleHTTPRequestHandler.extensions_map}
    extensions_map[".js"] = "text/javascript"  # Windows may call it plain text

    def log_message(self, *_):
        pass


def in_browser(folder: Path, profile: Path) -> dict:
    """Open folder/index.html without a window and return what the page reports."""
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Quiet, directory=folder)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    command = [BROWSER, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-first-run"]
    command += [f"--user-data-dir={profile}", "--virtual-time-budget=60000", "--dump-dom"]
    try:
        done = subprocess.run(
            [*command, f"http://127.0.0.1:{server.server_port}/index.html"],
            capture_output=True,
            timeout=120,
        )
    finally:
        server.shutdown()
    page = done.stdout.decode("utf-8")
    found = re.search("RESULT(.*)END", page, re.S)
    assert found, page[:2000] + done.stderr.decode("utf-8", "replace")[-2000:]
    return json.loads(found[1])


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome, Chromium or Edge")
def test_the_browser_version_agrees_with_python(tmp_path):
    angle = np.linspace(0, 5, 45)
    strokes = [
        np.c_[4 * np.cos(angle), 3 * np.sin(angle)],
        np.c_[np.linspace(0, 6, 20) ** 1.2, np.full(20, 2.0)],
        np.array([[3.0, 1.0], [3.1, 1.0]]),
    ]
    pauses, silence = [0.3, 0.15, 0.2], 0.4
    parts = []
    for stroke, pause in zip(strokes, pauses, strict=True):
        parts.append(np.zeros((round(pause * 200), COLUMNS), np.float32))
        parts.append(stroke_movement(stroke, 1.0))
    movement = np.concatenate([*parts, np.zeros((round(silence * 200), COLUMNS), np.float32)])
    movement = torch.from_numpy(movement).double()[None]

    settings = random_settings(1, torch.Generator().manual_seed(3))
    for name, value in vars(settings).items():
        setattr(settings, name, value.double())
    single = type(settings)(**{k: v.float() for k, v in vars(settings).items()})
    audio = render(movement.float(), single, torch.Generator().manual_seed(4))
    # The same random numbers in the same order: noise, then wavering of loudness, then of colour.
    frames, again = movement.shape[1], torch.Generator().manual_seed(4)
    levels = int((frames - 1) / (settings.lasting.item() * FRAME_RATE)) + 2
    sizes = [frames * HOP, levels, POINTS * levels]
    noise = torch.cat([torch.randn(size, generator=again) for size in sizes])
    uneven = 3 * torch.randn(POINTS, frames, generator=again).double()
    scores = torch.randn(12, len(LETTERS) + 1, generator=torch.Generator().manual_seed(5))
    small = scores.clone()
    small[:, 26:52] = -math.inf
    tree = WordTree(WORDS)
    expected = tree.score(small.double().log_softmax(-1)[None])

    torch.manual_seed(6)
    model = WordNet(hidden=12).eval()
    picture = torch.rand(1, 40, 203)
    index, weights = pack(model)
    with torch.no_grad():
        named = model.name(model.listen(picture))[0]

    (tmp_path / "site").mkdir()
    shutil.copy(DEMO / "engine.js", tmp_path / "site")
    shutil.copy(DEMO / "network.js", tmp_path / "site")
    (tmp_path / "site" / "model.bin").write_bytes(weights)
    (tmp_path / "site" / "index.html").write_text(PAGE, "utf-8")
    camel = {name: re.sub("_(.)", lambda m: m[1].upper(), name) for name in vars(settings)}
    given = {
        "strokes": [s.tolist() for s in strokes],
        "pauses": pauses,
        "silence": silence,
        "settings": {camel[k]: v[0].tolist() for k, v in vars(settings).items()},
        "noise": noise.tolist(),
        "uneven": uneven.tolist(),
        "scores": scores.flatten().tolist(),
        "words": WORDS,
        "index": index,
        "picture": picture.flatten().tolist(),
        "width": picture.shape[2],
    }
    (tmp_path / "site" / "given.json").write_text(json.dumps(given), "utf-8")
    got = in_browser(tmp_path / "site", tmp_path / "profile")

    np.testing.assert_allclose(got["speed"], movement[0, :, 0], atol=1e-3)
    np.testing.assert_allclose(got["land"], movement[0, :, 4])
    ours, theirs = np.array(got["power"]), power(movement, settings, uneven)[0]
    np.testing.assert_allclose(10 * np.log10(ours), 10 * torch.log10(theirs), atol=0.01)
    assert got["left"] == 0
    np.testing.assert_allclose(got["audio"], audio[0], atol=1e-3)
    np.testing.assert_allclose(np.reshape(got["features"], (40, -1)), features(audio)[0], atol=0.01)
    np.testing.assert_allclose(np.reshape(got["network"], named.shape), named, atol=0.005)
    np.testing.assert_allclose(got["scores"], expected[0], atol=1e-4)
    np.testing.assert_allclose(got["known"], tree.chances(expected, 0.5, 4)[0], atol=1e-4)
    unknown = tree.chances(expected, 0.5, bonus=3)
    np.testing.assert_allclose(got["unknown"], unknown[0], atol=1e-4)
