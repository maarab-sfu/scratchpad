"""Does UJI Pen Characters contain hidden timing?

People slow down in tight curves in a regular way: speed ~ curvature^-beta, with beta near 1/3. If
UJI's points were captured at a steady rate, the gap between points is proportional to speed and
the same law should show up. If the points were spaced evenly along the line, it would vanish.

UCI Character Trajectories has known timing (200 points per second), so it is the reference.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from scratchpad.pens import UCI_RATE, load_uci, load_uji


def slowing_in_curves(paths, rate: float, smooth: float) -> float:
    """Fit beta in speed ~ curvature^-beta over all paths."""
    log_speed, log_curvature = [], []
    for path in paths:
        if len(path) < 12:
            continue
        velocity = np.gradient(gaussian_filter1d(path, smooth, axis=0), axis=0) * rate
        change = np.gradient(velocity, axis=0) * rate
        speed = np.hypot(*velocity.T)
        turn = np.abs(velocity[:, 0] * change[:, 1] - velocity[:, 1] * change[:, 0])
        curvature = turn / np.maximum(speed, 1e-6) ** 3
        keep = (speed > 5) & (curvature > 0.05) & (curvature < 10)  # mm/s and 1/mm
        keep[:3] = keep[-3:] = False  # starting and stopping follow other rules
        log_speed.append(np.log(speed[keep]))
        log_curvature.append(np.log(curvature[keep]))
    return -np.polyfit(np.concatenate(log_curvature), np.concatenate(log_speed), 1)[0]


def evenly_spaced(path: np.ndarray) -> np.ndarray:
    """The same line and number of points, but spaced by distance, which erases any timing."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    even = np.linspace(0, along[-1], len(path))
    return np.c_[np.interp(even, along, path[:, 0]), np.interp(even, along, path[:, 1])]


def main() -> None:
    uji, uci = load_uji(), load_uci()
    uji_paths = [stroke for s in uji for stroke in s.strokes]
    uci_paths = [np.cumsum(track[:, :2], axis=0) for _, track in uci]
    single = [s for s in uji if len(s.strokes) == 1 and s.text.islower()]
    # UCI has no physical size, so scale its letters to UJI's typical height.
    scale = np.median([np.ptp(s.strokes[0][:, 1]) for s in single])
    scale /= np.median([np.ptp(p[:, 1]) for p in uci_paths])
    uci_paths = [p * scale for p in uci_paths]

    seconds, points = defaultdict(list), defaultdict(list)
    for (letter, _), path in zip(uci, uci_paths, strict=True):
        seconds[letter].append(len(path) / UCI_RATE)
    for s in single:
        points[s.text].append(len(s.strokes[0]))
    shared = sorted(seconds.keys() & points.keys())
    rates = [np.median(points[c]) / np.median(seconds[c]) for c in shared]

    results = {
        "slowing in curves (beta)": {
            "UCI, timing known": round(slowing_in_curves(uci_paths, UCI_RATE, 2.0), 3),
            "UJI, if points are evenly spaced in time": round(
                slowing_in_curves(uji_paths, 100.0, 1.0), 3
            ),
            "UJI, with timing erased (control)": round(
                slowing_in_curves([evenly_spaced(p) for p in uji_paths], 100.0, 1.0), 3
            ),
        },
        "UJI points per second, if both groups write equally fast": round(float(np.median(rates))),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/uji_timing.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
