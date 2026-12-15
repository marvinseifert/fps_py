"""1D flickering-bar noise for subunit / cone-row tests (15 Dec 2026).

Every frame the whole 1000 x 800 window is covered by parallel bars of one width and one orientation; each bar is
independently black (0) or white (255), drawn fresh every frame (p = 0.5). One orientation per file, all frames unique
(own seed per file). Same format as the *_shuffle_x4 noise files so the player and the STA code can read them:
    Noise              (frames, 800, 1000) uint8 0/255, chunks (282, 25, 32), Blosc(blosclz, clevel 9, no shuffle)
    Frame_Rate         uint8   (15)
    Checkerboard_Size  uint64  (bar width in px)
    Shuffle            bool    (False)
plus, for the analysis (the player ignores them):
    Bar_Values         (frames, n_bars) uint8 0/1   value of every bar in every frame
    Bar_Index          (800, 1000) int16           which bar each pixel belongs to
    Bar_Orientation_deg, Bar_Width_px
Orientation = angle of the bars' LONG axis in screen pixels (x to the right, y down): 0 = horizontal bars,
90 = vertical bars, 45 / 135 = diagonals. On the retina the angles follow the display transform (alignment_geometry).
Diagonal bars are drawn on the pixel grid, so their edges are pixel staircases (each pixel belongs to one bar).

Name: <letter>_bars_<w>px_15Hz_<mins>mins_<deg>deg.h5   e.g. A_bars_2px_15Hz_20mins_045deg.h5
Seed: 5 + width (2 digits) + orientation (3 digits) + letter index (1 digit) + mins (3 digits), e.g. 502045 1 020.

Run from the fps_py folder:
    python stimuli/laura_scripts/make_flicker_bar_sets.py --widths 2 4 --orientations 0 45 90 135 --letters A
"""
import argparse
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

OUT_DIR = Path("/mnt/mea_nas/Laura/stimuli/stimuli_Dec_2026")
HEIGHT, WIDTH, FPS = 800, 1000, 15
CHUNKS = (282, 25, 32)


def bar_index(width_px, orientation_deg):
    """Bar number of every pixel: bars are lines of constant position across the bar (perpendicular to the long axis)."""
    a = np.deg2rad(orientation_deg + 90)                     # direction ACROSS the bars
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    u = (x + 0.5) * np.cos(a) + (y + 0.5) * np.sin(a)
    idx = np.floor((u - u.min()) / width_px).astype(np.int64)
    return idx.astype(np.int16), int(idx.max()) + 1


def seed_for(width_px, orientation_deg, letter, mins):
    return int(f"5{width_px:02d}{orientation_deg:03d}{ord(letter) - ord('A') + 1}{mins:03d}")


def make(width_px, orientation_deg, letter, mins, out_dir):
    frames = mins * 60 * FPS
    name = f"{letter}_bars_{width_px}px_15Hz_{mins}mins_{orientation_deg:03d}deg.h5"
    out = Path(out_dir) / name
    if out.exists():
        raise SystemExit(f"{out} already exists - not overwriting")
    idx, n_bars = bar_index(width_px, orientation_deg)
    rng = np.random.default_rng(seed_for(width_px, orientation_deg, letter, mins))
    with h5py.File(out, "w") as f:
        d = f.create_dataset("Noise", shape=(frames, HEIGHT, WIDTH), dtype="uint8", chunks=CHUNKS,
                             compression=hdf5plugin.Blosc(cname="blosclz", clevel=9, shuffle=hdf5plugin.Blosc.NOSHUFFLE))
        bv = f.create_dataset("Bar_Values", shape=(frames, n_bars), dtype="uint8", compression="gzip")
        for start in range(0, frames, CHUNKS[0]):
            n = min(CHUNKS[0], frames - start)
            vals = rng.integers(0, 2, size=(n, n_bars), dtype=np.uint8)
            bv[start:start + n] = vals
            d[start:start + n] = vals[:, idx] * np.uint8(255)
        f.create_dataset("Bar_Index", data=idx)
        f.create_dataset("Frame_Rate", data=FPS, dtype="uint8")
        f.create_dataset("Checkerboard_Size", data=width_px, dtype="uint64")
        f.create_dataset("Shuffle", data=False, dtype="bool")
        f.create_dataset("Bar_Orientation_deg", data=orientation_deg, dtype="uint16")
        f.create_dataset("Bar_Width_px", data=width_px, dtype="uint16")
    print(f"written {out} ({n_bars} bars, seed {seed_for(width_px, orientation_deg, letter, mins)})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--orientations", type=int, nargs="+", default=[0, 45, 90, 135])
    ap.add_argument("--letters", nargs="+", default=["A"])
    ap.add_argument("--mins", type=int, default=20)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    a = ap.parse_args()
    for letter in a.letters:
        for w in a.widths:
            for o in a.orientations:
                make(w, o, letter, a.mins, a.out)
