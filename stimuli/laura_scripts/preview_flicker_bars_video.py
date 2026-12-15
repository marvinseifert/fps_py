import h5py, hdf5plugin, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
D = "/mnt/mea_nas/Laura/stimuli/stimuli_Dec_2026/"
FILES = [f"A_bars_{w}px_15Hz_20mins_{o:03d}deg.h5" for w in (2, 4) for o in (0, 45, 90, 135)]
N = 45                                   # 3 s at 15 Hz per file
Y0, X0, S = 350, 450, 100                # zoom patch: 100 x 100 px = 200 um
out = "/home/laura/Box/SUSSEX/Experiments/Zebrafish/Figures/rf_analysis/SNMF/flicker_bars_preview.mp4"
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6), facecolor="black", gridspec_kw=dict(width_ratios=[1.25, 1]))
for a in ax: a.set_axis_off()
im0 = ax[0].imshow(np.zeros((800, 1000)), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
rect = plt.Rectangle((X0, Y0), S, S, fill=False, ec="#2e9e6a", lw=1.5); ax[0].add_patch(rect)
im1 = ax[1].imshow(np.zeros((S, S)), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
ax[1].plot([5, 5 + 25], [S - 6, S - 6], color="#2e9e6a", lw=3); ax[1].text(5 + 12.5, S - 9, "50 um", color="#2e9e6a", ha="center", fontsize=9)
title = fig.suptitle("", color="white", fontsize=10)
ax[0].set_title("whole stimulus (1000 x 800 px = 2000 x 1600 um)", color="white", fontsize=9)
ax[1].set_title("zoom: green square (200 x 200 um), real pixels", color="white", fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.92))
w = FFMpegWriter(fps=15, codec="libx264", extra_args=["-crf", "12", "-pix_fmt", "yuv420p"])
with w.saving(fig, out, dpi=120):
    for fn in FILES:
        with h5py.File(D + fn, "r") as f:
            fr = f["Noise"][:N]; wpx = int(f["Bar_Width_px"][()]); o = int(f["Bar_Orientation_deg"][()]); nb = f["Bar_Values"].shape[1]
        for k in range(N):
            im0.set_data(fr[k]); im1.set_data(fr[k, Y0:Y0 + S, X0:X0 + S])
            title.set_text(f"{fn}\nbars {wpx} px = {2 * wpx} um wide, long axis {o} deg (screen), {nb} bars, new random values every frame (15 Hz)")
            w.grab_frame()
print("saved", out)
