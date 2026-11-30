"""
Compare raw / provided post-processing (target) / enhanced motion.
Saves metrics (CSV) and comparison plots to data/analysis/.
Run after p1_2_post_processing.py
"""
import os, sys
from glob import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = os.path.join(ROOT, "data", "analysis")
os.makedirs(OUT_DIR, exist_ok=True)
FPS = 30

BONES = {"L upper arm": (11, 13), "R upper arm": (12, 14),
         "L forearm": (13, 15), "R forearm": (14, 16),
         "L thigh": (23, 25), "R thigh": (24, 26),
         "L shin": (25, 27), "R shin": (26, 28)}
FEET = [27, 28, 31, 32]
WRISTS = [15, 16]


def metrics(seq):
    vel = np.linalg.norm(np.diff(seq, axis=0), axis=2)        # (T-1,33) m/frame
    acc = np.linalg.norm(np.diff(seq, 2, axis=0), axis=2)     # (T-2,33)
    bone_std = np.mean([np.linalg.norm(seq[:, a] - seq[:, b], axis=1).std() for a, b in BONES.values()])
    # L/R foot jumps: foot moving > 30 cm in one frame (= 9 m/s, impossible here)
    jumps = int((vel[:, [31, 32]] > 0.30).any(axis=1).sum())
    hip_y = seq[:, [23, 24], 1].mean(1)
    return {
        "Foot path length (m)": vel[:, [31, 32]].sum(0).mean(),
        "Foot jumps >30cm/frame": jumps,
        "Wrist mean accel (cm/f^2)": acc[:, WRISTS].mean() * 100,
        "All joints mean accel (cm/f^2)": acc.mean() * 100,
        "Bone length std (cm)": bone_std * 100,
        "Hip height frame jump max (cm)": np.abs(np.diff(hip_y)).max() * 100,
        "Torso turn max per frame (deg)": np.abs(((np.diff(torso_yaw(seq)) + 180) % 360) - 180).max(),
    }


def torso_yaw(seq):
    v = (seq[:, 12] - seq[:, 11]) + (seq[:, 24] - seq[:, 23])
    return np.degrees(np.arctan2(v[:, 2], v[:, 0]))


def main():
    for p in glob(os.path.join(PROC_DIR, "*_enhanced.npy")):
        base = os.path.basename(p).replace("_enhanced.npy", "")
        seqs = {name: np.load(os.path.join(PROC_DIR, f"{base}_{name}.npy"))
                for name in ["raw", "target", "enhanced"]}

        table = pd.DataFrame({k: metrics(v) for k, v in seqs.items()}).round(2)
        table.to_csv(os.path.join(OUT_DIR, f"{base}_metrics.csv"))
        print(table.to_string())

        fps = FPS
        try:
            import cv2
            cap = cv2.VideoCapture(os.path.join(ROOT, "data", "raw_videos", f"{base}.mp4"))
            fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        except Exception:
            pass
        t = np.arange(len(seqs["raw"])) / fps
        fig, ax = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
        colors = {"target": "tab:gray", "enhanced": "tab:red"}

        for j, ls in [(31, "-"), (32, "--")]:
            ax[0].plot(t, seqs["target"][:, j, 0] * 100, ls, color="tab:gray", lw=1,
                       label=f"{'L' if j == 31 else 'R'} foot x (provided)")
            ax[0].plot(t, seqs["enhanced"][:, j, 0] * 100, ls, color="tab:red", lw=1.5,
                       label=f"{'L' if j == 31 else 'R'} foot x (enhanced)")
        ax[0].set_title("Foot x position (L/R swap + jitter)"); ax[0].set_ylabel("cm"); ax[0].legend(ncol=2, fontsize=8)

        for name in ["target", "enhanced"]:
            ax[1].plot(t, np.degrees(np.unwrap(np.radians(torso_yaw(seqs[name])))), color=colors[name], label=f"torso facing ({name})")
        ax[1].set_title("Torso facing direction (sudden jump = tracking error)")
        ax[1].set_ylabel("deg"); ax[1].legend(fontsize=8)

        for name in ["target", "enhanced"]:
            v = np.linalg.norm(np.diff(seqs[name][:, 16], axis=0), axis=1) * 100
            ax[2].plot(t[1:], v, color=colors[name], label=f"R wrist speed ({name})")
        ax[2].set_title("Wrist speed (spikes = jitter)"); ax[2].set_ylabel("cm/frame"); ax[2].legend(fontsize=8)

        for name in ["target", "enhanced"]:
            ax[3].plot(t, seqs[name][:, [23, 24], 1].mean(1) * 100, color=colors[name], label=f"hip height ({name})")
        ax[3].set_title("Hip height after ground correction"); ax[3].set_ylabel("cm"); ax[3].set_xlabel("time (s)")
        ax[3].legend(fontsize=8)

        plt.tight_layout()
        out = os.path.join(OUT_DIR, f"{base}_before_after.png")
        plt.savefig(out, dpi=110)
        print(f"Saved → {out}")


if __name__ == "__main__":
    main()
