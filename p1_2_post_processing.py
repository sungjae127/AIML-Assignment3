import os
import numpy as np
import pandas as pd
from glob import glob
from scipy.signal import savgol_filter
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
UNITY_FPS = 30   # [Added] Unity player plays one data frame per 1/30 s
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq


# =====================================================================
# [Added] Enhanced post-processing
#   raw -> (1) L/R swap fix -> (2) outlier removal -> (3) smoothing
#       -> (4) bone length normalization -> (5) height correction (provided method)
# =====================================================================

# BlazePose left/right landmark pairs, grouped by body part.
# Each group is checked independently (e.g. only legs may flip).
LR_GROUPS = {
    "face": [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10)],
    "arms": [(11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)],
    "legs": [(25, 26), (27, 28), (29, 30), (31, 32)],
}
# Hips are NOT checked over time: they are only 20 cm apart, so a fast real body
# turn (e.g. a high side kick) looks like a swap. Instead they are matched to the
# (already corrected) knees: left hip must connect to the left knee.
HIP_PAIR = (23, 24)
KNEE_PAIR = (25, 26)
MIRROR = {HIP_PAIR[0]: HIP_PAIR[1], HIP_PAIR[1]: HIP_PAIR[0]}
for _pairs in LR_GROUPS.values():
    for _l, _r in _pairs:
        MIRROR[_l], MIRROR[_r] = _r, _l

# (parent, child) in parent-first order: torso -> limbs -> hands/feet
BONE_TREE = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]



def fix_left_right_swap(seq, ref_window=5, ratio=0.7):
    """
    (1) BlazePose confuses front/back views (e.g. swing follow-through),
    so left/right joints are exchanged in some frames.
    Reference = median of the last `ref_window` corrected frames
    (robust to in-between frames during a flip).
    If swapping a group matches the reference clearly better, swap it back.
    """
    out = seq.copy()
    n_swaps = 0
    for t in range(1, len(out)):
        ref = np.median(out[max(0, t - ref_window):t], axis=0)
        for pairs in LR_GROUPS.values():
            L = [a for a, _ in pairs]
            R = [b for _, b in pairs]
            cur_L, cur_R = out[t, L].copy(), out[t, R].copy()
            keep_cost = (np.linalg.norm(cur_L - ref[L], axis=1).sum()
                         + np.linalg.norm(cur_R - ref[R], axis=1).sum())
            swap_cost = (np.linalg.norm(cur_R - ref[L], axis=1).sum()
                         + np.linalg.norm(cur_L - ref[R], axis=1).sum())
            if swap_cost < keep_cost * ratio:
                out[t, L], out[t, R] = cur_R, cur_L
                n_swaps += 1

    # hips: anatomical check against the knees (not over time)
    hl, hr = HIP_PAIR
    kl, kr = KNEE_PAIR
    for t in range(len(out)):
        keep_cost = np.linalg.norm(out[t, hl] - out[t, kl]) + np.linalg.norm(out[t, hr] - out[t, kr])
        swap_cost = np.linalg.norm(out[t, hr] - out[t, kl]) + np.linalg.norm(out[t, hl] - out[t, kr])
        if swap_cost < keep_cost * ratio:
            out[t, [hl, hr]] = out[t, [hr, hl]]
            n_swaps += 1
    return out, n_swaps


def remove_outliers(seq, window=7, n_sigma=3.0, min_dev=0.01):
    """
    (2) Hampel filter: a joint that deviates from the local median
    by more than n_sigma * MAD (and > min_dev meters) is replaced by the median.
    Removes single-frame spikes (e.g. wrists during the fast swing).
    """
    out = seq.copy()
    T = len(seq)
    h = window // 2
    n_fixed = 0
    for t in range(T):
        lo, hi = max(0, t - h), min(T, t + h + 1)
        med = np.median(seq[lo:hi], axis=0)                       # (33,3)
        mad = 1.4826 * np.median(np.abs(seq[lo:hi] - med), axis=0)
        dev = np.abs(seq[t] - med)
        bad = ((dev > n_sigma * mad) & (dev > min_dev)).any(axis=1)  # (33,)
        out[t, bad] = med[bad]
        n_fixed += int(bad.sum())
    return out, n_fixed


def smooth_sequence(seq, window=9, polyorder=3):
    """
    (3) Savitzky-Golay filter along time.
    Keeps peaks (swing speed) better than a moving average.
    window=9 frames = 0.3 s at 30 fps.
    """
    return savgol_filter(seq, window_length=window, polyorder=polyorder, axis=0)


def normalize_bone_lengths(seq):
    """
    (4) Keep each bone direction but force a constant length
    (median over time, averaged with the mirrored bone for L/R symmetry).
    """
    out = seq.copy()
    for p, c in BONE_TREE:
        len_self = np.median(np.linalg.norm(seq[:, c] - seq[:, p], axis=1))
        len_mirror = np.median(np.linalg.norm(seq[:, MIRROR[c]] - seq[:, MIRROR[p]], axis=1))
        target_len = (len_self + len_mirror) / 2

        direction = seq[:, c] - seq[:, p]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True) + 1e-8
        out[:, c] = out[:, p] + direction * target_len
    return out



def enhance_motion(raw_seq, verbose=True):
    """Full enhanced pipeline. Returns (T,33,3)."""
    seq, n_swaps = fix_left_right_swap(raw_seq)
    seq, n_outliers = remove_outliers(seq)
    seq = smooth_sequence(seq)
    seq = normalize_bone_lengths(seq)
    seq = create_height_corrected_target(seq)   # provided method, applied last
    if verbose:
        print(f"  L/R swaps fixed: {n_swaps} (group-frames)")
        print(f"  Outlier joints replaced: {n_outliers}")
    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def get_video_fps(base):
    """[Added] fps of the source video (default 30 if not found)."""
    try:
        import cv2
        cap = cv2.VideoCapture(os.path.join(RAW_VIDEO_DIR, f"{base}.mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps > 0 else 30.0
    except Exception:
        return 30.0


def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")
        # [Added] 60 fps video -> keep every 2nd frame in the Unity CSV (real-time speed)
        video_fps = get_video_fps(base)
        unity_step = max(1, round(video_fps / UNITY_FPS))
        print(f"{base}: video {video_fps:.2f} fps -> Unity CSV uses every {unity_step} frame(s)")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq[::unity_step], OUTPUT_PATH)

        # ---------------------------------------
        # 3) [Added] Enhanced post-processing
        # ---------------------------------------
        enhanced_seq = enhance_motion(raw_seq)
        enhanced_out_path = os.path.join(OUT_DIR, f"{base}_enhanced.npy")
        np.save(enhanced_out_path, enhanced_seq)
        print(f"Saved enhanced → {enhanced_out_path}")
        export_unity_csv(enhanced_seq[::unity_step], os.path.join(OUT_DIR, f"{base}_enhanced.csv"))

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # left: provided post-processing (target) / right: enhanced
    if VISUALIZE:
        vis = PoseViser(fps=video_fps)   # same speed as the source video
        vis.play_two_sequences(target_seq, enhanced_seq)


VISUALIZE = True

if __name__ == "__main__":
    main()
