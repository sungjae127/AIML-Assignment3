# AI & ML Assignment 3 – 3D Motion Data Post-Processing

Taekwondo poomsae video (YouTube Shorts, 27.4 s, 60 fps) → BlazePose 3D keypoints → post-processing → Unity visualization.
The report (PPT) explains the problems, methods and results.

## Files
| File | Description |
|---|---|
| `p1_create_raw_keypoints.py` | Extracts BlazePose 3D keypoints from the YouTube video (provided code, URL changed) |
| `p1_2_post_processing.py` | **Modified post-processing** – provided height adjustment + added steps below |
| `p1_3_compare.py` | Compares raw / provided / enhanced data (metrics + plots) – added |

These files belong in the `scripts/` folder of the course project (`final_project/scripts/`).

## Post-processing (`enhance_motion()` in `p1_2_post_processing.py`)
1. **Left/right swap fix** – undo frames where BlazePose exchanged left/right joints
   (face/arms/legs compared with the previous 5 frames; hips checked against the knees).
2. **Outlier removal** – Hampel filter (7 frames, 3 × MAD).
3. **Smoothing** – Savitzky-Golay filter (9 frames = 0.15 s at 60 fps).
4. **Bone length normalization** – keep bone directions, fix lengths to the median.
5. **Height adjustment** – the provided method, applied last.

Outputs: `_raw.npy`, `_target.npy/.csv` (provided method only), `_enhanced.npy/.csv` (all steps).
The Unity CSV keeps every 2nd frame of a 60 fps video, because the Unity player advances one frame every 1/30 s.

## How to run (from `final_project/`)
```bash
conda activate ai_ml_final
python scripts/p1_create_raw_keypoints.py
python scripts/p1_2_post_processing.py   # opens Viser: provided (left) vs enhanced (right)
python scripts/p1_3_compare.py           # metrics + plots in data/analysis/
```

## Results
| Metric | Raw | Provided | Enhanced |
|---|---|---|---|
| Lowest foot height (ground = 0) | -89 ~ -29 cm | 0 cm | 0 cm |
| Foot jumps > 30 cm/frame | 34 | 34 | 0 |
| Max hip-height change per frame | – | 56.9 cm | 4.2 cm |
| Mean joint acceleration (cm/frame²) | 3.23 | 3.54 | 0.95 |
| Bone length std | 3.33 cm | 3.33 cm | 0.03 cm |
