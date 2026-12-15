# AI-Powered Football Performance & Tactical Intelligence Platform

An end-to-end Computer Vision and Football Analytics system built with Python, OpenCV, Ultralytics YOLO, ByteTrack, Kalman Filtering, Scikit-learn, and a zero-dependency interactive Coach Dashboard.

---

## Core Capabilities

### 1. Detection, Tracking & Camera Motion Compensation (CMC 2.0)
- **Multi-Model YOLO Inference (CUDA FP16)**: Dedicated models for player/goalkeeper/referee detection, small-ball detection, and pitch keypoint estimation.
- **Camera Motion Compensation 2.0 (`src/camera_motion.py`)**: Dynamic-object-masked Lucas-Kanade sparse optical flow + RANSAC 2D affine transformation + broadcast scene-cut detection + consecutive pitch-homography derivation.
- **Homography Hardening & Scene Classification (`src/geometry_hardening.py`)**: Spatial-spread and convex-hull validation (`HIGH`, `MEDIUM`, `LOW`, `INVALID`), Jacobian checks, one-sided touchline extrapolation drift guard, and scene classification (`WIDE_PITCH`, `ZOOMED_PITCH`, `CLOSE_UP`, `SCENE_CUT`, `INSUFFICIENT_PITCH`).
- **Dual-Zone Re-ID Stitching & Role Hysteresis (`src/analytics.py`)**: ByteTrack tracking paired with pitch-space Kalman filtering, torso + shorts CIE Lab color matching for up to 2.0s occlusion stitching, temporal role hysteresis (`player` / `goalkeeper` / `referee` / `unknown`), and statistical outlier protection against non-team-kit entities.

### 2. Physical & Spatial Player Analytics
- **Grass-Masked Team Classification**: HSV turf masking + Lab K-Means clustering to classify Team A / Team B while keeping goalkeepers, referees, and ambiguous entities isolated.
- **Calibrated Metric Movement**: Pitch-projected distance (m), rolling-window average/maximum speed (km/h) with broadcast camera-cut gating, fixed spatial thirds, team-relative attacking/defensive thirds (`AttackDirectionEstimator`), and spatial heatmaps.

### 3. Tactical Intelligence Engine (`src/tactical_engine.py`)
- **Ball-Player Association & Possession (`src/possession.py`)**: Temporal state model (`CONTROLLED`, `CONTESTED`, `LOOSE`, `UNKNOWN`) with hysteresis and explicit tracking of unknown possession time.
- **Pass Detection & Networks (`src/pass_detection.py`)**: Explainable transition rules (`COMPLETED_PASS`, `INTERCEPTED_PASS`, `INCOMPLETE_PASS`, `POTENTIAL_PASS`, `UNKNOWN`) and confidence-filtered passing graphs.
- **Team Shape & Formation (`src/team_shape.py`, `src/formation.py`)**: Outfield team centroid, width, length, convex-hull area, compactness, and cautious line-based formation estimation (defaults to `UNKNOWN` when evidence is insufficient).
- **Tactical States & Player Roles (`src/tactical_states.py`, `src/player_roles.py`)**: Rule-based temporal tactical state machine and duration/orientation-guarded player role profiling.
  > *Note: Possession, pass detection, formations, tactical states, and player role profiling are verified on deterministic unit suites and short highlight clips, and remain experimental pending full-match ground-truth validation.*

### 4. Interactive Coach Analytics Dashboard & Match Reports (`src/dashboard.py`, `src/dashboard_template.html`)
- Synchronized match video player + interactive 2D tactical pitch canvas.
- Toggleable **Team Shape Hulls**, **Selected Player Trajectory**, cumulative **Spatial Heatmap** overlay (`Heatmap` button), and one-click **Download Report (.md)** (`/api/report`) backed by automated Coach Match Report generation (`src/tactical_engine.py` -> `outputs/milestone3/*_match_report.md`).
- Four analytical tabs: **Match Overview**, **Player Performance**, **Tactical Shape & States**, and **Possession & Passing**.
- Gaussian-smoothed `COLORMAP_INFERNO` Mini-Pitch heatmaps with proportional ROI alpha blending and gold ball-controller rings on both video and 2D pitch windows (`src/visualizer.py`).

---

## Project Structure

```text
src/
  detectmain.py             # Main pipeline (Option B full-accuracy + normal-speed replay)
  analytics.py              # Spatial projection, Kalman tracking, Re-ID, teams, heatmaps
  camera_motion.py          # CMC 2.0 (masked optical flow + RANSAC affine + cut detection)
  geometry_hardening.py     # Homography tiering, extrapolation guards, scene classifier
  tactical_engine.py        # Orchestrator for Milestone 3 tactical modules
  possession.py             # Ball-player association & temporal possession estimation
  pass_detection.py         # Pass event classification & network builder
  team_shape.py             # Outfield centroid, spread, convex hull, compactness
  formation.py              # Line clustering formation estimator
  tactical_states.py        # Temporal attacking/defending/transition state machine
  player_roles.py           # Orientation- and duration-guarded player role profiler
  visualizer.py             # Main video & 2D tactical mini-pitch renderer
  dashboard.py              # Zero-dependency local HTTP Coach Dashboard server
  dashboard_template.html   # Interactive HTML5/Canvas Coach Dashboard UI
tests/
  test_camera_motion.py         # 9 tests
  test_milestone2_analytics.py  # 2 tests
  test_milestone2_validation.py # 13 tests
  test_milestone3_phase1.py     # 8 tests
  test_milestone3_tactical.py   # 8 tests
```

---

## Measured Benchmarks (NVIDIA RTX 3050 4GB Laptop GPU, CUDA FP16)

| Clip | Resolution & Source FPS | Latest Measured Speed (Option B) | Ball Detection Coverage | Homography Valid Frames | Track Fragments Stitched |
|---|---|---|---|---|---|
| `videos/messi.mp4` | 3840x2160 @ 50 FPS (350 frames) | 4.59 FPS under full-suite load (~5.7–6.3 FPS isolated; 217.78 ms/frame) | 65.43% (229/350) | 99.7% | 4 |
| `videos/NeymarFoul.mp4` | 1920x1080 @ 30 FPS (234 frames) | 5.09 FPS under full-suite load (~5.6–6.3 FPS isolated; 196.30 ms/frame) | 76.92% (180/234) | 100.0% | 13 |

*Note: AI inference runs offline at ~4.6–6.3 FPS (isolated 1080p frame rendering measured at 7.06 ms/frame) and exports full-resolution annotated match and mini-pitch videos at their exact original source frame rates (50 FPS and 30 FPS) for smooth 1x replay.*

---

## Quick Start

### 1. Run Full-Accuracy Analysis + Normal-Speed Export
```powershell
.\venv\Scripts\python.exe src\detectmain.py --video videos/messi.mp4 --no-display --no-play
.\venv\Scripts\python.exe src\detectmain.py --video videos/NeymarFoul.mp4 --no-display --no-play
```
Outputs are written to `outputs/` (`*_analytics.mp4`, `*_minipitch.mp4`, `*_telemetry.json`, `*_player_stats.csv`).

### 2. Launch the Interactive Coach Dashboard
```powershell
.\venv\Scripts\python.exe src\dashboard.py --telemetry outputs/messi_telemetry.json
```
Then open `http://127.0.0.1:8501/` in your browser.

### 3. Run All 40 Automated Tests (5 Suites)
```powershell
.\venv\Scripts\python.exe tests\test_camera_motion.py
.\venv\Scripts\python.exe tests\test_milestone2_analytics.py
.\venv\Scripts\python.exe tests\test_milestone2_validation.py
.\venv\Scripts\python.exe tests\test_milestone3_phase1.py
.\venv\Scripts\python.exe tests\test_milestone3_tactical.py
```
