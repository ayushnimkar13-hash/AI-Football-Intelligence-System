# Installation and execution

## Prerequisites

- Git, Python and a local terminal; the recorded successful development environment was Windows with Python 3.14.
- Compatible dependencies from `requirements.txt` (an environment snapshot, not a minimal or cross-platform lockfile). A clean virtual environment is recommended. If wheels are unavailable, select a supported Python/package combination and retest.
- A compatible custom YOLO checkpoint (`best.pt`) trained for ball, goalkeeper, player and referee detection. Generic pretrained weights are not a substitute.
- Football footage you have permission to analyse and a corresponding calibration JSON. Neither checkpoint nor footage is included; no public download is promised.
- FFmpeg is optional for browser-compatible video conversion.

## Set up

Clone the repository using its GitHub **Code** URL, then open a terminal in the cloned directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest test_backend -v
```

Use the virtual environment interpreter in subsequent commands (or activate it). On the original development machine, the existing Python environment can be used instead.

## Configure inputs

Inspect `main.py` and locate its input-video and `.pt` model path literals. The runner expects exactly one identifiable input video under `Input_videos/` and one model path. Place your authorised input and checkpoint at those locations; adapt any machine-specific absolute paths to the cloned project root or project-relative paths. Check the other backend modules for remaining drive-qualified paths. The runner intentionally refuses unsupported external paths rather than guessing.

The original experiment used `Input_videos/vid_1.mp4` and a custom checkpoint in the training output tree. Keep the calibration schema in `pitch_calibration.json`; its point correspondences must match the footage. Do not assume the bundled calibration applies to a different camera or pitch. Current team extraction is specific to white/bright-green kits, and pitch dimensions are assumed to be 105 × 68 m.

## Run

```powershell
python run_match.py --prepare-only
python run_match.py
```

Preparation creates a separate workspace without inference. A normal run creates another workspace, executes the pipeline, and prints the run directory and status. Inspect `run_manifest.json` and `pipeline.log`. Exit code zero confirms execution, not analytical accuracy.

For another compatible clip with an independently prepared calibration file:

```powershell
python run_match.py --video "path/to/clip.mp4" --calibration "path/to/calibration.json" --confirm-kit
```

Only use `--confirm-kit` when the white/bright-green and pitch assumptions hold. This does not perform automatic calibration. New clips clear manual role and attack-direction mappings in the run configuration.

## Dashboard

Change directory to the completed run path printed by the runner and use the same Python environment:

```powershell
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8502
```

Open http://localhost:8502. Do not expose this local prototype or its processing controls to the public internet. Upload staging does not automatically analyse arbitrary videos. Avoid running `main.py` directly if you need to preserve original reports.

## Validation

```powershell
python -m unittest test_backend -v
python validate_match.py events predicted.csv truth.csv --tolerance 0.5
python validate_match.py calibration points.json
```

Event inputs require `event_type` and `start_time_s`; ground truth must be manually annotated. Calibration inputs require `pixel_points`, `world_points` and optionally independent `check_pixels`, `check_world`. Inspect CLI help for additional details. Synthetic tests do not establish detection or tracking accuracy.
