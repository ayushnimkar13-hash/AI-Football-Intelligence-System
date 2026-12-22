# AI-Powered Football Intelligence & Tactical Analytics System

**Computer vision · Multi-object tracking · Spatial analytics · Interactive dashboards**

An end-to-end Python research prototype that transforms football footage into annotated video, player movement estimates, team tactical visualisations and downloadable analytical reports. Built to explore how computer vision can support football performance analysis without requiring manually entered tracking coordinates.

![Python](https://img.shields.io/badge/Python-3.14-blue) ![Computer%20Vision](https://img.shields.io/badge/Computer%20Vision-YOLO%20%7C%20OpenCV-green) ![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-red) ![Status](https://img.shields.io/badge/Status-Research%20prototype-orange)

## Highlights

- Custom-trained YOLO detector for players, goalkeepers, referees and the ball; ByteTrack-based multi-object tracking.
- Torso colour extraction, reference calibration and temporal team assignment; experimental segmentation of tracks with sustained opposing jersey evidence.
- Optical-flow camera translation compensation, manually calibrated pitch homography and tactical minimap.
- Estimated speed, accepted movement distance, sprint candidates, movement histories and player/team heatmaps.
- Possession intervals, pass and turnover candidates, passing combinations and networks.
- Team centroid, width, length, convex hull, compactness and 18-zone spatial analysis.
- Streamlit/Plotly dashboard with interactive filters, pitch visualisations, footage viewing and report downloads.
- Tracking-quality diagnostics, isolated analysis workspaces, calibration/event evaluation utilities and automated tests.

## Architecture

```mermaid
flowchart TD
    A[Football footage] --> B[YOLO detection]
    B --> C[ByteTrack tracking]
    C --> D[Camera compensation and pitch mapping]
    D --> E[Team colour calibration and assignment]
    E --> F[Track segmentation and role candidates]
    F --> G[Motion filtering and metric recalculation]
    G --> H[Possession and player analytics]
    G --> I[Team shape and spatial analytics]
    H --> J[Pass and turnover candidates]
    I --> K[Experimental formation eligibility]
    H --> L[Reports and annotated video]
    J --> L
    I --> L
    K --> L
    L --> M[Streamlit dashboard]
```

See [Architecture](ARCHITECTURE.md) for module responsibilities and data flow.

## Dashboard

| Workspace | Functionality |
| --- | --- |
| Match overview | Clip KPIs, possession, comparison and quality indicators |
| Player analytics | Tracking-ID selection, movement, speed, distance and heatmaps |
| Team tactics | Frame-level pitch views, centroids, shape and coverage |
| Passing analysis | Candidate events, networks and contributions |
| Zone analysis | Occupancy, possession and passing across pitch zones |
| Match footage | Original/processed footage viewing and upload staging |
| Data quality | Team votes, suspicious jumps and duplicate candidates |
| Reports | Report previews and downloads |
| Backend integration | Local pipeline controls and diagnostic outputs |

See [demo guide](demo/README.md) for adding screenshots and a demonstration video.

## Experimental results

One 30-second clip (750 frames, 25 FPS), comparing the earlier temporal team classifier with the upgraded pipeline:

| Internal quality indicator | Before | After |
| --- | ---: | ---: |
| Position jump candidates | 544 | 485 |
| Frames with jump candidates | 44.27% | 40.27% |
| Unknown team IDs | 19 | 15 |
| Classified track segments / all IDs | 25/44 | 39/54 |
| Invalid player-count frames | 0 | 0 |
| Detected candidate track splits | Not implemented | 10 |

The upgraded run produced four pass candidates, one turnover candidate and 27 coverage-qualified tracking IDs. All seven backend unit tests passed on the development machine. These are internal diagnostics on one clip, **not ground-truth accuracy metrics**. The goalkeeper role module returned zero goalkeeper candidates; formation estimates were withheld. See [Results](RESULTS.md) and [Limitations](LIMITATIONS.md).

## Technology stack

Python, Ultralytics YOLO, Supervision/ByteTrack, OpenCV, NumPy, Pandas, scikit-learn, Matplotlib, Streamlit and Plotly.

## Getting started

Read [Installation](INSTALLATION.md) before running the pipeline. The public source repository intentionally excludes trained weights, footage and generated reports. A compatible custom checkpoint, authorised footage and suitable pitch calibration are required; this is not a plug-and-play arbitrary-video service.

```powershell
python -m pip install -r requirements.txt
python -m unittest test_backend -v
python run_match.py --prepare-only
python run_match.py
```

Run the dashboard from the completed `match_runs/<run-id>/` directory:

```powershell
python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8502
```

The runner creates fresh caches and a separate output workspace. Direct execution of `main.py` may overwrite existing reports.

## Repository guide

- [Architecture](ARCHITECTURE.md) — modules and processing pipeline
- [Installation](INSTALLATION.md) — prerequisites, configuration and execution
- [Results](RESULTS.md) — single-clip experimental findings
- [Limitations](LIMITATIONS.md) — known failure modes and validation requirements
- [Changelog](CHANGELOG.md) — development milestones
- [Credits](CREDITS.md) — attribution and distribution notes

## Results

<img width="1917" height="1078" alt="Screenshot 2026-12-19 205728" src="https://github.com/user-attachments/assets/cf8fa919-3216-40f1-9a1b-3686fb08c4e9" />
<img width="1150" height="860" alt="team_2_compact_shape" src="https://github.com/user-attachments/assets/e9c23f98-3dec-405f-8f7a-6815675a1071" />
<img width="420" height="272" alt="combined_average_positions" src="https://github.com/user-attachments/assets/9e4fc9c6-183f-4159-9fea-ce9b3dc849c0" />
<img width="420" height="272" alt="team_1_heatmap" src="https://github.com/user-attachments/assets/90224491-6fa9-4022-823c-9126dd3e93d2" />







## Project status

Version 1.0 portfolio milestone — functional engineering research prototype. General jersey classification, robust ball tracking, automatic calibration, reliable goalkeeper association, verified formation estimation and independent accuracy benchmarking remain future work. Not intended for professional coaching decisions without further validation.

## Author

Ayush Nimkar — Robotics & Automation Engineering | Computer Vision & AI/ML
