# System architecture

The project uses a local batch-processing backend and a report-driven dashboard. The dashboard does not need to rerun inference when changing filters.

## Module responsibilities

| Path | Responsibility |
| --- | --- |
| `main.py` | Orchestrates detection, geometry, refinement, analytics and rendering |
| `trackers/` | YOLO inference, ByteTrack associations, ball selection/interpolation |
| `camera_movement_estimater/` | Optical-flow-based camera translation estimation |
| `view_transformer/`, `pitch_calibration.py`, `pitch_calibration.json` | Manually calibrated pitch coordinates |
| `team_assigner/` | Jersey crops, colour features, calibration and temporal votes |
| `backend_upgrade/` | Experimental track splits, role inference, motion filtering, formation gates and validation helpers |
| `speed_and_distance_estimator/` | Legacy movement estimation; upgraded refinement recalculates accepted motion metrics |
| `player_ball_assigner/` | Candidate owner assignment using image-space proximity |
| `player_analytics/` | Movement records, coverage, speed/distance summaries, heatmaps |
| `tactical_intelligence/` | Possession, passing, team centroids/shape and zones |
| `tactical_minimap/`, `graphics/` | Pitch projection and annotated-video overlays |
| `tracking_quality/` | Counts, duplicates, suspicious jumps and team consistency |
| `dashboard/` | Streamlit views, shared loading utilities and styling |
| `run_match.py` | Isolated workspace creation, fresh caches and subprocess execution |
| `validate_match.py`, `test_backend.py` | Evaluation utilities and synthetic regression tests |

## Processing and data contracts

The detector produces bounding boxes and classes. Tracking associates observations over frames. Player foot positions and ball centres support spatial mapping. Camera translation correction and a fixed homography estimate pitch coordinates. Temporal jersey votes classify track segments into team 1, team 2 or unknown. The current calibration assumes white and bright-green kits and a 105 × 68 m pitch.

The backend upgrade uses sustained opposing colour evidence to split suspect tracks, retains provenance via original IDs, associates sparse role evidence, rejects isolated spatial spikes and excludes implausible motion edges/gaps from accepted movement distance. It does not implement true identity recovery. Recalculated movement metrics feed subsequent possession and tactical algorithms. Formation candidates are gated on confirmed roles, configured attacking direction and eligible positions.

## Output layout

```text
match_runs/<run-id>/
  pipeline.log
  run_manifest.json
  analytics_output/
    csv_reports/
    tactical_reports/
      zone_analysis/
    tracking_quality/
  Output_videos/
  stubs/
  dashboard/
```

Representative CSVs: `player_movement_history.csv`, `qualified_player_statistics.csv`, `possession_events.csv`, `pass_events.csv`, `turnover_events.csv`, `team_centroid_history.csv`, `team_shape_history.csv`, `player_zone_occupancy.csv`, `tracking_quality_summary.csv`, `track_segments.csv`, `role_candidates.csv`, `motion_rejections.csv`, `formation_candidates.csv`.

The movement history includes tracking ID, frame, timestamp, team, estimated coordinates, speed, distance and ball ownership. IDs are track labels, not verified physical player identities. Unknown team assignments remain explicit. Tactical metrics describe visible classified observations, not necessarily full lineups.

## Workspace isolation

The runner copies source and configuration into a new run directory and may hard-link input footage and weights. Do not modify linked inputs. Original reports are not automatically replaced. Launch the run-specific dashboard to view its results. Report ingestion assumes files from the same run. See `BACKEND_UPDATE_README.md` for detailed implementation notes.
