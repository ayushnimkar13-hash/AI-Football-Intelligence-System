# Experimental results

## Scope

Single 30-second test clip, 750 frames at 25 FPS. Baseline: corrected temporal white/green team classification. Comparison: completed isolated backend-upgrade run with fresh caches (22 December 2026, IST). Values are from exported internal reports and the execution log, not manual ground truth.

| Indicator | Baseline | Upgraded |
| --- | ---: | ---: |
| Unique track IDs | 44 | 54 |
| Team 1 IDs | 13 | 20 |
| Team 2 IDs | 12 | 19 |
| Unknown IDs | 19 | 15 |
| Classified ID share | 56.82% | 72.22% |
| Maximum simultaneous Team 1 / Team 2 counts | 9 / 9 | 11 / 11 |
| Maximum simultaneous total player tracks | 22 | 22 |
| Invalid player-count frames | 0 | 0 |
| Duplicate candidates | 0 | 0 |
| Position jump candidates | 544 | 485 |
| Frames with position jumps | 332 | 302 |
| Share of frames with position jumps | 44.27% | 40.27% |

Jump candidate count fell by 59 (10.85% relative reduction). Unknown ID count fell by four. Because segmentation changes the denominator and may split genuine identities incorrectly, classified ID share is not classification accuracy or frame-level coverage.

## New diagnostics

- Ten candidate splits across nine original IDs, including previously suspected IDs 1, 11, 12 and 18.
- 515 motion rejection records: 30 isolated spikes and 485 rejected motion edges.
- 27 coverage-qualified player IDs; qualification measures data availability, not accuracy.
- 40 outfield role candidates, 14 unknown roles and zero goalkeeper candidates.
- All 60 formation evaluations withheld because attack direction was not configured.
- Four pass candidates and one turnover candidate; these were not independently annotated.
- Valid centroid frames: 730/750 for Team 1 and 750/750 for Team 2.

## Estimated team geometry

| Metric | Team 1 | Team 2 |
| --- | ---: | ---: |
| Mean observed player count | 9.73 | 9.86 |
| Mean width (m) | 44.85 | 41.21 |
| Mean length (m) | 27.26 | 25.61 |
| Mean convex hull area (m²) | 808.40 | 671.26 |
| Mean compactness radius (m) | 16.33 | 14.88 |

These metrics are affected by visibility, classification and pitch mapping errors. They should not be interpreted as validated team performance.

## Test evidence

All seven `test_backend` tests passed on the original Windows machine: calibration, events, formation gate, motion, patch integration, single-noise rejection and switch detection. The isolated pipeline completed with return code 0. No inference benchmark, mAP, IDF1, HOTA or event accuracy is claimed.

## Source reports

Baseline `tracking_quality_summary.csv` and reported team distribution; upgraded `tracking_quality_summary.csv`, `team_classification_confidence.csv`, `track_segments.csv`, `motion_rejections.csv`, `role_candidates.csv`, `formation_candidates.csv`, `qualified_player_statistics.csv`, `pass_events.csv`, `turnover_events.csv`, `team_centroid_summary.csv`, `team_shape_summary.csv`, `pipeline.log` and `run_manifest.json`. Raw reports and footage are intentionally excluded from version control. These figures can be reproduced by the project owner using the original inputs, environment and configuration.
