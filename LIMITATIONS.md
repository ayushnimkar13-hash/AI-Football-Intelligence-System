# Known limitations and future work

This is a functional research prototype, not a validated commercial sports analytics product.

| Area | Current limitation | Next validation / improvement |
| --- | --- | --- |
| Detection | Missed balls, multiple candidates and misclassified roles | Annotate representative clips; measure precision, recall and mAP per class |
| Tracking | Cross-team switches and fragmentation; segmentation does not recover physical identities | Review candidate splits, evaluate IDF1/HOTA, improve appearance association |
| Jersey assignment | Specific white/green colour thresholds; lighting and grass can bias votes | Generalise calibration and measure labelled team assignment accuracy |
| Goalkeepers | Zero goalkeeper candidates in the upgraded test despite detector evidence | Preserve role information and verify matching; annotate goalkeeper tracks |
| Spatial calibration | Fixed manual homography and translation-only camera compensation | Independent landmark checkpoints, dynamic calibration, zoom/cut handling |
| Motion | Rejection reduces implausible measurements but may discard genuine motion or retain biased coordinates | Validate against independent positions/speeds; quantify coverage and error |
| Possession and passing | Proximity-based estimates, interpolation gaps and unknown ownership | Label events and ball visibility; limit interpolation and assess precision/recall |
| Tactical metrics | Visible classified players only; missing players bias centroids, shape and zones | Compare like-for-like coverage and validated player positions |
| Formation | Experimental eligibility gate; no estimates on the recorded run | Verify roles, attack direction, stable outfield lineup and formation ground truth |
| Generalisation | One primary clip; manually configured inputs, colours and calibration | Evaluate independent matches, varied footage and camera angles |
| Dashboard | Local report viewer and local pipeline controls; arbitrary upload processing incomplete | Match-aware workflow, error handling, security and deployment tests |
| Reproducibility | Model weights/data excluded; dependency snapshot may contain unrelated packages and hardcoded paths | Publish authorised assets if permitted; create portable configuration and a clean tested dependency set |

Unknown measurements are retained rather than forced into a class. Coverage-qualified IDs are not independently verified players. No claim of professional-grade accuracy, real-time throughput or production readiness is made.
