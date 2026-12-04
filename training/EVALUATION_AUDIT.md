# Evaluation audit

The existing checkpoint and metrics are preserved. The saved classification report covers 958 samples, with 72.34% accuracy, fake recall 83.96%, real recall 60.67%, and macro F1 71.95%. The legacy metrics JSON reports real-class precision, recall and F1; the current training script explicitly labels fake-class metrics. Do not compare these fields directly. The training pipeline evaluates frames, not complete videos. The exact provenance of the legacy run must be verified before claiming video-level performance.

## Before retraining

- Use the official FF++ split or group both source and target IDs; the current first-ID grouping is insufficient to establish source-disjoint evaluation.
- Include manipulation method in extracted frame filenames to prevent collisions between methods.
- Prepare a fresh output directory for each dataset version and verify no overlapping source IDs.
- Evaluate per-video aggregation and independent datasets, and report both class recalls, macro F1 and ROC-AUC.
- Fit calibration and thresholds on validation data only. Keep test data untouched.
- Validate audio/video fusion on paired data; current fixed weights and consistency scores are not calibrated probabilities.

## Deployment

Same-origin frontend needs no CORS allowlist. For a separate frontend set ALLOWED_ORIGINS to comma-separated exact origins. FFmpeg extraction has a 60-second timeout. Remaining gates include decoded-media limits, concurrency limits, WebSocket origin validation and rate limiting. Do not expose publicly until these are addressed.
