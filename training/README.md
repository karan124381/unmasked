# Unmaskd Model Training

Reproducible training pipeline for the Unmaskd video detector.

## Dataset

Primary dataset: **FaceForensics++ (FF++)**, c23 compression. Official access:
<https://github.com/ondyari/FaceForensics>. The media is not in that repository and
must not be scraped or redistributed.

Expected layout:

```text
FF_Dataset/
├── original_sequences/youtube/c23/videos/
├── manipulated_sequences/Deepfakes/c23/videos/
├── manipulated_sequences/Face2Face/c23/videos/
├── manipulated_sequences/FaceSwap/c23/videos/
└── manipulated_sequences/NeuralTextures/c23/videos/
```

## 1. Prepare aligned frames

```bash
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o yunet.onnx

python training/prepare_ffpp.py \
  --dataset-root /path/to/FF_Dataset \
  --output-dir training/data \
  --face-model yunet.onnx \
  --frames-per-video 8
```

The script:

- groups videos by **connected components of source IDs** so both endpoints of a
  `target_source` pair and all manipulations stay in one split;
- refuses to write into an existing output directory (avoids stale-split contamination);
- detects the largest face per sampled frame with YuNet, aligns it to 224×224 using
  five landmarks, and discards frames without a detectable face;
- writes `manifest.csv` (split, label, video, source_ids, frame) and
  `preprocessing.json` (type, seed, model hash).

## 2. Train

```bash
pip install -r training/requirements.txt
python training/train_video.py --data-dir training/data --epochs 15 --patience 3
```

Training uses mixed precision, `ReduceLROnPlateau`, early stopping on macro F1, and a
fixed seed. The manifest is re-validated for source leakage before the first batch.

## 3. Evaluate

The script writes:

- `metrics.json` — history, frame-level test metrics, video-level metrics, class map;
- `classification_report.txt` — per-class precision/recall/F1;
- `confusion_matrix.png`;
- `unmaskd_video_best.pt` — best checkpoint by validation macro F1.

Reported metrics are for the **fake** class (`*_fake`) plus macro F1. Video-level
metrics aggregate frame probabilities per source video.

## Colab

`Unmaskd_Aligned_Colab.ipynb` runs the full flow on a GPU runtime and exports
artifacts to Google Drive. It requires GPU selection and FF++ access, and it does not
deploy a checkpoint.

## Important

This is a research baseline, not a production detector. A frame classifier can learn
compression and dataset-specific artifacts. Validate on an unseen dataset (Celeb-DF,
DFDC) before making performance claims, and never report metrics that were not
actually measured.