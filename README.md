# CTR-GCN AVA Action Recognition Pipeline


#**The S3 link used for the AVA-Kinetics dataset is**:

**HTTPS URL**:
https://s3.amazonaws.com/kinetics/700_2020/annotations/ava_kinetics_v1_0.tar.gz

**AWS S3 URI**:
s3://kinetics/700_2020/annotations/ava_kinetics_v1_0.tar.gz


Multi-label skeleton-based action recognition using **CTR-GCN** (Channel-wise Topology Refinement Graph Convolution) fine-tuned on the **AVA** and **AVA-Kinetics** datasets.

## Overview

This project implements a complete end-to-end pipeline from data download through model training, evaluation, and inference. It features a robust **Streaming Annotation Pipeline** that minimizes disk usage by downloading, extracting skeletons, and discarding video clips on-the-fly.

- **Phase 1**: Fine-tune Kinetics-400 pretrained CTR-GCN on AVA-Kinetics (multi-label, 50 epochs)
- **Phase 2**: Further fine-tune on AVA with ground-truth bounding boxes (multi-label, 30 epochs)

## Complete System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         MASTER ORCHESTRATOR                             │
│                                                                         │
│  Config → Mode Selector → Job Queue Builder → Pipeline Engine           │
│                                                                         │
│  ┌─────────────────────────────────────────────────────────────────┐   │
│  │                    PIPELINE ENGINE                              │   │
│  │                                                                 │   │
│  │  [Download Pool]     [Clip Buffer]      [Annotation Pool]       │   │
│  │  4 threads           Queue(max=8)       2 threads               │   │
│  │  I/O bound    ──►    backpressure  ──►  GPU bound               │   │
│  │                                                                 │   │
│  │  ┌──────────────────────────────────────────────────────────┐  │   │
│  │  │              DOWNLOAD MODE ROUTER                        │  │   │
│  │  │                                                          │  │   │
│  │  │  YOUTUBE_TRIMMED_ONLY │ S3_ONLY │ HYBRID │ HYBRID_SAFE  │  │   │
│  │  └──────────────────────────────────────────────────────────┘  │   │
│  └─────────────────────────────────────────────────────────────────┘   │
│                                                                         │
│  ClassLimiter → ReservePool → DeadVideoRegistry → ResumeManager         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Download Modes Explained

```
┌─────────────────────────────────────────────────────────────────────────┐
│  MODE               │ Sources Used      │ Non-Trimmable  │ Disk Impact  │
├─────────────────────┼───────────────────┼────────────────┼──────────────┤
│ youtube_trimmed     │ YouTube DASH only │ SKIP+REPLACE   │ ~15MB/clip   │
│ youtube_all         │ YouTube any fmt   │ Download+Trim  │ Up to 2GB    │
│ s3_only             │ Kinetics S3 only  │ N/A (pre-cut)  │ ~15MB/clip   │
│ hybrid              │ YT → Wayback → S3 │ Download+Trim  │ Variable     │
│ hybrid_safe         │ YT DASH → S3      │ SKIP+REPLACE   │ ~15MB/clip   │
└─────────────────────────────────────────────────────────────────────────┘
```

### Key Features

- **Streaming Annotation Architecture**: Thread-safe backpressure queues, fallback download modes, and strict class caps.
- OpenPose-18 skeleton graph (matching Kinetics-400 pretrained weights)
- COCO-17 → OpenPose-18 joint conversion for RTMPose compatibility
- Asymmetric Loss for multi-label class imbalance
- BF16 mixed precision for Ada Lovelace GPUs (no GradScaler)
- Gradual backbone unfreezing schedule with BN recalibration
- EMA model weights for stable evaluation
- IoU-based person tracking across frames
- Thread-safe SQLite state tracking (WAL mode)
- `torch.compile` for ~25% throughput gain

---

## Quick Start

### 1. Environment Setup

```bash
# Using conda + pip (requires NVIDIA GPU with SM 8.x+)
bash scripts/setup_env.sh
```

### 2. Download Pretrained Models

```bash
python scripts/download_pretrained.py
```

### 3. Smoke Test (< 15 minutes)

```bash
python main.py --mode test_run --test_mode --all_classes
```

### 4. Full Pipeline with Stream Annotation

```bash
# Safest: Stream download and annotate simultaneously (saves massive disk space)
python main.py --mode stream_annotate --class_ids 14 11 --download_mode hybrid_safe --max_per_class 2000

# Train (Phase 1 → Phase 2)
python main.py --mode train --phase both

# Evaluate
python main.py --mode evaluate

# Export to ONNX
python main.py --mode export
```

---

## Hardware Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | NVIDIA RTX 4500 Ada (or any SM 8.x+ GPU with BF16 support) |
| VRAM | 16+ GB recommended |
| Disk | 50GB+ (using `stream_annotate`), 15TB+ (legacy batch download) |
| Driver | >= 525.xx |
| CUDA | 12.1 |
| Python | 3.10+ |

---

## CLI Reference

All pipeline operations are accessed through `main.py`:

```bash
python main.py --mode <MODE> [OPTIONS]
```

### Execution Modes

| Mode | Description |
|------|-------------|
| `stream_annotate` | **[RECOMMENDED]** On-the-fly download & annotation. Prevents disk overflow. |
| `download` | Legacy batch download videos and annotations |
| `annotate` | Legacy batch extract skeletons from existing videos |
| `train` | Fine-tune model (phases 1, 2, or both) |
| `evaluate` | Evaluate best checkpoint on validation set |
| `full_pipeline` | Download → annotate → train → evaluate |
| `test_run` | Smoke test with synthetic data |
| `status` | Print per-class download/annotation counts |
| `export` | Export best checkpoint to ONNX + TorchScript |
| `infer` | Run model on a new video |

### Streaming Annotation Options

```bash
# Safest: YouTube trimmed only, replace non-trimmable
python main.py --mode stream_annotate --class_ids 14 11 --download_mode youtube_trimmed --max_per_class 2000

python main.py --mode stream_annotate --class_ids 10 11 12 14 49 64 70 71 72 --download_mode youtube_trimmed --max_per_class 2000

# S3 only (fastest, most reliable)
python main.py --mode stream_annotate --class_ids 14 11 --download_mode s3_only --max_per_class 2000

# Hybrid safe: YT trimmed → S3 fallback
python main.py --mode stream_annotate --class_ids 14 11 --download_mode hybrid_safe --max_per_class 2000 --download_workers 4 --annotate_workers 2

# Hybrid full: all sources, full download allowed
python main.py --mode stream_annotate --class_ids 14 11 --download_mode hybrid --max_per_class 2000 --quality 360

# No S3 (if AWS not configured)
python main.py --mode stream_annotate --class_ids 14 11 --download_mode hybrid_safe --skip_s3 --max_per_class 2000
```

### Class Selection

Filter which classes to process (applies to batch modes):

```bash
# By class names (partial match supported)
python main.py --mode download --classes eat drink walk

# By AVA class IDs
python main.py --mode download --class_ids 17 20 14

# All 80 target classes (default)
python main.py --mode download --all_classes
```

### Training Options

```bash
# Train specific phase
python main.py --mode train --phase 1    # Phase 1 only
python main.py --mode train --phase 2    # Phase 2 only
python main.py --mode train --phase both # Both phases (default)

# Resume from checkpoint
python main.py --mode train --resume_run_id 20240315_143200_phase1_ctrgcn_ava
```

### Inference Options

```bash
python main.py --mode infer     --input_video path/to/video.mp4     --checkpoint checkpoints/runs/phase2_best.pth     --classes eat drink walk     --output_json results.json     --use_tta     --threshold 0.3
```

---

## Target Classes (15 AVA Actions)

| Category | Actions | AVA IDs |
|----------|---------|---------|
| Movement | dance, run/jog, walk | 5, 11, 14 |
| Object | eat, drink, ride (bike/horse), smoke, use a computer | 17, 20, 41, 68, 80 |
| Interaction | hand shake, hug, kick, punch/slap, push | 49, 50, 52, 63, 74 |
| Pose | bend/bow, crouch/kneel | 1, 4 |

*(Note: Extended configuration uses 80 full classes mapping as managed in internal YAML).*

---

## Pipeline Details

### Complete Data Flow

```
                    CSV ANNOTATION FILE
                           │
                    build_download_queue()
                    ┌──────┴──────────┐
                    │                 │
               primary_jobs      reserve_jobs
               (2×2000=4000)     (2×6000=12000)
                    │                 │
                    └──────┬──────────┘
                           │
                     DB: insert all
                           │
              ┌────────────▼─────────────┐
              │      DOWNLOAD POOL       │
              │   4 threads (I/O bound)  │
              │                          │
              │  For each job:           │
              │  1. Class full? → SKIP   │
              │  2. Video dead? → REPLACE│
              │  3. Route to mode chain  │
              │                          │
              │  youtube_trimmed:        │
              │    DASH available?       │
              │    YES → download 10s ──►│
              │    NO  → REPLACE        │
              │                          │
              │  s3_only:                │
              │    S3 key exists?        │
              │    YES → download ──────►│
              │    NO  → REPLACE        │
              │                          │
              │  hybrid_safe:            │
              │    Try YT trimmed        │
              │    Fail → try S3         │
              │    Fail → REPLACE       │
              │                          │
              │  REPLACE = pull reserve  │
              │  pool, re-run worker     │
              └────────────┬─────────────┘
                           │ ~10-20MB clip
                    annotation_queue
                    (max 8, backpressure)
                           │
              ┌────────────▼─────────────┐
              │    ANNOTATION POOL       │
              │   2 threads (GPU bound)  │
              │                          │
              │  For each clip:          │
              │  1. Class full? → DELETE │
              │  2. Claim limiter slot   │
              │  3. Read 64 frames       │
              │  4. RTMDet detection     │
              │  5. RTMPose estimation   │
              │  6. IoU tracking         │
              │  7. COCO→OpenPose18      │
              │  8. Quality check ≥0.30  │
              │  9. Save .npz (atomic)   │
              │  10.DELETE clip ◄────────┤
              │  11.Fail → REPLACE      │
              └────────────┬─────────────┘
                           │
                    data/skeletons/
                    ava_kinetics/
                    ~4000 × 100KB
                    = ~400MB total
```

### 1. Data Download (Streaming)

**Streaming Architecture:**
- Concurrent multi-threaded downloading with robust fail-overs.
- Dynamic reserve assignment seamlessly handles non-trimmable and removed YouTube videos.
- SQLite Database Tracking uses WAL mode for robust, corruption-free thread sharing.

### 2. Annotation (Skeleton Extraction)

**Pose Estimation:**
- Detector: RTMDet-m (person detection), Pose Model: RTMPose-l (keypoint estimation).
- 4x faster than Faster-RCNN+HRNet with comparable accuracy.
- Skeleton Extraction discards raw video data post-estimation to enforce zero excessive disk impact.

**Quality Scoring:**
```
quality = 0.5 * mean_confidence + 0.5 * coverage_fraction
```

### 3. Training

**Data Format:**
- Shape: `(C=3, T=64, V=18, M=2)` - Channels, Frames, Joints, Persons
- Channels: [x, y, confidence]
- OpenPose-18 joint layout matching Kinetics-400 pretrained weights

**Augmentations (training set):**
1. Random temporal shift: ±8 frames, Horizontal flip
2. Speed perturbation, Gaussian noise
3. Random joint masking/Second-person dropout

**Loss Function:**
- Asymmetric Loss (Ben-Baruch 2021) handles severe positive/negative imbalance in multi-label setting.

### 4. Evaluation & Inference

- **Metrics**: mAP (mean Average Precision).
- **Test-Time Augmentation (TTA)**: 4-way augmentation averages predictions across variants for robustness.
- Output format offers detailed per-second action probabilities serialized into JSON maps.

---

## Project Structure

```
├── main.py                              # CLI entry point
├── requirements.txt                     # Pinned dependencies
│
├── configs/
│   ├── base_config.yaml
│   ├── stream_config.yaml               # NEW: streaming pipeline config
│   ├── download_modes.yaml              # NEW: per-mode settings
│   ├── class_config.yaml
│   └── phase configs...
│
├── scripts/
│   ├── stream_pipeline.py               # NEW: master orchestrator
│   ├── build_download_queue.py          # NEW: CSV parser + job builder
│   ├── clip_downloader.py               # NEW: legacy mode wrappers
│   ├── extract_and_discard.py           # NEW: skeleton extractor + GC
│   └── ...
│
├── downloaders/                         # NEW: Modular video providers
│   ├── __init__.py
│   ├── base_downloader.py               # Abstract base
│   ├── youtube_trimmed_downloader.py    # DASH-only trimmed
│   ├── youtube_full_downloader.py       # Any format + post-trim
│   ├── s3_downloader.py                 # Kinetics S3
│   ├── wayback_downloader.py            # Internet Archive
│   ├── trimmability_checker.py          # Pre-check DASH support
│   └── download_mode_router.py          # Mode-based routing chains
│
├── models/                              # Model architecture (unchanged)
├── annotation/                          # Batch-annotation utilities
├── data_pipeline/                       # PyTorch datasets
├── training/                            # Training engines
│
└── utils/
    ├── class_limiter.py                 # NEW: thread-safe class cap
    ├── reserve_pool.py                  # NEW: replacement job pool
    ├── db_manager.py                    # MODIFIED: extended schema
    ├── download_errors.py               # NEW: error classifier
    ├── pipeline_monitor.py              # NEW: progress + disk monitor
    ├── clip_validator.py                # NEW: size + duration checks
    └── ...
```

---

## Configuration

### Stream Config (`configs/stream_config.yaml`)

```yaml
pipeline:
  download_mode: "hybrid_safe"
  target_class_ids: [14, 11]
  max_per_class: 2000
  download_workers: 4
  annotate_workers: 2
  max_clip_size_mb: 80
```

---

## Non-Negotiable Constraints

1. **Multi-label Classification**: Both phases use multi-label (BCE/Asymmetric Loss, mAP metric)
2. **OpenPose-18 Layout**: Must match Kinetics-400 pretrained weights
3. **BF16 Precision**: Only supported on Ada Lovelace GPUs (no FP16/GradScaler)
4. **GT Bounding Boxes**: AVA uses ground-truth boxes for pose estimation
5. **EMA for Validation**: All validation uses Exponential Moving Average weights
6. **No Video Stashing**: Streaming annotations must aggressively clean working directories.

---

## Testing

```bash
# Run all tests
pytest tests/ -v --tb=short

# Run specific test modules
pytest tests/test_joint_converter.py -v
pytest tests/test_integration.py -v
```

---

## Troubleshooting

### Disk Filling Fast

If your disk is still filling up:
- Ensure you chose `stream_annotate` instead of `download`.
- Set `--download_mode youtube_trimmed` or `--download_mode s3_only`.

### Out of Memory (OOM)

If you encounter CUDA OOM during training:
```bash
# Edit phase configs to reduce batch size:
batch_size: 32  # instead of 64
```

### Training Stuck

- Check GPU utilization: `nvidia-smi`
- Monitor gradient health in logs
- Verify EMA is updating (check logs for "EMA updated")

---

## Citation

If you use this code, please cite:

```bibtex
@article{ctrgcn_ava,
  title={Channel-wise Topology Refinement Graph Convolution for Skeleton-Based Action Recognition},
  author={Chen, Yuxin and et al.},
  journal={ICCV},
  year={2021}
}
```
