# Industrial Robotic Arm Detection

**Augle AI Intern Assignment - AI / ML Engineering Track**  
Playwright data collection · Grounding DINO box proposals · custom PyTorch detector · Gemini RAG auditor

[![Python](https://img.shields.io/badge/Python-3.12-blue)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)](train.py)
[![Dataset](https://img.shields.io/badge/Images-150-2b7a78)](#results)

> This repository contains the implementation and recorded run results for an end-to-end vision curation, from-scratch detection, and RAG auditing pipeline. The repository is public for portfolio showcase. The detector is a from-scratch pseudo-supervised baseline trained for 20 epochs on 150 images using Grounding DINO proposals rather than exhaustively hand-cleaned ground truth.

## At a glance

| Data | Annotation | Detector | Auditor |
|---:|---:|---:|---:|
| 150 images | 288 boxes | 20 epochs | 2 tool-call demos |

## Pipeline

```mermaid
flowchart LR
  A[Playwright + Openverse] --> B[150 images + source metadata]
  B --> C[Grounding DINO proposals]
  C --> D[COCO validation + review queue]
  D --> E[OpenCV preprocessing + box-aware augmentation]
  E --> F[Custom CNN + manual PyTorch loop]
  F --> G[Checkpoint + TensorBoard metrics]
  D --> H[RAG index]
  G --> H
  H --> I[Gemini function calling + Python audit tools]
```

## Architecture design

- **Feature extractor:** Five convolutional blocks expand channels from 3 to 16, 32, 64, 96, and 128. Each uses a 3×3 convolution, batch normalization, and SiLU activation; stride-2 downsampling grows the receptive field while retaining local arm geometry.
- **Prediction head:** Adaptive pooling maps features to an 8×8 grid. A 1×1 convolution predicts objectness and normalized box coordinates for each cell. The single-class setup keeps the head small and straightforward to train from scratch.
- **Loss and optimization:** Focal objectness loss addresses the many background cells, Smooth L1 supervises box coordinates, and AdamW with a validation-loss scheduler and early stopping controls training.
- **No skip connections:** This compact five-stage network omits residual connections to keep the assignment model simple. Greedy NMS is applied during decoding to suppress duplicate predictions; some overlaps remain because of the grid head and noisy pseudo-labels.

## Visual results

### Automatic annotation spot check

Grounding DINO proposed boxes for a 12-image sample. This is a visual spot check, not a full manual review of all annotations.

![Contact sheet showing robotic arm images with Grounding DINO boxes](docs/images/annotation_contact_sheet.jpg)

### Custom model prediction

Example prediction from the trained scratch-built detector at confidence threshold `0.40`, after greedy NMS. Some overlapping predictions remain because of the grid head and noisy pseudo-labels.

![Custom detector prediction overlay with duplicate boxes](docs/images/prediction_example.jpg)

## Results

| Stage | Observed output |
|---|---|
| Collection | 150 unique, readable images at least 640 × 400 pixels; 150 source/license records |
| Providers | Flickr 140 · NASA 9 · Sketchfab 1 |
| COCO annotations | 150 images · 288 valid boxes · 3 zero-detection images |
| Review queue | 144 annotations/images flagged for a closer look based on confidence, size, or missing detections |
| Training | Custom CNN from random initialization, 20 epochs, CUDA on RTX 3050 Laptop GPU |
| Held-out test | Precision 0.107 · Recall 0.209 · F1 0.142 · test loss 0.2723 at IoU 0.50, threshold 0.40 |
| RAG | 319 indexed chunks; two `gemini-3.6-flash` tool-call demonstrations |

The detector's held-out metrics measure agreement with Grounding DINO pseudo-labels, not independent real-world accuracy. This is an end-to-end pseudo-supervised pipeline baseline, not a claim of production performance or COCO mAP. The assignment defines no numeric accuracy threshold.

### Auditor examples

- **Small boxes:** 0 of 288 boxes were below 256 px²; 1 was below 1,000 px² (smallest area: 861.52 px²).
- **Coverage:** 3 of 150 images had no boxes; median boxes/image was 2, maximum 3.

Full Gemini tool-call transcript: `runs/auditor_demo.txt` (generated locally and excluded from Git).

## How it works

1. `collect_and_annotate.py` uses Playwright to search Openverse and downloads image results with source and license metadata. Wikimedia Commons downloads returned HTTP 429 during the run, so Openverse was used as a fallback.
2. Grounding DINO tiny proposes bounding boxes. Python filters proposals, applies non-maximum suppression, validates the COCO structure, and writes a review queue.
3. `dataset.py` reads COCO, applies OpenCV resize/normalization and affine augmentation, and transforms boxes with the image.
4. `train.py` trains an original compact grid CNN from scratch using a manual loop, custom focal objectness loss, learning-rate scheduler, early stopping, and TensorBoard logging.
5. `predict.py` loads the checkpoint, decodes boxes with greedy NMS, and writes a box overlay.
6. `llm_auditor.py` embeds COCO/metrics evidence into a local NumPy vector index and uses `gemini-3.6-flash` API function calling to invoke custom Python audit functions.

## Setup (Windows PowerShell)

Use Python 3.11 or 3.12. The checked run used an RTX 3050 Laptop GPU with CUDA-enabled PyTorch 2.6.0+cu126 and batch size 4. The pinned `requirements.txt` is CPU-resolvable; install the compatible CUDA wheel separately if needed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126 torchvision==0.21.0+cu126
python -m playwright install chromium
```

For a different GPU/driver, choose the matching build with the [official PyTorch selector](https://pytorch.org/get-started/locally/).

## Run the pipeline

```powershell
# Collect, then annotate (Commons is default; Openverse was used for the recorded run)
python collect_and_annotate.py --source openverse --max-images 150

# Or collect and annotate existing metadata only
python collect_and_annotate.py --annotate-only

# Train from scratch and run an example prediction
python train.py --epochs 20 --batch-size 4
python predict.py data/images/openverse_0001.jpg --threshold 0.40

# Put GEMINI_API_KEY=... in the ignored project-root .env
python llm_auditor.py --build-index
python llm_auditor.py --demo
```

## Outputs

| Output | Location |
|---|---|
| COCO annotations and review queue | `data/annotations/instances.json`, `data/annotations/review_queue.csv` |
| Source/license metadata | `data/metadata.csv` |
| Best model checkpoint | `runs/default/best.pt` |
| Epoch metrics and validation threshold sweep | `runs/default/metrics.csv`, `runs/default/threshold_sweep.csv` |
| Held-out metrics | `runs/default/test_metrics.json` |
| TensorBoard curves and augmented samples | `runs/default/tensorboard/` |
| Prediction overlay | `runs/prediction.jpg` |
| Auditor index and transcript | `runs/auditor_index.npz`, `runs/auditor_demo.txt` |
| Assessment report PDF | `output/pdf/augle_ai_assessment_report.pdf` (local output) |

View training curves with:

```powershell
tensorboard --logdir runs/default/tensorboard
```

## Evaluation and limitations

The assignment evaluates data/geometry (25%), deep learning (30%), LLM/RAG (25%), and software engineering/reproducibility (20%). It requires loss/metric tracking and augmented examples in TensorBoard or W&B, but does not specify a detector accuracy threshold.

The reported precision, recall, and F1 use greedy matching at IoU 0.50 against DINO-generated labels. They are not independently verified ground truth and do not equal COCO mAP. The CNN predicts at most one arm per grid cell; decoding applies greedy NMS, but crowded scenes can still produce missed or overlapping boxes. A 12-image sample was inspected; the full set of 288 boxes was not manually reviewed. The repository is public for portfolio showcase, while the assignment requests private visibility.

All collected source and license metadata is retained without filtering. Image files and runtime outputs are excluded from Git. Check individual image terms before redistribution.

## Project report

The four-page A4 assessment report includes student details and actual run results. Its expected format was not specified by the placement message.
