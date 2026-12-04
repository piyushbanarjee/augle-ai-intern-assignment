# Industrial Robotic Arm Data Pipeline

Assignment implementation for automated image collection, box annotation, custom CNN training, and an LLM-driven dataset auditor.

## What the assignment explicitly requires

- At least 150 high-resolution images collected systematically with Playwright from a complex object category.
- A Python annotation script using an open-source vision foundation model, writing bounding boxes and/or masks in COCO JSON and validating the schema.
- OpenCV resizing, normalization and affine augmentation, with annotations transformed correctly.
- A PyTorch Dataset/DataLoader, custom CNN (no pre-built ResNet-like backbone), and manual training loop with custom loss, LR scheduler and early stopping.
- W&B or TensorBoard tracking of loss/metrics and augmented examples at each epoch checkpoint.
- A RAG workflow ingesting COCO annotations and training logs, embedding them for retrieval, and giving an LLM a custom Python tool. Demonstrate two distinct tool-call cases.
- Deliver `collect_and_annotate.py`, `dataset.py`, `train.py`, `llm_auditor.py`, exact dependency pins, setup/architecture/sample outputs in this README, and one end-to-end demo run with logged outputs.
- Evaluation weights: deep-learning architecture/gradients/device/backprop 30%; data geometry/COCO 25%; LLM/RAG/tool calling 25%; software engineering/reproducibility 20%.
- Submission instructions in the PDF: private GitHub repository, share access before deadline. No form URL is provided. At the user's request, the working repository is public: [augle-ai-intern-assignment](https://github.com/piyushbanarjee/augle-ai-intern-assignment). This visibility differs from the PDF instruction.

## Implementation choices (recommendations, not assignment rules)

- Category: industrial robotic arm. A box includes the visible arm assembly through its end-effector, not the factory/background.
- Source: Wikimedia Commons categories, browsed using Playwright. The current top-level Industrial robots category has only 86 files, so the collector follows selected robot-arm/vendor subcategories and fails clearly if it cannot obtain 150 valid images. Every file's Commons page, author and license metadata are recorded in `data/metadata.csv`; check each license for your intended use.
- Grounding DINO tiny proposes boxes. Its scores are proposal scores used for filtering/inspection, not validation labels and not confidence metrics from the custom CNN. Spot-check a contact sheet; annotations remain auto-generated otherwise.
- The custom detector is an original compact grid CNN from random initialization. It predicts at most one arm per grid cell, so crowded scenes can lose boxes. This makes the model a teaching/demo detector, not a production detector.
- 70/15/15 split (train/validation/test recommended); held-out annotations are still DINO-generated and therefore not independent ground truth.
- Local files and NumPy-backed embedding index; Gemini API function calling; no web application, database or Docker is required for the minimum demo.
- The two auditor examples are suspiciously small boxes and per-image annotation coverage. A class-balance tool is also available, though this chosen dataset has one target class.

## Pipeline

```text
Playwright → Commons images + source/license CSV → Grounding DINO boxes
 → COCO JSON validation → OpenCV and box-aware augmentation
 → custom PyTorch CNN + manual loop → checkpoint + CSV/TensorBoard metrics
 → sentence embedding index over annotations/metrics → API LLM + Python audit tools
```

## Time-aware execution plan

The assignment estimates two days. Given the stated 4pm IST deadline, finish the core artifacts first; collection, model downloads and training time depend on network/device speed. Do not claim a complete run until `runs/default/metrics.csv`, a checkpoint, and both auditor tool-call outputs actually exist.

| Phase | Target time | Action | Completion evidence |
|---|---:|---|---|
| 1. Environment | 20–40 min | Create Python 3.11/3.12 venv; install requirements; install Playwright Chromium; verify CUDA | Imports and `nvidia-smi` output |
| 2. Collect | 20–60 min | Run Commons collector for 150 images; inspect count and metadata | 150 valid files and `data/metadata.csv` |
| 3. Annotate | 20–60+ min | Run Grounding DINO; spot-check a small contact sheet | COCO JSON, valid box count, sampled image overlays |
| 4. Train | 20–60+ min | Run short baseline, then train up to 20 epochs; keep batch size 4 for 4GB VRAM | Checkpoint, `metrics.csv`, TensorBoard logs |
| 5. Audit | 15–30 min | Set API key, build embedding index, run two demos | Both tool outputs and grounded natural-language answers |
| 6. Package | 10–20 min | Record outputs/limitations and push milestones to the user-requested public repository | README demo evidence and repository link shared |

The user-supplied deadline (4:00pm IST, 4 December 2026) has passed. Commons image downloads were rate limited with HTTP 429 and a `Retry-After: 600` header. At last check, 21 image files and 6 metadata rows were saved; 150 candidate file pages were found. No COCO annotation file, model checkpoint, training metrics, or auditor demo has been generated. The first source commit is pushed to the public repository; dataset and model output directories are excluded by `.gitignore`.

## Setup (Windows PowerShell)

Use Python 3.11 or 3.12. PyTorch's CUDA wheel must match a supported local configuration; if the GPU build cannot be installed, CPU mode works but may exceed the deadline. This project uses an RTX 3050 with 4GB VRAM in the checked environment; use batch size 4 and close other GPU workloads.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
# requirements.txt is a fully pinned CPU-resolvable lock. For the detected RTX 3050,
# replace its CPU PyTorch pair with the matching CUDA build (CUDA 12.6 wheel):
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0+cu126 torchvision==0.21.0+cu126
python -m playwright install chromium
```

Choose a compatible wheel from the [official PyTorch install selector](https://pytorch.org/get-started/locally/) if your driver or hardware differs. The project venv currently has CPU-only PyTorch; GPU acceleration has not yet been installed.

If `py -3.12` is not available, install Python 3.12 first. Avoid blindly replacing the selected PyTorch command with a CUDA version that does not match your environment.

## Run

```powershell
python collect_and_annotate.py --max-images 150
python train.py --epochs 20 --batch-size 4
python predict.py data/images/commons_0001.jpg
$env:GEMINI_API_KEY = "your-key"
python llm_auditor.py --build-index
python llm_auditor.py --demo
```

To collect without annotating, use `python collect_and_annotate.py --max-images 150 --collect-only`. To annotate the saved collection later, use `python collect_and_annotate.py --annotate-only`. After training, `predict.py` loads a checkpoint and writes a predicted-box overlay for a selected image.

## Metrics and success criteria

**Required evidence:** valid COCO JSON; correctly transformed boxes; functioning custom manual training loop with loss, scheduler, early stopping and tracking; RAG retrieval and custom Python tool calling; at least two distinct auditor scenarios; README setup and logged end-to-end output.

**Recommended measurements (not official thresholds):** train/validation loss, precision/recall/F1 at IoU 0.50, annotation counts and small-box counts, epoch/LR, and reproducibility seed. The standard COCO detection benchmark reports AP averaged across IoU thresholds .50:.05:.95 and AP50 separately ([COCO detection evaluation](https://cocodataset.org/dataset/detection-eval.htm)). The included minimal detector reports greedy precision/recall/F1 at IoU .50, not official COCO mAP; add `pycocotools.COCOeval` for a standards-aligned AP score if time permits. Do not claim an official accuracy target: the assignment specifies none. Since references are pseudo-labels and only one class is used, these scores measure agreement with DINO proposals, not real-world accuracy. Manually validate a held-out sample for any quality claim.

## Known limitations

- Wikimedia Commons top-level category alone is insufficient; the script searches linked/selected subcategories. Confirm it actually reaches 150 valid high-resolution files before proceeding.
- Some Commons `extmetadata` is HTML-formatted. Preserve the source file page and verify license/author fields before redistribution.
- The model is deliberately small and one-class; one object per grid cell means overlapping or dense arms can be missed. Its F1 is not COCO mAP.
- RAG uses a downloaded sentence-transformer model and Gemini API; `GEMINI_API_KEY` and internet access are needed. Gemini API Studio currently offers a free tier for some models with limits; check current availability and data-use terms before sending data. The free tier may use submitted prompts/responses to improve Google products. No key was available during initial workspace inspection.
- TensorBoard logs scalar metrics and a batch of augmented input images each epoch. Predicted-box overlays are provided as a separate annotation contact sheet.
- No end-to-end run or actual metric screenshots/logs are included until the commands above complete successfully.

## Demo output

Initial collection attempt found 150 candidate file pages with license metadata. Wikimedia's image host then returned HTTP 429 with a `Retry-After` of 600 seconds; at the time of this status only 21 images had downloaded. Annotation, training, and auditor execution have not yet run. The collector persists metadata as successful downloads arrive; this section must be updated from a real full run before claiming submission readiness.
