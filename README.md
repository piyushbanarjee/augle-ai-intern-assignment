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
- Submission instructions: private GitHub repository. The user explicitly chose to keep the working repository public: [augle-ai-intern-assignment](https://github.com/piyushbanarjee/augle-ai-intern-assignment). This does not satisfy the private-repository criterion. A placement message additionally requires a project assessment PDF (not the original assignment brief) to be emailed to `placements@lineupro.com`; the final PDF must include real run outputs and must not claim unfinished work is complete.

## Implementation choices (recommendations, not assignment rules)

- Category: industrial robotic arm. A box includes the visible arm assembly through its end-effector, not the factory/background.
- Source used: Openverse catalog pages queried through Playwright because Wikimedia Commons' image host returned HTTP 429 with `Retry-After: 600`. The collector searches multiple phrases, skips Wikimedia-hosted results during the cooldown, and records landing URL, author, provider, license, and license URL. License metadata is retained but does not gate collection, per the user's direction. The resulting 150 images came from Flickr (140), NASA (9), and Sketchfab (1).
- Grounding DINO tiny proposes boxes. Its scores are proposal scores used for filtering/inspection, not validation labels and not confidence metrics from the custom CNN. Spot-check a contact sheet; annotations remain auto-generated otherwise.
- The custom detector is an original compact grid CNN from random initialization. It predicts at most one arm per grid cell, so crowded scenes can lose boxes. This makes the model a teaching/demo detector, not a production detector.
- 70/15/15 split (train/validation/test recommended); held-out annotations are still DINO-generated and therefore not independent ground truth.
- Local files and NumPy-backed embedding index; Gemini 3.6 Flash API function calling; no web application, database or Docker is required for the minimum demo.
- The two auditor examples are suspiciously small boxes and per-image annotation coverage. A class-balance tool is also available, though this chosen dataset has one target class.

## Pipeline

```text
Playwright → Openverse search → images + source/license CSV → Grounding DINO boxes
 → COCO JSON validation → OpenCV and box-aware augmentation
 → custom PyTorch CNN + manual loop → checkpoint + CSV/TensorBoard metrics
 → sentence embedding index over annotations/metrics → API LLM + Python audit tools
```

## Time-aware execution plan

The deadline supplied by the user was 4:00pm IST, 4 December 2026; it has passed. The full pipeline was run after the deadline. The current metrics and limitations below reflect the actual artifacts.

| Phase | Target time | Action | Completion evidence |
|---|---:|---|---|
| Environment | CUDA PyTorch 2.6.0+cu126 detected the NVIDIA RTX 3050; dependencies pass `pip check`. |
| Collection | 150 unique, readable images at least 640x400, with 150 source/license records. |
| Annotation | Grounding DINO proposals written to COCO JSON; validation passed for 150 images and 288 boxes. Contact sheet and a 144-row review queue were generated. |
| Training | Custom CNN trained from random initialization for 20 epochs. `best.pt`, epoch metrics, TensorBoard scalars/images, validation threshold sweep, and held-out test metrics exist. |
| RAG | 319 chunks indexed. Two Gemini 3.6 Flash function-call scenarios completed and were recorded in `runs/auditor_demo.txt`. |
| Package | Code and README are on the public repository. A four-page assessment PDF was generated from the actual run artifacts at `output/pdf/augle_ai_assessment_report.pdf`; the user will email it themselves. |

The assignment specifies a private GitHub repository, but the user chose to keep this repository public; that criterion is therefore not met. The placement message also asks for an assessment PDF to be emailed to `placements@lineupro.com`; the user will send it themselves. The expected PDF layout was not specified, so the accompanying report uses a concise A4 project-results format and does not reproduce the assignment brief.

## Setup (Windows PowerShell)

Use Python 3.11 or 3.12. The checked machine has an RTX 3050 Laptop GPU with 4 GB VRAM and an NVIDIA 610.91 driver. The venv used CUDA-enabled PyTorch 2.6.0+cu126; batch size 4 worked for the training run.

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

Choose a compatible wheel from the [official PyTorch install selector](https://pytorch.org/get-started/locally/) if your driver or hardware differs. `requirements.txt` is a CPU-resolvable pinned lock; use the CUDA override above for the checked GPU.

If `py -3.12` is not available, install Python 3.12 first. Avoid blindly replacing the selected PyTorch command with a CUDA version that does not match your environment.

## Run

```powershell
python collect_and_annotate.py --max-images 150
# The checked run used this fallback while Wikimedia image downloads were rate limited:
python collect_and_annotate.py --source openverse --max-images 150
python collect_and_annotate.py --annotate-only
python train.py --epochs 20 --batch-size 4
python predict.py data/images/openverse_0001.jpg --threshold 0.40
# Put GEMINI_API_KEY=... in the ignored project-root .env file.
python llm_auditor.py --build-index
python llm_auditor.py --demo
```

Add `--collect-only` to collect without annotating. The script defaults to Commons; pass `--source openverse` for the multi-provider fallback. `--annotate-only` uses the saved `data/metadata.csv`. `predict.py` loads `runs/default/best.pt` and writes a predicted-box overlay.

## Metrics and success criteria

**Required evidence:** valid COCO JSON; correctly transformed boxes; functioning custom manual training loop with loss, scheduler, early stopping and tracking; RAG retrieval and custom Python tool calling; at least two distinct auditor scenarios; README setup and logged end-to-end output.

**No numeric accuracy threshold is specified by the assignment.** The recommended benchmark here is greedy precision/recall/F1 at IoU 0.50. These scores compare the custom CNN against automatically generated Grounding DINO labels; they are not independent real-world accuracy and are not official COCO mAP. COCO AP averages precision across IoU .50:.05:.95, while AP50 uses IoU .50 ([COCO evaluation](https://cocodataset.org/dataset/detection-eval.htm)).

**Observed run:** 20 epochs; best checkpoint selected by validation loss; validation-selected objectness threshold 0.40; held-out test precision 0.107, recall 0.209, F1 0.142 at IoU 0.50. This is a weak baseline, not a production detector. It completed training and saved the required checkpoint/metrics, but the assignment does not define a minimum accuracy score.

## Known limitations

- The DINO labels are pseudo-labels. Three images have no boxes; 144 low-confidence/size/no-detection review flags are in `data/annotations/review_queue.csv`. A 12-image contact sheet was inspected; every box across all 150 images was not manually reviewed.
- Non-maximum suppression reduced duplicate proposals, but the custom grid CNN can still produce overlapping boxes and miss crowded objects. Its held-out F1 is low and is not COCO mAP.
- The Gemini tool-call API requires internet and the ignored `.env` key. The key is never printed or committed. The working model was `gemini-3.6-flash` after `gemini-3.8-flash` returned a high-demand 503 during the demo run.
- The working repository is public at the user's request, while the assignment asks for a private repository. Image data, generated annotations, checkpoints, TensorBoard logs, and `.env` are excluded from Git by `.gitignore`.

## Demo output

| Artifact | Observed output |
|---|---|
| Collection | 150 unique image URLs; 150 readable images >=640x400; 150 source/license records |
| DINO + COCO | 150 images; 288 valid boxes; 3 images without boxes; 144 review flags |
| Training | 20 epochs; best checkpoint at `runs/default/best.pt`; held-out IoU-0.50 F1 0.142 at threshold 0.40 |
| RAG | 319 indexed evidence chunks; two Gemini demos: small-box audit and image-coverage audit |
| Small-box result | 0 boxes under 256 px^2; 1 under 1000 px^2 |
| Coverage result | 3 images without boxes; median 2 boxes/image; maximum 3 |

The detailed console transcript is in `runs/auditor_demo.txt`. The contact sheet and prediction overlay are local run artifacts and are not committed with the code.
