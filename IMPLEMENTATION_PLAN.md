# Executable plan and status

## Deadline and execution choice

Deadline supplied by the user: **4:00pm IST, 4 December 2026**. It has passed. The minimum end-to-end technical pipeline and project-results assessment PDF have now been prepared, with limitations reported below.

## Requirement-to-output map

| Assignment requirement | Implementation/output | Completion evidence |
|---|---|---|
| Playwright collection, >=150 high-resolution images | `collect_and_annotate.py`, Openverse catalog fallback, `data/metadata.csv` | 150 unique readable image files, dimensions >=640x400 |
| Pretrained zero-shot box labeling, COCO JSON | Grounding DINO tiny; `data/annotations/instances.json` | valid COCO JSON, nonzero boxes, contact sheet |
| OpenCV resize, normalize, affine augmentation with transformed boxes | `dataset.py` | usable batches with bounded transformed boxes |
| Custom CNN from scratch and manual train loop | `train.py` | best checkpoint, finite loss, scheduler/early stopping |
| W&B or TensorBoard loss/metrics and augmented images | TensorBoard in `runs/default/tensorboard` | scalars and per-epoch augmented input images |
| RAG over annotations and metric log, embeddings/vector store, Python tool calls | `llm_auditor.py` plus NPZ vector index | retrieved evidence plus two distinct executed tool calls |
| Deliverable docs and dependency pins | `README.md`, `requirements.txt` | setup, architecture, limitations and real demo evidence |
| Share private GitHub repository before deadline | User chose to keep a public repository; source commits are pushed | https://github.com/piyushbanarjee/augle-ai-intern-assignment (does not meet the private-repository requirement; user explicitly keeps it public) |
| Prepare assessment report PDF and email it to placements@lineupro.com | PDF requested; user will send it themselves | Create a report from actual run outputs, not the original brief. Expected PDF layout is unclear; use a concise A4 project-results report and flag the uncertainty. |

## Explicit assignment criteria versus our choices

**Explicit:** 150 high-resolution images; Playwright; open-source foundation vision model for automatic boxes and/or masks; COCO JSON validation; OpenCV resize/normalize/affine with geometry preserved; custom PyTorch Dataset/DataLoader; from-scratch CNN (no off-the-shelf ResNet backbone); manual training loop, custom loss, scheduler, early stopping; W&B or TensorBoard with curves and augmented samples at each epoch checkpoint; RAG ingestion of COCO and metrics, embeddings and vector retrieval; Python area/statistics tool; two tool-call demos; six named deliverables; evaluation weights 25% data/geometry, 30% deep learning, 25% LLM/agentic, 20% software engineering; private GitHub submission.

**Chosen for this implementation:** industrial robotic arm; Openverse multi-provider search via Playwright because Commons image downloads returned HTTP 429 with a 600-second cooldown; boxes only; Grounding DINO tiny proposals plus NMS; Python conversion to COCO; 70/15/15 split; compact single-class grid CNN with focal objectness loss; TensorBoard; sentence-transformers embeddings with a local NumPy cosine-search index; Gemini 3.6 Flash API function calls; no web UI/database/Docker. Source/license fields are retained, but license filtering is disabled at the user's direction.

**Not set by assignment:** minimum detector AP/accuracy, a mandatory web UI, Postgres, Ollama, or a prescribed LLM provider. No numeric model-success threshold is invented here.

## Time-boxed work plan

| Order | Time box | Tasks | Depends on | Definition of done | Current state |
|---|---:|---|---|---|---|
| A. Confirm scope | 5 min | Read PDF; record requirements/weights; choose one instance definition; decide boxes-only | None | This document and README distinguish requirements from design choices | Complete |
| B. Inspect machine and source | 5 min | Check project files, Python packages, GPU, Commons category counts | A | Find Python/runtime status, GPU VRAM, source yield | Complete: RTX 3050 4GB; top category contains 86 files |
| C. Create project scaffold | 10 min | Write required scripts, README, pins, ignore rules, runnable commands | B | Required source files exist and parse | Complete; syntax compilation passed |
| D. Install runtime | 15–30 min | Install dependencies, Chromium, and compatible GPU PyTorch | C | imports succeed; CUDA device detected | Complete: CUDA 12.6 PyTorch sees RTX 3050; `pip check` clean |
| E. Collect dataset | 15–45 min | Crawl Commons; use Openverse multi-provider fallback during cooldown | D | >=150 unique readable images at >=640x400; CSV metadata present | Complete: 150 unique URLs/files, all readable >=640x400, 150 metadata rows; Flickr 140, NASA 9, Sketchfab 1 |
| F. Annotate and review | 15–45 min | Grounding DINO, NMS, COCO validation, contact sheet, prioritized risk queue | E | valid COCO with boxes and review artifacts | Complete: 150 images, 288 valid boxes, 3 zero-detection images, 144 review flags; inspected 12-image contact sheet |
| G. Train | 20–60 min | Train from scratch with manual loop, focal loss, scheduler, early stopping and TensorBoard | F | checkpoint, finite metrics, held-out test result | Complete: 20 epochs; `best.pt`; test precision 0.107, recall 0.209, F1 0.142 at IoU 0.50 and validation-selected threshold 0.40 |
| G2. Inference demo | 2–5 min | Load checkpoint on one image and export predicted boxes | G | `runs/prediction.jpg` exists | Complete; overlay shows residual duplicate/false-positive boxes, recorded as a limitation |
| H. RAG and demo | 15–30 min | Embed COCO/metrics, configure ignored `.env`, run two scenarios | G | retrieved evidence and two distinct executed tool calls | Complete: 319 indexed chunks; small-box and image-coverage calls/responses logged in `runs/auditor_demo.txt` using Gemini 3.6 Flash |
| I. Package | 10–20 min | Document real outputs and push milestones | H | README evidence and repo link | Public repo updated; data/model outputs and `.env` are git-ignored. Public visibility remains contrary to the assignment's private-repo instruction by user choice |
| J. Assessment PDF | 20–30 min | Create a concise results PDF, render and visually inspect | H, I | readable PDF, metrics match files, original assignment brief not reused | Complete: four-page A4 report created at `output/pdf/augle_ai_assessment_report.pdf`, text-checked and all four pages visually inspected. Exact format was not specified; user will email it themselves to the placement address. |

The technical pipeline has run end-to-end after the deadline. The custom detector's held-out F1 is low (0.142) and the auto-labels are not independent ground truth; the public repository also differs from the private-repo criterion. These limitations must remain explicit in the final report.

## Metric plan

- **Required by assignment:** tracking loss/metric curves; no detector accuracy threshold is named.
- **Recommended and measured:** train/validation loss; IoU=.50 precision/recall/F1; box count/area distribution; zero-detection count; epoch/LR; held-out test metrics. The compact implementation reports greedy IoU=.50 precision/recall/F1, not official COCO AP.
- **Interpretation:** DINO proposals are noisy pseudo-labels. Scores against them measure agreement with the label generator, not independent real-world accuracy. Reserve an image-level held-out split and manually inspect a modest random sample before any quality claim.
- **No official threshold:** the assignment gives no accuracy target. Completion is code execution with valid COCO, finite losses/checkpoint, metrics, and two tool-call scenarios. Report measured F1 and limitations; do not call it a quality pass.

## Environment commands

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Select a compatible CUDA wheel at https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python -m playwright install chromium
python collect_and_annotate.py --source openverse --collect-only --max-images 150
python collect_and_annotate.py --annotate-only
python train.py --epochs 20 --batch-size 4
# Place GEMINI_API_KEY=... in the git-ignored project-root .env.
python llm_auditor.py --build-index
python llm_auditor.py --demo
```

Do not commit `.env`, API keys, `.venv`, downloaded checkpoints, image files, annotations, or run logs. These are ignored by `.gitignore`; source/license metadata is preserved in the local CSV.
