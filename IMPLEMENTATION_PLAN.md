# Executable plan and status

## Deadline and execution choice

Deadline supplied by the user: **4:00pm IST, 4 December 2026**. At the time the work began it was about 2:57pm IST, leaving roughly one hour. The assignment document itself estimates two days. Therefore the end-to-end claim and 150-image requirement are at material risk. Prioritize a functioning demonstrator, but never present a partial run as complete.

## Requirement-to-output map

| Assignment requirement | Implementation/output | Completion evidence |
|---|---|---|
| Playwright collection, >=150 high-resolution images | `collect_and_annotate.py`, Commons category/subcategory crawl, `data/metadata.csv` | 150 readable image files, dimensions >=640x400 |
| Pretrained zero-shot box labeling, COCO JSON | Grounding DINO tiny; `data/annotations/instances.json` | valid COCO JSON, nonzero boxes, contact sheet |
| OpenCV resize, normalize, affine augmentation with transformed boxes | `dataset.py` | usable batches with bounded transformed boxes |
| Custom CNN from scratch and manual train loop | `train.py` | best checkpoint, finite loss, scheduler/early stopping |
| W&B or TensorBoard loss/metrics and augmented images | TensorBoard in `runs/default/tensorboard` | scalars and per-epoch augmented input images |
| RAG over annotations and metric log, embeddings/vector store, Python tool calls | `llm_auditor.py` plus NPZ vector index | retrieved evidence plus two distinct executed tool calls |
| Deliverable docs and dependency pins | `README.md`, `requirements.txt` | setup, architecture, limitations and real demo evidence |
| Share private GitHub repository before deadline | No remote exists and no connected GitHub publishing flow is configured | Must be completed by user or after providing a repository/connected GitHub authorization |

## Explicit assignment criteria versus our choices

**Explicit:** 150 high-resolution images; Playwright; open-source foundation vision model for automatic boxes and/or masks; COCO JSON validation; OpenCV resize/normalize/affine with geometry preserved; custom PyTorch Dataset/DataLoader; from-scratch CNN (no off-the-shelf ResNet backbone); manual training loop, custom loss, scheduler, early stopping; W&B or TensorBoard with curves and augmented samples at each epoch checkpoint; RAG ingestion of COCO and metrics, embeddings and vector retrieval; Python area/statistics tool; two tool-call demos; six named deliverables; evaluation weights 25% data/geometry, 30% deep learning, 25% LLM/agentic, 20% software engineering; private GitHub submission.

**Chosen for this implementation:** industrial robotic arm; Wikimedia Commons; boxes only; Grounding DINO tiny for proposals; Python conversion to COCO; 70/15/15 split; compact single-class grid CNN; TensorBoard; sentence-transformers embeddings with a local NumPy cosine-search index; Gemini Developer API for LLM function calls; no web UI/database/Docker.

**Not set by assignment:** minimum detector AP/accuracy, a mandatory web UI, Postgres, Ollama, or a prescribed LLM provider. No numeric model-success threshold is invented here.

## Time-boxed work plan

| Order | Time box | Tasks | Depends on | Definition of done | Current state |
|---|---:|---|---|---|---|
| A. Confirm scope | 5 min | Read PDF; record requirements/weights; choose one instance definition; decide boxes-only | None | This document and README distinguish requirements from design choices | Complete |
| B. Inspect machine and source | 5 min | Check project files, Python packages, GPU, Commons category counts | A | Find Python/runtime status, GPU VRAM, source yield | Complete: empty workspace, RTX 3050 4GB; top category contains 86 files |
| C. Create project scaffold | 10 min | Write required scripts, README, pins, ignore rules, runnable commands | B | Required source files exist and parse | Complete; syntax compilation passed |
| D. Install runtime | 15–30 min | Create local venv, install pinned packages, install Chromium | C | imports succeed; `torch.cuda.is_available()` and Playwright launch verified | Pinned packages installed; current torch is CPU-only; Chromium downloading |
| E. Collect dataset | 15–45 min | Crawl Commons category/subcategories, download files, deduplicate, record attribution/license | D | >=150 unique readable images at >=640x400; CSV metadata present | Not run |
| F. Annotate and review | 15–45 min | Run Grounding DINO tiny; validate JSON; inspect 12-image contact sheet; adjust thresholds only if needed | E | COCO valid, boxes nonzero, obvious false positives addressed in README | Not run |
| G. Train | 20–60 min | Train a small model for short run, save CSV/checkpoint, monitor VRAM | F | finite train/val metrics and checkpoint exist | Not run |
| G2. Inference demo | 2–5 min | Load checkpoint on one image and export predicted boxes | G | `runs/prediction.jpg` exists | Implemented, not run |
| H. RAG and demo | 15–30 min | Build embeddings, configure Gemini API key, run small-box and image-coverage scenarios | G | both Python tools called; answers grounded in retrieved data | Not run; API key not detected/provided |
| I. Package | 10–20 min | Add actual log excerpts/images to README, pin resolved dependency graph, prepare private repository | H | reproducible README evidence and private repo access shared | Not run; no Git repository/remote |

These phase times add up to more than the time remaining before deadline. The most likely incomplete requirements are 150 collected images, full DINO inference, training and end-to-end RAG. If full completion slips past 4pm, continue to a truthful, runnable local submission rather than fabricating evidence.

## Metric plan

- **Required by assignment:** tracking loss/metric curves; no detector accuracy threshold is named.
- **Recommended:** train/validation loss; detector AP across COCO IoU=.50:.05:.95 and AP50, or a clearly labeled IoU=.50 precision/recall/F1 if implementing minimal custom evaluation; box count/area distribution; zero-detection count; class counts; scheduler learning rate; repeatability seed; GPU/epoch runtime.
- **Interpretation:** DINO proposals are noisy pseudo-labels. Scores against them measure agreement with the label generator, not independent real-world accuracy. Reserve an image-level held-out split and manually inspect a modest random sample before any quality claim.
- **No threshold:** don't claim an official mAP target; assignment supplies none. A project completion threshold is instead: code runs, outputs valid nonempty COCO, loss is finite and a checkpoint is saved, plus both auditor scenarios invoke tools and cite evidence.

## Environment commands

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Select a compatible CUDA wheel at https://pytorch.org/get-started/locally/
pip install -r requirements.txt
python -m playwright install chromium
python collect_and_annotate.py --max-images 150
python train.py --epochs 20 --batch-size 4
$env:GEMINI_API_KEY = "..."
python llm_auditor.py --build-index
python llm_auditor.py --demo
```

Do not commit `.env`, API keys, `.venv`, downloaded checkpoints, or image files until the specific Commons license terms and repository needs are checked.
