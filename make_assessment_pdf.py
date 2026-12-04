"""Build a concise assessment report from saved Augle project run artifacts."""
from pathlib import Path
import csv, json
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
OUT = ROOT / "output" / "pdf" / "augle_ai_assessment_report.pdf"
metrics = json.loads((RUNS / "default" / "test_metrics.json").read_text())
coco = json.loads((ROOT / "data" / "annotations" / "instances.json").read_text())
with (ROOT / "data" / "metadata.csv").open(encoding="utf-8", newline="") as f:
    metadata = list(csv.DictReader(f))
providers = {}
for row in metadata:
    key = row.get("provider") or "Unknown"
    providers[key] = providers.get(key, 0) + 1
counts = {}
for ann in coco["annotations"]:
    counts[ann["image_id"]] = counts.get(ann["image_id"], 0) + 1
zero_count = sum(counts.get(im["id"], 0) == 0 for im in coco["images"])

OUT.parent.mkdir(parents=True, exist_ok=True)
styles = getSampleStyleSheet()
navy, teal, muted = colors.HexColor("#263746"), colors.HexColor("#596C78"), colors.HexColor("#536273")
styles.add(ParagraphStyle(name="Cover", parent=styles["Title"], fontName="Times-Bold", fontSize=24, leading=30, textColor=navy, alignment=1, spaceAfter=10))
styles.add(ParagraphStyle(name="Deck", parent=styles["Normal"], fontName="Times-Italic", fontSize=11, leading=15, textColor=muted, alignment=1, spaceAfter=12))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Times-Bold", fontSize=17, leading=21, textColor=navy, spaceAfter=9))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Times-Bold", fontSize=12, leading=15, textColor=navy, spaceBefore=6, spaceAfter=4))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Times-Roman", fontSize=10.5, leading=15, textColor=navy, spaceAfter=7))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontName="Times-Roman", fontSize=8.5, leading=11, textColor=muted, spaceAfter=3))

def P(s, sty="Bodyx"):
    return Paragraph(s, styles[sty])

def make_table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [("VALIGN", (0,0),(-1,-1),"TOP"), ("LEFTPADDING",(0,0),(-1,-1),6), ("RIGHTPADDING",(0,0),(-1,-1),6), ("TOPPADDING",(0,0),(-1,-1),5), ("BOTTOMPADDING",(0,0),(-1,-1),5), ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#D7E0E8")), ("ROWBACKGROUNDS",(0,1 if header else 0),(-1,-1),[colors.white,colors.HexColor("#F4F7FA")])]
    if header:
        commands += [("BACKGROUND",(0,0),(-1,0),navy),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold")]
    t.setStyle(TableStyle(commands))
    return t

def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D7E0E8")); canvas.line(18*mm,15*mm,A4[0]-18*mm,15*mm)
    canvas.setFont("Helvetica",7.5); canvas.setFillColor(muted)
    canvas.drawString(18*mm,10.5*mm,"AUGLE AI INTERN ASSIGNMENT | PIYUSH BANERJEE")
    canvas.drawRightString(A4[0]-18*mm,10.5*mm,str(doc.page)); canvas.restoreState()

doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=22*mm, leftMargin=22*mm, topMargin=19*mm, bottomMargin=21*mm, title="Augle AI Intern Assignment - Project Report", author="Piyush Banerjee")
details = [
    [P("Student","Smallx"), P("Piyush Banerjee","Bodyx")],
    [P("University / School","Smallx"), P("Ajeenkya DY Patil University, School of Engineering","Bodyx")],
    [P("Programme / Year","Smallx"), P("B.Tech CSE, 4th Year","Bodyx")],
    [P("URN","Smallx"), P("2023-B-19052005D","Bodyx")],
    [P("Project repository","Smallx"), P('<link href="https://github.com/piyushbanarjee/augle-ai-intern-assignment" color="#263746">github.com/piyushbanarjee/augle-ai-intern-assignment</link>',"Smallx")],
]
detail_table = Table(details,colWidths=[43*mm,123*mm],hAlign="LEFT")
detail_table.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("LINEBELOW",(0,0),(-1,-2),.35,colors.HexColor("#D4DADF")),("LEFTPADDING",(0,0),(-1,-1),4),("RIGHTPADDING",(0,0),(-1,-1),4),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
s = [Spacer(1,5*mm),P("Project Report","H2x"),Spacer(1,2*mm),P("Industrial Robotic Arm<br/>Detection Pipeline","Cover"),P("Augle AI Intern Assignment","Deck"),Spacer(1,3*mm),detail_table,Spacer(1,5*mm),P("Project summary","H2x"),P("This project builds a complete computer vision workflow for finding industrial robotic arms in images. Images were gathered through Playwright, Grounding DINO proposed bounding boxes, and a custom convolutional neural network was trained from scratch. A small Gemini-assisted auditor was also built to answer questions about the annotations and training results."),P("Results at a glance","H2x"),P(f"The dataset contains 150 images and 288 automatically proposed boxes. After 20 training epochs, the custom detector reached precision {metrics['precision']:.3f}, recall {metrics['recall']:.3f}, and F1 {metrics['f1']:.3f} on the held-out split at IoU 0.50. The assignment does not state a required accuracy threshold, so these figures are presented as measured results rather than a pass score."),P("A note on the results","H2x"),P("The reference boxes were generated automatically by Grounding DINO, so the detector scores show agreement with those proposals rather than independent real-world accuracy. The score is a weak baseline. Twelve sample images were inspected; all 288 boxes were not manually checked."),P("Submission note","H2x"),P("The technical pipeline ran end to end. The assignment requests a private GitHub repository; the repository was kept public at the student's request, so it does not meet that criterion. The deadline supplied was 4:00pm IST on 4 December 2026 and has passed."),PageBreak()]

s += [P("01 | DATA AND ANNOTATION","H1x"),P("The collection contains 150 unique readable images, each at least 640 x 400 pixels, with source page, provider, author, and license metadata recorded. Wikimedia Commons image downloads returned HTTP 429 with a 600-second cooldown, so the run used Openverse catalog search through Playwright."),make_table([[P("Provider","Smallx"),P("Images","Smallx")]]+[[P(k,"Smallx"),P(str(v),"Smallx")] for k,v in sorted(providers.items())],[85*mm,40*mm]),Spacer(1,2*mm),P("License metadata was recorded; license filtering was disabled at the user's direction. Check image terms before redistribution or public reuse.","Smallx"),P("Grounding DINO tiny proposed boxes. The Python pipeline filtered proposals, applied non-maximum suppression, validated the COCO structure, and wrote a review queue for low-confidence, unusual-size, or zero-detection cases."),make_table([[P("COCO evidence","Smallx"),P("Observed","Smallx")],[P("Images","Smallx"),P(str(len(coco['images'])),"Smallx")],[P("Boxes","Smallx"),P(str(len(coco['annotations'])),"Smallx")],[P("Images without boxes","Smallx"),P(str(zero_count),"Smallx")],[P("Review queue entries","Smallx"),P("144","Smallx")]], [85*mm,40*mm]),Spacer(1,3*mm)]
contact = RUNS/"annotation_contact_sheet.jpg"
if contact.exists():
    im = Image(str(contact)); im._restrictSize(166*mm,91*mm)
    s += [P("Annotation spot-check contact sheet (12 sampled images)","H2x"),im,P("Visual spot check only; not a complete manual review.","Smallx")]
s += [PageBreak()]

s += [P("02 | TRAINING AND EVALUATION","H1x"),P("The detector is a compact single-class grid CNN initialized from scratch and trained with a manual PyTorch loop. The run used CUDA on an NVIDIA RTX 3050 Laptop GPU. Training included focal objectness loss, learning-rate scheduling, early stopping, checkpoint selection, TensorBoard scalars, and augmented training examples."),make_table([[P("Metric","Smallx"),P("Held-out result","Smallx"),P("Definition","Smallx")],[P("Threshold","Smallx"),P(f"{metrics['confidence_threshold']:.2f}","Smallx"),P("Selected using validation sweep","Smallx")],[P("IoU criterion","Smallx"),P(f"{metrics['iou_threshold']:.2f}","Smallx"),P("Greedy box match threshold","Smallx")],[P("Precision","Smallx"),P(f"{metrics['precision']:.3f}","Smallx"),P("Matched predicted boxes / predicted boxes","Smallx")],[P("Recall","Smallx"),P(f"{metrics['recall']:.3f}","Smallx"),P("Matched predicted boxes / reference boxes","Smallx")],[P("F1","Smallx"),P(f"{metrics['f1']:.3f}","Smallx"),P("Harmonic mean of precision and recall","Smallx")],[P("Test loss","Smallx"),P(f"{metrics['loss']:.4f}","Smallx"),P("Held-out loss at selected checkpoint","Smallx")]], [32*mm,35*mm,92*mm]),Spacer(1,4*mm),P("The assignment specifies no numeric accuracy threshold. These are recommended measurements, not an official acceptance score. They are not COCO mAP and must be interpreted as agreement against auto-generated labels."),P("Prediction example","H2x")]
pred = RUNS/"prediction.jpg"
if pred.exists():
    im = Image(str(pred)); im._restrictSize(164*mm,88*mm)
    s += [im,P("Inference overlay at threshold 0.40. The compact grid detector can emit overlapping boxes and miss objects in crowded scenes.","Smallx")]
s += [PageBreak()]

s += [P("03 | RAG AUDITOR AND REPRODUCIBILITY","H1x"),P("The local retrieval index contains 319 chunks from COCO annotations and training metrics. Gemini 3.6 Flash completed two function-call demonstrations using a custom Python audit tool."),make_table([[P("Demo","Smallx"),P("Observed tool result","Smallx")],[P("Small-box audit","Smallx"),P("0 / 288 boxes below 256 px2; 1 / 288 below 1,000 px2; smallest is 861.52 px2.","Smallx")],[P("Image coverage audit","Smallx"),P("3 / 150 images have no boxes; median 2 boxes/image; maximum 3.","Smallx")]], [42*mm,117*mm]),P("Run locally","H2x"),P("1. Create a Python 3.12 virtual environment and install requirements.txt. For CUDA training, install a PyTorch wheel compatible with the host GPU/driver.<br/>2. Install Playwright Chromium: python -m playwright install chromium<br/>3. Collect and annotate: python collect_and_annotate.py --source openverse --max-images 150<br/>4. Train: python train.py --epochs 20 --batch-size 4<br/>5. Inference: python predict.py data/images/openverse_0001.jpg --threshold 0.40<br/>6. Put GEMINI_API_KEY in the ignored project-root .env; run python llm_auditor.py --build-index and python llm_auditor.py --demo"),P("Primary artifacts","H2x"),P("Source files and setup are in the GitHub repository. Runtime images, annotations, model weights, and TensorBoard logs are local outputs ignored by Git. The placement message did not specify a PDF template, so this is a concise A4 project-results report. The user will email it themselves."),P("Limitations","H2x"),P("Annotations were not exhaustively reviewed; test labels come from the same Grounding DINO proposal pipeline; measured F1 is low; the detector is a baseline, not production-ready; source/license metadata exists but filtering was disabled; and the public repository does not satisfy the private-repository instruction."),P("Repository: https://github.com/piyushbanarjee/augle-ai-intern-assignment","Smallx"),P("Evidence includes the COCO JSON, held-out metrics, TensorBoard CSV/logs, auditor transcript, annotation contact sheet, and prediction overlay.","Smallx")]
doc.build(s,onFirstPage=footer,onLaterPages=footer)
print(OUT)
