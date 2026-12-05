"""RAG auditor: embedded evidence retrieval plus deterministic Python audit tools.

Requires GEMINI_API_KEY for natural-language answers. Run --build-index once,
then --demo for two tool-call examples or --query "...".
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).parent
ANN=ROOT/"data/annotations/instances.json"
METRICS=ROOT/"runs/default/metrics.csv"
INDEX=ROOT/"runs/auditor_index.npz"
MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"


def load_local_env():
    """Load simple KEY=VALUE entries from the ignored project-root .env file."""
    env_path=ROOT/".env"
    if not env_path.exists(): return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line=line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        name,value=line.split("=",1)
        name=name.strip(); value=value.strip().strip("\"'")
        if name: os.environ.setdefault(name,value)


def evidence_chunks():
    coco=json.loads(ANN.read_text(encoding="utf-8")); imgs={i["id"]:i for i in coco["images"]}
    chunks=[]
    for a in coco["annotations"]:
        im=imgs.get(a["image_id"],{}); x,y,w,h=a["bbox"]
        chunks.append(f"image={im.get('file_name')} category_id={a.get('category_id')} bbox_xywh={[round(v,1) for v in a['bbox']]} area={round(a.get('area',w*h),1)} dino_score={a.get('score','unavailable')}")
    if METRICS.exists():
        with METRICS.open(encoding="utf-8") as f:
            for row in csv.DictReader(f): chunks.append("training_metrics "+json.dumps(row))
    test_metrics=ROOT/"runs/default/test_metrics.json"
    if test_metrics.exists(): chunks.append("held_out_test_metrics "+test_metrics.read_text(encoding="utf-8"))
    sweep=ROOT/"runs/default/threshold_sweep.csv"
    if sweep.exists():
        with sweep.open(encoding="utf-8") as f:
            for row in csv.DictReader(f): chunks.append("validation_threshold_sweep "+json.dumps(row))
    chunks.extend([f"dataset summary images={len(coco['images'])} annotations={len(coco['annotations'])}",
                   "Dataset labels were proposed by Grounding DINO and were not all manually verified."])
    return chunks


def build_index():
    from sentence_transformers import SentenceTransformer
    chunks=evidence_chunks(); model=SentenceTransformer(MODEL_NAME)
    vectors=model.encode(chunks,normalize_embeddings=True,show_progress_bar=True)
    INDEX.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(INDEX,chunks=np.asarray(chunks),vectors=vectors)
    print(f"Indexed {len(chunks)} evidence chunks at {INDEX}")


def retrieve(query,k=5):
    from sentence_transformers import SentenceTransformer
    data=np.load(INDEX,allow_pickle=True); model=SentenceTransformer(MODEL_NAME)
    q=model.encode([query],normalize_embeddings=True)[0]
    idx=np.argsort(data["vectors"]@q)[::-1][:k]
    return [str(data["chunks"][i]) for i in idx]


def audit_small_boxes(min_area=256):
    coco=json.loads(ANN.read_text(encoding="utf-8")); small=[]
    for a in coco["annotations"]:
        area=float(a.get("area",a["bbox"][2]*a["bbox"][3]))
        if area<min_area: small.append({"image_id":a["image_id"],"annotation_id":a["id"],"area_px":round(area,2),"bbox":a["bbox"],"dino_score":a.get("score")})
    return {"threshold_area_px":min_area,"small_box_count":len(small),"total_boxes":len(coco["annotations"]),"examples":small[:20]}


def audit_class_balance():
    coco=json.loads(ANN.read_text(encoding="utf-8")); cats={c["id"]:c["name"] for c in coco["categories"]}
    counts={name:0 for name in cats.values()}
    for a in coco["annotations"]: counts[cats.get(a["category_id"],str(a["category_id"]))]+=1
    total=sum(counts.values()); return {"box_count_by_class":counts,"total_boxes":total,"class_share":{k:(v/total if total else 0) for k,v in counts.items()}}


def audit_image_coverage():
    coco=json.loads(ANN.read_text(encoding="utf-8")); counts={im["id"]:0 for im in coco["images"]}
    for ann in coco["annotations"]: counts[ann["image_id"]]=counts.get(ann["image_id"],0)+1
    values=list(counts.values()); lookup={im["id"]:im["file_name"] for im in coco["images"]}
    ordered=sorted(counts.items(),key=lambda x:(-x[1],x[0]))
    return {"image_count":len(values),"images_without_boxes":[lookup[i] for i,n in counts.items() if n==0],
            "min_boxes_per_image":min(values) if values else 0,"max_boxes_per_image":max(values) if values else 0,
            "median_boxes_per_image":float(np.median(values)) if values else 0,
            "highest_box_count_examples":[{"file":lookup[i],"boxes":n} for i,n in ordered[:10]]}


TOOLS=[
 {"type":"function","name":"audit_small_boxes","description":"Count boxes smaller than an area threshold in pixels squared and return examples.","parameters":{"type":"object","properties":{"min_area":{"type":"number","default":256}},"required":[]}},
 {"type":"function","name":"audit_class_balance","description":"Calculate annotation counts and class shares from COCO JSON.","parameters":{"type":"object","properties":{},"required":[]}},
 {"type":"function","name":"audit_image_coverage","description":"Report images without boxes and the per-image annotation count distribution.","parameters":{"type":"object","properties":{},"required":[]}},
]


def ask(query):
    from google import genai
    load_local_env()
    key=os.getenv("GEMINI_API_KEY")
    if not key: raise SystemExit("Set GEMINI_API_KEY (create a key in Google AI Studio; free tier availability/limits apply).")
    client=genai.Client(api_key=key); evidence=retrieve(query)
    prompt=("You audit an image dataset. Use a Python tool for numeric claims. Ground your response in retrieved evidence and tool results. "
            "State that labels were auto-generated when relevant.\n\nQuestion: "+query+"\nRetrieved evidence:\n"+"\n".join(evidence))
    model=os.getenv("GEMINI_MODEL","gemini-3.5-flash-lite")
    generation_config={"thinking_level":"low"}
    interaction=client.interactions.create(model=model,input=prompt,tools=TOOLS,
                                           generation_config=generation_config,timeout=120)
    handlers={"audit_small_boxes":audit_small_boxes,"audit_class_balance":audit_class_balance,"audit_image_coverage":audit_image_coverage}
    for _ in range(4):
        function_results=[]
        for step in interaction.steps:
            if step.type!="function_call": continue
            args=step.arguments or {}
            if isinstance(args,str): args=json.loads(args)
            result=handlers[step.name](**args) if step.name=="audit_small_boxes" else handlers[step.name]()
            print(f"TOOL {step.name}: {json.dumps(result)}")
            function_results.append({"type":"function_result","name":step.name,"call_id":step.id,
                                    "result":{"content":[{"type":"text","text":json.dumps(result)}]}})
        if not function_results: break
        interaction=client.interactions.create(model=model,previous_interaction_id=interaction.id,
                                               input=function_results,tools=TOOLS,
                                               generation_config=generation_config,timeout=120)
    print(interaction.output_text)


def main():
    p=argparse.ArgumentParser(); p.add_argument("--build-index",action="store_true"); p.add_argument("--query"); p.add_argument("--demo",action="store_true"); a=p.parse_args()
    if a.build_index: build_index(); return
    if not INDEX.exists(): raise SystemExit("Run --build-index first")
    if a.demo:
        for q in ["Are any bounding boxes suspiciously small?", "Which images have no boxes, and what does box coverage look like?"]:
            print("\nUSER:",q); ask(q)
    elif a.query: ask(a.query)
    else: p.error("Use --build-index, --demo, or --query")

if __name__=="__main__": main()
