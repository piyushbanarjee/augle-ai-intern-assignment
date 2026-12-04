"""Collect Wikimedia Commons images with Playwright and annotate with Grounding DINO.

Usage: python collect_and_annotate.py --max-images 150
The Commons API is navigated through Playwright; images and per-file license/source
metadata are downloaded and retained in data/metadata.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlencode, urlsplit

from PIL import Image

ROOT = Path(__file__).parent
IMG_DIR = ROOT / "data" / "images"
ANN_DIR = ROOT / "data" / "annotations"
API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
CATEGORIES = [
    "Category:Industrial robots", "Category:Robot arms", "Category:ABB robots",
    "Category:Fanuc robots", "Category:Welding robots", "Category:Dobot",
    "Category:Selective Compliance Assembly Robot Arm",
]
PROMPT = "industrial robotic arm. robot arm."
CHECKPOINT = "IDEA-Research/grounding-dino-tiny"


def api_url(params):
    return API + "?" + urlencode({**params, "format": "json"})


def save_metadata(saved):
    out = ROOT / "data" / "metadata.csv"
    if not saved: return
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(saved[0]))
        writer.writeheader(); writer.writerows(saved)


def nms_xyxy(boxes, scores, iou_threshold=0.60, max_detections=10):
    """Greedy score-ordered NMS to suppress duplicate DINO proposals."""
    order = sorted(range(len(boxes)), key=lambda i: float(scores[i]), reverse=True)
    keep = []
    while order and len(keep) < max_detections:
        best = order.pop(0); keep.append(best)
        x1, y1, x2, y2 = boxes[best]
        area = max(0, x2-x1) * max(0, y2-y1)
        remaining = []
        for idx in order:
            a1, b1, a2, b2 = boxes[idx]
            iw = max(0, min(x2,a2)-max(x1,a1)); ih = max(0, min(y2,b2)-max(y1,b1))
            inter = iw*ih; other = max(0,a2-a1)*max(0,b2-b1)
            overlap = inter/max(1e-9,area+other-inter)
            if overlap <= iou_threshold: remaining.append(idx)
        order = remaining
    return keep


async def commons_files(page, max_images):
    """Walk selected Commons categories and return file metadata via MediaWiki API."""
    categories = list(CATEGORIES)
    seen_categories, seen_titles, titles = set(), set(), []
    while categories and len(titles) < max_images * 3:
        category = categories.pop(0)
        if category in seen_categories:
            continue
        seen_categories.add(category)
        print(f"Scanning Commons category {len(seen_categories)}: {category}", flush=True)
        cont = {}
        while True:
            params = {"action": "query", "list": "categorymembers", "cmtitle": category,
                      "cmtype": "file|subcat", "cmlimit": "500", **cont}
            await page.goto(api_url(params), wait_until="domcontentloaded")
            result = json.loads(await page.locator("body").inner_text())
            for item in result.get("query", {}).get("categorymembers", []):
                if item["ns"] == 6:
                    if item["title"] not in seen_titles:
                        seen_titles.add(item["title"])
                        titles.append(item["title"])
                elif item["ns"] == 14 and len(seen_categories) < 80:
                    categories.append(item["title"])
            cont = result.get("continue", {})
            if not cont or len(titles) >= max_images * 3:
                break
        await page.wait_for_timeout(80)

    records, seen_urls = [], set()
    # Batch file metadata requests to keep the request count low.
    for start in range(0, min(len(titles), max_images * 4), 40):
        batch = titles[start:start + 40]
        params = {"action": "query", "titles": "|".join(batch), "prop": "imageinfo",
                  "iiprop": "url|size|extmetadata", "iiurlwidth": "1800"}
        await page.goto(api_url(params), wait_until="domcontentloaded")
        data = json.loads(await page.locator("body").inner_text())
        for obj in data.get("query", {}).get("pages", {}).values():
            info = (obj.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            url = info.get("thumburl") or info.get("url")
            if not url or info.get("width", 0) < 640 or info.get("height", 0) < 400:
                continue
            if not re.search(r"\.(jpe?g|png|webp)$", url.split("?")[0], re.I):
                continue
            if url in seen_urls:
                continue
            seen_urls.add(url)
            records.append({
                "title": obj["title"], "file_page": "https://commons.wikimedia.org/wiki/" + obj["title"].replace(" ", "_"),
                "image_url": url, "author": meta.get("Artist", {}).get("value", ""),
                "license": meta.get("LicenseShortName", {}).get("value", ""),
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                "width": info.get("width"), "height": info.get("height"),
            })
            # Keep spare candidates so failed/duplicate downloads do not leave the
            # final collection short when Commons has enough usable files.
            if len(records) >= max_images * 2:
                return records
    return records


async def openverse_files(page, max_images):
    """Find high-resolution images across multiple providers.

    This fallback uses Openverse's public catalog through Playwright. It records
    the reported license and skips Wikimedia-hosted items while Commons' image
    CDN is returning 429s; license terms are metadata, not a collection gate.
    """
    queries = [
        "industrial robot arm", "robotic arm manufacturing",
        "robot arm assembly line", "industrial robot manipulators",
        "factory robot arms", "robot arm production line",
    ]
    seen_urls, records = set(), []
    for query in queries:
        page_number = 1
        while True:
            params = {"q": query, "page_size": 20, "page": page_number, "format": "json"}
            response = await page.goto(OPENVERSE_API + "?" + urlencode(params), wait_until="domcontentloaded")
            if response is None or not response.ok:
                print(f"Openverse request failed for '{query}' page {page_number}: "
                      f"HTTP {response.status if response else 'no response'}", flush=True)
                break
            data = await response.json()
            if page_number == 1:
                print(f"Openverse '{query}': {data.get('result_count', 0)} licensed candidates", flush=True)
            for item in data.get("results", []):
                url = item.get("url", "")
                license_code = item.get("license", "").lower()
                suffix = Path(urlsplit(url).path).suffix.lower()
                if (not url or url in seen_urls or
                        suffix not in {".jpg", ".jpeg", ".png", ".webp"} or
                        int(item.get("width") or 0) < 640 or int(item.get("height") or 0) < 400 or
                        item.get("source") == "wikimedia"):
                    continue
                seen_urls.add(url)
                records.append({
                    "title": item.get("title", "Untitled"),
                    "file_page": item.get("foreign_landing_url") or item.get("detail_url", ""),
                    "image_url": url,
                    "author": item.get("creator", ""),
                    "license": f"CC {license_code.upper()} {item.get('license_version', '')}".strip(),
                    "license_url": item.get("license_url", ""),
                    "width": item.get("width"), "height": item.get("height"),
                    "provider": item.get("source", ""),
                    "attribution": item.get("attribution", ""),
                })
                if len(records) >= max_images * 2:
                    return records
            if page_number >= data.get("page_count", 1) or not data.get("results"):
                break
            page_number += 1
    return records


async def collect(max_images, source="commons"):
    from playwright.async_api import async_playwright
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        page.set_default_navigation_timeout(20000)
        await page.set_extra_http_headers({"Accept": "application/json"})
        rows = (await openverse_files(page, max_images) if source == "openverse"
                else await commons_files(page, max_images))
        print(f"Candidate high-resolution files with license metadata: {len(rows)}")
        saved = []
        seen_hashes = set()
        for idx, row in enumerate(rows, 1):
            if len(saved) >= max_images: break
            path = None
            try:
                suffix = Path(urlsplit(row["image_url"]).path).suffix.lower()
                if suffix == ".jpeg": suffix = ".jpg"
                path = IMG_DIR / f"{source}_{idx:04d}{suffix}"
                if path.exists():
                    with Image.open(path) as im:
                        if im.width < 640 or im.height < 400: raise ValueError("existing image is below minimum dimensions")
                        im.verify()
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    if digest in seen_hashes: continue
                    seen_hashes.add(digest)
                    row["file_name"] = path.name; row["image_id"] = len(saved) + 1; saved.append(row)
                    save_metadata(saved)
                    print(f"Reuse {len(saved)}/{max_images}: {path.name}")
                    continue
                response = None
                for attempt in range(2):
                    response = await page.request.get(row["image_url"], timeout=30000,
                        headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/136.0 Safari/537.36"})
                    if response.ok: break
                    if response.status == 429:
                        try: delay = max(2, int(response.headers.get("retry-after", "30")))
                        except ValueError: delay = 30
                        print(f"Rate limited; waiting {delay}s")
                        await page.wait_for_timeout(delay * 1000)
                    elif attempt < 2: await page.wait_for_timeout(500 * (attempt + 1))
                if not response or not response.ok:
                    print(f"HTTP {response.status if response else 'no response'}: {row['title']}")
                    continue
                body = await response.body()
                digest = hashlib.sha256(body).hexdigest()
                if digest in seen_hashes:
                    path.unlink(missing_ok=True)
                    continue
                path.write_bytes(body)
                with Image.open(path) as im:
                    if im.width < 640 or im.height < 400:
                        path.unlink(missing_ok=True)
                        raise ValueError("downloaded image is below minimum dimensions")
                    im.verify()
                seen_hashes.add(digest)
                row["file_name"] = path.name
                row["image_id"] = len(saved) + 1
                saved.append(row)
                save_metadata(saved)
                print(f"Downloaded {len(saved)}/{max_images}: {path.name}")
                await page.wait_for_timeout(350)
            except Exception as exc:
                if path and path.exists() and path.name not in {item.get("file_name") for item in saved}:
                    path.unlink(missing_ok=True)
                print(f"Skip {row['title']}: {exc}")
        await browser.close()
    with (ROOT / "data" / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(saved[0]) if saved else ["title"])
        writer.writeheader(); writer.writerows(saved)
    if len(saved) < max_images:
        raise RuntimeError(f"Only collected {len(saved)} valid images; required {max_images}. Expand category/search scope.")
    return saved


def annotate(rows, box_threshold=0.28, text_threshold=0.22):
    """Run pretrained Grounding DINO; write predictions into COCO detection JSON."""
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(CHECKPOINT)
    # Smaller edge lengths reduce CPU/GPU inference time while boxes are mapped
    # back to each image's original dimensions by post_process below.
    processor.image_processor.size = {"shortest_edge": 640, "longest_edge": 1024}
    model = AutoModelForZeroShotObjectDetection.from_pretrained(CHECKPOINT).to(device).eval()
    images, annotations, review_rows, ann_id = [], [], [], 1
    license_map, license_rows, preview_tiles = {}, [], []
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    partial_path = ANN_DIR / "instances.partial.json"
    for image_index, row in enumerate(rows, 1):
        print(f"Grounding DINO {image_index}/{len(rows)}: {row['file_name']}", flush=True)
        image_path = IMG_DIR / row["file_name"]
        image = Image.open(image_path).convert("RGB")
        lic_name, lic_url = row.get("license", "unknown") or "unknown", row.get("license_url", "")
        lic_key = (lic_name, lic_url)
        if lic_key not in license_map:
            license_map[lic_key] = len(license_map) + 1
            license_rows.append({"id": license_map[lic_key], "name": lic_name, "url": lic_url})
        images.append({"id": row["image_id"], "file_name": row["file_name"], "width": image.width, "height": image.height,
                       "license": license_map[lic_key], "source_url": row.get("file_page", ""), "author": row.get("author", "")})
        inputs = processor(images=image, text=PROMPT, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**inputs)
        pred = processor.post_process_grounded_object_detection(
            out, inputs.input_ids, box_threshold=box_threshold, text_threshold=text_threshold,
            target_sizes=[(image.height, image.width)])[0]
        drawn = image.copy()
        from PIL import ImageDraw
        draw = ImageDraw.Draw(drawn)
        raw_boxes = pred["boxes"].cpu().tolist(); raw_scores = pred["scores"].cpu().tolist()
        keep = nms_xyxy(raw_boxes, raw_scores)
        for index in keep:
            box, score = raw_boxes[index], raw_scores[index]
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            annotation_id = ann_id
            annotations.append({"id": annotation_id, "image_id": row["image_id"], "category_id": 1,
                                "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1),
                                "iscrowd": 0, "score": float(score)})
            ann_id += 1
            area_ratio = ((x2-x1)*(y2-y1)) / (image.width * image.height)
            reasons = []
            if score < box_threshold + 0.10: reasons.append("near_score_threshold")
            if area_ratio < 0.001: reasons.append("very_small_box")
            if area_ratio > 0.90: reasons.append("covers_nearly_whole_image")
            for reason in reasons:
                review_rows.append({"image_file": row["file_name"], "source_url": row.get("file_page", ""),
                                    "annotation_id": annotation_id, "score": round(float(score), 4),
                                    "bbox_xyxy": [round(v, 1) for v in [x1, y1, x2, y2]], "reason": reason})
            draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, image.width//500))
            draw.text((x1, max(0, y1-18)), f"arm {score:.2f}", fill="red")
        if not len(pred["boxes"]):
            review_rows.append({"image_file": row["file_name"], "source_url": row.get("file_page", ""),
                                "annotation_id": "", "score": "", "bbox_xyxy": "", "reason": "no_detections"})
        drawn.thumbnail((320, 240))
        preview_tiles.append(drawn.copy())
        if image_index % 10 == 0:
            partial = {"info": {"description": "Partial auto-annotations; do not use as a completed dataset."},
                       "licenses": license_rows, "images": images, "annotations": annotations,
                       "categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "robot"}]}
            partial_path.write_text(json.dumps(partial), encoding="utf-8")
    coco = {"info": {"description": "Industrial robotic arm auto-annotations; DINO scores are proposal scores, not ground truth."},
            "licenses": license_rows, "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "robot"}]}
    (ANN_DIR / "instances.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    review_path = ANN_DIR / "review_queue.csv"
    fields = ["image_file", "source_url", "annotation_id", "score", "bbox_xyxy", "reason"]
    with review_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(review_rows)
    if preview_tiles:
        from PIL import ImageDraw
        (ROOT / "runs").mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (4*320, 3*260), "white")
        for i, tile in enumerate(preview_tiles[:12]):
            x, y = (i%4)*320, (i//4)*260
            sheet.paste(tile, (x, y+20))
            ImageDraw.Draw(sheet).text((x+4, y+3), rows[i]["file_name"], fill="black")
        sheet.save(ROOT / "runs" / "annotation_contact_sheet.jpg", quality=88)
    zero_images = sum(1 for image in images if not any(a["image_id"] == image["id"] for a in annotations))
    print(f"COCO saved: {len(images)} images, {len(annotations)} proposed boxes; "
          f"{zero_images} images without boxes; {len(review_rows)} risk/no-detection review flags at {review_path}")


def validate(coco_path):
    coco = json.loads(Path(coco_path).read_text(encoding="utf-8"))
    ids = {im["id"] for im in coco["images"]}
    errors = []
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        im = next((v for v in coco["images"] if v["id"] == ann["image_id"]), None)
        if im is None or ann["image_id"] not in ids or w <= 0 or h <= 0 or x < 0 or y < 0 or x+w > im["width"]+1 or y+h > im["height"]+1:
            errors.append(ann["id"])
    if errors: raise ValueError(f"Invalid annotations: {errors[:10]}")
    print(f"COCO validation passed: {len(ids)} images, {len(coco['annotations'])} valid boxes")


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-images", type=int, default=150)
    parser.add_argument("--source", choices=("commons", "openverse"), default="commons",
                        help="Openverse fallback searches multiple openly licensed providers; Wikimedia-hosted results are skipped.")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--annotate-only", action="store_true")
    parser.add_argument("--box-threshold", type=float, default=0.28)
    parser.add_argument("--text-threshold", type=float, default=0.22)
    args = parser.parse_args()
    import asyncio
    if args.annotate_only:
        with (ROOT / "data" / "metadata.csv").open(encoding="utf-8", newline="") as f:
            files = list(csv.DictReader(f))
        for row in files: row["image_id"] = int(row["image_id"])
    else:
        files = asyncio.run(collect(args.max_images, args.source))
    if not args.collect_only:
        annotate(files, args.box_threshold, args.text_threshold)
        validate(ANN_DIR / "instances.json")
