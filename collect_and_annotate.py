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


async def commons_files(page, max_images):
    """Walk selected Commons categories and return file metadata via MediaWiki API."""
    categories = list(CATEGORIES)
    seen_categories, seen_titles, titles = set(), set(), []
    while categories and len(titles) < max_images * 3:
        category = categories.pop(0)
        if category in seen_categories:
            continue
        seen_categories.add(category)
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


async def collect(max_images):
    from playwright.async_api import async_playwright
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        rows = await commons_files(page, max_images)
        print(f"Candidate high-resolution files with license metadata: {len(rows)}")
        saved = []
        seen_hashes = set()
        for idx, row in enumerate(rows, 1):
            if len(saved) >= max_images: break
            try:
                suffix = Path(urlsplit(row["image_url"]).path).suffix.lower()
                if suffix == ".jpeg": suffix = ".jpg"
                path = IMG_DIR / f"commons_{idx:04d}{suffix}"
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
    model = AutoModelForZeroShotObjectDetection.from_pretrained(CHECKPOINT).to(device).eval()
    images, annotations, ann_id = [], [], 1
    license_map, license_rows, preview_tiles = {}, [], []
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    for row in rows:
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
        for box, score in zip(pred["boxes"].cpu().tolist(), pred["scores"].cpu().tolist()):
            x1, y1, x2, y2 = box
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            annotations.append({"id": ann_id, "image_id": row["image_id"], "category_id": 1,
                                "bbox": [x1, y1, x2-x1, y2-y1], "area": (x2-x1)*(y2-y1),
                                "iscrowd": 0, "score": float(score)})
            ann_id += 1
            draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, image.width//500))
            draw.text((x1, max(0, y1-18)), f"arm {score:.2f}", fill="red")
        drawn.thumbnail((320, 240))
        preview_tiles.append(drawn.copy())
    coco = {"info": {"description": "Industrial robotic arm auto-annotations; DINO scores are proposal scores, not ground truth."},
            "licenses": license_rows, "images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "industrial_robotic_arm", "supercategory": "robot"}]}
    ANN_DIR.mkdir(parents=True, exist_ok=True)
    (ANN_DIR / "instances.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    if preview_tiles:
        from PIL import ImageDraw
        (ROOT / "runs").mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (4*320, 3*260), "white")
        for i, tile in enumerate(preview_tiles[:12]):
            x, y = (i%4)*320, (i//4)*260
            sheet.paste(tile, (x, y+20))
            ImageDraw.Draw(sheet).text((x+4, y+3), rows[i]["file_name"], fill="black")
        sheet.save(ROOT / "runs" / "annotation_contact_sheet.jpg", quality=88)
    print(f"COCO saved: {len(images)} images, {len(annotations)} proposed boxes")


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
        files = asyncio.run(collect(args.max_images))
    if not args.collect_only:
        annotate(files, args.box_threshold, args.text_threshold)
        validate(ANN_DIR / "instances.json")
