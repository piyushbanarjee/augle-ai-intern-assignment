"""COCO box dataset and box-aware OpenCV preprocessing."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class CocoBoxDataset(Dataset):
    def __init__(self, annotation_file, image_dir, image_size=256, augment=False):
        self.annotation_file = Path(annotation_file)
        self.image_dir = Path(image_dir)
        self.image_size = image_size
        self.augment = augment
        coco = json.loads(self.annotation_file.read_text(encoding="utf-8"))
        self.images = coco["images"]
        self.by_image = {im["id"]: [] for im in self.images}
        for ann in coco["annotations"]:
            self.by_image.setdefault(ann["image_id"], []).append(ann)

    def __len__(self): return len(self.images)

    def __getitem__(self, index):
        meta = self.images[index]
        image = cv2.imread(str(self.image_dir / meta["file_name"]))
        if image is None: raise FileNotFoundError(self.image_dir / meta["file_name"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        boxes = np.array([a["bbox"] for a in self.by_image.get(meta["id"], [])], dtype=np.float32).reshape(-1, 4)
        sx, sy = self.image_size / w, self.image_size / h
        boxes[:, [0, 2]] *= sx; boxes[:, [1, 3]] *= sy
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        if self.augment and np.random.rand() < 0.5:
            image = cv2.flip(image, 1)
            if len(boxes): boxes[:, 0] = self.image_size - (boxes[:, 0] + boxes[:, 2])
        if self.augment and np.random.rand() < 0.25:
            angle = float(np.random.uniform(-8, 8)); scale = float(np.random.uniform(.92, 1.08))
            matrix = cv2.getRotationMatrix2D((self.image_size/2, self.image_size/2), angle, scale)
            image = cv2.warpAffine(image, matrix, (self.image_size, self.image_size), borderMode=cv2.BORDER_REFLECT_101)
            if len(boxes):
                corners = np.stack([boxes[:, [0,1]], boxes[:, [0,1]] + boxes[:, [2,0]],
                                    boxes[:, [0,1]] + boxes[:, [0,3]], boxes[:, [0,1]] + boxes[:, [2,3]]], axis=1)
                ones = np.ones((*corners.shape[:2], 1), dtype=np.float32)
                warped = np.concatenate([corners, ones], axis=2) @ matrix.T
                lo, hi = warped.min(axis=1), warped.max(axis=1)
                boxes = np.concatenate([lo, hi-lo], axis=1)
                boxes[:, [0,2]] = np.clip(boxes[:, [0,2]], 0, self.image_size)
                boxes[:, [1,3]] = np.clip(boxes[:, [1,3]], 0, self.image_size)
                boxes[:, 2] = np.minimum(boxes[:,2], self.image_size-boxes[:,0])
                boxes[:, 3] = np.minimum(boxes[:,3], self.image_size-boxes[:,1])
                boxes = boxes[(boxes[:,2] > 2) & (boxes[:,3] > 2)]
        tensor = torch.from_numpy(image.copy()).permute(2,0,1).float().div_(255.0)
        tensor = (tensor - 0.5) / 0.5
        return tensor, torch.as_tensor(boxes, dtype=torch.float32), meta["id"]


def detection_collate(batch):
    images, boxes, ids = zip(*batch)
    return torch.stack(images), list(boxes), list(ids)
