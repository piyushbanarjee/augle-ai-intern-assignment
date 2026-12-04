"""Train a compact custom single-class grid detector from scratch."""
import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset import CocoBoxDataset, detection_collate

ROOT = Path(__file__).parent


class ConvBlock(nn.Sequential):
    def __init__(self, a, b, stride=1):
        super().__init__(nn.Conv2d(a,b,3,stride,1,bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True))


class TinyGridDetector(nn.Module):
    """Original small CNN, no pretrained backbone. One box per grid cell."""
    def __init__(self, grid=8):
        super().__init__(); self.grid = grid
        self.features = nn.Sequential(ConvBlock(3,16,2), ConvBlock(16,32,2), ConvBlock(32,64,2),
                                      ConvBlock(64,96,2), ConvBlock(96,128,2), nn.AdaptiveAvgPool2d((grid,grid)))
        self.head = nn.Conv2d(128, 6, 1)  # objectness, tx,ty,tw,th,class logit
    def forward(self, x): return self.head(self.features(x)).permute(0,2,3,1)


def encode_boxes(boxes, grid, size, device):
    target = torch.zeros((grid,grid,6), dtype=torch.float32, device=device)
    for box in boxes:
        x,y,w,h = (box / size).tolist()
        cx,cy=x+w/2,y+h/2; col=min(grid-1,int(cx*grid)); row=min(grid-1,int(cy*grid))
        if target[row,col,0] == 1: continue
        target[row,col] = torch.tensor([1,cx*grid-col,cy*grid-row,min(1,w),min(1,h),1], device=device)
    return target


def loss_fn(pred, target):
    obj = target[...,0] > 0
    obj_bce = nn.functional.binary_cross_entropy_with_logits(pred[...,0], target[...,0], reduction="none")
    obj_prob = pred[...,0].sigmoid()
    pt = target[...,0]*obj_prob + (1-target[...,0])*(1-obj_prob)
    alpha = target[...,0]*0.75 + (1-target[...,0])*0.25
    object_loss = (alpha * (1-pt).pow(2) * obj_bce).mean()
    if not obj.any(): return object_loss
    box_loss = nn.functional.smooth_l1_loss(pred[...,1:5][obj].sigmoid(), target[...,1:5][obj])
    cls_loss = nn.functional.binary_cross_entropy_with_logits(pred[...,5][obj], target[...,5][obj])
    return object_loss + 5.0*box_loss + cls_loss


def decode(pred, size=256, threshold=.25):
    prob = pred[...,0].sigmoid(); rows,cols = torch.where(prob >= threshold)
    out=[]; g=pred.shape[0]
    for r,c in zip(rows.tolist(),cols.tolist()):
        tx,ty,tw,th=pred[r,c,1:5].sigmoid().tolist()
        cx=(c+tx)/g*size; cy=(r+ty)/g*size; w=tw*size; h=th*size
        x1=max(0,cx-w/2); y1=max(0,cy-h/2); x2=min(size,cx+w/2); y2=min(size,cy+h/2)
        if x2>x1 and y2>y1: out.append([x1,y1,x2-x1,y2-y1,float(prob[r,c])])
    # Greedy NMS prevents the grid head from drawing many overlapping boxes
    # around one arm; cap the output to keep inference overlays interpretable.
    kept=[]
    for box in sorted(out,key=lambda z:-z[4]):
        if all(iou(box,prior) <= 0.50 for prior in kept): kept.append(box)
        if len(kept) >= 10: break
    return kept


def iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[0]+a[2],b[0]+b[2]); y2=min(a[1]+a[3],b[1]+b[3])
    inter=max(0,x2-x1)*max(0,y2-y1); return inter/max(1e-9,a[2]*a[3]+b[2]*b[3]-inter)


@torch.no_grad()
def evaluate(model, loader, device, size, threshold=.25):
    model.eval(); losses=[]; matches=pred_count=gt_count=0
    for x, boxes, _ in loader:
        x=x.to(device); pred=model(x); ts=torch.stack([encode_boxes(b,model.grid,size,device) for b in boxes])
        losses.append(loss_fn(pred,ts).item())
        for p,b in zip(pred,boxes):
            gt=b.cpu().tolist(); pd=decode(p.cpu(),size,threshold); gt_count+=len(gt); pred_count+=len(pd)
            used=set()
            for q in sorted(pd,key=lambda z:-z[4]):
                candidates=[(iou(q,g),i) for i,g in enumerate(gt) if i not in used]
                if candidates:
                    score,j=max(candidates)
                    if score>=.5: matches+=1; used.add(j)
    precision=matches/max(1,pred_count); recall=matches/max(1,gt_count)
    return sum(losses)/max(1,len(losses)), precision, recall, 2*precision*recall/max(1e-9,precision+recall)


def main(args):
    random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"); size=256; grid=8
    ann=ROOT/"data/annotations/instances.json"; imgs=ROOT/"data/images"
    base=CocoBoxDataset(ann,imgs,size,augment=False); n=len(base); ids=list(range(n)); random.shuffle(ids)
    nval=max(1,int(n*.15)); ntest=max(1,int(n*.15)) if n>=10 else 0
    train_ids=ids[nval+ntest:]; val_ids=ids[:nval]; test_ids=ids[nval:nval+ntest]
    train_ds=CocoBoxDataset(ann,imgs,size,augment=True); val_ds=CocoBoxDataset(ann,imgs,size,augment=False)
    train=DataLoader(Subset(train_ds,train_ids),batch_size=args.batch_size,shuffle=True,collate_fn=detection_collate)
    val=DataLoader(Subset(val_ds,val_ids),batch_size=args.batch_size,collate_fn=detection_collate)
    test=DataLoader(Subset(val_ds,test_ids),batch_size=args.batch_size,collate_fn=detection_collate)
    model=TinyGridDetector(grid).to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=2,factor=.5)
    out=ROOT/"runs/default"; out.mkdir(parents=True,exist_ok=True)
    writer=None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/"tensorboard"))
    except ImportError: pass
    metrics=[]; best=float("inf"); stale=0
    for epoch in range(1,args.epochs+1):
        model.train(); losses=[]
        for batch_index,(x,boxes,_) in enumerate(train):
            x=x.to(device); target=torch.stack([encode_boxes(b,grid,size,device) for b in boxes])
            opt.zero_grad(set_to_none=True); pred=model(x); loss=loss_fn(pred,target); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); losses.append(loss.item())
            if writer and batch_index == 0:
                writer.add_images("augmented_samples", (x.detach().cpu()*0.5+0.5).clamp(0,1), epoch)
        val_loss,precision,recall,f1=evaluate(model,val,device,size); train_loss=sum(losses)/max(1,len(losses)); sched.step(val_loss)
        row={"epoch":epoch,"train_loss":train_loss,"val_loss":val_loss,"precision_iou50":precision,"recall_iou50":recall,"f1_iou50":f1,"lr":opt.param_groups[0]["lr"]}; metrics.append(row)
        print(json.dumps(row))
        if writer:
            for k,v in row.items():
                if k!="epoch": writer.add_scalar(k,v,epoch)
        if val_loss < best:
            best=val_loss; stale=0; torch.save({"state_dict":model.state_dict(),"grid":grid,"image_size":size},out/"best.pt")
        else: stale+=1
        if stale>=5: break
    if writer: writer.close()
    with (out/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=metrics[0].keys()); w.writeheader(); w.writerows(metrics)
    best_state=torch.load(out/"best.pt",map_location=device,weights_only=True)
    model.load_state_dict(best_state["state_dict"])
    sweep=[]
    for threshold in [0.05,0.10,0.15,0.20,0.25,0.30,0.40,0.50]:
        _,precision,recall,f1=evaluate(model,val,device,size,threshold)
        sweep.append({"threshold":threshold,"precision_iou50":precision,"recall_iou50":recall,"f1_iou50":f1})
    chosen=max(sweep,key=lambda row:row["f1_iou50"])
    with (out/"threshold_sweep.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sweep[0].keys()); w.writeheader(); w.writerows(sweep)
    test_loss,test_precision,test_recall,test_f1=evaluate(model,test,device,size,chosen["threshold"])
    test_metrics={"split":"held-out test","confidence_threshold":chosen["threshold"],"iou_threshold":0.5,
                  "loss":test_loss,"precision":test_precision,"recall":test_recall,"f1":test_f1,
                  "note":"Reference labels are automatically generated Grounding DINO proposals."}
    (out/"test_metrics.json").write_text(json.dumps(test_metrics,indent=2),encoding="utf-8")
    print("Validation-selected threshold and held-out test:",json.dumps({"selected_threshold":chosen["threshold"],"validation":chosen,"test":test_metrics}))
    print(f"Saved best checkpoint and {len(metrics)} epoch metrics under {out}; device={device}")


if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=20); p.add_argument("--batch-size",type=int,default=4); p.add_argument("--seed",type=int,default=42)
    main(p.parse_args())
