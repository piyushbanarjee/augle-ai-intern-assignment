"""Run the saved custom CNN on one image and write a box-overlay preview."""
import argparse
from pathlib import Path
import cv2
import torch
from train import TinyGridDetector, decode

def main():
    p=argparse.ArgumentParser(); p.add_argument("image"); p.add_argument("--checkpoint",default="runs/default/best.pt"); p.add_argument("--output",default="runs/prediction.jpg"); p.add_argument("--threshold",type=float,default=.25); a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved=torch.load(a.checkpoint,map_location=device,weights_only=True); size=saved["image_size"]
    model=TinyGridDetector(saved["grid"]).to(device); model.load_state_dict(saved["state_dict"]); model.eval()
    im=cv2.imread(a.image)
    if im is None: raise SystemExit(f"Could not open image: {a.image}")
    h,w=im.shape[:2]; rgb=cv2.cvtColor(cv2.resize(im,(size,size)),cv2.COLOR_BGR2RGB)
    x=torch.from_numpy(rgb).permute(2,0,1).float().div(255).sub(.5).div(.5).unsqueeze(0).to(device)
    with torch.inference_mode(): pred=model(x)[0].cpu()
    sx,sy=w/size,h/size
    for x0,y0,bw,bh,score in decode(pred,size,a.threshold):
        p1=(int(x0*sx),int(y0*sy)); p2=(int((x0+bw)*sx),int((y0+bh)*sy))
        cv2.rectangle(im,p1,p2,(0,0,255),2); cv2.putText(im,f"arm {score:.2f}",(p1[0],max(20,p1[1]-5)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(out),im)
    print(f"Saved {out}; device={device}")

if __name__=="__main__": main()
