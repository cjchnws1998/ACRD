import argparse,json,csv
from pathlib import Path
import torch
from .models import create,predict
from .data import evaluation
def main():
    p=argparse.ArgumentParser()
    for key in ("config","upstream","weights","datasets","output"):p.add_argument("--"+key,required=True)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--limit",type=int);p.add_argument("--device",default="cuda")
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text());net=create(cfg,a.upstream,a.weights,a.device)
    sites=json.loads(Path(a.datasets).read_text());dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open("x",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["dataset","image_id","photo_id","seed","label","prediction","correct"])
        for name,entry in sites.items():
            rows=list(evaluation(entry))
            if not a.limit and len(rows)!=entry["expected"]:raise ValueError((name,len(rows),entry["expected"]))
            rows=rows[:a.limit] if a.limit else rows
            for start in range(0,len(rows),64):
                batch=rows[start:start+64]
                y=predict(net,torch.as_tensor(__import__("numpy").stack([r[3] for r in batch]),device=a.device),cfg)
                for r,yp in zip(batch,y):w.writerow([name,r[0],r[1],a.seed,r[2],yp,int(r[2]==yp)])
