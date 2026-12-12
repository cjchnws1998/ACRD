import argparse,sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from acrd.interpolation import load,interpolate
p=argparse.ArgumentParser()
for k in ("anchor","student","output"):p.add_argument("--"+k,required=True)
p.add_argument("--alpha",type=float,default=.75)
a=p.parse_args()
if Path(a.output).exists():raise FileExistsError(a.output)
torch.save(interpolate(load(a.anchor),load(a.student),a.alpha),a.output)
