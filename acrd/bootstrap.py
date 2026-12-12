import argparse,json
import numpy as np
import pandas as pd
N_BOOT=10000
def interval(left,right,group,sizes):
    def totals(method):
        return np.stack([np.bincount(group, weights=z, minlength=len(sizes)) for z in method])
    a=totals(left)
    b=totals(right)
    n=len(sizes)
    rng=np.random.default_rng(0)
    boot=np.empty(N_BOOT)
    def sample_seeds(n_seeds,batch):
        if n_seeds==1:
            return np.ones((batch,1))
        ids=rng.integers(n_seeds,size=(batch,n_seeds))
        return (ids[:,:,None]==np.arange(n_seeds)).mean(1)
    for start in range(0,N_BOOT,64):
        stop=min(start+64,N_BOOT)
        width=stop-start
        values=sample_seeds(len(a),width)@a-sample_seeds(len(b),width)@b
        drawn=rng.integers(n,size=(width,n))
        boot[start:stop]=np.take_along_axis(values,drawn,1).sum(1)/sizes[drawn].sum(1)
    point=(left.mean()-right.mean())*100
    lo,hi=np.quantile(boot,[.025,.975])*100
    return point,lo,hi
def main():
    p=argparse.ArgumentParser();p.add_argument("--left",nargs="+",required=True);p.add_argument("--right",nargs="+",required=True)
    p.add_argument("--datasets",nargs="+",required=True);p.add_argument("--cluster",action="store_true");p.add_argument("--output",required=True)
    a=p.parse_args()
    def read(paths):
        frames=[pd.read_csv(p,dtype={"image_id":str,"photo_id":str}).query("dataset in @a.datasets").sort_values(["dataset","image_id"]).reset_index(drop=True) for p in paths]
        for f in frames[1:]:
            assert frames[0][["dataset","image_id","label"]].equals(f[["dataset","image_id","label"]])
        return frames
    l,r=read(a.left),read(a.right)
    assert l[0][["dataset","image_id","label"]].equals(r[0][["dataset","image_id","label"]])
    f=l[0];keys=(f.dataset+"/"+f.photo_id).to_numpy() if a.cluster else np.arange(len(f))
    group=np.unique(keys,return_inverse=True)[1];sizes=np.bincount(group)
    d,lo,hi=interval(np.stack([f.correct for f in l]),np.stack([f.correct for f in r]),group,sizes)
    with open(a.output,"x") as h:json.dump(dict(delta_pp=d,ci95_low_pp=lo,ci95_high_pp=hi,repetitions=N_BOOT,seed=0),h,indent=2)
