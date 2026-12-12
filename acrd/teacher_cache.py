"""Precompute frozen teacher outputs once before training, in host memory."""
import time
import torch
from .models import teacher_outputs
@torch.no_grad()
def cache_teacher(teacher,raw,labels,cfg,device,batch=64):
    started=time.perf_counter()
    features=logits=None
    for start in range(0,len(labels),batch):
        x=torch.as_tensor(raw[start:start+batch],device=device)
        with torch.autocast("cuda",enabled=cfg["amp"],dtype=torch.float16):
            h,z=teacher_outputs(teacher,x,labels[start:start+batch],cfg)
        if features is None:
            features=torch.empty((len(labels),*h.shape[1:]),dtype=h.dtype,device="cpu")
            logits=torch.empty((len(labels),*z.shape[1:]),dtype=z.dtype,device="cpu")
        features[start:start+len(h)].copy_(h.cpu())
        logits[start:start+len(z)].copy_(z.cpu())
    return features,logits,{"examples":len(labels),"seconds":time.perf_counter()-started,
                          "storage":"CPU RAM","feature_dtype":str(features.dtype),"logit_dtype":str(logits.dtype)}
