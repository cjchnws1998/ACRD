import argparse,json,time,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from .data import bank
from .models import create,core,forward_train,teacher_outputs
from .degradation import batch_input
from .losses import feature_loss,kl_loss,total_loss
def main():
    p=argparse.ArgumentParser()
    for k in ("config","upstream","anchor","output"):p.add_argument("--"+k,required=True)
    p.add_argument("--train",nargs="+",required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--method",choices=["plain_ft","kd_only","deg_only","acrd","l2sp","lwf","replay","lora","plain_ft_perm","acrd_perm","kd_ltr_loss","kd_ltr_loss_degradation"],default="acrd")
    p.add_argument("--replay",nargs="+");p.add_argument("--max-steps",type=int);p.add_argument("--device",default="cuda")
    cache_option=p.add_mutually_exclusive_group()
    cache_option.add_argument("--cache-teacher",dest="cache_teacher",action="store_true")
    cache_option.add_argument("--no-cache-teacher",dest="cache_teacher",action="store_false")
    p.set_defaults(cache_teacher=True)
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text())
    dest=Path(a.output);dest.mkdir(parents=True,exist_ok=False)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    net=create(cfg,a.upstream,a.anchor,a.device)
    mentor=create(cfg,a.upstream,a.anchor,a.device).eval().requires_grad_(False)
    base={k:v.detach().clone() for k,v in core(net,cfg).named_parameters()}
    ids,labels,low,high=bank(a.train,True,True)
    if not a.max_steps and len(labels)!=17237:
        raise ValueError(f"Expected 17237 training pairs, found {len(labels)}")
    torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    distill=a.method in ("kd_only","acrd","lwf","acrd_perm")
    deg=a.method in ("deg_only","acrd","acrd_perm","kd_ltr_loss_degradation")
    cfg["permutation"]=a.method.endswith("_perm")
    if cfg["recognizer"]=="parseq":
        net.eval()
        for b in net.model.encoder.blocks[-4:]:b.train()
        groups=[{"params":[p for n,p in net.model.named_parameters() if n.startswith(tuple(f"encoder.blocks.{i}." for i in range(8,12)))],"lr":cfg["lr"]},
                {"params":[p for n,p in net.model.named_parameters() if not n.startswith(tuple(f"encoder.blocks.{i}." for i in range(8,12)))],"lr":cfg["other_lr"]}]
        if a.method=="lora":
            from .lora import attach
            attach(net);groups=[{"params":[p for p in net.parameters() if p.requires_grad],"lr":cfg["lora_lr"]}]
    else: net.train();groups=[{"params":net.parameters(),"lr":cfg["lr"]}]
    criterion=None
    if a.method.startswith("kd_ltr_loss"):
        from loss.DistillLoss import PARSeq_distill_loss
        criterion=PARSeq_distill_loss(None).to(a.device)
        groups.append({"params":criterion.parameters(),"lr":1e-4})
    opt=torch.optim.AdamW(groups,betas=tuple(cfg["betas"]),weight_decay=cfg["weight_decay"])
    scaler=torch.amp.GradScaler("cuda",enabled=cfg["amp"],init_scale=16384)
    if cfg["recognizer"]=="parseq":
        net.rng=np.random.default_rng(np.random.SeedSequence([a.seed,4951]))
    plan=np.random.default_rng(a.seed);steps=0;history=[]
    replay=bank(a.replay) if a.method=="replay" and a.replay else None
    if a.method=="replay" and replay is None:raise ValueError("--replay is required; validate split separation before training")
    cached=None;cache_info={"enabled":False}
    if distill and a.cache_teacher:
        from .teacher_cache import cache_teacher
        cached_h,cached_z,cache_info=cache_teacher(mentor,low if a.method=="lwf" else high,labels,cfg,a.device)
        cached=(cached_h,cached_z);cache_info["enabled"]=True
        mentor.to("cpu");torch.cuda.empty_cache()
    with ThreadPoolExecutor(max_workers=4) as pool:
      for epoch in range(cfg["epochs"]):
        tick=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for offset in range(0,len(labels),64):
            selected=plan_order[offset:offset+64] if offset else None
            if offset==0:plan_order=plan.permutation(len(labels));selected=plan_order[:64]
            raw=low[selected].copy()
            if deg:
                pos,mod=batch_input(selected,high,epoch,a.seed,True,pool)
                if mod is not None:raw[pos]=mod
            groups_data=[(raw,high[selected],[labels[i] for i in selected])]
            if replay:
                ri=plan.integers(len(replay[1]),size=64)
                groups_data.append((replay[2][ri],replay[2][ri],[replay[1][i] for i in ri]))
            opt.zero_grad(set_to_none=True)
            for raw,hr,ys in groups_data:
              for left in range(0,len(ys),cfg["microbatch"]):
                right=min(left+cfg["microbatch"],len(ys));sub=ys[left:right]
                x=torch.as_tensor(raw[left:right],device=a.device)
                with torch.autocast("cuda",enabled=cfg["amp"],dtype=torch.float16):
                    h,z,valid,ce=forward_train(net,x,sub,cfg);loss=ce
                    if criterion is not None:
                        from .kd_control import objective
                        from .losses import make_targets
                        t,lens=make_targets(net,sub,a.device)
                        t=t[:,:int(lens.max())+1]
                        loss=objective(net,mentor,criterion,x,torch.as_tensor(hr[left:right],device=a.device),t,steps)
                    if distill:
                        if cached is not None:
                            ix=torch.as_tensor(selected[left:right],dtype=torch.long)
                            ht=cached[0].index_select(0,ix).to(a.device)
                            zt=cached[1].index_select(0,ix)[:,:z.shape[1]].to(a.device)
                        else:
                            tx=x if a.method=="lwf" else torch.as_tensor(hr[left:right],device=a.device)
                            with torch.no_grad():ht,zt=teacher_outputs(mentor,tx,sub,cfg)
                            zt=zt[:,:z.shape[1]]
                        # Eq. (3); accumulation restores token/image reductions below.
                        loss=total_loss(ce,feature_loss(h,ht),kl_loss(z,zt,valid))
                    if a.method=="l2sp":
                        loss=loss+cfg["l2sp"]*sum((p-base[n]).square().sum() for n,p in core(net,cfg).named_parameters())
                    # Restore token-weighted OCR/KL and image-weighted feature reduction.
                    weight=sum(len(s)+1 for s in sub)/sum(len(s)+1 for s in ys)
                    if distill:
                        loss=weight*(ce+.5*kl_loss(z,zt,valid))+.5*len(sub)/len(ys)*feature_loss(h,ht)
                    else:loss=weight*loss
                    loss=loss*sum(len(s)+1 for s in ys)/sum(len(z)+1 for _,_,zs in groups_data for z in zs)
                scaler.scale(loss).backward()
            scaler.step(opt);scaler.update();steps+=1
            if a.max_steps and steps>=a.max_steps:break
        torch.cuda.synchronize()
        history.append({"epoch":epoch+1,"seconds":time.perf_counter()-tick,"peak_MiB":torch.cuda.max_memory_allocated()/2**20,"last_loss":float(loss.detach())})
        if a.max_steps and steps>=a.max_steps:break
    if a.method=="lora":
        from torch.nn.utils import parametrize
        for _,module,key in [(n,m,k) for n,m in net.model.named_modules() for k in ("weight","in_proj_weight") if parametrize.is_parametrized(m,k)]:
            parametrize.remove_parametrizations(module,key,leave_parametrized=True)
    torch.save({k:v.detach().cpu() for k,v in core(net,cfg).state_dict().items()},dest/"last.pt")
    (dest/"training.json").write_text(json.dumps({"seed":a.seed,"method":a.method,"steps":steps,"teacher_cache":cache_info,"config":cfg,"history":history},indent=2))
