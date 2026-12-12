"""PARSeq adaptation (Apache-2.0); ABINet components retain LICENSE_ABINET."""
import sys,json
from pathlib import Path
from types import SimpleNamespace
import torch
from .interpolation import load
from .losses import make_targets,decode_teacher_forced
def create(cfg,upstream,weight,device):
    sys.path.insert(0,str(Path(upstream).resolve()))
    if cfg["recognizer"]=="parseq":
        from strhub.models.utils import create_model
        net=create_model("parseq")
        net.model.load_state_dict(load(weight),strict=True)
        net.model.refine_iters=1
    else:
        from model.ABINet.ABINet import ABINet_model
        c=json.loads((Path(__file__).parents[1]/"configs/abinet_architecture.json").read_text())
        c["dataset_charset_path"]=str(Path(upstream)/"dataset/charset_36.txt")
        for k in ("vision","language"):c[k]=SimpleNamespace(**c[k])
        net=ABINet_model(SimpleNamespace(**c));net.load_state_dict(load(weight),strict=True)
    return net.to(device)
def core(net,cfg):return net.model if cfg["recognizer"]=="parseq" else net
def images(raw,cfg):return (raw.float()/255-.5)/.5 if cfg["recognizer"]=="parseq" else raw.float()/255
def full(net,x):
    v=net.vision(x);a=v;langs=[];aligns=[]
    for _ in range(3):
        lang=net.language(a["logits"].softmax(-1),a["pt_lengths"].clamp(2,net.max_length))
        a=net.alignment(lang["feature"],v["sematic_feat"])
        langs.append(lang["logits"]);aligns.append(a["logits"])
    return v,langs,aligns
def forward_train(net,raw,labels,cfg):
    import torch.nn.functional as F
    x=images(raw,cfg)
    if cfg["recognizer"]=="parseq":
        tokens,lens=make_targets(net,labels,x.device);n=int(lens.max())
        ctx=tokens[:,:n];y=tokens[:,1:n+1]
        causal=torch.full((n,n),float("-inf"),device=x.device).triu(1)
        padding=(ctx==net.tokenizer.pad_id)|(ctx==net.tokenizer.eos_id)
        h=net.model.encode(x);z=decode_teacher_forced(net,h,ctx,causal,padding)
        ce=F.cross_entropy(z.float().flatten(0,1),y.flatten(),ignore_index=net.tokenizer.pad_id)
        if cfg.get("permutation",False):
            from .losses import perm_ocr
            ce=perm_ocr(net,h,tokens[:,:n+1])
        return h,z,y!=net.tokenizer.pad_id,ce
    y=torch.full((len(labels),26),-100,dtype=torch.long,device=x.device)
    for i,s in enumerate(labels):
        ids=[net.charset.char_to_label[c] for c in s]+[net.charset.null_label]
        y[i,:len(ids)]=torch.tensor(ids,device=x.device)
    v,l,a=full(net,x)
    def ce(z):return F.cross_entropy(z.float().flatten(0,1),y.flatten(),ignore_index=-100)
    return v["sematic_feat"],a[-1],y!=-100,ce(v["logits"])+sum(map(ce,l))/3+sum(map(ce,a))/3
@torch.inference_mode()
def predict(net,raw,cfg):
    from .data import normalize
    net.eval()
    x=images(raw,cfg)
    if cfg["recognizer"]=="parseq":
        words,_=net.tokenizer.decode(net(x).float().softmax(-1).cpu())
    else:
        z=full(net,x)[2][-1]
        words=["".join(net.charset.label_to_char[i] for i in row).split(net.charset.null_char)[0] for row in z.argmax(-1).tolist()]
    return [normalize(w) for w in words]

@torch.no_grad()
def teacher_outputs(net,raw,labels,cfg):
    """Frozen teacher features and logits, with fixed 26-position decoding."""
    net.eval()
    x=images(raw,cfg)
    if cfg["recognizer"]=="parseq":
        tokens,_=make_targets(net,labels,x.device)
        ctx=tokens[:,:26]
        causal=torch.full((26,26),float("-inf"),device=x.device).triu(1)
        padding=(ctx==net.tokenizer.pad_id)|(ctx==net.tokenizer.eos_id)
        h=net.model.encode(x)
        return h,decode_teacher_forced(net,h,ctx,causal,padding)
    v,_,a=full(net,x)
    return v["sematic_feat"],a[-1]
