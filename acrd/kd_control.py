"""Saved full-resolution KD-LTR loss control; weights 4, 2, 0.025, 20."""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from .models import images
import heapq
import numpy as np
class Node:
    __slots__=('path','prob')
    def __init__(self,path,prob):
        self.path=path
        self.prob=prob
    def score(self):
        return self.prob/(len(self.path)+1e-6)
    def __lt__(self,other):
        return self.score()>=other.score()

def beam_vectorized(probs,alpha=.2,path_thred=.1,beam_width=3,topk=6):
    # The top-k list at each timestep is independent of active paths. Move those
    # lists to CPU once, keeping the reference queue order, cutoff and backtrace.
    n,t,c=probs.shape
    assert t<=26
    values,indices=probs.topk(beam_width)
    vs,ids=values.cpu().numpy(),indices.cpu().numpy()
    maps=np.zeros((n,t,c),dtype=np.float32)
    lengths=np.empty(n,dtype=np.int64)
    mix=np.zeros((n,1,1),dtype=np.float32)
    slots=np.arange(t)
    for i in range(n):
        queue=[Node((),1.)]
        qsize=1
        paths=[]
        while qsize<=200:
            node=heapq.heappop(queue)
            depth=len(node.path)
            if depth==t or (depth and node.path[-1]==0):
                paths.append(node)
                if len(paths)>=topk:
                    break
                continue
            for p,k in zip(vs[i,depth],ids[i,depth]):
                heapq.heappush(queue,Node((*node.path,int(k)),node.prob*float(p)))
            qsize+=beam_width-1
        if not paths:
            paths=[heapq.heappop(queue) for _ in range(topk)]
        total=np.float32(0)
        for node in sorted(paths,key=Node.score):
            length=len(node.path)
            cur=np.float32(node.prob)
            maps[i,slots,node.path+(0,)*(t-length)]+=cur
            total+=cur
        assert total>0
        maps[i]/=total
        lengths[i]=length
        if cur>=path_thred:
            mix[i]=alpha
    def on_device(x):
        return torch.as_tensor(x,device=probs.device)
    return on_device(maps),on_device(lengths),on_device(mix).expand_as(probs)

def optimized_kl(module,student,teacher,metadata):
    # Exact per-sample length-weighted reduction from the release.
    x=F.log_softmax(student/module.KD_tmp,dim=-1).clamp_min(-10)
    y=(teacher.detach()/module.KD_tmp).softmax(-1)
    seq,length,weight=beam_vectorized(y,alpha=module.alpha,path_thred=module.path_thred)
    y=weight*seq+(1-weight)*y
    losses=F.kl_div(x,y,reduction='none').sum(-1)
    mask=torch.arange(x.shape[1],device=x.device)[None,:]<length[:,None]
    return ((losses*mask).sum(1)/length).mean()

def verify_kl(loss,student_output,teacher_output,gt):
    comparisons=[]
    for student_logits,teacher_logits in zip(student_output['logits'][:2],teacher_output['logits'][:2]):
        a,b=student_logits[:4].float(),teacher_logits[:4].float()
        x=loss(a,b,gt)
        y=optimized_kl(loss,a,b,gt)
        assert torch.allclose(x,y,atol=3e-7,rtol=3e-6),(x.item(),y.item())
        comparisons.append(abs(x.item()-y.item()))
    print(f'Official/accelerated KL spot check absolute errors {comparisons}',flush=True)

def flatten_tokens(tensor,indices):
    return tensor.flatten(0,1).index_select(0,indices)

def vectorized_semantic(module,student,teacher,gt):
    ids=gt['flat_indices']
    anchor=flatten_tokens(module.proj(student),ids)
    positive=flatten_tokens(module.proj(teacher),ids)
    return module.vec_contrastive_loss(anchor,positive,len(ids),gt['length'])

def vectorized_ce(module,logits,teacher,gt):
    ids=gt['flat_indices']
    return module.CE.ce(flatten_tokens(logits,ids),flatten_tokens(gt['label'],ids))
def objective(net, mentor, criterion, low, high, target, verified):
    ctx, y = target[:, :-1], target[:, 1:].contiguous()
    eos, pad = net.tokenizer.eos_id, net.tokenizer.pad_id
    padding = (ctx == eos) | (ctx == pad)
    count = (y != pad).sum(1, keepdim=True)
    indices = (y != pad).flatten().nonzero().flatten()
    gt = dict(label=F.one_hot(y.masked_fill(y == pad, 0), num_classes=95).float(),
              length=count, flat_indices=indices)
    with torch.autocast('cuda', dtype=torch.float16):
        memory = net.model.encode(images(low,{"recognizer":"parseq"}))
        with torch.no_grad():
            hr_memory = mentor.model.encode(images(high,{"recognizer":"parseq"}))
    def decode(network, encoded, causal, query):
        with torch.autocast('cuda', dtype=torch.float16):
            features = network.decode(ctx, encoded, causal, padding, tgt_query_mask=query)
            logits = network.head(features)
        return features.float(), logits.float()
    a = memory.float()
    b = hr_memory.float()
    a = (a - a.mean(dim=1, keepdim=True)) / a.std(dim=1, keepdim=True)
    b = (b - b.mean(dim=1, keepdim=True)) / b.std(dim=1, keepdim=True)
    visual = (1 - F.cosine_similarity(a, b, dim=1)).mean()
    terms = []
    for i, perm in enumerate(net.gen_tgt_perms(target)):
        causal, query = net.generate_attn_masks(perm)
        student_feat, student_logits = checkpoint(
            lambda m, c, q: decode(net.model, m, c, q), memory, causal, query, use_reentrant=False)
        with torch.no_grad():
            teacher_feat, teacher_logits = decode(mentor.model, hr_memory, causal, query)
        if i == 0:
            ocr = F.cross_entropy(student_logits.flatten(0, 1), y.flatten(), ignore_index=pad)
            if not verified:
                verify_kl(criterion.soft_tea_loss, {'logits':[student_logits]}, {'logits':[teacher_logits]}, gt)
                for layer, fn, x, z in (
                    (criterion.sematic_loss, vectorized_semantic, student_feat, teacher_feat),
                    (criterion.cross_entropy, vectorized_ce, student_logits, teacher_logits),
                ):
                    with torch.no_grad():
                        a, b = layer(x, z, gt), fn(layer, x, z, gt)
                        assert torch.allclose(a, b, rtol=1e-5, atol=1e-7), (a, b)
        semantic = checkpoint(lambda x,z:vectorized_semantic(criterion.sematic_loss,x,z,gt),
                              student_feat, teacher_feat, use_reentrant=False)
        ce = vectorized_ce(criterion.cross_entropy, student_logits, teacher_logits, gt)
        kl = optimized_kl(criterion.soft_tea_loss, student_logits, teacher_logits, gt)
        terms.append(torch.stack((semantic, ce, kl)))
    semantic, ce, kl = torch.stack(terms).mean(0)
    w = criterion.loss_wight
    return ocr + w['visual']*visual + w['sematic']*semantic + w['ce']*ce + w['kl']*kl