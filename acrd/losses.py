import torch
import torch.nn.functional as F
TEMP=2.
MAX_LABEL=25
def decode_teacher_forced(model,memory,contexts,causal,padding):
    predicted=model.model.decode(contexts,memory,tgt_mask=causal,tgt_padding_mask=padding,
                                 tgt_query_mask=causal)
    return model.model.head(predicted)

def feature_loss(student,teacher):
    """Eq. (1): mean token cosine distance after parameter-free LayerNorm."""
    assert student.shape==teacher.shape and not teacher.requires_grad
    a=F.layer_norm(student.float(),(student.shape[-1],))
    b=F.layer_norm(teacher.float(),(teacher.shape[-1],))
    return (1-F.cosine_similarity(a,b,dim=-1)).mean()

def kl_loss(student,teacher,valid):
    """Eq. (2): KL(teacher || student), T=2, T-squared valid-token mean."""
    assert student.shape==teacher.shape and valid.shape==student.shape[:2] and not teacher.requires_grad
    s=F.log_softmax(student.float()/TEMP,dim=-1)
    t=F.softmax(teacher.float()/TEMP,dim=-1)
    per_token=F.kl_div(s,t,reduction='none').sum(dim=-1)
    return (per_token*valid).sum()*TEMP**2/valid.sum()

def make_targets(model,labels,device):
    pad=model.tokenizer.pad_id
    encoded=torch.full((len(labels),MAX_LABEL+2),pad,dtype=torch.long)
    for i,label in enumerate(labels):
        assert len(label)<=MAX_LABEL
        ids=[model.tokenizer.bos_id,*model.tokenizer._tok2ids(label),model.tokenizer.eos_id]
        encoded[i,:len(ids)]=torch.tensor(ids)
    lengths=torch.tensor([len(label)+1 for label in labels],dtype=torch.long)
    return encoded.to(device),lengths
def perm_ocr(net, memory, tgt):
    permutations=net.gen_tgt_perms(tgt)
    ctx=tgt[:,:-1]
    targets=tgt[:,1:].contiguous()
    pad=net.tokenizer.pad_id
    eos=net.tokenizer.eos_id
    padding=(ctx==pad)|(ctx==eos)
    # The native implementation uses EOS on permutations 0 and 1 only.
    eos_free=torch.where(targets==eos,pad,targets)
    total=memory.new_zeros((),dtype=torch.float32)
    count=total.clone()
    def permutation_loss(encoded, mask, query, y):
        out=net.model.decode(ctx,encoded,mask,padding,tgt_query_mask=query)
        logits=net.model.head(out).float()
        return F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=pad,reduction='sum')

    for i,perm in enumerate(permutations):
        mask,query=net.generate_attn_masks(perm)
        y=targets if i<2 else eos_free
        total=total+permutation_loss(memory,mask,query,y)
        count=count+(y!=pad).sum()
    return total/count
def total_loss(ocr,feat,kd):
    """Eq. (3): OCR + 0.5 feature loss + 0.5 logit loss."""
    return ocr + 0.5 * feat + 0.5 * kd
