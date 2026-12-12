import math
import torch
from torch import nn
from torch.nn.utils import parametrize
RANK=8
class LoRA(nn.Module):
    def __init__(self,weight):
        super().__init__()
        out_dim,in_dim=weight.shape
        self.a=nn.Parameter(weight.new_empty((RANK,in_dim)))
        self.b=nn.Parameter(weight.new_zeros((out_dim,RANK)))
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))

    def forward(self,weight):
        return weight+self.b@self.a

def attach(network):
    network.requires_grad_(False)
    selected=[]
    for name,module in list(network.model.named_modules()):
        if name.startswith('encoder.blocks.') and isinstance(module,nn.Linear) and any(
            component in name.split('.') for component in ('attn','mlp')
        ):
            selected.append((name,module,'weight'))
        if name.startswith('decoder.layers.'):
            if isinstance(module,nn.MultiheadAttention):
                selected.append((name,module,'in_proj_weight'))
            if isinstance(module,nn.Linear) and name.endswith(('.out_proj','.linear1','.linear2')):
                selected.append((name,module,'weight'))
    assert len(selected)==54,[k for k,_,_ in selected]
    for _,module,key in selected:
        parametrize.register_parametrization(module,key,LoRA(getattr(module,key)))
    return selected