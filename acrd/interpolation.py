import torch
def load(path):
    value=torch.load(path,map_location="cpu",weights_only=True)
    for key in ("state_dict_G","model","state_dict"):
        if key in value and isinstance(value[key],dict): value=value[key]; break
    if not all(isinstance(v,torch.Tensor) for v in value.values()):
        raise ValueError("Expected a tensor-only state dictionary")
    return {k.removeprefix("module."):v for k,v in value.items()}
def interpolate(anchor,student,alpha):
    """Eq. (5): (1-alpha) anchor + alpha student; retain student integers."""
    assert anchor.keys()==student.keys() and 0<=alpha<=1
    return {k:torch.lerp(anchor[k],v,alpha) if v.is_floating_point() else v.clone()
            for k,v in student.items()}
