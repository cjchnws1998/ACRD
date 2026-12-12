"""Synthetic degradation used in the saved training runs."""
import cv2
import numpy as np
def motion_kernel(length, angle):
    kernel=np.zeros((length,length),dtype=np.float32)
    half=(length-1)/2
    displacement=half*np.array((np.cos(angle),np.sin(angle)))
    center=np.array((half,half))
    # Subpixel endpoints preserve angular coverage for short motion kernels.
    cv2.line(kernel,tuple(np.rint((center-displacement)*16).astype(int)),
             tuple(np.rint((center+displacement)*16).astype(int)),1.0,1,shift=4)
    return kernel/kernel.sum()

def degradation(pixels, seed):
    rng=np.random.default_rng(seed)
    # bank_part already applies the specified bicubic 32×128 resize.
    image=np.ascontiguousarray(pixels.transpose(1,2,0))
    if rng.random()<.7:
        sigma=float(rng.uniform(.3,1.8))
        image=cv2.GaussianBlur(image,(0,0),sigma)
    else:
        length=int(rng.integers(3,10))
        image=cv2.filter2D(image,-1,motion_kernel(length,rng.uniform(0,np.pi)),
                           borderType=cv2.BORDER_REFLECT_101)
    h=int(rng.integers(10,29))
    method=int(rng.choice((cv2.INTER_AREA,cv2.INTER_LINEAR,cv2.INTER_CUBIC)))
    image=cv2.resize(image,(4*h,h),interpolation=method)
    if rng.random()<.5:
        noise=rng.normal(0,rng.uniform(0,8),size=image.shape)
        image=np.rint(np.clip(image.astype(np.float32)+noise,0,255)).astype(np.uint8)
    if rng.random()<.5:
        bgr=cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
        ok,jpeg=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(40,96))])
        assert ok
        image=cv2.cvtColor(cv2.imdecode(jpeg,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    return cv2.resize(image,(128,32),interpolation=cv2.INTER_CUBIC).transpose(2,0,1)

def batch_input(batch,hr_cpu,epoch,seed,augment,executor):
    """Eq. (4): select real LR or synthetic degradation with probability 0.5."""
    if not augment:
        return np.empty((0,),dtype=np.int64),None
    # Each sample/epoch has its own stream, stable across microbatch size and worker order.
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,44203,batch[0]]))
    positions=np.flatnonzero(rng.random(len(batch))<.5)
    seeds=[[seed,epoch,int(batch[i]),9979] for i in positions]
    values=list(executor.map(degradation,(hr_cpu[batch[i]] for i in positions),seeds))
    return positions,np.stack(values) if len(values) else None