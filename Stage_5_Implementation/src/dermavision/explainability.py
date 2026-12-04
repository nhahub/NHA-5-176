"""Grad-CAM on the predicted class; qualitative visualization only."""
import numpy as np
import torch
from PIL import Image
from .models import get_gradcam_layer

def gradcam(model,model_name,tensor,class_index):
    activations=[]; gradients=[]
    layer=get_gradcam_layer(model,model_name)
    def forward_hook(_module,_inputs,output): activations.append(output)
    def backward_hook(_module,_grad_in,grad_out): gradients.append(grad_out[0])
    fwd=layer.register_forward_hook(forward_hook)
    bwd=layer.register_full_backward_hook(backward_hook)
    try:
        model.eval(); model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            scores=model(tensor)
            scores[0,int(class_index)].backward()
        act=activations[-1].detach()
        grad=gradients[-1].detach()
        heat=(act*grad.mean(dim=(2,3),keepdim=True)).sum(dim=1).relu()[0]
        heat=torch.nn.functional.interpolate(heat[None,None],size=tensor.shape[-2:],mode='bilinear',align_corners=False)[0,0]
        heat=heat.cpu().numpy(); heat-=heat.min(); heat/=max(heat.max(),1e-8)
        return heat
    finally:
        fwd.remove(); bwd.remove(); model.zero_grad(set_to_none=True)

def overlay(image,heatmap,alpha=.42):
    """Pure numpy red-yellow heat overlay without plotting dependencies."""
    resized=image.convert('RGB').resize((heatmap.shape[1],heatmap.shape[0]))
    base=np.asarray(resized,dtype=np.float32)
    h=np.clip(heatmap,0,1)
    color=np.stack([np.minimum(h*2,1),np.clip(2-2*h,0,1),np.zeros_like(h)],axis=-1)*255
    blend=base*(1-alpha)+color*alpha
    return Image.fromarray(np.uint8(np.clip(blend,0,255)))
