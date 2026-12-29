from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_HERE = Path(__file__).resolve().parent
_ext_module = None

def _ext():
    """Compile on the first call, then reuse."""
    global _ext_module
    if _ext_module is None:
        _ext_module = load(
            name="hepattn_mask_loss",
            sources=[str(_HERE / "mask_loss_binding.cpp"), str(_HERE / "mask_loss_host.cu")],
        )
    return _ext_module

class MaskLoss(torch.autograd.Function):
    @staticmethod 
    def forward(ctx, q, h, target, hit_pad, logit_scale):
        bce, overlap, psum, tsum = _ext().mask_loss_fwd(q,h,target,hit_pad, logit_scale)
        ctx.save_for_backward(q, h, target, hit_pad)
        ctx.scale = logit_scale
        return bce, overlap, psum, tsum
    
    @staticmethod 
    def backward(ctx, g_bce, g_overlap, g_psum, g_tsum):
        q, h, target, hit_pad = ctx.saved_tensors
        scale = ctx.scale
        dq, dh = _ext().mask_loss_bwd(q, h, target, hit_pad, scale, g_bce, g_overlap, g_psum)

        return dq.to(q.dtype), dh.to(h.dtype), None, None, None