import importlib.util
import os
from pathlib import Path
import torch
from torch.utils.cpp_extension import load

_HERE = Path(__file__).resolve().parent
_ext_module = None

def _ext():
    """Load the prebuilt .so if MASK_LOSS_EXT is set, otherwise compile. Cached after the first call."""
    global _ext_module
    if _ext_module is None:
        path = os.environ.get("MASK_LOSS_EXT")
        if path:
            spec = importlib.util.spec_from_file_location("hepattn_mask_loss", path)
            _ext_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_ext_module)
        else:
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