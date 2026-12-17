from __future__ import annotations

import torch
import triton
import triton.language as tl
from helion.runtime import default_launcher as _default_launcher

_BLOCK_SIZE_0 = tl.constexpr(8)
_BLOCK_SIZE_1 = tl.constexpr(256)

@triton.jit
def _helion_add(x, y, out):
    # src[helion_add.py:49]: for tile in hl.tile(out.size()):
    num_blocks_0 = tl.cdiv(1024, _BLOCK_SIZE_0)
    pid_0 = tl.program_id(0) % num_blocks_0
    pid_1 = tl.program_id(0) // num_blocks_0
    offset_0 = pid_0 * _BLOCK_SIZE_0
    indices_0 = (offset_0 + tl.arange(0, _BLOCK_SIZE_0)).to(tl.int32)
    offset_1 = pid_1 * _BLOCK_SIZE_1
    indices_1 = (offset_1 + tl.arange(0, _BLOCK_SIZE_1)).to(tl.int32)
    # src[helion_add.py:50]: out[tile] = x[tile] + y[tile]
    load = tl.load(x + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), None)
    load_1 = tl.load(y + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), None, eviction_policy='evict_first')
    v_0 = load + load_1
    tl.store(out + (indices_0[:, None] * 1024 + indices_1[None, :] * 1), v_0, None)

def add(x: torch.Tensor, y: torch.Tensor, *, _launcher=_default_launcher):
    """
    Add two tensors element-wise with broadcasting support.

    Args:
        x: First input tensor
        y: Second input tensor

    Returns:
        A new tensor containing the element-wise sum of x and y
    """
    # src[helion_add.py:41]: x, y = torch.broadcast_tensors(x, y)
    x, y = torch.broadcast_tensors(x, y)
    # src[helion_add.py:42]: out = torch.empty(
    # src[helion_add.py:43]:     x.shape,
    # src[helion_add.py:44]:     # match type promotion of torch.add
    # src[helion_add.py:42-47]: ...
    out = torch.empty(x.shape, dtype=torch.promote_types(x.dtype, y.dtype), device=x.device)
    # src[helion_add.py:49]: for tile in hl.tile(out.size()):
    # src[helion_add.py:50]:     out[tile] = x[tile] + y[tile]
    _launcher(_helion_add, (512,), x, y, out, num_warps=4, num_stages=1)
    # src[helion_add.py:51]: return out
    return out

def call():
    from torch._dynamo.testing import rand_strided
    # src[helion_add.py:29]: def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # src[helion_add.py:30]:     """
    # src[helion_add.py:31]:     Add two tensors element-wise with broadcasting support.
    # src[helion_add.py:29-51]: ...
    x = rand_strided(size=(1024, 1024), stride=(1024, 1), dtype=torch.bfloat16, device='cuda:0')
    y = rand_strided(size=(1024, 1024), stride=(1024, 1), dtype=torch.bfloat16, device='cuda:0')
    add(x, y)
if __name__ == '__main__':
    call()