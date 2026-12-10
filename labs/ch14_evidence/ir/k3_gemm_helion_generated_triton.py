from __future__ import annotations

import torch
import helion
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor as _helion_tensor_descriptor
from helion.runtime import default_launcher as _default_launcher

_BLOCK_SIZE_1 = tl.constexpr(256)
_BLOCK_SIZE_0 = tl.constexpr(256)
_BLOCK_SIZE_2 = tl.constexpr(32)
# src[helion_matmul.py:43]: def matmul(
# src[helion_matmul.py:44]:     x: Tensor,
# src[helion_matmul.py:45]:     y: Tensor,
# src[helion_matmul.py:43-69]: ...
helion.runtime.set_triton_allocator()

@triton.jit
def _helion_matmul(x_desc, y_desc, out_desc, _SHAPE_DIM: tl.constexpr):
    # src[helion_matmul.py:64]: for tile_m, tile_n in hl.tile([m, n]):
    num_pid_m = tl.cdiv(4096, _BLOCK_SIZE_1)
    num_pid_n = tl.cdiv(4096, _BLOCK_SIZE_0)
    inner_2d_pid = tl.program_id(0)
    num_pid_in_group = 64 * num_pid_n
    group_id = inner_2d_pid // num_pid_in_group
    first_pid_m = group_id * 64
    group_size_m = min(num_pid_m - first_pid_m, 64)
    pid_0 = first_pid_m + inner_2d_pid % num_pid_in_group % group_size_m
    pid_1 = inner_2d_pid % num_pid_in_group // group_size_m
    offset_1 = pid_0 * _BLOCK_SIZE_1
    offset_0 = pid_1 * _BLOCK_SIZE_0
    # src[helion_matmul.py:65]: acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
    acc = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 0.0, tl.float32)
    # src[helion_matmul.py:66]: for tile_k in hl.tile(k):
    # src[helion_matmul.py:67]:     acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
    for offset_2 in tl.range(0, 4096, _BLOCK_SIZE_2, warp_specialize=False, flatten=True):
        acc_copy = acc
        acc_copy_0 = acc_copy
        # src[helion_matmul.py:67]: acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        load = x_desc.load([tl.cast(offset_0, tl.int32), tl.cast(offset_2, tl.int32)])
        load_1 = y_desc.load([tl.cast(offset_2, tl.int32), tl.cast(offset_1, tl.int32)])
        acc = tl.dot(tl.cast(load, tl.bfloat16), tl.cast(load_1, tl.bfloat16), acc=acc_copy_0, input_precision='tf32', out_dtype=tl.float32)
    # src[helion_matmul.py:66]: for tile_k in hl.tile(k):
    # src[helion_matmul.py:67]:     acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
    view_default = tl.reshape(acc, [_BLOCK_SIZE_0, 2, _SHAPE_DIM])
    permute_default = tl.permute(view_default, [0, 2, 1])
    getitem_1 = tl.split(permute_default)[0]
    getitem_2 = tl.split(permute_default)[1]
    # src[helion_matmul.py:68]: out[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))
    v_0 = tl.cast(getitem_1, tl.bfloat16)
    v_1 = tl.cast(getitem_2, tl.bfloat16)
    out_desc.store([tl.cast(offset_0, tl.int32), tl.cast(offset_1 + 0, tl.int32)], tl.cast(v_0, tl.bfloat16))
    out_desc.store([tl.cast(offset_0, tl.int32), tl.cast(offset_1 + _BLOCK_SIZE_1 // 2, tl.int32)], tl.cast(v_1, tl.bfloat16))

def matmul(x: Tensor, y: Tensor, epilogue: Callable[[Tensor, tuple[Tensor, ...]], Tensor], *, _launcher=_default_launcher):
    """
    Performs matrix multiplication of x and y with an optional epilogue function.
    Args:
        x (Tensor): Left matrix of shape [m, k].
        y (Tensor): Right matrix of shape [k, n].
        epilogue (Callable, optional): Function applied to the accumulator and tile indices
            after the matmul. Defaults to identity (no change).
    Returns:
        Tensor: Resulting matrix of shape [m, n].
    """
    # src[helion_matmul.py:58]: m, k = x.size()
    m, k = x.size()
    # src[helion_matmul.py:59]: k2, n = y.size()
    k2, n = y.size()
    # src[helion_matmul.py:60]: assert k == k2, f"size mismatch {k} != {k2}"
    assert k == k2, f'size mismatch {k} != {k2}'
    # src[helion_matmul.py:61]: out = torch.empty(
    # src[helion_matmul.py:62]:     [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    # src[helion_matmul.py:63]: )
    out = torch.empty([m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device)
    # src[helion_matmul.py:64]: for tile_m, tile_n in hl.tile([m, n]):
    _BLOCK_SIZE_1 = 256
    _BLOCK_SIZE_0 = 256
    # src[helion_matmul.py:66]: for tile_k in hl.tile(k):
    # src[helion_matmul.py:67]:     acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
    _BLOCK_SIZE_2 = 32
    _SHAPE_DIM = _BLOCK_SIZE_1 // 2
    # src[helion_matmul.py:64]: for tile_m, tile_n in hl.tile([m, n]):
    # src[helion_matmul.py:65]:     acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
    # src[helion_matmul.py:66]:     for tile_k in hl.tile(k):
    # src[helion_matmul.py:64-68]: ...
    _launcher(_helion_matmul, (256,), _helion_tensor_descriptor(x, [x.size(0), x.size(1)], [x.stride(0), 1], [_BLOCK_SIZE_0, _BLOCK_SIZE_2]), _helion_tensor_descriptor(y, [y.size(0), y.size(1)], [y.stride(0), 1], [_BLOCK_SIZE_2, _BLOCK_SIZE_1]), _helion_tensor_descriptor(out, [out.size(0), out.size(1)], [out.stride(0), 1], [_BLOCK_SIZE_0, 128]), _SHAPE_DIM, num_warps=8, num_stages=5)
    # src[helion_matmul.py:69]: return out
    return out