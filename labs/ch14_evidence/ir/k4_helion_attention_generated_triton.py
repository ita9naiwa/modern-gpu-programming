from __future__ import annotations

import torch
import helion
import triton
import triton.language as tl
from torch._inductor.runtime.triton_compat import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor as _helion_tensor_descriptor
from helion.runtime import default_launcher as _default_launcher
from triton.language.extra.libdevice import fast_dividef

_BLOCK_SIZE_1 = tl.constexpr(32)
_BLOCK_SIZE_0 = tl.constexpr(1)
_BLOCK_SIZE_3 = tl.constexpr(64)
# src[helion_attention.py:202]: def attention(
# src[helion_attention.py:203]:     q_in: torch.Tensor,
# src[helion_attention.py:204]:     k_in: torch.Tensor,
# src[helion_attention.py:202-267]: ...
helion.runtime.set_triton_allocator()

@triton.jit
def _helion_attention(q_view, k_view, v_view_desc, lse, out, _RDIM_SIZE_2: tl.constexpr):
    # src[helion_attention.py:241]: for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
    num_blocks_0 = 64
    pid_0 = tl.program_id(0) % num_blocks_0
    pid_1 = tl.program_id(0) // num_blocks_0
    offset_0 = pid_0
    indices_0 = offset_0 + tl.zeros([1], tl.int32)
    offset_1 = pid_1 * _BLOCK_SIZE_1
    indices_1 = (offset_1 + tl.arange(0, _BLOCK_SIZE_1)).to(tl.int32)
    indices_2 = tl.arange(0, _RDIM_SIZE_2).to(tl.int32)
    # src[helion_attention.py:242]: m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
    m_i = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], float('-inf'), tl.float32)
    # src[helion_attention.py:243]: l_i = torch.full_like(m_i, 1.0)
    l_i = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1], 1.0, tl.float32)
    # src[helion_attention.py:244]: acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
    acc = tl.full([_BLOCK_SIZE_0, _BLOCK_SIZE_1, _RDIM_SIZE_2], 0.0, tl.float32)
    # src[helion_attention.py:245]: q = q_view[tile_b, tile_m, :]
    q = tl.load(q_view + (indices_0[:, None, None] * 65536 + indices_1[None, :, None] * 64 + (0 + indices_2)[None, None, :] * 1), None)
    # src[helion_attention.py:246]: for tile_n in hl.tile(v_view.size(1)):
    # src[helion_attention.py:247]:     # scaling Q in-loop on-demand reduces spillage, faster than keeping pre-scaled Q
    # src[helion_attention.py:248]:     q_scaled = q * qk_scale
    # src[helion_attention.py:246-263]: ...
    for offset_3 in tl.range(0, 1024, _BLOCK_SIZE_3, disallow_acc_multi_buffer=True, flatten=False):
        indices_3 = offset_3 + tl.arange(0, _BLOCK_SIZE_3).to(tl.int32)
        q_copy = q
        m_i_copy = m_i
        l_i_copy = l_i
        acc_copy = acc
        q_copy_0 = q_copy
        m_i_copy_0 = m_i_copy
        l_i_copy_0 = l_i_copy
        acc_copy_0 = acc_copy
        # src[helion_attention.py:248]: q_scaled = q * qk_scale
        v_0 = tl.full([], 0.18033688, tl.float32)
        v_1 = q_copy_0 * v_0
        q_scaled = tl.cast(v_1, tl.float16)
        # src[helion_attention.py:249]: k = k_view[tile_b, tile_n, :]
        k = tl.load(k_view + (indices_0[:, None, None] * 65536 + indices_3[None, :, None] * 64 + (0 + indices_2)[None, None, :] * 1), None)
        # src[helion_attention.py:252]: qk = torch.bmm(q_scaled, k.transpose(1, 2), torch.float32)
        permute = tl.permute(k, [0, 2, 1])
        qk = tl.reshape(tl.dot(tl.reshape(tl.cast(q_scaled, tl.float16), [_BLOCK_SIZE_1, _RDIM_SIZE_2]), tl.reshape(tl.cast(permute, tl.float16), [_RDIM_SIZE_2, _BLOCK_SIZE_3]), input_precision='tf32', out_dtype=tl.float32), [_BLOCK_SIZE_0, _BLOCK_SIZE_1, _BLOCK_SIZE_3])
        # src[helion_attention.py:253]: m_ij = torch.maximum(m_i, torch.amax(qk, -1))
        amax = tl.cast(tl.max(qk, 2), tl.float32)
        v_2 = tl.maximum(m_i_copy_0, amax)
        # src[helion_attention.py:254]: qk = qk - m_ij[:, :, None]
        subscript = v_2[:, :, None]
        v_3 = qk - subscript
        # src[helion_attention.py:255]: p = torch.exp2(qk)
        v_4 = libdevice.exp2(v_3)
        # src[helion_attention.py:256]: l_ij = torch.sum(p, -1)
        l_ij = tl.cast(tl.sum(v_4.to(tl.float32), 2), tl.float32)
        # src[helion_attention.py:257]: alpha = torch.exp2(m_i - m_ij)
        v_5 = m_i_copy_0 - v_2
        v_6 = libdevice.exp2(v_5)
        # src[helion_attention.py:258]: l_i = l_i * alpha + l_ij
        v_7 = l_i_copy_0 * v_6
        l_i = v_7 + l_ij
        # src[helion_attention.py:259]: acc = acc * alpha[:, :, None]
        subscript_1 = v_6[:, :, None]
        v_9 = acc_copy_0 * subscript_1
        # src[helion_attention.py:260]: v = v_view[tile_b, tile_n, :]
        v = v_view_desc.load([tl.cast(offset_0, tl.int32), tl.cast(offset_3, tl.int32), tl.cast(0 + 0, tl.int32)])
        # src[helion_attention.py:261]: p = p.to(v.dtype)
        v_10 = tl.cast(v_4, tl.float16)
        # src[helion_attention.py:262]: acc = torch.baddbmm(acc, p, v)
        acc = tl.reshape(tl.dot(tl.reshape(tl.cast(v_10, tl.float16), [_BLOCK_SIZE_1, _BLOCK_SIZE_3]), tl.reshape(tl.cast(v, tl.float16), [_BLOCK_SIZE_3, _RDIM_SIZE_2]), acc=tl.reshape(v_9, [_BLOCK_SIZE_1, _RDIM_SIZE_2]), input_precision='tf32', out_dtype=tl.float32), [_BLOCK_SIZE_0, _BLOCK_SIZE_1, _RDIM_SIZE_2])
        # src[helion_attention.py:263]: m_i = m_ij
        m_i = v_2
    # src[helion_attention.py:264]: acc = acc / l_i[:, :, None]
    subscript_2 = l_i[:, :, None]
    v_11 = fast_dividef(tl.cast(acc, tl.float32), tl.cast(subscript_2, tl.float32))
    # src[helion_attention.py:265]: lse[tile_b, tile_m, :] = (m_i + torch.log2(l_i))[:, :, None]
    v_12 = libdevice.log2(l_i)
    v_13 = m_i + v_12
    subscript_3 = v_13[:, :, None]
    tl.store(lse + (indices_0[:, None, None] * 1024 + indices_1[None, :, None] * 1), subscript_3, None)
    # src[helion_attention.py:266]: out[tile_b, tile_m, :] = acc.to(out.dtype)
    v_14 = tl.cast(v_11, tl.float16)
    tl.store(out + (indices_0[:, None, None] * 65536 + indices_1[None, :, None] * 64 + (0 + indices_2)[None, None, :] * 1), v_14, None)

def attention(q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor, *, _launcher=_default_launcher):
    """
    Computes scaled dot-product attention.

    Implements the attention mechanism: Attention(Q, K, V) = softmax(Q * K^T / sqrt(d_k)) * V

    Args:
        q_in: Query tensor of shape [..., seq_len_q, head_dim]
        k_in: Key tensor of shape [..., seq_len_k, head_dim]
        v_in: Value tensor of shape [..., seq_len_k, head_dim]

    Returns:
        Output tensor of shape [..., seq_len_q, head_dim] and base-2 LSE
        tensor of shape [..., seq_len_q]
    """
    # src[helion_attention.py:221]: m_dim = q_in.size(-2)
    m_dim = q_in.size(-2)
    # src[helion_attention.py:222]: n_dim = k_in.size(-2)
    n_dim = k_in.size(-2)
    # src[helion_attention.py:223]: assert n_dim == v_in.size(-2)
    assert n_dim == v_in.size(-2)
    # src[helion_attention.py:224]: head_dim = hl.specialize(q_in.size(-1))
    head_dim = 64
    # src[helion_attention.py:225]: assert head_dim == k_in.size(-1) == v_in.size(-1)
    assert head_dim == k_in.size(-1) == v_in.size(-1)
    # src[helion_attention.py:226]: q_view = q_in.reshape([-1, m_dim, head_dim])
    q_view = q_in.reshape([-1, m_dim, head_dim])
    # src[helion_attention.py:227]: v_view = v_in.reshape([-1, n_dim, head_dim])
    v_view = v_in.reshape([-1, n_dim, head_dim])
    # src[helion_attention.py:228]: k_view = k_in.reshape([-1, n_dim, head_dim])
    k_view = k_in.reshape([-1, n_dim, head_dim])
    # src[helion_attention.py:229]: out = torch.empty_like(q_view)
    out = torch.empty_like(q_view)
    # src[helion_attention.py:236]: lse = torch.empty(
    # src[helion_attention.py:237]:     [q_view.size(0), m_dim, 1], device=q_in.device, dtype=torch.float32
    # src[helion_attention.py:238]: )
    lse = torch.empty([q_view.size(0), m_dim, 1], device=q_in.device, dtype=torch.float32)
    # src[helion_attention.py:241]: for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
    _RDIM_SIZE_2 = 64
    # src[helion_attention.py:242]: m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
    _BLOCK_SIZE_0 = 1
    # src[helion_attention.py:246]: for tile_n in hl.tile(v_view.size(1)):
    # src[helion_attention.py:247]:     # scaling Q in-loop on-demand reduces spillage, faster than keeping pre-scaled Q
    # src[helion_attention.py:248]:     q_scaled = q * qk_scale
    # src[helion_attention.py:246-263]: ...
    _BLOCK_SIZE_3 = 64
    # src[helion_attention.py:241]: for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
    # src[helion_attention.py:242]:     m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
    # src[helion_attention.py:243]:     l_i = torch.full_like(m_i, 1.0)
    # src[helion_attention.py:241-266]: ...
    _launcher(_helion_attention, (2048,), q_view, k_view, _helion_tensor_descriptor(v_view, [v_view.size(0), v_view.size(1), v_view.size(2)], [v_view.stride(0), v_view.stride(1), 1], [_BLOCK_SIZE_0, _BLOCK_SIZE_3, 64]), lse, out, _RDIM_SIZE_2, num_warps=1, num_stages=2)
    # src[helion_attention.py:267]: return out.view(q_in.size()), lse.reshape(q_in.size()[:-1])
    return (out.view(q_in.size()), lse.reshape(q_in.size()[:-1]))

def call():
    from torch._dynamo.testing import rand_strided
    # src[helion_attention.py:202]: def attention(
    # src[helion_attention.py:203]:     q_in: torch.Tensor,
    # src[helion_attention.py:204]:     k_in: torch.Tensor,
    # src[helion_attention.py:202-267]: ...
    q_in = rand_strided(size=(2, 32, 1024, 64), stride=(2097152, 65536, 64, 1), dtype=torch.float16, device='cuda:0')
    k_in = rand_strided(size=(2, 32, 1024, 64), stride=(2097152, 65536, 64, 1), dtype=torch.float16, device='cuda:0')
    v_in = rand_strided(size=(2, 32, 1024, 64), stride=(2097152, 65536, 64, 1), dtype=torch.float16, device='cuda:0')
    attention(q_in, k_in, v_in)
if __name__ == '__main__':
    call()