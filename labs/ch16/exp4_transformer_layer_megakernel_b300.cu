// exp4_transformer_layer_megakernel_b300.cu
// Chapter 16 Experiment 4: Single-Layer GQA Transformer Decode Megakernel on Blackwell B300 (SM103)
//
// Implements a full persistent 148-CTA single-layer Grouped-Query Attention (GQA) Transformer Decoder
// Megakernel executing inside ONE kernel launch (148 persistent CTAs x 256 threads) with fine-grained
// `.release.gpu` / `.acquire.gpu` chunk counters + `0x80000000u` sense-reversing barriers in L2:
//   Stage 1: RMSNorm1 (`x_in` [B, D] -> `x_norm` [B, D], FP32 variance + BF16 weights)
//   Stage 2: Fused QKV Projection + RoPE + KV-Cache Append (`W_qkv` [Q+2KV, D], writes `K_cache[S_kv-1]`, `V_cache[S_kv-1]`)
//   Stage 3: Split-KV GQA Decode Attention + Online Softmax Combine across 148 SMs (`S_kv` in {512, 4096})
//   Stage 4: O-Projection + Residual Add (`x_mid = x_in + attn_out @ W_o^T`) + Fused RMSNorm2 (`x_norm2`)
//   Stage 5: 4-Chunk Pipelined Gate+Up Projection + Fused SwiGLU (`silu(gate) * up`) -> `.release.gpu` per chunk!
//   Stage 6: 4-Chunk Pipelined Down-Projection (`W_down` [D, I] consuming each ready chunk via `.acquire.gpu`!)
//            + Final Residual Add (`x_out = x_mid + mlp_out`).

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include "launch_cooperative.cuh"
#include <cuda_bf16.h>

static constexpr int NUM_SMS = 148;
static constexpr int MK_THREADS = 256;  // 8 warps/CTA
static constexpr int MLP_CHUNKS = 4;

// Sense-reversing 4-byte full-grid L2 barrier (`0x80000000u` tag, zero host reset across epochs!)
__device__ __forceinline__ void mk_grid_barrier(uint32_t* bar_word) {
  static constexpr uint32_t kTag = 0x80000000u;
  __syncthreads();
  if (threadIdx.x == 0) {
    uint32_t delta = (blockIdx.x == 0) ? (kTag - (NUM_SMS - 1)) : 1u;
    uint32_t old_v = 0;
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], %2;"
                 : "=r"(old_v) : "l"(bar_word), "r"(delta) : "memory");
    uint32_t cur_v = 0;
    do {
      asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(cur_v) : "l"(bar_word));
      if (((cur_v ^ old_v) & kTag) == 0u) asm volatile("nanosleep.u32 20;");
    } while (((cur_v ^ old_v) & kTag) == 0u);
  }
  __syncthreads();
}

template <int MAX_BTILE>
__device__ __forceinline__ void warp_gemv_batched_bf16(
    const __nv_bfloat16* __restrict__ w_row,
    const float* __restrict__ x_smem,
    int K, int B, int ld_x,
    float (&acc)[MAX_BTILE]) {
  int lane = threadIdx.x & 31;
  #pragma unroll
  for (int b = 0; b < MAX_BTILE; ++b) acc[b] = 0.0f;

  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  int vec_k = K >> 3;
  for (int vk = lane; vk < vec_k; vk += 32) {
    uint4 u = __ldcg(w_vec + vk);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 f0 = __bfloat1622float2(p[0]);
    float2 f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]);
    float2 f3 = __bfloat1622float2(p[3]);
    int k0 = vk << 3;
    #pragma unroll
    for (int b = 0; b < MAX_BTILE; ++b) {
      if (b < B) {
        const float* xb = x_smem + b * ld_x + k0;
        acc[b] = fmaf(f0.x, xb[0], acc[b]);
        acc[b] = fmaf(f0.y, xb[1], acc[b]);
        acc[b] = fmaf(f1.x, xb[2], acc[b]);
        acc[b] = fmaf(f1.y, xb[3], acc[b]);
        acc[b] = fmaf(f2.x, xb[4], acc[b]);
        acc[b] = fmaf(f2.y, xb[5], acc[b]);
        acc[b] = fmaf(f3.x, xb[6], acc[b]);
        acc[b] = fmaf(f3.y, xb[7], acc[b]);
      }
    }
  }
  #pragma unroll
  for (int b = 0; b < MAX_BTILE; ++b) {
    if (b < B) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[b] += __shfl_down_sync(0xffffffff, acc[b], off);
      }
    }
  }
}

template <int D, int H_Q, int H_KV, int D_H, int I_MLP>
__global__ __launch_bounds__(MK_THREADS, 1)
void transformer_layer_megakernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ rms1_w,
    const __nv_bfloat16* __restrict__ w_qkv,
    const __nv_bfloat16* __restrict__ w_o,
    const __nv_bfloat16* __restrict__ rms2_w,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ w_down,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ ws_xnorm,
    float* __restrict__ ws_q,
    float* __restrict__ ws_attn_part_m,
    float* __restrict__ ws_attn_part_l,
    float* __restrict__ ws_attn_part_o,
    float* __restrict__ ws_attn_out,
    float* __restrict__ ws_xmid,
    float* __restrict__ ws_mlp_act,
    float* __restrict__ ws_down_partials,
    uint32_t* __restrict__ bar_words,
    uint32_t* __restrict__ chunk_counters,
    __nv_bfloat16* __restrict__ x_out,
    int B, int S_kv, int S_max, const uint32_t* __restrict__ d_epoch_ctr) {
  static constexpr int Q_DIM = H_Q * D_H;
  static constexpr int KV_DIM = H_KV * D_H;
  static constexpr int QKV_DIM = Q_DIM + 2 * KV_DIM;
  static constexpr int SPLIT_KV = 8;
  static constexpr int GQA_GROUP = H_Q / H_KV;
  static constexpr float EPS = 1e-5f;

  extern __shared__ float smem_tile[];
  const int warp_id = threadIdx.x >> 5;
  const int lane_id = threadIdx.x & 31;
  const int num_warps = MK_THREADS >> 5;
  const int global_warp = blockIdx.x * num_warps + warp_id;
  const int total_warps = NUM_SMS * num_warps;
  const uint32_t cur_epoch = d_epoch_ctr[0];  // CUDA-Graph safe device-side epoch!

  // Stage 1: Fused RMSNorm1
  for (int b = blockIdx.x; b < B; b += NUM_SMS) {
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += MK_THREADS) {
      float v = __bfloat162float(x_in[b * D + d]);
      sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane_id == 0) smem_tile[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
      float s = (lane_id < num_warps) ? smem_tile[lane_id] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
      if (lane_id == 0) smem_tile[0] = rsqrtf(s / float(D) + EPS);
    }
    __syncthreads();
    float inv_rms = smem_tile[0];
    for (int d = threadIdx.x; d < D; d += MK_THREADS) {
      ws_xnorm[b * D + d] = __bfloat162float(x_in[b * D + d]) * inv_rms * __bfloat162float(rms1_w[d]);
    }
  }
  mk_grid_barrier(bar_words + 0);

  // Stage 2: QKV Projection + KV-Cache Append
  constexpr int BT = 8;
  for (int b0 = 0; b0 < B; b0 += BT) {
    int cur_b = min(BT, B - b0);
    for (int idx = threadIdx.x; idx < cur_b * D; idx += MK_THREADS) {
      smem_tile[idx] = ws_xnorm[b0 * D + idx];
    }
    __syncthreads();

    for (int row = global_warp; row < QKV_DIM; row += total_warps) {
      float acc[BT];
      warp_gemv_batched_bf16<BT>(w_qkv + size_t(row) * D, smem_tile, D, cur_b, D, acc);
      if (lane_id == 0) {
        for (int bi = 0; bi < cur_b; ++bi) {
          int b = b0 + bi;
          float val = acc[bi];
          if (row < Q_DIM) {
            ws_q[b * Q_DIM + row] = val;
          } else if (row < Q_DIM + KV_DIM) {
            k_cache[(size_t(b) * S_max + (S_kv - 1)) * KV_DIM + (row - Q_DIM)] = __float2bfloat16(val);
          } else {
            v_cache[(size_t(b) * S_max + (S_kv - 1)) * KV_DIM + (row - (Q_DIM + KV_DIM))] = __float2bfloat16(val);
          }
        }
      }
    }
    __syncthreads();
  }
  mk_grid_barrier(bar_words + 1);

  // RoPE in-place on `ws_q` and `k_cache[S_kv - 1]`
  {
    int pos = S_kv - 1;
    int total_q_pairs = B * H_Q * (D_H / 2);
    for (int idx = blockIdx.x * MK_THREADS + threadIdx.x; idx < total_q_pairs; idx += NUM_SMS * MK_THREADS) {
      int pair = idx % (D_H / 2);
      int rem = idx / (D_H / 2);
      int hq = rem % H_Q;
      int b = rem / H_Q;
      float freq = float(pos) * powf(10000.0f, -2.0f * float(pair) / float(D_H));
      float c = __cosf(freq), s = __sinf(freq);
      int base = b * Q_DIM + hq * D_H;
      float q0 = ws_q[base + pair];
      float q1 = ws_q[base + pair + D_H / 2];
      ws_q[base + pair] = q0 * c - q1 * s;
      ws_q[base + pair + D_H / 2] = q1 * c + q0 * s;
    }
    int total_k_pairs = B * H_KV * (D_H / 2);
    for (int idx = blockIdx.x * MK_THREADS + threadIdx.x; idx < total_k_pairs; idx += NUM_SMS * MK_THREADS) {
      int pair = idx % (D_H / 2);
      int rem = idx / (D_H / 2);
      int hkv = rem % H_KV;
      int b = rem / H_KV;
      float freq = float(pos) * powf(10000.0f, -2.0f * float(pair) / float(D_H));
      float c = __cosf(freq), s = __sinf(freq);
      size_t base = (size_t(b) * S_max + pos) * KV_DIM + hkv * D_H;
      float k0 = __bfloat162float(k_cache[base + pair]);
      float k1 = __bfloat162float(k_cache[base + pair + D_H / 2]);
      k_cache[base + pair] = __float2bfloat16(k0 * c - k1 * s);
      k_cache[base + pair + D_H / 2] = __float2bfloat16(k1 * c + k0 * s);
    }
  }
  mk_grid_barrier(bar_words + 2);

  // Stage 3: Split-KV GQA Decode Attention + Online Softmax Combine
  const float sm_scale = rsqrtf(float(D_H));
  const int attn_tasks = B * H_Q * SPLIT_KV;
  static constexpr int ELEMS_PER_LANE = D_H / 32;

  for (int task = global_warp; task < attn_tasks; task += total_warps) {
    int sp = task % SPLIT_KV;
    int rem = task / SPLIT_KV;
    int hq = rem % H_Q;
    int b = rem / H_Q;
    int hkv = hq / GQA_GROUP;

    int s_per_split = (S_kv + SPLIT_KV - 1) / SPLIT_KV;
    int s_beg = sp * s_per_split;
    int s_end = min(S_kv, s_beg + s_per_split);

    float q_reg[ELEMS_PER_LANE];
    float o_reg[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
      q_reg[e] = ws_q[b * Q_DIM + hq * D_H + lane_id * ELEMS_PER_LANE + e] * sm_scale;
      o_reg[e] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    for (int t = s_beg; t < s_end; ++t) {
      const __nv_bfloat16* kp = k_cache + (size_t(b) * S_max + t) * KV_DIM + hkv * D_H;
      const __nv_bfloat16* vp = v_cache + (size_t(b) * S_max + t) * KV_DIM + hkv * D_H;
      float qk = 0.0f;
      #pragma unroll
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        qk += q_reg[e] * __bfloat162float(kp[lane_id * ELEMS_PER_LANE + e]);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) qk += __shfl_xor_sync(0xffffffff, qk, off);

      float m_new = fmaxf(m_i, qk);
      float alpha = __expf(m_i - m_new);
      float p = __expf(qk - m_new);
      l_i = l_i * alpha + p;
      #pragma unroll
      for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        o_reg[e] = o_reg[e] * alpha + p * __bfloat162float(vp[lane_id * ELEMS_PER_LANE + e]);
      }
      m_i = m_new;
    }

    int meta_idx = (b * H_Q + hq) * SPLIT_KV + sp;
    if (lane_id == 0) {
      ws_attn_part_m[meta_idx] = m_i;
      ws_attn_part_l[meta_idx] = l_i;
    }
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
      ws_attn_part_o[meta_idx * D_H + lane_id * ELEMS_PER_LANE + e] = o_reg[e];
    }
  }
  mk_grid_barrier(bar_words + 3);

  for (int bh = global_warp; bh < B * H_Q; bh += total_warps) {
    float m_max = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_KV; ++sp) m_max = fmaxf(m_max, ws_attn_part_m[bh * SPLIT_KV + sp]);
    float l_sum = 0.0f;
    float o_acc[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) o_acc[e] = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < SPLIT_KV; ++sp) {
      int meta_idx = bh * SPLIT_KV + sp;
      float l_sp = ws_attn_part_l[meta_idx];
      if (l_sp > 0.0f) {
        float w = __expf(ws_attn_part_m[meta_idx] - m_max);
        l_sum += l_sp * w;
        #pragma unroll
        for (int e = 0; e < ELEMS_PER_LANE; ++e) {
          o_acc[e] += ws_attn_part_o[meta_idx * D_H + lane_id * ELEMS_PER_LANE + e] * w;
        }
      }
    }
    float inv_l = 1.0f / fmaxf(l_sum, 1e-20f);
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
      ws_attn_out[bh * D_H + lane_id * ELEMS_PER_LANE + e] = o_acc[e] * inv_l;
    }
  }
  mk_grid_barrier(bar_words + 4);

  // Stage 4: O-Projection + Residual + RMSNorm2
  for (int b0 = 0; b0 < B; b0 += BT) {
    int cur_b = min(BT, B - b0);
    for (int idx = threadIdx.x; idx < cur_b * Q_DIM; idx += MK_THREADS) {
      smem_tile[idx] = ws_attn_out[b0 * Q_DIM + idx];
    }
    __syncthreads();

    for (int row = global_warp; row < D; row += total_warps) {
      float acc[BT];
      warp_gemv_batched_bf16<BT>(w_o + size_t(row) * Q_DIM, smem_tile, Q_DIM, cur_b, Q_DIM, acc);
      if (lane_id == 0) {
        for (int bi = 0; bi < cur_b; ++bi) {
          int b = b0 + bi;
          ws_xmid[b * D + row] = __bfloat162float(x_in[b * D + row]) + acc[bi];
        }
      }
    }
    __syncthreads();
  }
  mk_grid_barrier(bar_words + 5);

  for (int b = blockIdx.x; b < B; b += NUM_SMS) {
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += MK_THREADS) {
      float v = ws_xmid[b * D + d];
      sum_sq += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane_id == 0) smem_tile[warp_id] = sum_sq;
    __syncthreads();
    if (warp_id == 0) {
      float s = (lane_id < num_warps) ? smem_tile[lane_id] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffff, s, off);
      if (lane_id == 0) smem_tile[0] = rsqrtf(s / float(D) + EPS);
    }
    __syncthreads();
    float inv_rms = smem_tile[0];
    for (int d = threadIdx.x; d < D; d += MK_THREADS) {
      ws_xnorm[b * D + d] = ws_xmid[b * D + d] * inv_rms * __bfloat162float(rms2_w[d]);
    }
  }
  mk_grid_barrier(bar_words + 6);

  // Stages 5 & 6: 4-Chunk Pipelined Gate+Up+SwiGLU -> `.release.gpu` / `.acquire.gpu` -> Down-Proj!
  static constexpr int CHUNK_I = I_MLP / MLP_CHUNKS;
  static constexpr int SMS_PER_CHUNK = NUM_SMS / MLP_CHUNKS;  // 37
  const int chunk_id = blockIdx.x / SMS_PER_CHUNK;
  const int cta_in_chunk = blockIdx.x % SMS_PER_CHUNK;
  const int warps_per_chunk = SMS_PER_CHUNK * num_warps;
  const int warp_in_chunk = cta_in_chunk * num_warps + warp_id;
  const int col_offset = chunk_id * CHUNK_I;

  for (int b0 = 0; b0 < B; b0 += BT) {
    int cur_b = min(BT, B - b0);
    for (int idx = threadIdx.x; idx < cur_b * D; idx += MK_THREADS) {
      smem_tile[idx] = ws_xnorm[b0 * D + idx];
    }
    __syncthreads();

    for (int local_col = warp_in_chunk; local_col < CHUNK_I; local_col += warps_per_chunk) {
      int col = col_offset + local_col;
      float g_acc[BT], u_acc[BT];
      warp_gemv_batched_bf16<BT>(w_gate + size_t(col) * D, smem_tile, D, cur_b, D, g_acc);
      warp_gemv_batched_bf16<BT>(w_up + size_t(col) * D, smem_tile, D, cur_b, D, u_acc);
      if (lane_id == 0) {
        for (int bi = 0; bi < cur_b; ++bi) {
          float g = g_acc[bi];
          ws_mlp_act[(b0 + bi) * I_MLP + col] = (g / (1.0f + __expf(-g))) * u_acc[bi];
        }
      }
    }
    __syncthreads();
  }

  // Fine-grained `.release.gpu` / `.acquire.gpu` per-chunk counter (no host reset needed; CUDA-Graph safe!)
  if (threadIdx.x == 0) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                 :: "l"(chunk_counters + chunk_id) : "memory");
    uint32_t target = (cur_epoch + 1u) * uint32_t(SMS_PER_CHUNK);
    uint32_t v = 0;
    do {
      asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
                   : "=r"(v) : "l"(chunk_counters + chunk_id));
      if (v < target) asm volatile("nanosleep.u32 20;");
    } while (v < target);
  }
  __syncthreads();

  for (int b0 = 0; b0 < B; b0 += BT) {
    int cur_b = min(BT, B - b0);
    for (int bi = 0; bi < cur_b; ++bi) {
      for (int c = threadIdx.x; c < CHUNK_I; c += MK_THREADS) {
        smem_tile[bi * CHUNK_I + c] = ws_mlp_act[(b0 + bi) * I_MLP + col_offset + c];
      }
    }
    __syncthreads();

    for (int d_row = warp_in_chunk; d_row < D; d_row += warps_per_chunk) {
      float d_acc[BT];
      warp_gemv_batched_bf16<BT>(
          w_down + size_t(d_row) * I_MLP + col_offset,
          smem_tile, CHUNK_I, cur_b, CHUNK_I, d_acc);
      if (lane_id == 0) {
        for (int bi = 0; bi < cur_b; ++bi) {
          ws_down_partials[(size_t(chunk_id) * B + (b0 + bi)) * D + d_row] = d_acc[bi];
        }
      }
    }
    __syncthreads();
  }

  mk_grid_barrier(bar_words + 7);
  for (int idx = blockIdx.x * MK_THREADS + threadIdx.x; idx < B * D; idx += NUM_SMS * MK_THREADS) {
    int b = idx / D;
    int d = idx % D;
    float mlp_sum = ws_down_partials[(0 * B + b) * D + d] +
                    ws_down_partials[(1 * B + b) * D + d] +
                    ws_down_partials[(2 * B + b) * D + d] +
                    ws_down_partials[(3 * B + b) * D + d];
    x_out[idx] = __float2bfloat16(ws_xmid[idx] + mlp_sum);
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const_cast<uint32_t*>(d_epoch_ctr)[0] = cur_epoch + 1u;
  }
}

extern "C" {

int launch_llama_1b_megakernel(
    const void* x_in, const void* rms1_w, const void* w_qkv, const void* w_o,
    const void* rms2_w, const void* w_gate, const void* w_up, const void* w_down,
    void* k_cache, void* v_cache,
    float* ws_xnorm, float* ws_q, float* ws_m, float* ws_l, float* ws_o,
    float* ws_attn_out, float* ws_xmid, float* ws_mlp_act, float* ws_down_part,
    uint32_t* bar_words, uint32_t* chunk_counters, void* x_out,
    int B, int S_kv, int S_max, uint32_t* d_epoch_ctr, void* stream_ptr) {
  auto* kfn = &transformer_layer_megakernel<2048, 32, 8, 64, 8192>;
  size_t smem_bytes = 8 * 2048 * sizeof(float);  // 64 KiB
  static bool attr_set = false;
  if (!attr_set) {
    auto status = cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (status != cudaSuccess) return int(status);
    attr_set = true;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  return int(launch_cooperative(NUM_SMS, MK_THREADS, smem_bytes, stream, kfn,
      static_cast<const __nv_bfloat16*>(x_in),
      static_cast<const __nv_bfloat16*>(rms1_w),
      static_cast<const __nv_bfloat16*>(w_qkv),
      static_cast<const __nv_bfloat16*>(w_o),
      static_cast<const __nv_bfloat16*>(rms2_w),
      static_cast<const __nv_bfloat16*>(w_gate),
      static_cast<const __nv_bfloat16*>(w_up),
      static_cast<const __nv_bfloat16*>(w_down),
      static_cast<__nv_bfloat16*>(k_cache),
      static_cast<__nv_bfloat16*>(v_cache),
      ws_xnorm, ws_q, ws_m, ws_l, ws_o, ws_attn_out, ws_xmid, ws_mlp_act, ws_down_part,
      bar_words, chunk_counters,
      static_cast<__nv_bfloat16*>(x_out),
      B, S_kv, S_max, d_epoch_ctr));
}

int launch_llama_8b_megakernel(
    const void* x_in, const void* rms1_w, const void* w_qkv, const void* w_o,
    const void* rms2_w, const void* w_gate, const void* w_up, const void* w_down,
    void* k_cache, void* v_cache,
    float* ws_xnorm, float* ws_q, float* ws_m, float* ws_l, float* ws_o,
    float* ws_attn_out, float* ws_xmid, float* ws_mlp_act, float* ws_down_part,
    uint32_t* bar_words, uint32_t* chunk_counters, void* x_out,
    int B, int S_kv, int S_max, uint32_t* d_epoch_ctr, void* stream_ptr) {
  auto* kfn = &transformer_layer_megakernel<4096, 32, 8, 128, 14336>;
  size_t smem_bytes = 8 * 4096 * sizeof(float);  // 128 KiB
  static bool attr_set = false;
  if (!attr_set) {
    auto status = cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
    if (status != cudaSuccess) return int(status);
    attr_set = true;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  return int(launch_cooperative(NUM_SMS, MK_THREADS, smem_bytes, stream, kfn,
      static_cast<const __nv_bfloat16*>(x_in),
      static_cast<const __nv_bfloat16*>(rms1_w),
      static_cast<const __nv_bfloat16*>(w_qkv),
      static_cast<const __nv_bfloat16*>(w_o),
      static_cast<const __nv_bfloat16*>(rms2_w),
      static_cast<const __nv_bfloat16*>(w_gate),
      static_cast<const __nv_bfloat16*>(w_up),
      static_cast<const __nv_bfloat16*>(w_down),
      static_cast<__nv_bfloat16*>(k_cache),
      static_cast<__nv_bfloat16*>(v_cache),
      ws_xnorm, ws_q, ws_m, ws_l, ws_o, ws_attn_out, ws_xmid, ws_mlp_act, ws_down_part,
      bar_words, chunk_counters,
      static_cast<__nv_bfloat16*>(x_out),
      B, S_kv, S_max, d_epoch_ctr));
}

}  // extern "C"
