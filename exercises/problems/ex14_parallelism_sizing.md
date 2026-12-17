# ex14 · Chapter 14 · Multi-GPU memory, communication and overlap

Start with one parameter. List its weight, gradient and optimizer state separately so you can divide just the parts that each ZeRO stage shards.

> [Chapter 14 · Choosing a ZeRO stage for a 60B model](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p02)

[Chapter 14](../../chapters/ch14.md) · [Core solutions](../solutions/ex14_parallelism_sizing.py) · [Practice solutions](../solutions/practice_ch14.py)

Run the reference checks from the repository root with `python3 -m pytest -q exercises/test_practice_ch14.py`.

**Constants and sources:** Model state takes 16 B/param. That breaks down into 2 B/param of BF16 weights, 2 B/param of BF16 gradients, and 12 B/param of FP32 master weights plus the first and second Adam moments m and v (from the ZeRO paper).

**Link speeds and units:** Each B300 (SM103) GPU has 268.6 GiB/GPU of HBM (275,040 MiB/GPU, or 288.4 × 10^9 B/GPU). Unidirectional NVLink bandwidth is 720 GB/s per GPU, which is the nominal 900 GB/s per GPU times an achieved efficiency of 0.8.

InfiniBand (IB) bandwidth is 40 GB/s per GPU, which is an assumed value: the nominal 50 GB/s per GPU times 0.8 efficiency (not a B300 measurement). Assume each GPU owns one IB port. If k GPUs share one network interface card (NIC), multiply the IB time by k.

Units follow IEC for capacities and SI for rates: GiB = 2^30 B, while GB = 10^9 B and MB = 10^6 B (1 GiB = 1.073741824 GB). Capacities and per-GPU footprints appear in GiB, with the decimal byte count shown once in parentheses. Traffic and rates stay in B, GB/s, and TB/s.

---

## Problem 1 (easy): 16 bytes per parameter and ZeRO

A model has 7B (7 × 10^9) parameters, and the data parallel size is `dp = 8`. Compare DDP (every GPU holds a full copy of the state) with ZeRO-1, ZeRO-2, and ZeRO-3 (FSDP). These stages split the optimizer state, the gradients, and the parameters across the `dp` GPUs, one stage at a time. For each option, find the per-GPU (param, grad, optimizer) memory (GiB/GPU) and the total (GiB/GPU). Leave out activations.

- Hint: ZeRO-1 splits only the optimizer state (12 B/param). ZeRO-2 also splits the gradients (2 B/param). ZeRO-3 also splits the parameters (2 B/param), which are divided by `dp`.
- Implementation: `adam_bytes_per_gpu(params, dp, zero) -> (param, grad, optim)`, in bytes. Divide by `2**30` to get GiB.
- Self-check format: Four totals, in GiB/GPU: 104.3 (DDP), 35.9 (ZeRO-1), 24.4 (ZeRO-2), and 13.0 (ZeRO-3). They are 112, 38.5, 26.25, and 14 × 10^9 B. For example, ZeRO-2 has `param 13.0 GiB/GPU + grad 1.6 GiB/GPU + optim 9.8 GiB/GPU = 24.4 GiB/GPU`.

## Problem 2 (easy): Time for a ring all-reduce

The gradients of 1B (10^9) parameters in BF16 (2 B per element) are 2 GB (2 × 10^9 B, which is 1.8626 GiB). Sum them across N = 8 GPUs with a ring all-reduce. In a ring all-reduce, the GPUs form a ring, and they run a reduce-scatter followed by an all-gather. A reduce-scatter sums the data and leaves each GPU with one piece of the result. An all-gather gives every GPU all the pieces.

(a) Find the traffic per GPU (B/GPU). (b) Find the time (ms) over NVLink at 720 GB/s per GPU. (c) Find the time (ms) over IB at 40 GB/s per GPU with latency α = 0 µs. (d) As N becomes very large, what value does the traffic per GPU approach?

- Hint: `2(N−1)/N · S`. The reduce-scatter and the all-gather each take `(N−1)/N · S`.
- Implementation: `ring_allreduce_bytes(size, n)` and `ring_allreduce_time_s(size, n, bw_bps, alpha_s=0.0)`.
- Self-check format: (a) 3.5e9 B/GPU, (b) 4.86 ms, (c) 87.5 ms, (d) `2S` (= 4 GB/GPU).

## Problem 3 (medium): Why TP must stay inside one node

Tensor parallelism (TP) splits the matrix operations of one layer across several GPUs so they run in parallel. Use sequence length `s = 4096` tokens, microbatch size `b = 1`, hidden size `h = 8192`, and `tp = 8`. Activations are BF16 (2 B/element), and each layer runs 2 all-reduces in the forward pass (attention and MLP) and 2 in the backward pass.

(a) Find the traffic per GPU per layer (MB/GPU/layer, decimal MB = 10^6 B).
(b) Find the time (ms/layer) over NVLink at 720 GB/s per GPU and over IB at 40 GB/s per GPU.
(c) In an 80-layer model with TP over IB, find how much time each step adds (one microbatch, s/step).

- Hint: One activation tensor is `s·b·h·2` B. Multiply by the number of layers.
- Implementation: `tp_comm_bytes_per_layer(s, b, h, tp, bpe=2)`.
- Self-check format: (a) ≈ 469.8 MB/GPU/layer, (b) ≈ 0.65 ms over NVLink and 11.7 ms over IB (ms/layer), (c) 0.94 s/step over IB versus 0.052 s/step over NVLink (an extra time of about 0.89 s/step).

## Problem 4 (medium): The pipeline bubble

In 1F1B (one-forward-one-backward, a schedule that alternates the forward and backward passes of each microbatch), there are `p = 8` stages and `m = 32` microbatches. Find the bubble fraction (the idle share of the total time, as a decimal). Also find the smallest `m` (microbatches) that makes the bubble 5% or less.

- Hint: `(p−1)/(m+p−1)`. The bubble fraction is the idle time divided by the total time, which is `(p−1)/(m+p−1)`. The ratio `(p−1)/m` shows the increase over the ideal time. Practice 7 uses it.
- Implementation: `pp_bubble_fraction(p, m)` and `pp_min_microbatches(p, target)`.
- Self-check format: The bubble fraction (3 digits after the point), and the smallest `m` (an integer): 0.179 and 133.

## Problem 5 (hard): The gain from overlap

The backward pass takes 10 ms per bucket, for 4 buckets. Each bucket's gradient communication takes (a) 12 ms per bucket, or (b) 6 ms per bucket. Find the serial total time (ms), the total time with overlap (ms), the gain (ms), and the exposed communication time (ms), which is the communication time that does not hide behind compute.

- Hint: The communication stream is first in, first out (FIFO): `finish_i = max(ready_i, finish_{i-1}) + comm_i`. If communication takes longer than compute, the total is the time when the first bucket is ready, plus the sum of all communication times.
- Implementation: `overlap_times(compute, comm) -> (serial, overlapped)`.
- Self-check format: (a) serial 88 ms, overlap 58 ms, gain 30 ms, exposed communication 18 ms. (b) serial 64 ms, overlap 46 ms, gain 18 ms, exposed communication 6 ms.

## Problem 6 (hard): Communication volume of EP all-to-all and CP ring

Find the communication volume of expert parallelism (EP, which splits the experts of a mixture-of-experts (MoE) model across GPUs) and context parallelism (CP, which splits a long sequence across GPUs). Use BF16 (2 B per element).

(a) An all-to-all sends each token to the GPU that owns its expert (dispatch), then returns the results (combine). In an MoE layer with `tokens = 8192`, hidden size `h = 4096`, `top_k = 2` experts per token, and `ep = 8`, find the traffic per GPU for one all-to-all (B/GPU) and the total per layer across dispatch and combine in forward and backward (B/GPU/layer).

(b) In CP with sequence length `s = 32768`, microbatch size `b = 1`, key/value dimension `kv_dim = 1024`, and `cp = 4`, find the forward-pass traffic per GPU for the key (K) and value (V) tensors of one layer (B/GPU/layer).

- Hint: (a) A GPU does not send the `1/ep` share that stays on itself. (b) There are two tensors, K and V, and `(cp−1)` steps.
- Implementation: `ep_alltoall_bytes(tokens, h, top_k, ep, bpe=2)` and `cp_ring_kv_bytes_fwd(s, b, kv_dim, cp, bpe=2)`.
- Self-check format: (a) 117,440,512 B/GPU for one all-to-all, and 4 times that per layer (469,762,048 B/GPU/layer). (b) 100,663,296 B/GPU.

## Problem 7 (hard): Search the parallel configurations

A 70B-parameter model trains on 64 B300 (SM103) GPUs. Each GPU has 268.6 GiB/GPU of HBM (288.4 × 10^9 B/GPU), which is the capacity limit for every fit check below. Assume a fixed activation budget of 18.6 GiB/GPU (20 × 10^9 B/GPU).

Use the ZeRO-1 memory model, where `tp·pp` shards the parameters and gradients (4 B/param combined) and `tp·pp·dp` shards the 12 B/param optimizer state. Consider all layouts with `tp·pp·dp = 64`, `tp ≤ 8`, and `pp ∈ {1, 2, 4, 8}`:

(a) Find all the configurations that fit. (b) Calculate by hand the memory per GPU for `(8,1,8)`. (c) Explain why `(1,1,64)` does not work.

- Hint: With the parameter share per GPU `shard = P / (tp · pp)` (parameters/GPU), the memory is `4 B/param × shard + 12 B/param × shard / dp + 18.6 GiB` (the activation budget, 20 × 10^9 B).
- Implementation: `config_memory_gib(params, tp, pp, dp, act_gib)` and `feasible_configs(params, world, mem_gib, act_gib)`, with memory in GiB.
- Self-check format: (b) 63.4 GiB/GPU (68.125 × 10^9 B/GPU). (a) 15 configurations fit. `(8,1,8)` is in the list, and `(1,1,64)` is not. (c) `(1,1,64)` needs 291.6 GiB (313.125 × 10^9 B) per GPU, which is more than 268.6 GiB.

---

## Practice problems

> Work through each problem before opening its [Chapter 14 solution](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:practice).
> Calculation functions: `exercises/solutions/practice_ch14.py`. Tests: `python3 -m pytest -q exercises/test_practice_ch14.py` from the book root.
> The numbers come from one B300 GPU: 268.6 GiB of memory (288.4 × 10^9 B), 2250 TFLOP/s of BF16 dense peak, and 6.72 TB/s of measured HBM bandwidth per GPU. The NVLink speed is 720 GB/s per GPU in one direction. The InfiniBand speed of 40 GB/s per GPU is an assumed value.
> The logs and tables are made-up teaching examples.

### Practice 1 (★★): Reading an nccl-tests log: is a 12.5 times slowdown a fault?

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p01)

You run `all_reduce_perf` from nccl-tests (section 2.3) twice during acceptance testing of a new cluster. Both runs use a message size of S = 2 × 10^9 B, which is 10^9 BF16 gradients.

The infrastructure team opens a ticket. It says the 16-GPU run is 12.5 times slower than the 8-GPU run, so NCCL (NVIDIA Collective Communications Library) must be broken.

The log below is an invented example, and its `algbw` and `busbw` columns are still empty. Here `algbw` is the algorithm bandwidth (message size divided by time), and `busbw` is the bus bandwidth (the algorithm bandwidth times a factor that counts the data each link really carries).

```
#   A: 1 node  x 8 GPU  (NVLink only)
#        size(B)      type  redop    time(us)   algbw   busbw
    2000000000  bfloat16   sum       10400       ?       ?
#   B: 2 nodes x 8 GPU  (nodes are linked by InfiniBand)
    2000000000  bfloat16   sum      130000       ?       ?
#   (the count, root, and in-place columns of the real output are left out)
```

Solve these five questions.

(a) Find the algbw and the busbw of run A and run B.

(b) What percent of its link speed is each busbw?

(c) Find the lower-bound time of A and B with zero latency. How many times is the measured time larger than that bound?

(d) Judge the claim "12.5 times slower." Which gap must you investigate?

(e) In run A, suppose one GPU receives the vectors of the other seven GPUs and adds them itself. How long does that receive take?

### Practice 2 (★★): Choose a ZeRO stage before an OOM: a 60B model on eight B300 GPUs

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p02)

A team trains a 60B model (Ψ = 60 × 10^9 parameters) with mixed-precision Adam on one node of 8 B300 GPUs, with data parallel size dp = 8. Each GPU has 268.6 GiB of memory (288.4 × 10^9 B). With plain DDP, which keeps a full model copy on each GPU, the first step runs out of memory (OOM).

After the team turns on activation checkpointing, the measured activation memory is 18 × 10^9 B per GPU (16.8 GiB/GPU). The team wiki says: "If you see OOM, always use ZeRO-3 (FSDP)."

Solve these five questions.

(a) Use 16 B per parameter for DDP. Explain the OOM with the memory on one GPU.

(b) Find the memory per GPU for ZeRO-1, 2, and 3. Split it into parameters, gradients, and optimizer state, and include the 18 × 10^9 B of activation.

(c) Which is the lowest stage that fits in 268.6 GiB?

(d) What is the communication difference between that choice and ZeRO-3?

(e) How much memory is left in the chosen setup?

### Practice 3 (★★★): DDP bucket size: why bucket_cap_mb=1 can be slower

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p03)

A DDP job runs on 2 nodes with 16 GPUs. The nodes are linked by InfiniBand at an assumed speed of 40 GB/s per GPU.

The gradient is 2 × 10^9 B in BF16, and the backward pass produces the gradients evenly over 0.4 s. Assume that one ring step has a latency of α = 10 µs.

A teammate says, "Smaller buckets start the communication earlier, so more of it overlaps." They set `bucket_cap_mb=1`, and the step became slower. In this problem, bucket sizes are decimal: a bucket of 1 means 1 × 10^6 B. The real `bucket_cap_mb` setting counts MiB (2^20 B).

Solve these five questions.

(a) Write the time of a ring all-reduce for one bucket of b bytes, including α.

(b) For bucket sizes of 1, 5, 25, 100, 500, and 2000 × 10^6 B, find the number of buckets, the communication time per bucket, and the **exposed communication time**. The exposed time is the total time minus 0.4 s.

(c) Why is the table U-shaped? Find the boundary bucket size where communication just catches up with backward, and explain it.

(d) Write a function that computes (a) and (b), using the FIFO formula of section 5.1.

(e) If α is 10 times larger (100 µs), how do the 5 × 10^6 B and 25 × 10^6 B buckets change?

### Practice 4 (★★★): EP all-to-all across a node boundary: ep = 8 to 16

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p04)

An MoE (mixture-of-experts) model has several expert FFNs, and each token goes to its top_k = 2 experts. The hidden size is h = 4096 in BF16. Each GPU trains 8192 tokens per microbatch, and the model has 60 layers.

The experts are spread evenly over ep GPUs with expert parallelism (EP), and the routing is even. So one copy of a token goes to each GPU with probability 1/ep.

Today the job runs on one node with ep = 8. The team wants to add experts by moving to two nodes (ep = 16). A node has 8 GPUs, with NVLink at 720 GB/s per GPU and InfiniBand at 40 GB/s per GPU.

Solve these five questions.

(a) For ep = 8 and ep = 16, find the bytes that one GPU sends in one all-to-all to itself, to a GPU in the same node over NVLink, and to a GPU in another node over InfiniBand.

(b) Assume NVLink and InfiniBand work at the same time. Find the all-to-all time.

(c) Each layer has 4 all-to-alls (dispatch and combine, in forward and backward). Find the time difference over 60 layers.

(d) Suppose the routing sends only 25% of the copies to other nodes. This is an assumption, similar to the node-limited routing in DeepSeek-V3. What is the time now?

(e) For ep = 16, the InfiniBand share is only half of the bytes. Why does InfiniBand still set the time?

### Practice 5 (★★★): 70B serving capacity: how much KV cache does GQA save?

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p05)

A 70B model has 80 layers, 64 attention (query) heads, and 8 KV heads. GQA (grouped-query attention) lets several query heads share one K head and one V head. The head dimension is 128, and the weights are BF16 and take 140 × 10^9 B.

The team wants to serve it on 8 B300 GPUs with 268.6 GiB each, using TP = 8 (tensor parallelism, which splits each layer across the GPUs). They use only 90% of each GPU memory, and they ignore activation and workspace memory.

The KV cache stores the keys and values of earlier tokens. Each request is 1500 tokens long (prompt plus output), and the longest allowed request is 4096 tokens.

The first method reserves 4096 token slots for every request before it starts. PagedAttention (a KV cache layout that uses small memory blocks, like memory pages) reserves only the blocks that a request needs, one block of 16 tokens at a time.

Solve these five questions.

(a) Find the KV bytes per token, and the KV bytes per request for each method.

(b) Find the total bytes available for KV.

(c) Find the maximum number of requests for each method, and the ratio.

(d) At the maximum number of PagedAttention requests, find the lower-bound time of one decode step. Assume the HBM (high-bandwidth memory) bandwidth is 6.72 TB/s per GPU (measured), and the weights and the KV are split evenly by TP. Then find the upper limit of tokens per second.

(e) If the model had 64 KV heads (MHA, multi-head attention, where each query head has its own K and V), what is the answer to (c)?

### Practice 6 (★★★★): A stuck training job: when one rank skips a backward pass

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p06)

A DDP smoke test (a short run that checks the basic training path) uses 4 GPUs, rank 0 to rank 3. A rank is one process that drives one GPU. The test runs five steps (step 0 to 4), then it hangs at the end.

In each step, the backward pass makes four all-reduce calls, one for each 25 × 10^6 B bucket. The log below is an invented example.

```
[rank3] step 2: loss is nan -> skipping batch          # code: if not torch.isfinite(loss): continue
[rank0] step 3 done  loss=2.31      [rank3] step 3 done  loss=2.29
[rank0] step 4 ... (no output)      [rank3] step 4 done  loss=2.30   [rank3] training finished
[rank0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=17, OpType=ALLREDUCE, ... Timeout(ms)=600000) ran for 600001 ms
[rank1] ... SeqNum=17 ...      [rank2] ... SeqNum=17 ...
```

A teammate says, "The InfiniBand link flickered. Raise the timeout to one hour." Solve these six questions to test that claim.

(a) How does NCCL pair the collective calls of the ranks?

(b) Write the call sequence of each rank, and find the first place where they differ. Use SeqNum to convert the position.

(c) Why did the job stop at step 4, and not at step 2?

(d) What happened during the steps between?

(e) Write a function that finds the first difference.

(f) Show the correct fix as code.

On a CUDA host with PyTorch, compare the last lines from these two runs. Both use four Gloo ranks and can share one GPU. The second run deliberately breaks the collective order and may time out or exit with an error.

```bash
DIST_BACKEND=gloo torchrun --standalone --nproc_per_node=4 labs/ch14_desync_b300.py fixed
DIST_BACKEND=gloo torchrun --standalone --nproc_per_node=4 labs/ch14_desync_b300.py bug
```

### Practice 7 (★★★★): 70B on 64 GPUs: step time for seven (tp, pp, dp) choices

[Worked solution in Chapter 14](https://ita9naiwa.github.io/gpu-bible/chapters/ch14.html#ch12:p07)

Section 4.6 checked that the (8, 1, 8) layout fits in memory. The team chose (8, 1, 8) because "TP stays inside NVLink, so a larger TP is faster." Here you compare the step times of several layouts under the same conditions.

A layout (tp, pp, dp) sets the tensor, pipeline, and data parallel sizes, and tp × pp × dp = 64. The model is 70B with 80 layers and a hidden size of 8192. The job uses 64 GPUs in 8 nodes.

The global batch is 256 sequences of 4096 tokens, which is about 1.05 M tokens. The microbatch is 1 sequence, and the compute utilization (the share of peak compute that the matrix math uses) is 0.4.

The B300 BF16 dense peak is 2250 TFLOP/s per GPU. The memory uses ZeRO-1 with a fixed activation of 20 × 10^9 B per GPU (section 4.6). The NVLink speed is 720 GB/s per GPU, and the InfiniBand speed is 40 GB/s per GPU.

The pipeline multiplies the compute time by (1 + (p − 1)/m). TP communication runs over NVLink and is not overlapped, so all of it is exposed. Ignore the traffic between pipeline stages, the latency, and the optimizer time.

DP communication (InfiniBand, with ZeRO-1) splits into two halves. The gradient reduce-scatter half overlaps with backward in 20 buckets (FIFO, section 5.1). The all-gather half of the updated parameters runs after the optimizer step, so it cannot overlap, and it is fully exposed.

Solve these five questions.

(a) Find the step time of (8, 1, 8) by hand.

(b) Find the step time of (4, 2, 8).

(c) Make a table for the seven layouts (8, 1, 8), (4, 2, 8), (2, 4, 8), (1, 8, 8), (8, 2, 4), (4, 4, 4), and (8, 4, 2), and pick the fastest. Use these columns: `t_pipe` (s/step), TP comm (s/step), DP exposed (s/step), step time (s/step), effective MFU (model FLOPs utilization, 0 to 1), and memory (× 10^9 B/GPU).

(d) Show why the TP time depends only on tp.

(e) How far can you trust the result?
