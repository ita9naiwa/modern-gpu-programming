#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This program turns the "PyTorch Distributed" example of ch12 (the DDP and FSDP2 fully_shard training loops) into a real multi-GPU program.
The chapter block (dist.init_process_group("nccl") ... opt.step()) stays as it is inside `train()`. This file fills in only build_model() and the loader.
Check: train a single GPU (the reference), DDP and FSDP2 for STEPS steps each, with the same initial weights and the same global batch. Measure the largest absolute difference in the final parameters (fp32, TF32 off).
Also, `allreduce` mode prints the busbw of torch.distributed all_reduce for each size (= 2(N-1)/N * S / t, the nccl-tests definition). It compares with the ring all-reduce model of ch12.
verified on NVIDIA B300 (cc 10.3), torch 2.13.0+cu130, NCCL 2.29.7, ONE GPU: gloo with 4 ranks sharing it (DIST_BACKEND=gloo) or NCCL with 1 rank; NCCL refuses 2 ranks on one device.
Run:  torchrun --standalone --nproc_per_node=4 labs/ch12_ddp_fsdp_b300.py [ddp|fsdp|allreduce]      (4 GPUs)
"""
import os, sys, time, statistics
import torch, torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed.fsdp import fully_shard          # FSDP2: shards the parameters along dim 0 (stores them split across the GPUs). Same idea as ZeRO-3.
if not torch.cuda.is_available():
    print("no CUDA GPU on this host: %s needs a GPU (verified on B300) -- skipped" % __file__); sys.exit(0)

H, LAYERS, GLOBAL_B, STEPS = 1024, 4, 64, 5


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(H, 4 * H), nn.Linear(4 * H, H)
    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block() for _ in range(LAYERS)])
    def forward(self, x):
        for b in self.layers:
            x = b(x)
        return x


def build_model():
    torch.manual_seed(1234)                                  # Every rank uses the same initial weights.
    return Net()


def global_batches():
    g = torch.Generator().manual_seed(7)
    return [torch.randn(GLOBAL_B, H, generator=g) for _ in range(STEPS)]


def reference_params():
    """Single GPU: run AdamW for STEPS steps on the full global batch."""
    model = build_model().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for batch in global_batches():
        loss = model(batch.cuda()).mean()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train(use_fsdp):
    # ---- Start of the chapter block ----
    dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"))                          # NCCL is the GPU backend.
    local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local % torch.cuda.device_count())
    model = build_model().cuda()

    USE_FSDP = use_fsdp
    if USE_FSDP:
        for block in model.layers:                           # Shard by layer: all-gather just before forward, reshard just after.
            fully_shard(block)
        fully_shard(model)
    else:
        # DDP: during backward, gather the gradients into buckets (default 25 MiB) and overlap all-reduce with compute.
        model = DDP(model, device_ids=[local % torch.cuda.device_count()], bucket_cap_mb=25)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rank, world = dist.get_rank(), dist.get_world_size()
    step_ms = []
    for batch in (b.cuda().chunk(world)[rank] for b in global_batches()):   # loader: the rank-th piece of the global batch
        t0 = torch.cuda.Event(enable_timing=True); t1 = torch.cuda.Event(enable_timing=True); t0.record()
        loss = model(batch).mean()
        loss.backward()                                      # reduce-scatter / all-reduce overlap with backward.
        opt.step(); opt.zero_grad(set_to_none=True)
        t1.record(); t1.synchronize(); step_ms.append(t0.elapsed_time(t1))
    # ---- End of the chapter block ----
    sd = {k.removeprefix("module."): (v.full_tensor() if hasattr(v, "full_tensor") else v).detach().clone() for k, v in model.state_dict().items()}   # DDP prefixes keys with "module."
    return sd, step_ms


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ddp"
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if mode == "allreduce":
        return allreduce_bench()
    use_fsdp = mode == "fsdp"
    # Set this rank's GPU before any allocation. Otherwise every rank builds the reference on cuda:0 and the comparison fails on rank 1.
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")) % torch.cuda.device_count())
    ref = reference_params()                                 # every rank computes the same reference on its own GPU
    sd, step_ms = train(use_fsdp)
    rank, world = dist.get_rank(), dist.get_world_size()
    err = max((sd[k].float() - ref[k].float()).abs().max().item() for k in ref)
    ok = err < 1e-4
    flag = torch.tensor([0.0 if ok else 1.0], device="cuda"); dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    print(f"[rank {rank}/{world}] {mode.upper()} {STEPS} steps, global batch {GLOBAL_B}, H={H}, layers={LAYERS}, fp32: max|param - single-GPU reference| = {err:.3e} -> {'PASS' if ok else 'FAIL'}; "
          f"step ms median {statistics.median(step_ms[1:]):.2f} [min {min(step_ms[1:]):.2f}, max {max(step_ms[1:]):.2f}] (steps 2..{STEPS})", flush=True)
    dist.barrier(); dist.destroy_process_group()
    sys.exit(int(flag.item()))


def allreduce_bench():
    dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"))
    local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local % torch.cuda.device_count())
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        print(f"torch.distributed all_reduce, fp32 sum, {world} ranks (NCCL {torch.cuda.nccl.version()}); warm-up 5, 20 timed, CUDA events; busbw = 2(N-1)/N * S / t")
        print(f"{'size':>10} {'median us':>11} {'min us':>9} {'max us':>9} {'algbw GB/s':>11} {'busbw GB/s':>11}")
    ok = True
    for mb in (0.001, 0.016, 1, 16, 128, 1024):
        n = max(int(mb * 1e6 / 4), 1)
        x = torch.full((n,), float(rank + 1), device="cuda")
        for _ in range(5):
            dist.all_reduce(x); x.fill_(float(rank + 1))
        torch.cuda.synchronize(); ts = []
        for _ in range(20):
            x.fill_(float(rank + 1)); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); dist.all_reduce(x); b.record(); b.synchronize(); ts.append(a.elapsed_time(b) * 1000)
        ok &= bool((x == world * (world + 1) / 2).all().item())
        med = statistics.median(ts); S = n * 4
        if rank == 0:
            print(f"{S:>10} {med:>11.1f} {min(ts):>9.1f} {max(ts):>9.1f} {S / med / 1e3:>11.2f} {2 * (world - 1) / world * S / med / 1e3:>11.2f}")
    flag = torch.tensor([0.0 if ok else 1.0], device="cuda"); dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    if rank == 0:
        print("result check (every element == N(N+1)/2): " + ("PASS" if flag.item() == 0 else "FAIL"))
    dist.barrier(); dist.destroy_process_group()
    sys.exit(int(flag.item()))


if __name__ == "__main__":
    main()
