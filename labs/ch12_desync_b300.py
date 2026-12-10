#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ch12 hands-on problem "collective_desync.py": when only one rank gets loss = nan, that rank skips all_reduce and the call order breaks. This is a bug. The fix makes every rank take the same decision.
`bug` mode skips the step only on rank 3, at step 2. The NCCL watchdog (timeout 20 s) catches the hang and ends the process.
`fixed` mode applies the fix from the chapter (all ranks agree with all_reduce MAX). Every rank skips the same step and the run finishes.
verified on NVIDIA B300 (cc 10.3), torch 2.13.0+cu130, NCCL 2.29.7, ONE GPU: `fixed` runs with gloo (DIST_BACKEND=gloo) and 4 ranks sharing it; the NCCL watchdog demo of `bug` needs >= 2 GPUs.
Run:  torchrun --standalone --nproc_per_node=4 labs/ch12_desync_b300.py [bug|fixed]
"""
import os, sys, datetime
import torch, torch.distributed as dist
if not torch.cuda.is_available():
    print("no CUDA GPU on this host: %s needs a GPU (verified on B300) -- skipped" % __file__); sys.exit(0)

mode = sys.argv[1] if len(sys.argv) > 1 else "fixed"
dist.init_process_group(os.environ.get("DIST_BACKEND", "nccl"), timeout=datetime.timedelta(seconds=20))
local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local % torch.cuda.device_count())
rank = dist.get_rank()
w = torch.ones(8, device="cuda", requires_grad=True)
done = 0
for step in range(5):
    loss = (w * (rank + 1)).sum()
    if rank == 3 and step == 2:
        loss = loss * float("nan")                          # The data of one rank is broken.
    if mode == "bug":
        if not torch.isfinite(loss):
            print(f"[rank {rank}] step {step}: loss is nan -> skipping batch", flush=True)
            continue                                        # One rank skips all_reduce alone. The other ranks wait.
    else:
        bad = torch.tensor([0. if torch.isfinite(loss) else 1.], device="cuda")
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)          # If any rank has nan, every rank gets 1.
        if bad.item() > 0:
            if rank == 0: print(f"[rank {rank}] step {step}: some rank has nan -> ALL ranks skip this step", flush=True)
            continue                                        # Every rank skips the same step.
    loss.backward()
    dist.all_reduce(w.grad); w.grad.zero_()                 # Gradient all-reduce, once per step.
    torch.cuda.synchronize()
    done += 1
    print(f"[rank {rank}] step {step} done (collectives so far: {done + (step + 1 if mode != 'bug' else 0)})", flush=True)
print(f"[rank {rank}] finished loop, completed {done} gradient all-reduces", flush=True)
dist.barrier()
if rank == 0: print("PASS: all ranks finished" , flush=True)
dist.destroy_process_group()
