"""Run upstream FlashAttention-4 forward and backward on Blackwell.

From the book root run python3 kernels/fa4/fa4.py --probe.
See kernels/fa4/README.md for the pinned CuTe implementation and setup.
"""

import argparse
from importlib import metadata
import json
import math
from statistics import median


def set_probe(q, k, v, dout):
    """Embed the chapter's four scores across a 128-key boundary."""
    for tensor in (q, k, v, dout):
        tensor[...] = 0
    # Storage order is batch, token, head, feature. Keep one feature active.
    q[0, 129, 0, 0] = 8
    k[0, :, 0, 0] = -64
    # In reverse tile order the score pairs are (1, 3) followed by (2, 5).
    for key, score, value in [(128, 1, 2), (129, 3, -1), (0, 2, 4), (1, 5, 0.5)]:
        k[0, key, 0, 0] = score
        v[0, key, 0, 0] = value
    k[0, 130, 0, 0] = 32  # A large future score must have zero weight.
    v[0, 130, 0, 0] = 9
    dout[0, 129, 0, 0] = 1  # Differentiate only this scalar output.
    return 1 / 8  # Q[129, 0] * K[j, 0] * scale = K[j, 0]


def reference(q, k, v, dout, causal, scale):
    """Materialize scores in FP32 and let PyTorch differentiate both products."""
    import torch

    # Start a separate graph from the same rounded BF16 data.
    inputs = tuple(x.detach().float().requires_grad_() for x in (q, k, v))
    qh, kh, vh = (x.transpose(1, 2) for x in inputs)  # B, H, S, D
    scores = (qh @ kh.transpose(-2, -1)) * scale
    if causal:
        index = torch.arange(q.shape[1], device=q.device)
        future = index[None, :] > index[:, None]  # j > i, square attention
        scores = scores.masked_fill(future, -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)  # One log sum per (batch, head, query).
    out = (scores.softmax(dim=-1) @ vh).transpose(1, 2)  # Back to B, S, H, D.
    gradients = torch.autograd.grad(out, inputs, dout.float())
    return out.detach(), lse.detach(), *gradients


def forward(q, k, v, causal, scale):
    from flash_attn.cute import flash_attn_func

    return flash_attn_func(
        q, k, v,
        causal=causal,
        softmax_scale=scale,  # The probe overrides the usual 1 / sqrt(D).
        num_splits=1,         # Keep one set of running sums per query.
        return_lse=True,      # Check the statistic backward will use.
    )


def backward(out, q, k, v, dout, retain_graph=False):
    import torch

    # Autograd calls FA4's backward using the state saved by forward.
    return torch.autograd.grad(out, (q, k, v), dout, retain_graph=retain_graph)


def check(actual, expected):
    import torch

    for name, value, ref in zip(("O", "LSE", "dQ", "dK", "dV"), actual, expected):
        value = value.detach().float()
        assert value.shape == ref.shape, (name, value.shape, ref.shape)
        error = value - ref
        rel = error.norm() / ref.norm().clamp_min(1e-12)
        print(f"{name:>3}  max_abs={error.abs().max().item():.3e}  rel_l2={rel.item():.3e}")
        # Lab gates for these BF16 fixtures, including elements close to zero.
        atol, rtol = (1e-3, 0.0) if name == "LSE" else (2e-2, 2e-2)
        torch.testing.assert_close(value, ref, atol=atol, rtol=rtol)
        if name != "LSE" and not rel.item() <= 0.025:
            raise AssertionError(f"{name} relative L2 error exceeds 2.5%")


def time_calls(fn):
    """Report the median of 11 current-stream CUDA event intervals, in us/call."""
    import torch

    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(11):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / 20)  # ms to us per call
    return median(samples)


def version(name):
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return "no package metadata"
    source = json.loads(dist.read_text("direct_url.json") or "{}")
    revision = source.get("vcs_info", {}).get("commit_id")
    return f"{dist.version} @ {revision}" if revision else dist.version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seqlen", type=int, default=1024)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense", action="store_true", help="disable the causal mask")
    mode.add_argument("--probe", action="store_true", help="trace a single causal row")
    parser.add_argument("--bench", action="store_true", help="time after correctness checks")
    args = parser.parse_args()
    if not 131 <= args.seqlen <= 4096:
        parser.error("use 131..4096 tokens for the probe and quadratic reference")

    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA required. For the CPU exercise run python3 kernels/fa4/trace.py")
    import flash_attn.cute.interface as interface

    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
          "torch", torch.__version__, "CUDA", torch.version.cuda)
    print("nvidia-cutlass-dsl", version("nvidia-cutlass-dsl"))
    print("flash-attn-4", version("flash-attn-4"), interface.__file__)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")  # Full FP32 reference products.
    shape = (1, args.seqlen, 4, 128)
    q, k, v, dout = (torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    causal = not args.dense
    scale = set_probe(q, k, v, dout) if args.probe else 1 / math.sqrt(shape[-1])
    print(f"B,S,H,D={shape} BF16 seed=0 causal={causal} probe={args.probe} scale={scale}")
    for x in (q, k, v):
        x.requires_grad_()

    out, lse = forward(q, k, v, causal, scale)
    dq, dk, dv = backward(out, q, k, v, dout)
    if args.probe:
        print("O[129,0]", out[0, 129, 0, 0].item(), "LSE[129]", lse[0, 0, 129].item())
        for j in (128, 129, 0, 1, 130):
            print(f"key {j:3}  dK={dk[0, j, 0, 0].item():.6f}  dV={dv[0, j, 0, 0].item():.6f}")
    check((out, lse, dq, dk, dv), reference(q, k, v, dout, causal, scale))
    print("PASS")
    if args.bench:
        # Build one graph for all backward calls, outside both event intervals.
        saved, _ = forward(q, k, v, causal, scale)
        fwd = time_calls(lambda: forward(q, k, v, causal, scale))
        bwd = time_calls(lambda: backward(saved, q, k, v, dout, retain_graph=True))
        print(f"CUDA events, median us/call (11 x 20): forward {fwd:.2f}  backward {bwd:.2f}")


if __name__ == "__main__":
    main()
