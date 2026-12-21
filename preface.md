# How to Read This Book {.unnumbered}

Change the second token in a sentence. Can a language model use that change when predicting what comes after the first token? In [one causal attention head](#one-head){.withpage}, the first answer must stay the same. We will check that rule on two tokens, then open the three operations that produce the answer.

First, normalize each token’s features. Next, multiply the resulting matrix by learned weights to form queries, keys and values. Finally, use the queries and keys to decide how much of each visible value to take. The GPU can change how it divides up each operation, but it must preserve which inputs affect which outputs.

Try a smaller change. Keep the second token still and edit one number inside the first token. The first line of our attention head sends five numbers into root mean square normalization (RMSNorm) and gets five numbers back. Change just the last input and watch the first output.

```python
from math import sqrt

def rmsnorm(row):
    mean_square = sum(x * x for x in row) / len(row)
    scale = 1 / sqrt(mean_square + 1e-6)
    return [x * scale for x in row]

print(round(rmsnorm([3, 0, 0, 0, 0])[0], 5))  # 2.23607
print(round(rmsnorm([3, 0, 0, 0, 4])[0], 5))  # 1.34164
```

Here the model's five weights are all 1. The tiny constant keeps an all-zero row safe to divide by. In the second call the two nonzero squares add to $9+16=25$. All five entries count in the mean, so every output uses the same scale, about $1/\sqrt{5}$. The result is approximately `[1.34164, 0, 0, 0, 1.78885]`.

Now give the 3 and the 4 to different threads. The thread holding the 3 can square it immediately. Before it can write 1.34164, it needs the contribution of the 4. How do we bring those squares together and get the scale back to both threads?

## Follow three kernels {.unnumbered}

On a first reading, follow the three kernels below. When you need a particular tool or instruction, use the chapter numbers. Each stop follows a value through a working CuTe Python function. Read the short loop, predict a value, then check it with the lab. You can work through all three calculations on a CPU.

**1. RMSNorm.** In the fused kernel we add two rows, keep the rounded sum for the next layer and normalize that same sum. With one row ending in 0 and the other adding just the 4, the calculation above tells us what to expect before the final rounding. Give [one thread a row](#rmsnorm-start){.withpage}, then share it across [one warp](#rmsnorm-layout){.withpage} and [eight warps](#rmsnorm-reduce){.withpage}. Keep [eight values per load](#rmsnorm-vector){.withpage}. Inspect [the machine code](#rmsnorm-sass){.withpage}, [time the four kernels](#rmsnorm-measure){.withpage} and [fuse a residual addition](#rmsnorm-fused){.withpage}. For an extra check, [make one warp miss the 4](#rmsnorm-audit){.withpage}.

**2. Matrix multiplication.** For `C = A @ B`, one entry must keep both $6 × 5$ and $2 × 7$ even if they arrive at different times. Expect 44. Plant [two products](#gemm-start){.withpage} in one dot product. Follow [a warp’s requests](#ch04:step1-2){.withpage}, [shared inputs](#ch04:step3){.withpage}, [register tiles](#ch04:step4-5){.withpage}, [vector copies](#ch04:step6){.withpage} and [warp tiles](#ch04:step7){.withpage}. Return to the vector copy to [overlap two buffers](#ch04:step8){.withpage}. Place [16-byte chunks](#gemm-swizzle){.withpage} where the warp can [load its fragments](#gemm-mma){.withpage} and [multiply them](#gemm-tiled-mma){.withpage}. Decide [when to refill a buffer](#gemm-pipeline){.withpage}, [follow the sum on Blackwell](#gemm-blackwell){.withpage} and [compare the ten steps](#gemm-results){.withpage}.

**3. FlashAttention-4.** Each query scores the keys, discards future keys and uses the remaining scores to take a weighted average of the values. Key 130 must have no influence on query 129, even with a score of 32. Start with [one causal query](#fa4-start){.withpage}. In [the forward pass](#fa4-forward){.withpage} two matrix products share a row reduction. In [the backward pass](#fa4-backward){.withpage} reconstruct the weights that the forward pass discarded. [Check both passes](#fa4-run){.withpage} against PyTorch.

To try the whole head with plain Python, run `python3 labs/ch01/one_head.py` from the repository root. To isolate the normalization step, run `python3 labs/ch01/one_row.py`. The [reading guide](#kernel-guide) links the later labs and CPU tests.

## Using a chapter as a reference {.unnumbered}

Two kernels multiply the same matrices. One warp reads 32 values of A from 32 sectors. After we swap the thread indices, the warp gets what it needs from one sector. Which values do the lanes now share?

Pick one thread and write down the address it reads. Do the same for the other 31 lanes in its warp. In [Chapter 7](#ch04:step1-2) we’ll see how swapping two indices changes those addresses. Later we’ll follow the bytes that have to cross a link between GPUs.

## Working through an example {.unnumbered}

Start with the whole array in NumPy. For example, `C = A @ B` gives 44 in one cell. Cut the dot product into 64-element pieces and ask which two supply the 30 and the 14. Keep the reference result as you change the way the GPU assigns work. A check on just the 44 could miss a second thread writing to the wrong column, so compare the rest of the tile too.

In the web edition, **Copy example** collects the successive NumPy steps into one program. You can also download the Python file beside an example or the complete ZIP from the book home page. Install NumPy once with `python3 -m pip install numpy`. Each example runs on a CPU without CuTe or a GPU.

Where does a number like 13 come from? A thread takes four values two slots apart. Threads 0 and 1 use the even and odd slots in the first eight positions. Threads 2 and 3 do the same in the next eight. Thread 3 therefore reads slots 9, 11, 13 and 15. If each thread now takes four consecutive values, where does thread 3 get its third value? Each lab points to the calculation that explains the result. In Chapter 2, for instance, changing how far a thread steps between loads changes where the next thread must start. The [complement](#ch05:complement) gives those starting positions.

From the repository root, run `python3 labs/ch02/lab.py`, then try `python3 labs/ch02/lab.py --stride 1`. Look for `Thread 3, position 2`. The first run gives $9 + 2 × 2 = 13$. In the second, three threads have taken the first 12 slots, so the answer is $12 + 2 = 14$. Every chapter includes a `lab.py` that needs only Python 3.9 or later. On a B300, follow the [GPU setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup) and run `python3 labs/ch02/cute.py` to check the mapping on the GPU.

You’ll need some Python, PyTorch indexing and matrix multiplication. We write kernels in CuTe Python (`cutlass.cute`) and turn to PTX and SASS when we need to see which instructions the compiler chose.

Before timing a kernel, estimate how long it should take. Keep the units beside the numbers. We use KiB, MiB and GiB for capacity and GB/s and TB/s for bandwidth.

For an optimistic lower bound on time, use the vendor’s peak rate. When a problem gives an assumed rate, try replacing it with the throughput you measure on your GPU. Keep the shape, data type and timing boundaries the same.

In the web edition, open the listing beneath a short example to see how the surrounding code fits together. **Copy code** copies the lines you see. **Download** saves the whole lab file. To get the supporting files and CPU tests together, choose **Download the three labs** on the web home page. For [the first GEMM kernel](#ch04:step1-2), you can follow one thread through the loop here in the book, then open the code to find the other threads in its warp.

The [lab guides](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) pair each example with a problem and give the command to check your solution.

## Returning to the book {.unnumbered}

On another day, try the [mixed problems](#return-practice) before rereading the examples. For each one, write down one intermediate value that could be wrong even when the final answer looks right. Then check your reasoning against the solution.

If you are working through a chapter by topic, use **First pass** to find a short route through it. In **Self-check**, try the new case before opening the explanation. In print, cover the solution while you trace the first few steps.

The [cheat sheet](#app:cheatsheet) collects the formulas and the [workbook](#app:exercises) has more problems. If you already have a slow kernel, start with [timing](#ch11:measure) and [the stream timeline](#ch11:tools).
