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

Choose any of the three chapters. Each one starts with an input and an output you can check by hand. Run its `trace.py` to follow the calculation and `check.py` to test what happens at a boundary. Both use standard Python.

**[RMSNorm](#kernel-rmsnorm).** The 3 and 4 can land in different warps. Which threads have to exchange their partial sums before either can write an output?

**[Matmul](#kernel-matmul).** Two products contribute to one output. The first tile gives $6 × 5 = 30$ and the second gives $2 × 7 = 14$. Where does the 30 wait while the second tile loads?

**[FlashAttention-4](#kernel-fa4).** Key 130 has the highest score, but query 129 cannot see it. At which point in the calculation do we have to exclude that score?

## Using a chapter as a reference {.unnumbered}

Two kernels multiply the same matrices. One warp reads 32 values of A from 32 sectors. After we swap the thread indices, the warp gets what it needs from one sector. Which values do the lanes now share?

Pick one thread and write down the address it reads. Do the same for the other 31 lanes in its warp. In [Chapter 7](#ch04:step1-2) we’ll see how swapping two indices changes those addresses. Later we’ll follow the bytes that have to cross a link between GPUs.

## Working through an example {.unnumbered}

In the web edition, **Copy example** collects the steps of a calculation into one Python program. Use **Download chapter** to keep a kernel chapter with all its local files.

Where does a number like 13 come from? A thread takes four values two slots apart. Threads 0 and 1 use the even and odd slots in the first eight positions. Threads 2 and 3 do the same in the next eight. Thread 3 therefore reads slots 9, 11, 13 and 15. If each thread now takes four consecutive values, where does thread 3 get its third value? Each lab points to the calculation that explains the result. In Chapter 2, for instance, changing how far a thread steps between loads changes where the next thread must start. The [complement](#ch05:complement) gives those starting positions.

From the repository root, run `python3 labs/ch02/lab.py`, then try `python3 labs/ch02/lab.py --stride 1`. Look for `Thread 3, position 2`. The first run gives $9 + 2 × 2 = 13$. In the second, three threads have taken the first 12 slots, so the answer is $12 + 2 = 14$. Every numbered chapter includes a `lab.py` that needs only Python 3.9 or later. On a B300, follow the [GPU setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup) and run `python3 labs/ch02/cute.py` to check the mapping on the GPU.

You’ll need some Python, PyTorch indexing and matrix multiplication. We write kernels in CuTe Python (`cutlass.cute`) and turn to PTX and SASS when we need to see which instructions the compiler chose.

Before timing a kernel, estimate how long it should take. Keep the units beside the numbers. We use KiB, MiB and GiB for capacity and GB/s and TB/s for bandwidth.

For an optimistic lower bound on time, use the vendor’s peak rate. When a problem gives an assumed rate, try replacing it with the throughput you measure on your GPU. Keep the shape, data type and timing boundaries the same.

In the web edition, open the listing beneath a short example to see how the surrounding code fits together. **Copy code** copies the lines you see. **Download** saves the whole lab file. To get the supporting files and CPU tests together, choose **Download the three labs** on the web home page. For [the first GEMM kernel](#ch04:step1-2), you can follow one thread through the loop here in the book, then open the code to find the other threads in its warp.

The [lab guides](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) pair each example with a problem and give the command to check your solution.

## Returning to the book {.unnumbered}

On another day, try the [mixed problems](#return-practice) before rereading the examples. For each one, write down one intermediate value that could be wrong even when the final answer looks right. Then check your reasoning against the solution.

If you are working through a chapter by topic, use **First pass** to find a short route through it. In **Self-check**, try the new case before opening the explanation. In print, cover the solution while you trace the first few steps.

The [cheat sheet](#app:cheatsheet) collects the formulas and the [workbook](#app:exercises) has more problems. If you already have a slow kernel, start with [timing](#ch11:measure) and [the stream timeline](#ch11:tools).
