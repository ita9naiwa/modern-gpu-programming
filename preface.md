# How to Read This Book {.unnumbered}

Start with a result you can predict. In [causal attention](#one-head){.withpage}, changing the second token cannot affect the first. Within one token, changing the last feature can affect every output of RMSNorm.

```python
from math import sqrt

def rmsnorm(row):
    mean_square = sum(x * x for x in row) / len(row)
    scale = 1 / sqrt(mean_square + 1e-6)
    return [x * scale for x in row]

print(round(rmsnorm([3, 0, 0, 0, 0])[0], 5))  # 2.23607
print(round(rmsnorm([3, 0, 0, 0, 4])[0], 5))  # 1.34164
```

If different threads hold the 3 and the 4, where do their squares meet?

## Follow three kernels {.unnumbered}

Each kernel includes a CPU trace and boundary checks in `trace.py` and `check.py`.

- [RMSNorm](#kernel-rmsnorm) shares one scale across eight warps.
- [Matmul](#kernel-matmul) keeps 30 alive until the next tile adds 14.
- [FlashAttention-4](#kernel-fa4) excludes key 130 before its score can affect query 129.

## Using a chapter as a reference {.unnumbered}

Start with the failing output. For [a slow matrix multiply](#ch04:step1-2), compare the addresses that all 32 lanes read in one instruction. Then [swap the lane mapping](#ch04:step1-2) and count sectors again. For a performance claim, check the [timer boundaries](#ch11:measure) and [stream timeline](#ch11:tools).

When studying with an AI assistant, include the section, input and code. Ask it to trace one value and predict a counterexample. For instance, “Show which lane owns column 32 at widths of one and eight values per thread. Which bug could the second assignment hide?” Verify the prediction with the lab.

## Working through an example {.unnumbered}

From the repository root, compare `python3 labs/ch02/lab.py` with `python3 labs/ch02/lab.py --stride 1`. Thread 3’s third read moves from slot 13 to 14. The [complement](#ch05:complement) explains the new starting positions.

The [lab guides](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) cover CPU checks and [GPU setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup). In the web edition, **Copy example** collects the Python steps into one program.

## Returning to the book {.unnumbered}

Use the [cheat sheet](#app:cheatsheet) for formulas and the [workbook](#app:exercises) for [mixed practice](#return-practice). Before reading a solution, predict the first intermediate value that would expose the bug.
