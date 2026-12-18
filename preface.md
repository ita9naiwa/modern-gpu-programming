# How to Read This Book {.unnumbered}

Two kernels multiply the same matrices. One warp reads 32 values of A from 32 sectors. After we swap the thread indices, the warp gets what it needs from one sector. Which values do the lanes now share?

Pick one thread and write down the address it reads. Do the same for the other 31 lanes in its warp. In [Chapter 7](#ch04:step1-2) we’ll see how swapping two indices changes those addresses. Later we’ll follow the bytes that have to cross a link between GPUs.

## Working through an example {.unnumbered}

Start with the first lab in a chapter. Run it once, change one input and predict which line of output will change. Each lab points to the calculation that explains the result. In Chapter 2, for instance, changing how far a thread steps between loads changes where the next thread must start. The [complement](#ch05:complement) gives those starting positions.

From the repository root, run `python3 labs/ch02/lab.py`, then try `python3 labs/ch02/lab.py --stride 1`. Every chapter opens with a `lab.py` that needs only Python 3.9 or later. On a B300, follow the [GPU setup](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs#gpu-setup) and run `python3 labs/ch02/cute.py` to check the mapping on the GPU.

You’ll need some Python, PyTorch indexing and matrix multiplication. We write kernels in CuTe Python (`cutlass.cute`) and turn to PTX and SASS when we need to see which instructions the compiler chose.

Before timing a kernel, estimate how long it should take. Keep the units beside the numbers. We use KiB, MiB and GiB for capacity and GB/s and TB/s for bandwidth.

For an optimistic lower bound on time, use the vendor’s peak rate. When a problem gives an assumed rate, try replacing it with the throughput you measure on your GPU. Keep the shape, data type and timing boundaries the same.

In the web edition, open the listing beneath a short example to see how the surrounding code fits together. **Copy code** copies the lines you see. **Download** saves the whole lab file. For [the first GEMM kernel](#ch04:step1-2), you can follow one thread through the loop here in the book, then open the code to find the other threads in its warp.

The [lab guides](https://github.com/ita9naiwa/modern-gpu-programming/tree/main/labs) pair each example with a problem and give the command to check your solution.

## Returning to the book {.unnumbered}

Follow the links in the text to revisit a calculation or definition. The [cheat sheet](#app:cheatsheet) collects the formulas and the [workbook](#app:exercises) has more problems. If you already have a slow kernel, start with [timing](#ch11:measure) and [the stream timeline](#ch11:tools).
