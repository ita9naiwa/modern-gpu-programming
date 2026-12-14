# How to Read This Book {.unnumbered}

Two kernels multiply the same pair of $2048 \times 2048$ matrices on a B300. They agree on the answer, yet one takes twelve times as long. Where did the time go?

Pick one thread and write down the address it reads. Do the same for the other 31 lanes in its warp. In [Chapter 7](#ch04:step1-2) we’ll see how swapping two indices changes those addresses and accounts for the gap. Later we’ll follow the bytes that have to cross a link between GPUs.

## Working through an example {.unnumbered}

You’ll need some Python, PyTorch indexing and matrix multiplication. We write kernels in CuTe Python (`cutlass.cute`) and turn to PTX and SASS when we need to see which instructions the compiler chose.

Before timing a kernel, estimate how long it should take. Keep the units beside the numbers. We use KiB, MiB and GiB for capacity and GB/s and TB/s for bandwidth. When you compare your timing with ours, check which rate the estimate uses. A vendor peak and a rate we measured on an NVIDIA B300 SXM6 (`sm_103a`) answer different questions.

## Returning to the book {.unnumbered}

Follow the links in the text to revisit a calculation or definition. The [cheat sheet](#app:cheatsheet) collects the formulas and the [workbook](#app:exercises) has more problems. If you already have a slow kernel, start with [timing](#ch11:measure) and [the stream timeline](#ch11:tools).
