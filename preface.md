# How to Read This Book {.unnumbered}

Two kernels multiply the same pair of $2048 \times 2048$ matrices on a B300. They agree on the answer, yet one takes twelve times as long. Where did the time go?

Pick one thread and write down the address it reads. Do the same for the other 31 lanes in its warp. In [Chapter 7](#ch04:step1-2) we’ll see how swapping two indices changes those addresses and accounts for the gap. Later we’ll follow the bytes that have to cross a link between GPUs.

## Working through an example {.unnumbered}

Start with the first lab in a chapter. Run it once, change one input and predict which line of output will change. Each lab points to the calculation that explains the result. In Chapter 2, for instance, changing how far a thread steps between loads changes where the next thread must start. The [complement](#ch05:complement) gives those starting positions.

The opening labs run on a CPU with Python 3.9 or later and no extra packages. The longer labs show how to test the same ideas on a GPU.

You’ll need some Python, PyTorch indexing and matrix multiplication. We write kernels in CuTe Python (`cutlass.cute`) and turn to PTX and SASS when we need to see which instructions the compiler chose.

Before timing a kernel, estimate how long it should take. Keep the units beside the numbers. We use KiB, MiB and GiB for capacity and GB/s and TB/s for bandwidth.

For an optimistic lower bound on time, use the vendor’s peak rate. For a sense of what you might see on our NVIDIA B300 SXM6 (`sm_103a`), use a rate we measured on similar work. We’ll show you how to repeat those measurements on your own GPU.

In the web edition, open the listing beneath a short example to see how the surrounding code fits together. **Copy code** copies the lines you see. **Download** saves the whole lab file. For [the first GEMM kernel](#ch04:step1-2), you can follow one thread through the loop here in the book, then open the code to find the other threads in its warp.

Lab and exercise numbers match the chapters. The measured logs preserve the original runs. In the excerpts we’ve updated the chapter labels and file paths to match the commands you can run today.

## Returning to the book {.unnumbered}

Follow the links in the text to revisit a calculation or definition. The [cheat sheet](#app:cheatsheet) collects the formulas and the [workbook](#app:exercises) has more problems. If you already have a slow kernel, start with [timing](#ch11:measure) and [the stream timeline](#ch11:tools).
