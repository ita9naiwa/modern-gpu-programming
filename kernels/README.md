# Kernel chapters

Choose any chapter. In the downloaded version, open its `index.html` to read the text beside the code. Run these commands from the folder that contains `kernels/`. The traces and checks use only the Python standard library.

| Chapter | Run one example | Check the boundary cases |
|---|---|---|
| [RMSNorm](rmsnorm/) | `python3 kernels/rmsnorm/trace.py` | `python3 kernels/rmsnorm/check.py` |
| [Matmul](matmul/) | `python3 kernels/matmul/trace.py` | `python3 kernels/matmul/check.py` |
| [FlashAttention-4](fa4/) | `python3 kernels/fa4/trace.py` | `python3 kernels/fa4/check.py` |

Each folder has its own CuTe programs and GPU setup. The optional links to upstream FlashAttention source files need an internet connection.
