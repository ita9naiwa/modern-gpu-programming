# Chapter 14 evidence

This folder holds copies of the evidence from the B300 runs of chapter 14. The runs used one B300 GPU on the fleet. Every file here came from one of those runs, or it is an upstream example that the runs used.

Chapter 14 cites these files by path and line number. All paths in the chapter are relative to this folder. For example, `ncu/k2p_add_rmsnorm_triton_D4096.txt` line 136 is the `Theoretical Occupancy` line, and `results.md` line 52 is the roofline point of the fused add and RMSNorm kernel.

## What is in the folder

| Folder | What it holds |
|---|---|
| `results.md` | The measured results of chapter 14, with sections 0 to 9. |
| `kernels/` | The kernel sources of K1 to K5 and the K2P pair (`k2p_add_rmsnorm_pair.py`). |
| `kernels/official/` | Unchanged copies of the upstream examples. `ORIGINS.txt` gives the repository and commit of each file. |
| `ptx/`, `sass/` | PTX and SASS text dumps of the compiled kernels. |
| `ncu/` | Nsight Compute reports of the kernels. |
| `map/` | Line-by-line maps from Python to PTX and SASS, with the census of instructions. |
| `ir/` | Text IR files (Triton, Helion, TileLang, and cuTile Tile IR) for the kernels. |
| `raw/` | Run logs, environment logs, and the cuTile and Helion debug logs. |

## Changes to the copies

The copies are unchanged except for one edit. The home directory prefix of the fleet account is replaced by `~`. The edit changes no line count, so every line number in the chapter still points to the same line.

## What was not copied

The fleet tree holds about 430 files and 11 MB. This folder keeps the text files that the chapter names, and the whole `kernels/official/` folder. The rest was left out, in these groups:

- `raw/dump4/`, `raw/dump5/`, and `raw/dump6/`: compiler dumps with cubin, LLVM IR, and TTGIR files. The chapter names the FP8 copies in `raw/dump4/` and `raw/dump6/` once, in its FP8 search. It cites no line of them.
- Cubin files and cuTile bytecode (`*.cubin`, `*.tileirbc`, `*.bytecode`): binary files.
- `*.llir` files: large LLVM IR dumps. The chapter cites the PTX and SASS of the same kernels instead.
- `ir/cutile_k4_cutile_attention/`: the Tile IR dumps of the cuTile FMHA autotune runs. The chapter cites the SASS of that kernel, `sass/k4_cutile_attention.sass`.
- Chart images (`*.png`) of the official examples.
- Text files that the chapter does not cite, such as extra logs and tool scripts.

The fleet tree keeps all of these files. The chapter does not depend on them.
