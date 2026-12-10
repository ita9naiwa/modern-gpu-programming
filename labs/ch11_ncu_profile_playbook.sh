#!/usr/bin/env bash
# =============================================================================
# ch11_ncu_profile_playbook.sh: Chapter 5 (ch11) playbook for profiling, debugging and determinism
#
# Purpose: group Nsight Compute (ncu), Nsight Systems (nsys), compute-sanitizer and a determinism audit
#          as "subcommands". One place shows which command to use, and why.
# Safety: with no arguments, or on a host without the tools (ncu/nsys/compute-sanitizer), the script only
#         prints help or a dry run, and exits 0. To run the tools, pass --run on a GPU machine.
#
# verified on NVIDIA B300 (cc 10.3, sm_103), driver 580.178.04, ncu 2025.3.1, nsys 2026.6.1, compute-sanitizer 2025.3.1:
#    every subcommand was run with --run on ch04 sgemm_2d_vec4 / ch11_sanitizer_cases_b300.cu (the B300 run record is in the chapter).
#    Without ncu/nsys/compute-sanitizer on PATH the script only prints the commands (dry-run), so it is safe on a host without a GPU.
#
# Usage:  ./ch11_ncu_profile_playbook.sh <subcommand> [--dry-run] [--run] [-o OUTDIR] [-k KERNEL_REGEX] -- <app> [args...]
# =============================================================================
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: ch11_ncu_profile_playbook.sh <subcommand> [options] [-- <app> [args...]]

Subcommands
  ncu-quick      one-page speed-of-light summary (SpeedOfLight section)  → "Is compute or memory the limit?"
  ncu-memory     MemoryWorkloadAnalysis + key metrics (dram/l2/l1 bytes, sector/request)
  ncu-stall      WarpStateStats + SchedulerStats (why warps stall, issue slot use)
  ncu-occupancy  Occupancy + LaunchStats (how registers and SMEM limit occupancy)
  ncu-source     SourceCounters + --import-source (stall and bottleneck per SASS or CUDA source line)
  ncu-full       --set full (slow: tens of replay passes per kernel). Use it on one kernel only
  nsys           nsys profile + nsys stats (timeline of kernels, memcpy, NVTX and NCCL; find the gaps)
  sanitize       four compute-sanitizer tools: memcheck, racecheck, initcheck, synccheck
  determinism    run N times with the same input, compare the output checksums, and print the fixed env and flags
  all            every subcommand except ncu-full, in order (run ncu-full separately, because it is slow)
  help           this help text

Options
  --dry-run      print the commands only and execute nothing (automatic when the tools are missing)
  --run          run the tools when they are present (the default is dry-run, to prevent accidents)
  -o DIR         result directory (default ./profile_out)
  -k REGEX       ncu --kernel-name regex:REGEX  (only kernels whose name matches REGEX)
  -s N           ncu --launch-skip N  (skip the first N launches; default 1; usually used with -k)
  -c N           ncu --launch-count N (profile only the next N launches; default 3)
  -n N           number of determinism runs (default 3)
  --             everything after this is the program to profile and its arguments (default: ./ch04 2048)

Examples
  ./ch11_ncu_profile_playbook.sh ncu-memory -k sgemm_2d -s 5 -c 1 -- ./ch04 2048        # dry-run
  ./ch11_ncu_profile_playbook.sh nsys --run -- python train.py
  ./ch11_ncu_profile_playbook.sh determinism --run -n 5 -- ./ch02
USAGE
}

# ---------------------------- option parsing ---------------------------------
SUB="${1:-help}"
[ "$#" -gt 0 ] && shift
DRY=1            # Default is dry-run. Only --run runs the tools for real.
OUT="./profile_out"
KREGEX=""
SKIP=1
COUNT=3
NREP=3
APP=("./ch04" "2048")

while [ "$#" -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --run) DRY=0 ;;
    -o) OUT="${2:?-o needs a dir}"; shift ;;
    -k) KREGEX="${2:?-k needs a regex}"; shift ;;
    -s) SKIP="${2:?-s needs N}"; shift ;;
    -c) COUNT="${2:?-c needs N}"; shift ;;
    -n) NREP="${2:?-n needs N}"; shift ;;
    --) shift; APP=("$@"); break ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

# ---------------------------- helpers ----------------------------------------
have() { command -v "$1" >/dev/null 2>&1; }

# Print the command. Run it only when --run is set and the tool is present.
# Dry-run (the default) prints the command and exits 0, even without the tool. With --run and no tool, it prints "[skip]" and returns 127, so a skip never looks like a PASS.
run_cmd() {
  local tool="$1"; shift
  printf '+'; printf ' %q' "$tool" "$@"; printf '\n'
  if [ "$DRY" -eq 1 ]; then return 0; fi
  if ! have "$tool"; then echo "[skip] '$tool' not found: nothing was run, so this is NOT a PASS (exit 127; put its directory on PATH)"; return 127; fi
  "$tool" "$@"
}

mkdirs() { [ "$DRY" -eq 1 ] && echo "+ mkdir -p $OUT" || mkdir -p "$OUT"; }

# Common ncu options: kernel filter, plus launch-skip and launch-count.
#  --kernel-name regex:...  : match by name to limit the target kernel (a full profile is very slow because of replay)
#  --launch-skip N          : skip the first N launches (the first launch has lazy init, JIT and a cold cache)
#  --launch-count N         : measure only the N launches after that
ncu_common() {
  NCU_ARGS=(--launch-skip "$SKIP" --launch-count "$COUNT")
  if [ -n "$KREGEX" ]; then NCU_ARGS+=(--kernel-name "regex:$KREGEX")
  else echo "Note: using -s without -k mixes different kernels, because launches are counted in order. Choose the kernel with -k."; fi
}

# ---------------------------- ncu --------------------------------------------
# Reading order: SpeedOfLight (check the limit), then Memory, Stall and Occupancy (causes), then Source (which line).
cmd_ncu_quick() {
  echo "## ncu-quick: SpeedOfLight. The higher of SM% and Memory% is the current limit. If both are low, the kernel is latency-bound."
  ncu_common; mkdirs
  run_cmd ncu "${NCU_ARGS[@]}" --section SpeedOfLight -o "$OUT/sol" --force-overwrite "${APP[@]}"
  run_cmd ncu --import "$OUT/sol.ncu-rep" --page details
}
cmd_ncu_memory() {
  echo "## ncu-memory: bytes actually moved vs bytes needed (coalescing, sector efficiency, L2 hit rate)"
  ncu_common; mkdirs
  # The raw metric names in --metrics ran unchanged on B300 with ncu 2025.3.1, and they gave values. (If the names change between versions,
  #   check them with: ncu --query-metrics | grep -E "dram__bytes|lts__t_bytes|l1tex__t_bytes|bytes_per_sector|sectors_per_request|bank_conflicts")
  run_cmd ncu "${NCU_ARGS[@]}" --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
      --metrics dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum,l1tex__t_bytes.sum,\
smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,l1tex__average_t_sectors_per_request_pipe_lsu_mem_global_op_ld.ratio,l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum \
      -o "$OUT/mem" --force-overwrite "${APP[@]}"
}
cmd_ncu_stall() {
  echo "## ncu-stall: why a warp cannot issue (long_scoreboard = waiting for memory, barrier, mio_throttle, math_pipe_throttle...)"
  ncu_common; mkdirs
  run_cmd ncu "${NCU_ARGS[@]}" --section WarpStateStats --section SchedulerStats --section InstructionStats \
      -o "$OUT/stall" --force-overwrite "${APP[@]}"
}
cmd_ncu_occupancy() {
  echo "## ncu-occupancy: theoretical vs achieved occupancy, and the limit (registers, smem, blocks)"
  ncu_common; mkdirs
  run_cmd ncu "${NCU_ARGS[@]}" --section Occupancy --section LaunchStats \
      --metrics launch__registers_per_thread,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem \
      -o "$OUT/occ" --force-overwrite "${APP[@]}"
}
cmd_ncu_source() {
  echo "## ncu-source: line by line. Compile with -lineinfo first:  nvcc -O3 -lineinfo -arch=sm_90 ..."
  ncu_common; mkdirs
  run_cmd ncu "${NCU_ARGS[@]}" --section SourceCounters --import-source yes \
      -o "$OUT/src" --force-overwrite "${APP[@]}"
  run_cmd ncu --import "$OUT/src.ncu-rep" --page source --print-source cuda,sass
}
cmd_ncu_full() {
  echo "## ncu-full: --set full (every section; tens of passes per kernel). Use -k and -c to select exactly 1 kernel."
  ncu_common; mkdirs
  run_cmd ncu "${NCU_ARGS[@]}" --set full --import-source yes -o "$OUT/full" --force-overwrite "${APP[@]}"
}

# ---------------------------- nsys -------------------------------------------
# ncu explains the inside of one kernel. nsys covers the whole timeline: gaps between kernels, H2D/D2H, CPU launch delay, and NCCL overlap.
cmd_nsys() {
  echo "## nsys: collect a timeline, then print text statistics. Look at the GPU idle gaps and the share of memcpy first."
  mkdirs
  run_cmd nsys profile --trace=cuda,nvtx,osrt,cublas --sample=none --cuda-memory-usage=true \
      --force-overwrite=true -o "$OUT/timeline" "${APP[@]}"
  run_cmd nsys stats --report cuda_gpu_kern_sum --format table "$OUT/timeline.nsys-rep"
  run_cmd nsys stats --report cuda_gpu_mem_time_sum --format table "$OUT/timeline.nsys-rep"
  run_cmd nsys stats --report cuda_api_sum --format table "$OUT/timeline.nsys-rep"
  echo "# For distributed training, add nccl to --trace:  nsys profile --trace=cuda,nvtx,nccl ..."
}

# ---------------------------- compute-sanitizer ------------------------------
# The four tools find different bugs. They are slow (10 to 100x), so run them on small inputs.
cmd_sanitize() {
  echo "## sanitize: memcheck (out-of-bounds, misaligned) racecheck (SMEM race) initcheck (read of uninitialized data) synccheck (wrong barrier use)"
  mkdirs
  local tool rc=0
  for tool in memcheck racecheck initcheck synccheck; do
    echo "# --- $tool"
    # Because of set -e, the loop must not stop at the first error. Catch each failure with ||, run all four tools, then report the failures at once.
    if run_cmd compute-sanitizer --tool "$tool" --error-exitcode 1 --log-file "$OUT/sanitizer_$tool.log" "${APP[@]}"; then
      echo "PASS $tool log=$OUT/sanitizer_$tool.log"
    else
      echo "FAIL $tool log=$OUT/sanitizer_$tool.log"; rc=1
    fi
  done
  echo "# Hint: use --leak-check full with memcheck, and --racecheck-report hazard with racecheck"
  return $rc
}

# ---------------------------- determinism ------------------------------------
# Determinism audit: (1) fix the environment  (2) run the same input N times  (3) compare that all output checksums match.
# Main causes of non-determinism: float atomicAdd order, cuBLAS/cuDNN algorithm choice (workspace), split-K, NCCL tree/ring choice.
# One list makes both the printed list and the export lines, so the counts never differ.
DET_ENV=(CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 NCCL_ALGO=Ring NCCL_PROTO=Simple)

det_env_comment() {
  case "$1" in
    CUBLAS_WORKSPACE_CONFIG) echo "Fix the cuBLAS work buffer as ':size(KiB):count' (eight 4096 KiB buffers)" ;;
    PYTHONHASHSEED) echo "Fix the Python hash order" ;;
    NCCL_ALGO) echo "Fix the algorithm (the Tree or Ring choice changes the reduce order)" ;;
    NCCL_PROTO) echo "Fix the protocol (LL, LL128 or Simple)" ;;
    *) echo "" ;;
  esac
}

print_determinism_env() {
  local kv
  echo "# Fix these for determinism (PyTorch, cuBLAS and NCCL):"
  for kv in "${DET_ENV[@]}"; do printf 'export %-32s # %s\n' "$kv" "$(det_env_comment "${kv%%=*}")"; done
  cat <<'ENV'
# Debug aid, not related to determinism: CUDA_LAUNCH_BLOCKING=1 serializes the launches, so only the timing changes.
# Code side: torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic=True;
#          torch.backends.cudnn.benchmark=False; fix every RNG seed; use a fixed-order reduce instead of float atomicAdd.
# Note: deterministic means "bit-identical on the same hardware and the same build". A different GPU model or driver can change the result.
ENV
}

checksum_of() {   # stdin → short hash (sha256sum or shasum, whichever exists)
  if have sha256sum; then sha256sum | cut -c1-16; elif have shasum; then shasum -a 256 | cut -c1-16; else cksum | cut -d' ' -f1; fi
}

cmd_determinism() {
  echo "## determinism: run the same input ${NREP} times, compare the stdout checksums"
  print_determinism_env
  mkdirs
  if [ "$DRY" -eq 1 ]; then
    local i
    for i in $(seq 1 "$NREP"); do printf '+ run %d: ' "$i"; printf '%q ' "${APP[@]}"; echo '| checksum'; done
    echo "+ compare: PASS if all checksums are the same, FAIL (exit 1) if any differs"
    return 0
  fi
  if ! have "${APP[0]}" && [ ! -x "${APP[0]}" ]; then echo "[skip] app '${APP[0]}' not found: nothing was checked, so this is NOT a PASS (exit 3)"; return 3; fi
  export "${DET_ENV[@]}"
  case "$NREP" in ''|*[!0-9]*) echo "FAIL: -n must be an integer of 2 or more"; return 2 ;; esac
  if [ "$NREP" -lt 2 ]; then echo "FAIL: -n must be an integer of 2 or more"; return 2; fi
  local first="" cs i out filtered
  for i in $(seq 1 "$NREP"); do
    # Compare stdout only. Send stderr to a file, so a warning that the driver prints once does not change the hash.
    # Do not delete lines. Delete only tokens with a number plus a time or throughput unit, so result numbers (max|err| and so on) stay in the checksum.
    # If the app fails, print FAIL here. Otherwise pipefail would stop the script silently inside $(...).
    if ! out="$("${APP[@]}" 2>"$OUT/determinism_run_$i.err")"; then echo "FAIL: app exited non-zero on run $i"; return 1; fi
    filtered="$(printf '%s\n' "$out" | sed -E 's#[-+0-9.eE]+ *(ms|us|µs|GFLOPS|GFLOP/s|GB/s|TFLOPS|TFLOP/s)##g')"
    if [ -z "${filtered//[[:space:]]/}" ]; then echo "FAIL: empty output"; return 1; fi
    cs="$(printf '%s\n' "$filtered" | checksum_of)"
    echo "run $i: checksum=$cs"
    if [ -z "$first" ]; then first="$cs"; elif [ "$cs" != "$first" ]; then echo "FAIL: non-deterministic output"; return 1; fi
  done
  echo "PASS: ${NREP} runs identical"
}

# ---------------------------- dispatch ---------------------------------------
case "$SUB" in
  ncu-quick) cmd_ncu_quick ;;
  ncu-memory) cmd_ncu_memory ;;
  ncu-stall) cmd_ncu_stall ;;
  ncu-occupancy) cmd_ncu_occupancy ;;
  ncu-source) cmd_ncu_source ;;
  ncu-full) cmd_ncu_full ;;
  nsys) cmd_nsys ;;
  sanitize) cmd_sanitize ;;
  determinism) cmd_determinism ;;
  all)
    for f in cmd_ncu_quick cmd_ncu_memory cmd_ncu_stall cmd_ncu_occupancy cmd_ncu_source cmd_nsys cmd_sanitize cmd_determinism; do
      "$f"; echo
    done ;;
  help|-h|--help) usage ;;
  *) echo "unknown subcommand: $SUB" >&2; usage >&2; exit 2 ;;
esac
