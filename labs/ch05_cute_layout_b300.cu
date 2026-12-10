// ch05_cute_layout_b300.cu: a real CuTe C++ program (NVIDIA/CUTLASS v4.6.1, cute/ headers). It prints the same
// layouts as the CPU oracle labs/ch05_cute_layout_cpu.py. Then it uses them in a real kernel on the GPU.
// Origin: written for this book on top of the CuTe headers from https://github.com/NVIDIA/cutlass (tag v4.6.1,
//         commit e05f953a5b3d38adc240df2ff928e0421c2abba3). The worked examples come from
//         media/docs/cpp/cute/02_layout_algebra.md (coalesce / composition / complement / divide / product).
// Verified on B300 (sm_103a, CUDA 13.4 nvcc). See the B300 environment box of chapter 5.
//
// Build. CUTLASS is header-only. Add -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK only when nvcc and the CCCL headers
// of the pip toolkit differ in minor version (as in our venv):
//   nvcc -std=c++17 -arch=sm_103a --expt-relaxed-constexpr -I$CUTLASS/include ch05_cute_layout_b300.cu -o ch05_cute_b300
// Run:   ./ch05_cute_b300      (last line: ALL CHECKS PASSED, exit code 0)
//
// Part 1 (host): CuTe computes every layout that the oracle checks. Its printed form is compared with the string the
//   oracle prints. The strings below are copied from `python3 ch05_cute_layout_cpu.py`.
// Part 2 (host): the TV layout ((8,4),2):((1,16),8) maps one-to-one onto the 8x8 tile. The owner table is printed.
// Part 3 (device): a kernel evaluates the layouts (one thread per index) and compares them with the host values.
//   A tiled copy through local_tile and composition is checked against a hand-written index formula.
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

using namespace cute;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2);} } while (0)

static int g_fail = 0;
template <class T> static std::string str(T const& t) { std::ostringstream os; os << t; return os.str(); }
// Canonical form of a printed layout "S:D". Static ints print as _N, and the '_' is stripped.
// CuTe cannot prune a size-1 mode whose extent is a run-time int (for example (1,6) built from plain ints), but the oracle prunes it.
// canon() drops size-1 modes and unwraps 1-tuples on both sides. So the comparison checks the same layout function and the same hierarchy.
struct Nd { std::string leaf; std::vector<Nd> kid; bool tup = false; };
static Nd parse_nd(const std::string& s, size_t& i) {
  Nd n;
  if (s[i] == '(') { n.tup = true; ++i; while (true) { n.kid.push_back(parse_nd(s, i)); if (s[i] == ',') { ++i; continue; } ++i; break; } }
  else { if (s[i] == '_') ++i; while (i < s.size() && (isdigit((unsigned char)s[i]) || s[i] == '-')) n.leaf += s[i++]; }
  return n;
}
static void prune(Nd& sh, Nd& st) {
  if (!sh.tup) return;
  std::vector<Nd> a, b;
  for (size_t k = 0; k < sh.kid.size(); ++k) {
    prune(sh.kid[k], st.kid[k]);
    if (!sh.kid[k].tup && sh.kid[k].leaf == "1") continue;
    a.push_back(sh.kid[k]); b.push_back(st.kid[k]);
  }
  if (a.empty()) { sh = Nd(); sh.leaf = "1"; st = Nd(); st.leaf = "0"; }
  else if (a.size() == 1) { Nd x = a[0], y = b[0]; sh = x; st = y; }
  else { sh.kid = a; st.kid = b; }
}
static std::string pr(const Nd& n) { if (!n.tup) return n.leaf; std::string r = "("; for (size_t k = 0; k < n.kid.size(); ++k) r += (k ? "," : "") + pr(n.kid[k]); return r + ")"; }
static std::string canon(const std::string& t) {
  size_t c = t.find(':'); if (c == std::string::npos || t[0] == ' ') return t;
  size_t i = 0, j = 0; std::string a = t.substr(0, c), b = t.substr(c + 1);
  Nd sh = parse_nd(a, i), st = parse_nd(b, j); prune(sh, st); return pr(sh) + ":" + pr(st);
}
static void expect(const char* name, std::string const& got_raw, const char* want_raw) {
  std::string got = canon(got_raw), want_s = canon(want_raw); const char* want = want_s.c_str();
  bool ok = (got == want);
  printf("  %-44s = %-34s %s\n", name, got.c_str(), ok ? "== oracle" : "!= oracle");
  if (!ok) { printf("    expected (oracle): %s\n", want); ++g_fail; }
}

// ---- Part 3 kernels --------------------------------------------------------------------------
// (a) evaluate a Layout inside a kernel: out[i] = layout(i)
template <class Layout>
__global__ void eval_layout(Layout lay, int* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size(lay)) out[i] = lay(i);
}
// (b) a tiled copy: gmem (M,N) col-major matrix cut into (4,8) tiles with local_tile; one CTA per tile, 32 threads,
//     thread t copies the elements of the tile it owns through a (Thread):(stride) partition (local_partition)
template <class GLayout>
__global__ void tile_copy(float const* src, float* dst, GLayout g) {
  auto gS = make_tensor(make_gmem_ptr(src), g);
  auto gD = make_tensor(make_gmem_ptr(dst), g);
  auto tS = local_tile(gS, make_shape(Int<4>{}, Int<8>{}), make_coord(blockIdx.x, blockIdx.y));   // (4,8) tile
  auto tD = local_tile(gD, make_shape(Int<4>{}, Int<8>{}), make_coord(blockIdx.x, blockIdx.y));
  auto thr = make_layout(make_shape(Int<4>{}, Int<8>{}));                                           // 32 threads, colex
  auto pS = local_partition(tS, thr, threadIdx.x);                                                  // 1 element/thread
  auto pD = local_partition(tD, thr, threadIdx.x);
  copy(pS, pD);
}

int main() {
  printf("=== [1] layout algebra: CuTe C++ vs oracle strings ===\n");
  // coalesce
  expect("coalesce (2,(1,6)):(1,(6,2))",
         str(coalesce(make_layout(make_shape(_2{}, make_shape(_1{}, _6{})), make_stride(_1{}, make_stride(_6{}, _2{}))))), "12:1");  // static ints: CuTe merges modes only when it can prove stride == previous size*stride at compile time
  expect("coalesce (2,4):(1,3)", str(coalesce(make_layout(make_shape(2, 4), make_stride(1, 3)))), "(2,4):(1,3)");
  expect("coalesce (1,4):(7,1)", str(coalesce(make_layout(make_shape(1, 4), make_stride(7, 1)))), "4:1");
  expect("coalesce (4,(3,2)):(1,(4,12))",
         str(coalesce(make_layout(make_shape(_4{}, make_shape(_3{}, _2{})), make_stride(_1{}, make_stride(_4{}, _12{}))))), "24:1");
  // composition
  expect("composition (20:2)o((5,4):(4,1))",
         str(composition(make_layout(20, 2), make_layout(make_shape(5, 4), make_stride(4, 1)))), "(5,4):(8,2)");
  expect("composition (10,2):(16,4)o(5,4):(1,5)",
         str(composition(make_layout(make_shape(10, 2), make_stride(16, 4)),
                         make_layout(make_shape(5, 4), make_stride(1, 5)))), "(5,(2,2)):(16,(80,4))");
  expect("composition (6,2):(8,2)o(4,3):(3,1)",
         str(composition(make_layout(make_shape(6, 2), make_stride(8, 2)),
                         make_layout(make_shape(4, 3), make_stride(3, 1)))), "((2,2),3):((24,2),8)");
  expect("composition (8,16):(1,8) by-mode (4,8)",
         str(composition(make_layout(make_shape(8, 16), make_stride(1, 8)),
                         make_tile(make_layout(4), make_layout(8)))), "(4,8):(1,8)");
  // the "weak divisibility" case of the oracle: (3,6):(2,3) o 6:2  -> (2,3):(4,3)
  {
    auto C = composition(make_layout(make_shape(3, 6), make_stride(2, 3)), make_layout(6, 2));
    expect("composition (3,6):(2,3)o6:2 (weak case)", str(C), "(2,3):(4,3)");
    // values of C vs A(B(i)): oracle says C = [0,4,3,7,6,10]  and  A(B(i)) = [0,4,5,6,10,11]
    auto A = make_layout(make_shape(3, 6), make_stride(2, 3)); auto B = make_layout(6, 2);
    std::string c, ab;
    for (int i = 0; i < 6; ++i) { c += std::to_string(C(i)) + " "; ab += std::to_string(A(B(i))) + " "; }
    expect("  C(i), i=0..5", c, "0 4 3 7 6 10 ");
    expect("  A(B(i)), i=0..5", ab, "0 4 5 6 10 11 ");
  }
  // complement: CuTe requires static (compile-time) strides for multi-mode layouts ("Dynamic-stride complement only for
  // rank-1 layouts" static_assert), so those cases use Int<>/_N constants; the rank-1 ones may stay dynamic
  expect("complement(4:2, 24)", str(complement(make_layout(4, 2), 24)), "(2,3):(1,8)");
  expect("complement(4:1, 24)", str(complement(make_layout(4, 1), 24)), "6:4");
  expect("complement((2,2):(0,1), 8)", str(complement(make_layout(make_shape(_2{}, _2{}), make_stride(_0{}, _1{})), _8{})), "4:2");
  expect("complement((2,4):(1,2), 16)", str(complement(make_layout(make_shape(_2{}, _4{}), make_stride(_1{}, _2{})), _16{})), "2:8");
  expect("complement((2,2):(1,6), 24)", str(complement(make_layout(make_shape(_2{}, _2{}), make_stride(_1{}, _6{})), _24{})), "(3,2):(2,12)");
  expect("complement(6:1, 24)", str(complement(make_layout(6, 1), 24)), "4:6");
  // logical_divide / logical_product
  auto A3 = make_layout(make_shape(4, 2, 3), make_stride(2, 1, 8));
  expect("logical_divide((4,2,3):(2,1,8), 4:2)", str(logical_divide(A3, make_layout(4, 2))), "((2,2),(2,3)):((4,1),(2,8))");
  expect("logical_divide(12:1, 4:1)", str(logical_divide(make_layout(12, 1), make_layout(4, 1))), "(4,3):(1,4)");
  expect("logical_divide((8,16):(1,8), (4,8))",
         str(logical_divide(make_layout(make_shape(8, 16), make_stride(1, 8)), make_tile(make_layout(4), make_layout(8)))),
         "((4,2),(8,2)):((1,4),(8,64))");
  expect("logical_product((2,2):(4,1), 6:1)",
         str(logical_product(make_layout(make_shape(_2{}, _2{}), make_stride(_4{}, _1{})), make_layout(_6{}, _1{}))), "((2,2),(2,3)):((4,1),(2,8))");
  expect("logical_product(4:1, 3:1)", str(logical_product(make_layout(4, 1), make_layout(3, 1))), "(4,3):(1,4)");
  expect("logical_product((2,5):(5,1), (3,4))",
         str(logical_product(make_layout(make_shape(_2{}, _5{}), make_stride(_5{}, _1{})), make_tile(make_layout(_3{}), make_layout(_4{})))),
         "((2,3),(5,4)):((5,1),(1,5))");
  // Layout call: int and coord give the same offset; size vs cosize with padding; row-major
  {
    auto a = make_layout(make_shape(4, 2), make_stride(1, 8));
    bool ok = a(5) == a(make_coord(1, 1)) && a(5) == 9 && size(a) == 8 && cosize(a) == 12;
    auto rm = make_layout(make_shape(4, 8), make_stride(8, 1));
    ok = ok && rm(make_coord(2, 3)) == 19 && rm(2 + 4 * 3) == 3 * 1 + 2 * 8;
    printf("  Layout call / size / cosize / row-major        %s\n", ok ? "== oracle" : "!= oracle");
    g_fail += !ok;
  }

  printf("\n=== [2] TV layout ((8,4),2):((1,16),8) on the 8x8 col-major tile ===\n");
  auto tv = make_layout(make_shape(make_shape(8, 4), 2), make_stride(make_stride(1, 16), 8));
  {
    int owner[64]; for (int i = 0; i < 64; ++i) owner[i] = -1;
    bool bij = true;
    for (int t = 0; t < 32; ++t) for (int v = 0; v < 2; ++v) {
      int off = tv(make_coord(t, v)); if (off < 0 || off >= 64 || owner[off] != -1) bij = false; else owner[off] = t;
    }
    for (int i = 0; i < 64; ++i) if (owner[i] < 0) bij = false;
    printf("  TV = %s  bijective onto 0..63: %s\n", str(tv).c_str(), bij ? "yes" : "NO");
    for (int m = 0; m < 8; ++m) { printf("   "); for (int n = 0; n < 8; ++n) printf(" %2d", owner[m + 8 * n]); printf("\n"); }
    // oracle table row 0: "0 0 8 8 16 16 24 24"
    bool row0 = owner[0] == 0 && owner[8] == 0 && owner[16] == 8 && owner[24] == 8 && owner[32] == 16 && owner[48] == 24 && owner[56] == 24;
    printf("  owner table row 0 / row 7 match oracle: %s\n", (row0 && owner[7] == 7 && owner[63] == 31) ? "yes" : "NO");
    g_fail += !(bij && row0);
    auto thr = make_layout(make_shape(_8{}, _4{}), make_stride(_1{}, _16{}));   // static: logical_product needs complement(thr)
    auto val = make_layout(_2{}, _8{});
    expect("TV == make_layout(thr, val)", str(make_layout(thr, val)), "((8,4),2):((1,16),8)");
    expect("logical_product(thr, val)", str(logical_product(thr, val)), "((8,4),2):((1,16),256)");
    printf("  cosize(logical_product(thr,val)) = %d  (oracle: 312)\n", (int)cosize(logical_product(thr, val)));
    g_fail += (int)cosize(logical_product(thr, val)) != 312;
  }

  printf("\n=== [3] the same layouts evaluated on the GPU ===\n");
  int dev; cudaDeviceProp p; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&p, dev));
  printf("  device: %s  cc %d.%d\n", p.name, p.major, p.minor);
  {
    auto lay = make_layout(make_shape(make_shape(2, 2), make_shape(3, 2)), make_stride(make_stride(1, 4), make_stride(2, 12)));
    auto lay2 = composition(make_layout(make_shape(10, 2), make_stride(16, 4)), make_layout(make_shape(5, 4), make_stride(1, 5)));
    int n1 = size(lay), n2 = size(lay2);
    int *d1, *d2; CK(cudaMalloc(&d1, n1 * 4)); CK(cudaMalloc(&d2, n2 * 4));
    eval_layout<<<1, 64>>>(lay, d1); eval_layout<<<1, 64>>>(lay2, d2); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    std::vector<int> h1(n1), h2(n2); CK(cudaMemcpy(h1.data(), d1, n1 * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h2.data(), d2, n2 * 4, cudaMemcpyDeviceToHost));
    int bad = 0; for (int i = 0; i < n1; ++i) bad += h1[i] != lay(i); for (int i = 0; i < n2; ++i) bad += h2[i] != lay2(i);
    printf("  eval_layout kernel: %s (%d + %d indices) mismatches=%d\n", str(lay).c_str(), n1, n2, bad);
    printf("    %s on GPU, i=0..9:", str(lay2).c_str()); for (int i = 0; i < 10; ++i) printf(" %d", h2[i]); printf("\n");
    g_fail += bad != 0; cudaFree(d1); cudaFree(d2);
  }
  {
    const int M = 64, N = 96;   // col-major (M,N):(1,M); 16 x 12 tiles of (4,8)
    auto g = make_layout(make_shape(M, N), make_stride(1, M));
    std::vector<float> hs(M * N), hd(M * N, -1.f); for (int i = 0; i < M * N; ++i) hs[i] = (float)i;
    float *ds, *dd; CK(cudaMalloc(&ds, M * N * 4)); CK(cudaMalloc(&dd, M * N * 4));
    CK(cudaMemcpy(ds, hs.data(), M * N * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(dd, 0xFF, M * N * 4));
    tile_copy<<<dim3(M / 4, N / 8), 32>>>(ds, dd, g); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(hd.data(), dd, M * N * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0; for (int i = 0; i < M * N; ++i) maxerr = fmax(maxerr, fabs((double)hd[i] - hs[i]));
    printf("  tile_copy kernel (local_tile (4,8) + local_partition, %dx%d fp32, grid %dx%d): max|err| = %g\n", M, N, M / 4, N / 8, maxerr);
    g_fail += maxerr != 0; cudaFree(ds); cudaFree(dd);
  }

  if (g_fail) { printf("\n%d CHECK(S) FAILED\n", g_fail); return 1; }
  printf("\nALL CHECKS PASSED\n");
  return 0;
}
