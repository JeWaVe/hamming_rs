# hamming_rs
[![CI](https://github.com/JeWaVe/hamming_rs/actions/workflows/ci.yml/badge.svg)](https://github.com/JeWaVe/hamming_rs/actions/workflows/ci.yml)

Tests run on every push: on the runner CPU, and under Intel SDE emulating Haswell (avx2), Skylake-X (avx512bw) and Ice Lake (avx512vpopcntdq). Click the badge, then a run, to see the test report in its summary.

Computes hamming distance and weight, possibly with avx2 or avx512 instructions for x86 processors  

On x86_64, the fastest available implementation is selected at runtime:
* **avx512** (requires `avx512f` + `avx512bw`), used for inputs of at least 64 bytes, whatever their alignment:
  * with `avx512vpopcntdq` (Ice Lake, Zen 4 and later): native 64-bit popcount instruction;
  * otherwise (Skylake-X): Harvey-Seal carry-save adders built on `vpternlogq`;
* **avx2**, used when inputs have same memory alignment and are large enough;
* otherwise, functions fall back to slower versions, still faster than `strsim` or `hamming` crates.

Each kernel is also exposed directly (`lib_avx2`, `lib_avx512` modules).

Minimum supported Rust version: 1.89 (stabilization of avx512 intrinsics).

# references
Muła, Wojciech, Nathan Kurz, and Daniel Lemire. "Faster population counts using AVX2 instructions." The Computer Journal 61.1 (2018): 111-120.

https://arxiv.org/pdf/1611.07612.pdf

Thanks to @emschwartz (github), his fast implementation is now used when avx2 is not available. It allows auto-vectorization on non intel platforms.

# performances
We ran benchmarks with `cargo bench` on a laptop with a AMD Ryzen 5 PRO 5675U @4.4Ghz with 32Gb of RAM. 
Before that, we set `export RUSTFLAGS="-C target-feature=+avx2,+fma"`.
Benchmarks compare the runtime dispatcher (`hamming_rs`) and each kernel (`hamming_rs_naive`, `hamming_rs_avx2`,
`hamming_rs_avx512_harvey_seal`, `hamming_rs_avx512_vpopcnt`); avx512 kernels are only benched when the CPU supports them.
We compare ourselves against `hamming` and `strsim` reference crates.
We notice a speedup of \~3 against `hamming` and of \~30 against `strsim` 

<img src="assets/hamming_rs_vs_others.png" alt="hamming_rs vs hamming and strsim" width="400"/>
<img src="assets/speedups.png" alt="speedup over hamming and strsim" width="400"/>
