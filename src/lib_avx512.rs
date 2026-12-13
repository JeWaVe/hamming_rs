//! AVX-512 implementations of hamming distance and weight.
//!
//! Two kernels are provided:
//! * a `VPOPCNTDQ` kernel (Ice Lake, Zen 4 and later), which uses the native
//!   64-bit lane popcount instruction;
//! * a Harvey-Seal kernel requiring only `AVX512F` + `AVX512BW` (Skylake-X and later),
//!   using carry-save adders built on `vpternlogq` and a nibble lookup popcount.
//!
//! Both kernels use unaligned loads and masked loads for the tail, so, unlike the
//! avx2 version, they do not require inputs to be aligned nor to share the same alignment.

use std::arch::x86_64::{
    __m512i, _mm512_add_epi64, _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_loadu_epi8,
    _mm512_maskz_loadu_epi8, _mm512_popcnt_epi64, _mm512_reduce_add_epi64, _mm512_sad_epu8,
    _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_slli_epi64,
    _mm512_srli_epi32, _mm512_ternarylogic_epi64, _mm512_xor_si512, _mm_setr_epi8,
};
use std::is_x86_feature_detected;

/// Size in bytes of an AVX-512 register
const LANE: usize = 64;

/// returns true if the avx512 kernels can be used on the running CPU (`avx512f` and `avx512bw`)
#[inline]
pub fn is_available() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

/// returns true if the running CPU supports the `avx512vpopcntdq` kernel
#[inline]
pub fn has_vpopcntdq() -> bool {
    is_available() && is_x86_feature_detected!("avx512vpopcntdq")
}

/// loads 64 bytes at `off` from `x` (xored with `y` if `DIST`)
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn load<const DIST: bool>(x: *const u8, y: *const u8, off: usize) -> __m512i {
    let a = _mm512_loadu_epi8(x.add(off) as *const i8);
    if DIST {
        _mm512_xor_si512(a, _mm512_loadu_epi8(y.add(off) as *const i8))
    } else {
        a
    }
}

/// loads the `rem` (< 64) last bytes starting at `off`, zeroing the others
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn load_tail<const DIST: bool>(x: *const u8, y: *const u8, off: usize, rem: usize) -> __m512i {
    debug_assert!(rem < LANE);
    let mask: u64 = (1u64 << rem) - 1;
    let a = _mm512_maskz_loadu_epi8(mask, x.add(off) as *const i8);
    if DIST {
        _mm512_xor_si512(a, _mm512_maskz_loadu_epi8(mask, y.add(off) as *const i8))
    } else {
        a
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
unsafe fn vpopcnt_core<const DIST: bool>(x: *const u8, y: *const u8, len: usize) -> u64 {
    let mut a0 = _mm512_setzero_si512();
    let mut a1 = _mm512_setzero_si512();
    let mut a2 = _mm512_setzero_si512();
    let mut a3 = _mm512_setzero_si512();
    let mut i = 0;
    while i + 4 * LANE <= len {
        a0 = _mm512_add_epi64(a0, _mm512_popcnt_epi64(load::<DIST>(x, y, i)));
        a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(load::<DIST>(x, y, i + LANE)));
        a2 = _mm512_add_epi64(a2, _mm512_popcnt_epi64(load::<DIST>(x, y, i + 2 * LANE)));
        a3 = _mm512_add_epi64(a3, _mm512_popcnt_epi64(load::<DIST>(x, y, i + 3 * LANE)));
        i += 4 * LANE;
    }
    while i + LANE <= len {
        a0 = _mm512_add_epi64(a0, _mm512_popcnt_epi64(load::<DIST>(x, y, i)));
        i += LANE;
    }
    if i < len {
        a1 = _mm512_add_epi64(a1, _mm512_popcnt_epi64(load_tail::<DIST>(x, y, i, len - i)));
    }
    let total = _mm512_add_epi64(_mm512_add_epi64(a0, a1), _mm512_add_epi64(a2, a3));
    _mm512_reduce_add_epi64(total) as u64
}

/// carry save adder: returns (high, low) = (majority(a, b, c), a ^ b ^ c)
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn csa(a: __m512i, b: __m512i, c: __m512i) -> (__m512i, __m512i) {
    (
        _mm512_ternarylogic_epi64::<0xE8>(a, b, c),
        _mm512_ternarylogic_epi64::<0x96>(a, b, c),
    )
}

/// popcount of each 64 bits lane
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn count(v: __m512i) -> __m512i {
    let lookup = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    ));
    let low_mask = _mm512_set1_epi8(0x0f);
    let lo = _mm512_and_si512(v, low_mask);
    let hi = _mm512_and_si512(_mm512_srli_epi32::<4>(v), low_mask);
    _mm512_add_epi64(
        _mm512_sad_epu8(_mm512_shuffle_epi8(lookup, lo), _mm512_setzero_si512()),
        _mm512_sad_epu8(_mm512_shuffle_epi8(lookup, hi), _mm512_setzero_si512()),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn harvey_seal_core<const DIST: bool>(x: *const u8, y: *const u8, len: usize) -> u64 {
    let mut total = _mm512_setzero_si512();
    let mut ones = _mm512_setzero_si512();
    let mut twos = _mm512_setzero_si512();
    let mut fours = _mm512_setzero_si512();
    let mut eights = _mm512_setzero_si512();
    let mut i = 0;
    while i + 16 * LANE <= len {
        macro_rules! ld {
            ($k:expr) => {
                load::<DIST>(x, y, i + $k * LANE)
            };
        }
        let (twos_a, o) = csa(ones, ld!(0), ld!(1));
        let (twos_b, o) = csa(o, ld!(2), ld!(3));
        let (fours_a, t) = csa(twos, twos_a, twos_b);
        let (twos_a, o) = csa(o, ld!(4), ld!(5));
        let (twos_b, o) = csa(o, ld!(6), ld!(7));
        let (fours_b, t) = csa(t, twos_a, twos_b);
        let (eights_a, f) = csa(fours, fours_a, fours_b);
        let (twos_a, o) = csa(o, ld!(8), ld!(9));
        let (twos_b, o) = csa(o, ld!(10), ld!(11));
        let (fours_a, t) = csa(t, twos_a, twos_b);
        let (twos_a, o) = csa(o, ld!(12), ld!(13));
        let (twos_b, o) = csa(o, ld!(14), ld!(15));
        let (fours_b, t) = csa(t, twos_a, twos_b);
        let (eights_b, f) = csa(f, fours_a, fours_b);
        let (sixteens, e) = csa(eights, eights_a, eights_b);
        ones = o;
        twos = t;
        fours = f;
        eights = e;
        total = _mm512_add_epi64(total, count(sixteens));
        i += 16 * LANE;
    }
    total = _mm512_slli_epi64::<4>(total);
    total = _mm512_add_epi64(total, _mm512_slli_epi64::<3>(count(eights)));
    total = _mm512_add_epi64(total, _mm512_slli_epi64::<2>(count(fours)));
    total = _mm512_add_epi64(total, _mm512_slli_epi64::<1>(count(twos)));
    total = _mm512_add_epi64(total, count(ones));
    while i + LANE <= len {
        total = _mm512_add_epi64(total, count(load::<DIST>(x, y, i)));
        i += LANE;
    }
    if i < len {
        total = _mm512_add_epi64(total, count(load_tail::<DIST>(x, y, i, len - i)));
    }
    _mm512_reduce_add_epi64(total) as u64
}

/// hamming distance using the `avx512vpopcntdq` instruction
/// # Safety
/// the CPU must support `avx512f`, `avx512bw` and `avx512vpopcntdq` (see [has_vpopcntdq])
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
pub unsafe fn distance_vpopcnt(x: &[u8], y: &[u8]) -> u64 {
    assert_eq!(x.len(), y.len());
    vpopcnt_core::<true>(x.as_ptr(), y.as_ptr(), x.len())
}

/// hamming weight using the `avx512vpopcntdq` instruction
/// # Safety
/// the CPU must support `avx512f`, `avx512bw` and `avx512vpopcntdq` (see [has_vpopcntdq])
#[target_feature(enable = "avx512f,avx512bw,avx512vpopcntdq")]
pub unsafe fn weight_vpopcnt(x: &[u8]) -> u64 {
    vpopcnt_core::<false>(x.as_ptr(), x.as_ptr(), x.len())
}

/// hamming distance using the Harvey-Seal algorithm on avx512 registers
/// # Safety
/// the CPU must support `avx512f` and `avx512bw` (see [is_available])
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn distance_harvey_seal(x: &[u8], y: &[u8]) -> u64 {
    assert_eq!(x.len(), y.len());
    harvey_seal_core::<true>(x.as_ptr(), y.as_ptr(), x.len())
}

/// hamming weight using the Harvey-Seal algorithm on avx512 registers
/// # Safety
/// the CPU must support `avx512f` and `avx512bw` (see [is_available])
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn weight_harvey_seal(x: &[u8]) -> u64 {
    harvey_seal_core::<false>(x.as_ptr(), x.as_ptr(), x.len())
}

/// hamming distance with the best avx512 kernel available
/// # Safety
/// the CPU must support `avx512f` and `avx512bw` (see [is_available])
pub unsafe fn distance_vect(x: &[u8], y: &[u8]) -> u64 {
    if is_x86_feature_detected!("avx512vpopcntdq") {
        distance_vpopcnt(x, y)
    } else {
        distance_harvey_seal(x, y)
    }
}

/// hamming weight with the best avx512 kernel available
/// # Safety
/// the CPU must support `avx512f` and `avx512bw` (see [is_available])
pub unsafe fn weight_vect(x: &[u8]) -> u64 {
    if is_x86_feature_detected!("avx512vpopcntdq") {
        weight_vpopcnt(x)
    } else {
        weight_harvey_seal(x)
    }
}
