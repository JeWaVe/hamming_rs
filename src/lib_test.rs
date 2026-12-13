use crate::utils;

unsafe fn random_data(x: *mut u8, len: usize) {
    for i in 0..len {
        *x.add(i) = rand::random();
    }
}

fn random_slice<'a>(size: usize) -> &'a [u8] {
    unsafe {
        let ptr = utils::aligned_malloc(64, size);
        random_data(ptr, size);
        return std::slice::from_raw_parts(ptr, size);
    }
}

#[test]
pub fn test_dist_naive() {
    let x = random_slice(12);
    let y = random_slice(12);
    let a = super::distance_naive(&x, &y);
    let b = hamming::distance(&x, &y);
    assert_eq!(a, b);
}

#[test]
pub fn test_weight_naive() {
    let x = random_slice(12);
    let a = super::weight_naive(&x);
    let b = hamming::weight(&x);
    assert_eq!(a, b);
}

#[test]
pub fn test_dist_avx() {
    let x = random_slice(1024);
    let y = random_slice(1024);
    let a = super::distance(&x, &y);
    let b = hamming::distance(&x, &y);
    assert_eq!(a, b);
}

#[test]
pub fn test_weight_avx() {
    let x = random_slice(1024);
    let a = super::weight(&x);
    let b = hamming::weight(&x);
    assert_eq!(a, b);
}

#[test]
pub fn test_dist_avx_2() {
    let x = random_slice(12);
    let y = random_slice(12);
    let a = super::distance(&x, &y);
    let b = hamming::distance(&x, &y);
    assert_eq!(a, b);
}

#[test]
pub fn test_weight_avx_2() {
    let x = random_slice(12);
    let a = super::weight(&x);
    let b = hamming::weight(&x);
    assert_eq!(a, b);
}

#[test]
pub fn test_dist_avx_3() {
    let x = random_slice(128);
    let y = random_slice(128);
    let a = super::distance(&x, &y);
    let b = hamming::distance(&x, &y);
    assert_eq!(a, b);
}

#[test]
pub fn test_weight_avx_3() {
    let x = random_slice(128);
    let a = super::weight(&x);
    let b = hamming::weight(&x);
    assert_eq!(a, b);
}

pub fn black_box<T>(dummy: T) -> T {
    unsafe {
        let ret = std::ptr::read_volatile(&dummy);
        std::mem::forget(dummy);
        ret
    }
}

/// lengths covering empty input, partial lanes, exact multiples of 32/64 bytes
/// and of the harvey-seal blocks (512 bytes for avx2, 1024 bytes for avx512)
const LENGTHS: [usize; 24] = [
    0, 1, 7, 8, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 257, 511, 512, 1023, 1024, 1025,
    2047, 2048, 4096 + 13, 16384 + 960,
];

fn random_vec(size: usize) -> Vec<u8> {
    (0..size).map(|_| rand::random()).collect()
}

/// checks `dist` against the reference implementation, for every length and several
/// (possibly different) alignments of both inputs
fn check_distance(dist: impl Fn(&[u8], &[u8]) -> u64) {
    for &len in LENGTHS.iter() {
        for (ox, oy) in [(0, 0), (1, 1), (3, 3), (1, 2), (0, 5), (7, 0)] {
            let x = random_vec(len + ox);
            let y = random_vec(len + oy);
            let (x, y) = (&x[ox..], &y[oy..]);
            assert_eq!(dist(x, y), hamming::distance(x, y), "len={len} offsets=({ox},{oy})");
            assert_eq!(dist(x, x), 0, "len={len}");
            let not_x: Vec<u8> = x.iter().map(|b| !b).collect();
            assert_eq!(dist(x, &not_x), 8 * len as u64, "len={len}");
        }
    }
}

/// checks `weight` against the reference implementation, for every length and several alignments
fn check_weight(weight: impl Fn(&[u8]) -> u64) {
    for &len in LENGTHS.iter() {
        for o in [0, 1, 3, 7] {
            let x = random_vec(len + o);
            let x = &x[o..];
            assert_eq!(weight(x), hamming::weight(x), "len={len} offset={o}");
            assert_eq!(weight(&vec![0u8; len]), 0, "len={len}");
            assert_eq!(weight(&vec![0xffu8; len]), 8 * len as u64, "len={len}");
        }
    }
}

#[test]
pub fn test_distance_all_sizes() {
    check_distance(super::distance_naive);
    check_distance(super::distance);
}

#[test]
pub fn test_weight_all_sizes() {
    check_weight(super::weight_naive);
    check_weight(super::weight);
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_distance_avx2_kernel() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("avx2 not available -- skipped");
        return;
    }
    check_distance(|x, y| unsafe { crate::lib_avx2::distance_vect(x, y) });
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_weight_avx2_kernel() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("avx2 not available -- skipped");
        return;
    }
    check_weight(|x| unsafe { crate::lib_avx2::weight_vect(x) });
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_distance_avx512_harvey_seal() {
    if !crate::lib_avx512::is_available() {
        eprintln!("avx512f/avx512bw not available -- skipped");
        return;
    }
    check_distance(|x, y| unsafe { crate::lib_avx512::distance_harvey_seal(x, y) });
    check_distance(|x, y| unsafe { crate::lib_avx512::distance_vect(x, y) });
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_weight_avx512_harvey_seal() {
    if !crate::lib_avx512::is_available() {
        eprintln!("avx512f/avx512bw not available -- skipped");
        return;
    }
    check_weight(|x| unsafe { crate::lib_avx512::weight_harvey_seal(x) });
    check_weight(|x| unsafe { crate::lib_avx512::weight_vect(x) });
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_distance_avx512_vpopcnt() {
    if !crate::lib_avx512::has_vpopcntdq() {
        eprintln!("avx512vpopcntdq not available -- skipped");
        return;
    }
    check_distance(|x, y| unsafe { crate::lib_avx512::distance_vpopcnt(x, y) });
}

#[cfg(target_arch = "x86_64")]
#[test]
pub fn test_weight_avx512_vpopcnt() {
    if !crate::lib_avx512::has_vpopcntdq() {
        eprintln!("avx512vpopcntdq not available -- skipped");
        return;
    }
    check_weight(|x| unsafe { crate::lib_avx512::weight_vpopcnt(x) });
}

/// large input: checks there is no overflow in the vector accumulators
#[test]
pub fn test_weight_large_all_ones() {
    let len = 4 * 1024 * 1024 + 17;
    let x = vec![0xffu8; len];
    assert_eq!(super::weight(&x), 8 * len as u64);
    let y = vec![0u8; len];
    assert_eq!(super::distance(&x, &y), 8 * len as u64);
}

#[test]
#[should_panic]
pub fn test_distance_length_mismatch() {
    super::distance(&[0u8; 128], &[0u8; 127]);
}
