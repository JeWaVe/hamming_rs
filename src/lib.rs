#[cfg(target_arch = "x86_64")]
use std::is_x86_feature_detected;

/// Computes hamming distance (naive version)
/// copied from [hamming bitwise fast crate](https://github.com/emschwartz/hamming-bitwise-fast/) as author agreed
pub fn distance_naive(x: &[u8], y: &[u8]) -> u64 {
    assert_eq!(x.len(), y.len());

    // Process 8 bytes at a time using u64
    let mut distance = x
        .chunks_exact(8)
        .zip(y.chunks_exact(8))
        .map(|(x_chunk, y_chunk)| {
            // This is safe because we know the chunks are exactly 8 bytes.
            // Also, we don't care whether the platform uses little-endian or big-endian
            // byte order. Since we're only XORing values, we just care that the
            // endianness is the same for both.
            let x_val = u64::from_ne_bytes(x_chunk.try_into().unwrap());
            let y_val = u64::from_ne_bytes(y_chunk.try_into().unwrap());
            (x_val ^ y_val).count_ones() as u64
        })
        .sum::<u64>();

    if x.len() % 8 != 0 {
        distance += x
            .chunks_exact(8)
            .remainder()
            .iter()
            .zip(y.chunks_exact(8).remainder())
            .map(|(x_byte, y_byte)| (x_byte ^ y_byte).count_ones() as u64)
            .sum::<u64>();
    }

    distance
}

/// computes hamming weight (naive version)
pub fn weight_naive(x: &[u8]) -> u64 {
    let mut accum: u64 = 0;
    for byte in x.iter() {
        accum += byte.count_ones() as u64;
    }
    accum
}

/// Minimal input length (in bytes) from which the avx512 kernels are used
#[cfg(target_arch = "x86_64")]
const AVX512_THRESHOLD: usize = 64;

/// Minimal input length (in bytes) from which the avx2 kernel is used for distance
#[cfg(target_arch = "x86_64")]
const AVX2_THRESHOLD: usize = 1024;

/// Computes hamming distance  
/// Uses highly optimized avx512 version if available (`avx512f` + `avx512bw`, and `avx512vpopcntdq` if present),
/// whatever the alignment of `x` and `y`  
/// Otherwise uses highly optimized avx2 version if available, assuming x and y have same memory alignment  
/// fallback on [distance_naive] if `x` and `y` have different alignment or if avx2/avx512 features are not available
/// # Arguments
/// * `x` - a byte slice (prefer 32 byte alignment to get highest performance with avx2)
/// * `y` - same
///
/// # Examples
/// ```
/// use hamming_rs::distance;
/// let x: [u8;5] = [0, 1, 2, 3, 4];
/// let y: [u8;5] = [0, 1, 3, 2, 4];
/// let dist = distance(&x, &y);
/// assert_eq!(2, dist);
/// ```
pub fn distance(x: &[u8], y: &[u8]) -> u64 {
    assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if x.len() >= AVX512_THRESHOLD && lib_avx512::is_available() {
            return lib_avx512::distance_vect(x, y);
        }
        // from benchmarks, it seems avx2 implementation is slower than naive for very small vectors
        if is_x86_feature_detected!("avx2") && x.len() >= AVX2_THRESHOLD {
            return lib_avx2::distance_vect(x, y);
        }
    }

    distance_naive(x, y)
}

/// Computes hamming weight  
/// Uses highly optimized avx512 or avx2 version if available
pub fn weight(x: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if x.len() >= AVX512_THRESHOLD && lib_avx512::is_available() {
            return lib_avx512::weight_vect(x);
        }
        if is_x86_feature_detected!("avx2") {
            return lib_avx2::weight_vect(x);
        }
    }

    weight_naive(x)
}

/// avx2 target specific functions
#[cfg(target_arch = "x86_64")]
pub mod lib_avx2;

/// avx512 target specific functions
#[cfg(target_arch = "x86_64")]
pub mod lib_avx512;

/// export utilies (such as cross platform aligned_alloc)
pub mod utils;

#[cfg(test)]
pub mod lib_test;
