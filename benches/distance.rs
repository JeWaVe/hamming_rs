use std::time::Duration;

use criterion::{
    black_box, criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId,
    Criterion,
};

const KB: usize = 1024;

fn random_vector(len: usize) -> Vec<u8> {
    (0..len).map(|_| rand::random()).collect()
}

/// returns a slice of `len` random bytes, aligned on 256 bytes
fn random_aligned(len: usize) -> &'static [u8] {
    unsafe {
        let ptr = hamming_rs::utils::aligned_malloc(256, len.max(256));
        let data = random_vector(len);
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, len);
        std::slice::from_raw_parts(ptr, len)
    }
}

/// benches every distance implementation (reference crates, hamming_rs dispatcher and each kernel)
fn bench_dist_impls(
    group: &mut BenchmarkGroup<WallTime>,
    s: usize,
    xx: &[u8],
    yy: &[u8],
    with_strsim: bool,
) {
    if with_strsim {
        group.bench_with_input(BenchmarkId::new("strsim", s), &(xx, yy), |b, data| {
            b.iter(|| black_box(strsim::generic_hamming(data.0, data.1)))
        });
    }
    group.bench_with_input(BenchmarkId::new("hamming", s), &(xx, yy), |b, data| {
        b.iter(|| black_box(hamming::distance_fast(data.0, data.1)))
    });
    group.bench_with_input(BenchmarkId::new("hamming_rs", s), &(xx, yy), |b, data| {
        b.iter(|| black_box(hamming_rs::distance(data.0, data.1)))
    });
    group.bench_with_input(BenchmarkId::new("hamming_rs_naive", s), &(xx, yy), |b, data| {
        b.iter(|| black_box(hamming_rs::distance_naive(data.0, data.1)))
    });
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            group.bench_with_input(BenchmarkId::new("hamming_rs_avx2", s), &(xx, yy), |b, data| {
                b.iter(|| black_box(unsafe { hamming_rs::lib_avx2::distance_vect(data.0, data.1) }))
            });
        }
        if hamming_rs::lib_avx512::is_available() {
            group.bench_with_input(
                BenchmarkId::new("hamming_rs_avx512_harvey_seal", s),
                &(xx, yy),
                |b, data| {
                    b.iter(|| {
                        black_box(unsafe {
                            hamming_rs::lib_avx512::distance_harvey_seal(data.0, data.1)
                        })
                    })
                },
            );
        }
        if hamming_rs::lib_avx512::has_vpopcntdq() {
            group.bench_with_input(
                BenchmarkId::new("hamming_rs_avx512_vpopcnt", s),
                &(xx, yy),
                |b, data| {
                    b.iter(|| {
                        black_box(unsafe { hamming_rs::lib_avx512::distance_vpopcnt(data.0, data.1) })
                    })
                },
            );
        }
    }
}

const DIST_SIZES: [usize; 12] = [
    KB / 32,
    KB / 16,
    KB / 8,
    KB / 4,
    KB / 2,
    KB,
    KB * 2,
    KB * 4,
    KB * 8,
    KB * 16,
    KB * 32,
    KB * 64,
];

fn bench_dist_aligned(c: &mut Criterion) {
    let mut group = c.benchmark_group("distance_aligned");
    group
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    for &s in DIST_SIZES.iter() {
        let xx = random_aligned(s);
        let yy = random_aligned(s);
        bench_dist_impls(&mut group, s, xx, yy, true);
    }
    group.finish();
}

fn bench_dist_unaligned(c: &mut Criterion) {
    let mut group = c.benchmark_group("distance_unaligned");
    group
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    for &s in DIST_SIZES.iter() {
        // different offsets: x and y do not share the same alignment
        let vec_x = random_vector(s + 1);
        let vec_y = random_vector(s + 3);
        bench_dist_impls(&mut group, s, &vec_x[1..], &vec_y[3..], true);
    }
    group.finish();
}

fn bench_weight(c: &mut Criterion) {
    let sizes = [
        KB,
        KB * 2,
        KB * 4,
        KB * 8,
        KB * 16,
        KB * 32,
        KB * 64,
        KB * 128,
        KB * 256,
    ];
    let mut group = c.benchmark_group("weight");
    group
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    for &s in sizes.iter() {
        let xx = random_aligned(s);
        group.bench_with_input(BenchmarkId::new("hamming", s), &xx, |b, data| {
            b.iter(|| black_box(hamming::weight(data)))
        });
        group.bench_with_input(BenchmarkId::new("hamming_rs", s), &xx, |b, data| {
            b.iter(|| black_box(hamming_rs::weight(data)))
        });
        group.bench_with_input(BenchmarkId::new("hamming_rs_naive", s), &xx, |b, data| {
            b.iter(|| black_box(hamming_rs::weight_naive(data)))
        });
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") {
                group.bench_with_input(BenchmarkId::new("hamming_rs_avx2", s), &xx, |b, data| {
                    b.iter(|| black_box(unsafe { hamming_rs::lib_avx2::weight_vect(data) }))
                });
            }
            if hamming_rs::lib_avx512::is_available() {
                group.bench_with_input(
                    BenchmarkId::new("hamming_rs_avx512_harvey_seal", s),
                    &xx,
                    |b, data| {
                        b.iter(|| {
                            black_box(unsafe { hamming_rs::lib_avx512::weight_harvey_seal(data) })
                        })
                    },
                );
            }
            if hamming_rs::lib_avx512::has_vpopcntdq() {
                group.bench_with_input(
                    BenchmarkId::new("hamming_rs_avx512_vpopcnt", s),
                    &xx,
                    |b, data| {
                        b.iter(|| black_box(unsafe { hamming_rs::lib_avx512::weight_vpopcnt(data) }))
                    },
                );
            }
        }
    }
    group.finish();
}

criterion_group!(
    name = benches;
    config = Criterion::default();
    targets = bench_dist_aligned, bench_dist_unaligned, bench_weight);

criterion_main!(benches);
