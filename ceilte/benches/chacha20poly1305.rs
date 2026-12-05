use aws_lc_rs::aead::{CHACHA20_POLY1305, LessSafeKey, UnboundKey};
use core::hint::black_box;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fearless_simd::{Level, Simd, dispatch};

use ceilte::symmetric::chacha20poly1305::ChaCha20Poly1305;

fn bench_chacha20poly1305(c: &mut Criterion) {
    let key = [1u8; 32];
    let aad = [2u8; 20];
    let nonce = [3u8; 12];

    let level = Level::new();
    let mut group = c.benchmark_group("chacha20poly1305");
    for (buf_size, label) in [(32, "32B"), (1500, "1500B"), (2048, "2KB"), (16384, "16KB")] {
        group.throughput(Throughput::Bytes(buf_size as u64));
        group.bench_with_input(
            BenchmarkId::new("ceilte", label), &buf_size,
            |b, size| {
                let mut inout = vec![0u8; *size];
                b.iter(|| {
                    dispatch!(level, simd => { ceilte_chacha20poly1305(simd, &key, &nonce, &aad, inout.as_mut_slice()); });
                })
            });
        group.bench_with_input(BenchmarkId::new("aws-lc", label), &buf_size, |b, size| {
            let mut inout = vec![0u8; *size];
            b.iter(|| {
                aws_lc_chacha20poly1305(&key, &nonce, &aad, inout.as_mut_slice());
            })
        });
    }

    fn ceilte_chacha20poly1305<S: Simd>(
        simd: S,
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        inout: &mut [u8],
    ) {
        let chacha20poly1305 = ChaCha20Poly1305::new(simd, key);
        _ = black_box(chacha20poly1305.encrypt_in_place(
            simd,
            black_box(nonce),
            black_box(aad),
            black_box(inout),
        ));
    }

    fn aws_lc_chacha20poly1305(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], inout: &mut [u8]) {
        let key = UnboundKey::new(&CHACHA20_POLY1305, key).unwrap();
        let key = LessSafeKey::new(key);
        _ = black_box(
            key.seal_in_place_separate_tag(
                nonce.into(),
                black_box(aws_lc_rs::aead::Aad::from(aad)),
                black_box(inout),
            )
            .unwrap(),
        );
    }
}

criterion_group!(benches, bench_chacha20poly1305);
criterion_main!(benches);
