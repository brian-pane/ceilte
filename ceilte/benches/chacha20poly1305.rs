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
                let input = vec![0u8; *size];
                let mut output = vec![0u8; *size];
                b.iter(|| {
                    dispatch!(level, simd => { ceilte_chacha20poly1305(simd, &key, &nonce, &aad, input.as_slice(), output.as_mut_slice()); });
                })
            });
    }

    fn ceilte_chacha20poly1305<S: Simd>(
        simd: S,
        key: &[u8; 32],
        nonce: &[u8; 12],
        aad: &[u8],
        input: &[u8],
        output: &mut [u8],
    ) {
        let chacha20poly1305 = ChaCha20Poly1305::new(simd, key);
        _ = chacha20poly1305.encrypt(
            black_box(nonce),
            black_box(aad),
            black_box(input),
            black_box(output),
        );
    }
}

criterion_group!(benches, bench_chacha20poly1305);
criterion_main!(benches);
