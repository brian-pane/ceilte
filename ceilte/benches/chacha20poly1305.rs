use core::hint::black_box;
use criterion::{Criterion, criterion_group, criterion_main};
use fearless_simd::{Level, Simd, dispatch};

use ceilte::symmetric::chacha20;

fn ceilte_chacha20poly1305(c: &mut Criterion) {
    let level = Level::new();
    dispatch!(level, simd => _celite_chacha20poly1305(simd, c));
}

fn _celite_chacha20poly1305<S: Simd>(simd: S, c: &mut Criterion) {
    let key: [u8; 32] = *b"0123456789abcdef0123456789abcdef";
    let nonce: [u8; 16] = *b"fedcba9876543210";
    let mut data = [0; 2048];
    c.bench_function("chacha20poly1305 2KB", |b| {
        b.iter(|| {
            let mut chacha20 = chacha20::ChaCha20::new(simd, &key, &nonce);
            chacha20.cipher_in_place(black_box(&mut data));
        })
    });
}

criterion_group!(benches, ceilte_chacha20poly1305);
criterion_main!(benches);
