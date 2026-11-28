// SPDX-License-Identifier: MIT

use core::ops::{Add, BitOr, BitXor, Index, Shl, Shr};
use fearless_simd::{Bytes, Simd, SimdBase, SimdFrom, SimdSplit, u8x16, u8x32, u32x4, u32x8};

pub struct ChaCha20<S: Simd> {
    key: u32x8<S>,
    nonce: u32x4<S>,
    simd: S,
}

macro_rules! rotate_left {
    ($reg:expr, 8) => {
        $reg.swizzle_dyn([3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14])
    };
    ($reg:expr, 16) => {
        $reg.swizzle_dyn([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13])
    };
    ($reg:expr, $rot:literal) => {
        $reg.shl($rot).bitor($reg.shr(32 - $rot))
    };
}

// Compute a round of ChaCha for each of one or more blocks.
// Each block is represented as (a, b, c, d)
macro_rules! round {
    ($($a:expr, $b:expr, $c:expr, $d:expr),+) => {
        $(
            $a = $a.add($b);
        )+
        $(
            $d = $d.bitxor($a);
            $d = rotate_left!($d, 16);
        )+
        $(
            $c = $c.add($d);
        )+
        $(
            $b = $b.bitxor($c);
            $b = rotate_left!($b, 12);
        )+
        $(
            $a = $a.add($b);
        )+
        $(
            $d = $d.bitxor($a);
            $d = rotate_left!($d, 8);
        )+
        $(
            $c = $c.add($d);
        )+
        $(
            $b = $b.bitxor($c);
            $b = rotate_left!($b, 7);
        )+
    }
}

impl<S: Simd> ChaCha20<S> {
    pub fn new(simd: S, key: &[u8; 32], nonce: &[u8; 16]) -> Self {
        let key = u32x8::from_bytes(u8x32::simd_from(simd, *key));
        let nonce = u32x4::from_bytes(u8x16::simd_from(simd, *nonce));
        Self { key, nonce, simd }
    }

    const SIGMA: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];

    pub fn cipher(&mut self, buffer: &mut [u8]) {
        let (blocks_x4, remainder) = buffer.as_chunks_mut::<256>();
        for block_x4 in blocks_x4 {
            self.core_x4(block_x4);
        }
        let (blocks_x1, remainder) = remainder.as_chunks_mut::<64>();
        for block_x1 in blocks_x1 {
            self.core_x1(block_x1);
        }
        if !remainder.is_empty() {
            let mut keystream = [0; 64];
            self.core_x1(&mut keystream);
            for (out, key) in remainder.iter_mut().zip(keystream.iter()) {
                *out ^= key;
            }
        }
    }

    // Compute four blocks of ChaCha20 and exclusive-or the results onto `buffer`.
    fn core_x4(&self, buffer: &mut [u8; 256]) {
        // Transpose the state into columns, which will make it more efficient to
        // compute the ChaCha rounds.
        let mut col_a = [
            u32x4::simd_from(self.simd, Self::SIGMA[0]),
            u32x4::simd_from(self.simd, Self::SIGMA[1]),
            u32x4::simd_from(self.simd, Self::SIGMA[2]),
            u32x4::simd_from(self.simd, Self::SIGMA[3]),
        ];
        let mut col_b = [
            u32x4::simd_from(self.simd, *self.key.index(0)),
            u32x4::simd_from(self.simd, *self.key.index(1)),
            u32x4::simd_from(self.simd, *self.key.index(2)),
            u32x4::simd_from(self.simd, *self.key.index(3)),
        ];
        let mut col_c = [
            u32x4::simd_from(self.simd, *self.key.index(4)),
            u32x4::simd_from(self.simd, *self.key.index(5)),
            u32x4::simd_from(self.simd, *self.key.index(6)),
            u32x4::simd_from(self.simd, *self.key.index(7)),
        ];
        let n0 = *self.nonce.index(0);
        let mut col_d = [
            u32x4::from_slice(
                self.simd,
                &[
                    n0,
                    n0.wrapping_add(1),
                    n0.wrapping_add(2),
                    n0.wrapping_add(3),
                ],
            ),
            u32x4::simd_from(self.simd, *self.nonce.index(1)),
            u32x4::simd_from(self.simd, *self.nonce.index(2)),
            u32x4::simd_from(self.simd, *self.nonce.index(3)),
        ];

        // Compute 20 rounds of ChaCha.
        for _ in 0..10 {
            #[rustfmt::skip]
            round!(
                col_a[0], col_b[0], col_c[0], col_d[0],
                col_a[1], col_b[1], col_c[1], col_d[1],
                col_a[2], col_b[2], col_c[2], col_d[2],
                col_a[3], col_b[3], col_c[3], col_d[3]
            );
            // The operands are permuted differently for the odd-numbered rounds.
            #[rustfmt::skip]
            round!(
                col_a[0], col_b[1], col_c[2], col_d[3],
                col_a[1], col_b[2], col_c[3], col_d[0],
                col_a[2], col_b[3], col_c[0], col_d[1],
                col_a[3], col_b[0], col_c[1], col_d[2]
            );
        }

        Self::xor(col_a[0], (&mut buffer[0..16]).try_into().unwrap());
        Self::xor(col_a[1], (&mut buffer[64..80]).try_into().unwrap());
        Self::xor(col_a[2], (&mut buffer[128..144]).try_into().unwrap());
        Self::xor(col_a[3], (&mut buffer[192..208]).try_into().unwrap());
        Self::xor(col_b[0], (&mut buffer[16..32]).try_into().unwrap());
        Self::xor(col_b[1], (&mut buffer[80..96]).try_into().unwrap());
    }

    // Compute one block of ChaCha20 and exclusive-or the results onto `buffer`.
    fn core_x1(&mut self, buffer: &mut [u8; 64]) {
        let mut row_a = u32x4::simd_from(self.simd, Self::SIGMA);
        let (mut row_b, mut row_c) = self.key.split();
        let mut row_d = self.nonce;
        let row_a_saved = row_a;
        let row_b_saved = row_b;
        let row_c_saved = row_c;
        let row_d_saved = row_d;

        for _ in 0..10 {
            round!(row_a, row_b, row_c, row_d);

            // For the odd-numbered rounds, the operands are mixed differently,
            // so we have to shuffle the vector lanes.
            row_b = row_b.rotate_elements_left::<1>();
            row_c = row_c.rotate_elements_left::<2>();
            row_d = row_d.rotate_elements_left::<3>();
            round!(row_a, row_b, row_c, row_d);
            row_b = row_b.rotate_elements_left::<3>();
            row_c = row_c.rotate_elements_left::<2>();
            row_d = row_d.rotate_elements_left::<1>();
        }

        row_a = row_a.add(row_a_saved);
        row_b = row_b.add(row_b_saved);
        row_c = row_c.add(row_c_saved);
        row_d = row_d.add(row_d_saved);
        Self::xor(row_a, (&mut buffer[0..16]).try_into().unwrap());
        Self::xor(row_b, (&mut buffer[16..32]).try_into().unwrap());
        Self::xor(row_c, (&mut buffer[32..48]).try_into().unwrap());
        Self::xor(row_d, (&mut buffer[48..64]).try_into().unwrap());
    }

    // Exclusive-or `value` onto the contents of `buffer`.
    fn xor(value: u32x4<S>, buffer: &mut [u8; 16]) {
        let current = u8x16::simd_from(value.simd, *buffer);
        let result = value.to_bytes().bitxor(current);
        result.store_array(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem;
    use fearless_simd::{Level, dispatch};

    #[test]
    fn chacha20_rfc8439_test_vectors() {
        let level = Level::new();

        // Test vectors from RFC 8439 appendix A.1
        let key = [0; 32];
        let nonce = [0; 16];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected: [u32; 16] = [
            0xade0b876, 0x903df1a0, 0xe56a5d40, 0x28bd8653,
            0xb819d2bd, 0x1aed8da0, 0xccef36a8, 0xc70d778b,
            0x7c5941da, 0x8d485751, 0x3fe02477, 0x374ad8b8,
            0xf4b8436a, 0x1ca11815, 0x69b687c3, 0x8665eeb2
        ];
        assert_eq!(data, unsafe {
            mem::transmute::<[u32; 16], [u8; 64]>(expected)
        });
    }
}
