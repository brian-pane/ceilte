// SPDX-License-Identifier: MIT

#![forbid(unsafe_code)]

use core::ops::{Add, BitOr, BitXor, Index, Shl, Shr};
use fearless_simd::{
    Bytes, Simd, SimdBase, SimdFrom, SimdSplit, u8x16, u8x32, u32x4, u32x8, u64x2,
};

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
    fn core_x4(&mut self, buffer: &mut [u8; 256]) {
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

        fn cols_to_rows<S: Simd>(cols: &[u32x4<S>; 4]) -> [u32x4<S>; 4] {
            // Input:
            //   cols[0] = [x0_0, x1_0, x2_0, x3_0]
            //   cols[1] = [x0_1, x1_1, x2_1, x3_1]
            //   cols[2] = [x0_2, x1_2, x2_2, x3_3]
            //   cols[3] = [x0_3, x1_3, x2_3, x3_3]
            // Output:
            //   rows[0] = [x0_0, x0_1, x0_2, x0_3]
            //   rows[1] = [x1_0, x1_1, x1_2, x1_3]
            //   rows[2] = [x2_0, x2_1, x2_2, x2_3]
            //   rows[3] = [x3_0, x3_1, x3_2, x3_3]

            // zip_0 = [(x0_0, x0_1), (x1_0, x1_1)]
            // zip_1 = [(x2_0, x2_1), (x3_0, x3_1)]
            let zip0: u64x2<S> = cols[0].zip_low(cols[1]).bitcast();
            let zip1: u64x2<S> = cols[0].zip_high(cols[1]).bitcast();

            // zip_2 = [(x0_2, x0_3), (x1_2, x1_3)]
            // zip_3 = [(x2_2, x2_3), (x3_2, x3_3)]
            let zip2: u64x2<S> = cols[2].zip_low(cols[3]).bitcast();
            let zip3: u64x2<S> = cols[2].zip_high(cols[3]).bitcast();

            [
                zip0.zip_low(zip2).bitcast(),
                zip0.zip_high(zip2).bitcast(),
                zip1.zip_low(zip3).bitcast(),
                zip1.zip_high(zip3).bitcast(),
            ]
        }

        let mut a_rows = cols_to_rows(&col_a);
        for a in a_rows.iter_mut() {
            *a = a.add(u32x4::simd_from(self.simd, Self::SIGMA));
        }
        let (key_low, key_high) = self.key.split();
        let mut b_rows = cols_to_rows(&col_b);
        for b in b_rows.iter_mut() {
            *b = b.add(key_low);
        }
        let mut c_rows = cols_to_rows(&col_c);
        for c in c_rows.iter_mut() {
            *c = c.add(key_high);
        }
        let mut d_rows = cols_to_rows(&col_d);
        for d in d_rows.iter_mut() {
            *d = d.add(self.nonce);
        }
        for (seq, row) in d_rows.iter_mut().enumerate().skip(1) {
            *row = row.add(u32x4::simd_from(self.simd, [seq as u32, 0, 0, 0]));
        }
        for i in 0..4 {
            Self::xor(
                a_rows[i],
                (&mut buffer[i * 64..i * 64 + 16]).try_into().unwrap(),
            );
            Self::xor(
                b_rows[i],
                (&mut buffer[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
            );
            Self::xor(
                c_rows[i],
                (&mut buffer[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
            );
            Self::xor(
                d_rows[i],
                (&mut buffer[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
            );
        }
        self.nonce = self.nonce.add(u32x4::simd_from(self.simd, [4, 0, 0, 0]));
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
        self.nonce = self.nonce.add(u32x4::simd_from(self.simd, [1, 0, 0, 0]));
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
    use fearless_simd::{Level, dispatch};

    // Test vectors from RFC 8439 appendix A.1
    #[test]
    fn chacha20_rfc8439_a1_test_vectors() {
        let level = Level::new();

        // Test vector 1
        let key = [0; 32];
        let nonce = [0; 16];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xade0b876, 0x903df1a0, 0xe56a5d40, 0x28bd8653,
            0xb819d2bd, 0x1aed8da0, 0xccef36a8, 0xc70d778b,
            0x7c5941da, 0x8d485751, 0x3fe02477, 0x374ad8b8,
            0xf4b8436a, 0x1ca11815, 0x69b687c3, 0x8665eeb2,
        ]);
        assert_eq!(data, expected.as_slice());

        // Test vector 2
        let key = [0; 32];
        // Block counter starts at 1
        let nonce = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xbee7079f, 0x7a385155, 0x7c97ba98, 0x0d082d73,
            0xa0290fcb, 0x6965e348, 0x3e53c612, 0xed7aee32,
            0x7621b729, 0x434ee69c, 0xb03371d5, 0xd539d874,
            0x281fed31, 0x45fb0a51, 0x1f0ae1ac, 0x6f4d794b,
        ]);
        assert_eq!(data, expected.as_slice());

        // Test vectors 1 and 2, concatenated
        let key = [0; 32];
        let nonce = [0; 16];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 128];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xade0b876, 0x903df1a0, 0xe56a5d40, 0x28bd8653,
            0xb819d2bd, 0x1aed8da0, 0xccef36a8, 0xc70d778b,
            0x7c5941da, 0x8d485751, 0x3fe02477, 0x374ad8b8,
            0xf4b8436a, 0x1ca11815, 0x69b687c3, 0x8665eeb2,

            0xbee7079f, 0x7a385155, 0x7c97ba98, 0x0d082d73,
            0xa0290fcb, 0x6965e348, 0x3e53c612, 0xed7aee32,
            0x7621b729, 0x434ee69c, 0xb03371d5, 0xd539d874,
            0x281fed31, 0x45fb0a51, 0x1f0ae1ac, 0x6f4d794b,
        ]);
        assert_eq!(data, expected.as_slice());

        // Test vector 3
        let key = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 1,
        ];
        let nonce = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0x2452eb3a, 0x9249f8ec, 0x8d829d9b, 0xddd4ceb1,
            0xe8252083, 0x60818b01, 0xf38422b8, 0x5aaa49c9,
            0xbb00ca8e, 0xda3ba7b4, 0xc4b592d1, 0xfdf2732f,
            0x4436274e, 0x2561b3c8, 0xebdd4aa6, 0xa0136c00,
        ]);
        assert_eq!(data, expected.as_slice());

        // Test vector 4
        let key = [
            0, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0,
        ];
        let nonce = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xfb4dd572, 0x4bc42ef1, 0xdf922636, 0x327f1394,
            0xa78dea8f, 0x5e269039, 0xa1bebbc1, 0xcaf09aae,
            0xa25ab213, 0x48a6b46c, 0x1b9d9bcb, 0x092c5be6,
            0x546ca624, 0x1bec45d5, 0x87f47473, 0x96f0992e,
        ]);
        assert_eq!(data, expected.as_slice());

        // Test vector 5
        let key = [0; 32];
        let nonce = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        let mut cipher = dispatch!(level, simd => ChaCha20::new(simd, &key, &nonce));
        let mut data = [0; 64];
        cipher.cipher(&mut data);
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0x374dc6c2, 0x3736d58c, 0xb904e24a, 0xcd3f93ef,
            0x88228b1a, 0x96a4dfb3, 0x5b76ab72, 0xc727ee54,
            0x0e0e978a, 0xf3145c95, 0x1b748ea8, 0xf786c297,
            0x99c28f5f, 0x628314e8, 0x398a19fa, 0x6ded1b53,
        ]);
        assert_eq!(data, expected.as_slice());
    }

    fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
        let mut result = Vec::with_capacity(vals.len() * 4);
        for val in vals {
            result.extend_from_slice(val.to_le_bytes().as_slice());
        }
        result
    }
}
