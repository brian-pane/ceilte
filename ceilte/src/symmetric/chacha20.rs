// SPDX-License-Identifier: MIT

use crate::common::{Secret, SecretSlice, SecretSliceMut, SecretZone};
use crate::symmetric::poly1305::Poly1305;
use core::cmp::min;
use core::marker::PhantomData;
use core::ops::{Add, BitOr, BitXor, Shl, Shr};
use fearless_simd::{
    Bytes, Simd, SimdBase, SimdFrom, SimdSplit, u8x16, u8x32, u32x4, u32x8, u64x2, u64x4,
};
use fearless_simd_macros::simd;

pub(crate) struct ChaCha20<S: Simd> {
    key: Secret<u32x8<S>>,
    nonce: u32x4<S>,
    _simd: PhantomData<S>,
}

// StitchedMac describes a Message Authentication Code whose calculation
// can be stitched into the ChaCha implementation for faster processing.
pub(crate) trait StitchedMac<S: Simd> {
    fn add_block(&mut self, simd: S, block: u8x16<S>);
    fn add_padded(&mut self, simd: S, input: &[u8]);
}

// A dummy implementation of StitchedMac that does no computation.
pub(crate) struct NoMac {}

impl<S: Simd> StitchedMac<S> for NoMac {
    #[simd]
    fn add_block(&mut self, _simd: S, _block: u8x16<S>) {}

    #[simd]
    fn add_padded(&mut self, _simd: S, _input: &[u8]) {}
}

impl<S: Simd> StitchedMac<S> for Poly1305<S> {
    #[simd]
    fn add_block(&mut self, simd: S, block: u8x16<S>) {
        Poly1305::add_block(self, simd, block);
    }

    #[simd]
    fn add_padded(&mut self, simd: S, input: &[u8]) {
        Poly1305::add_padded(self, simd, input)
    }
}

// A value on which the ChaCha round computations can be done,
// e.g. a 32-bit unsigned integer or a vector thereof. This
// abstraction enables the `round!` macro to work for both
// scalar and vector values.
trait ChaChaOperand<S: Simd> {
    // Wrapping add
    fn sum(&mut self, simd: S, rhs: Self);
    // Rotate left by `N` bits
    fn rol<const N: u32>(&mut self, simd: S);
    // Exclusive-or
    fn xor(&mut self, simd: S, rhs: Self);
}

impl<S: Simd> ChaChaOperand<S> for u32x4<S> {
    #[simd]
    fn sum(&mut self, simd: S, rhs: Self) {
        *self = self.add(rhs);
    }

    #[simd]
    fn rol<const N: u32>(&mut self, simd: S) {
        // Generally speaking, rustc+LLVM generates efficient code from
        // this, even on targets with no vector rotate instruction.
        // On aarch64, for example, the rotate-by-8 case becomes a `tbl`
        // instruction, the by-16 becomes `vrev32`, and the general case
        // that's expressed as two shifts and a bitwise-OR in the Rust
        // code becomes a `shl; usra` pair (no actual OR opcode needed).
        *self = if N == 8 {
            self.swizzle_dyn([3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14])
        } else if N == 16 {
            self.swizzle_dyn([2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13])
        } else {
            self.shl(N).bitor(self.shr(32 - N))
        };
    }

    #[simd]
    fn xor(&mut self, simd: S, rhs: Self) {
        *self = self.bitxor(rhs);
    }
}

impl<S: Simd> ChaChaOperand<S> for u32x8<S> {
    #[simd]
    fn sum(&mut self, simd: S, rhs: Self) {
        *self = self.add(rhs);
    }

    #[simd]
    fn rol<const N: u32>(&mut self, simd: S) {
        *self = if N == 8 {
            self.swizzle_dyn([
                3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 19, 16, 17, 18, 23, 20, 21,
                22, 27, 24, 25, 26, 31, 28, 29, 30,
            ])
        } else if N == 16 {
            self.swizzle_dyn([
                2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 18, 19, 16, 17, 22, 23, 20,
                21, 26, 27, 24, 25, 30, 31, 28, 29,
            ])
        } else {
            self.shl(N).bitor(self.shr(32 - N))
        };
    }

    #[simd]
    fn xor(&mut self, simd: S, rhs: Self) {
        *self = self.bitxor(rhs);
    }
}

impl<S: Simd> ChaChaOperand<S> for u32 {
    fn sum(&mut self, _simd: S, rhs: Self) {
        *self = self.wrapping_add(rhs);
    }

    fn rol<const N: u32>(&mut self, _simd: S) {
        *self = self.rotate_left(N);
    }

    fn xor(&mut self, _simd: S, rhs: Self) {
        *self = self.bitxor(rhs);
    }
}

// Compute a round of ChaCha for each of one or more blocks.
// Each block is represented as (a, b, c, d) and the computation
// of multiple blocks is interleaved to help the CPU schedule
// instructions that don't depend on each other's results.
macro_rules! round {
    ($simd:expr, $($a:expr, $b:expr, $c:expr, $d:expr),+) => {
        $(  $a.sum($simd, $b);    )+
        $(  $d.xor($simd, $a);    )+
        $(  $d.rol::<16>($simd);  )+
        $(  $c.sum($simd, $d);    )+
        $(  $b.xor($simd, $c);    )+
        $(  $b.rol::<12>($simd);  )+
        $(  $a.sum($simd, $b);    )+
        $(  $d.xor($simd, $a);    )+
        $(  $d.rol::<8>($simd);   )+
        $(  $c.sum($simd, $d);    )+
        $(  $b.xor($simd, $c);    )+
        $(  $b.rol::<7>($simd);   )+
    }
}

impl<S: Simd> ChaCha20<S> {
    /// Construct a ChaCha20 cipher with the specified key and nonce.
    /// Note: the lower 32 bits of the nonce are used as the initial
    /// block counter.
    #[simd]
    pub(crate) fn new(simd: S, key: &[u8; 32], nonce: &[u8; 16]) -> Self {
        let key = Secret::new(u32x8::from_bytes(u8x32::simd_from(simd, *key)));
        let nonce = u32x4::from_bytes(u8x16::simd_from(simd, *nonce));
        Self {
            key,
            nonce,
            _simd: PhantomData,
        }
    }

    const SIGMA: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];

    /// Encrypt or decrypt `buffer`.
    #[simd]
    pub(crate) fn cipher_in_place<const ENCRYPT: bool, M: StitchedMac<S>>(
        &mut self,
        simd: S,
        buffer: &mut [u8],
        mac: &mut M,
    ) {
        let _secret_zone = SecretZone::new();
        let mut remainder = &mut *SecretSliceMut::new(buffer);

        macro_rules! process_blocks {
            ($block_size:literal, $block_function:path) => {
                let blocks;
                (blocks, remainder) = remainder.as_chunks_mut::<$block_size>();
                for block in blocks {
                    if !ENCRYPT {
                        for block in block.as_chunks::<16>().0 {
                            mac.add_block(simd, u8x16::simd_from(simd, *block));
                        }
                    }
                    $block_function(self, simd, block);
                    if ENCRYPT {
                        for block in block.as_chunks::<16>().0 {
                            mac.add_block(simd, u8x16::simd_from(simd, *block));
                        }
                    }
                }
            };
        }

        process_blocks!(512, Self::process_block_x8_in_place);
        process_blocks!(256, Self::process_block_x4_in_place);
        process_blocks!(128, Self::process_block_x2_in_place);
        process_blocks!(64, Self::process_block_x1_in_place);

        if !remainder.is_empty() {
            let mut keystream = [0; 64];
            keystream[..remainder.len()].copy_from_slice(remainder);
            if !ENCRYPT {
                mac.add_padded(simd, &keystream[0..remainder.len()]);
            }
            self.process_block_x1_in_place(simd, &mut keystream);
            remainder.copy_from_slice(&keystream[..remainder.len()]);
            if ENCRYPT {
                mac.add_padded(simd, &keystream[0..remainder.len()]);
            }
        }
    }

    /// Encrypt or decrypt the contents of `input` and `output`.
    /// If `output` is a smaller slice than `input`, only the first
    /// `output.len()` bytes of `input` are processed.
    #[simd]
    pub(crate) fn cipher<const ENCRYPT: bool, M: StitchedMac<S>>(
        &mut self,
        simd: S,
        input: &[u8],
        output: &mut [u8],
        mac: &mut M,
    ) {
        let _secret_zone = SecretZone::new();
        let input = &input[..min(input.len(), output.len())];
        let mut remainder = &*SecretSlice::new(input);
        let output = &mut *SecretSliceMut::new(output);
        let mut offset = 0;

        macro_rules! process_blocks {
            ($block_size:literal, $block_function:path) => {
                let blocks;
                (blocks, remainder) = remainder.as_chunks::<$block_size>();
                for block in blocks {
                    if !ENCRYPT {
                        for block in block.as_chunks::<16>().0 {
                            mac.add_block(simd, u8x16::simd_from(simd, *block));
                        }
                    }
                    $block_function(
                        self,
                        simd,
                        block,
                        (&mut output[offset..offset + $block_size])
                            .try_into()
                            .unwrap(),
                    );
                    if ENCRYPT {
                        for block in output[offset..offset + $block_size].as_chunks::<16>().0 {
                            mac.add_block(simd, u8x16::simd_from(simd, *block));
                        }
                    }
                    offset += $block_size;
                }
            };
        }

        process_blocks!(512, Self::process_block_x8);
        process_blocks!(256, Self::process_block_x4);
        process_blocks!(128, Self::process_block_x2);
        process_blocks!(64, Self::process_block_x1);
        if !remainder.is_empty() {
            let mut keystream = [0; 64];
            keystream[..remainder.len()].copy_from_slice(remainder);
            if !ENCRYPT {
                mac.add_padded(simd, &keystream[0..remainder.len()]);
            }
            self.process_block_x1_in_place(simd, &mut keystream);
            output[offset..offset + remainder.len()].copy_from_slice(&keystream[..remainder.len()]);
            if ENCRYPT {
                mac.add_padded(simd, &keystream[0..remainder.len()]);
            }
        }
    }

    // Compute eight blocks of ChaCha20 and exclusive-or the results onto `buffer`.
    #[simd]
    fn process_block_x8_in_place(&mut self, simd: S, buffer: &mut [u8; 512]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x8(simd);
        let mut offset = 0;
        for i in 0..4 {
            let (a0, a1) = a_rows[i].split();
            let (b0, b1) = b_rows[i].split();
            let (c0, c1) = c_rows[i].split();
            let (d0, d1) = d_rows[i].split();
            Self::xor_in_place(
                simd,
                a0,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                b0,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                c0,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                d0,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                a1,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                b1,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                c1,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                d1,
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
        }
    }

    // Compute eight blocks of ChaCha20 and exclusive-or the results onto `buffer`.
    #[simd]
    fn process_block_x8(&mut self, simd: S, input: &[u8; 512], output: &mut [u8; 512]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x8(simd);
        let mut offset = 0;
        for i in 0..4 {
            let (a0, a1) = a_rows[i].split();
            let (b0, b1) = b_rows[i].split();
            let (c0, c1) = c_rows[i].split();
            let (d0, d1) = d_rows[i].split();
            Self::xor(
                simd,
                a0,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                b0,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                c0,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                d0,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                a1,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                b1,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                c1,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor(
                simd,
                d1,
                (&input[offset..offset + 16]).try_into().unwrap(),
                (&mut output[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
        }
    }

    #[allow(clippy::type_complexity)]
    #[simd]
    fn core_x8(&mut self, simd: S) -> ([u32x8<S>; 4], [u32x8<S>; 4], [u32x8<S>; 4], [u32x8<S>; 4]) {
        // Transpose the state into columns, which will make it more efficient to
        // compute the ChaCha rounds.

        // Transpose the state into columns, which will make it more efficient to
        // compute the ChaCha rounds.
        let mut col_a = [
            u32x8::simd_from(simd, Self::SIGMA[0]),
            u32x8::simd_from(simd, Self::SIGMA[1]),
            u32x8::simd_from(simd, Self::SIGMA[2]),
            u32x8::simd_from(simd, Self::SIGMA[3]),
        ];
        let mut col_b = [
            u32x8::simd_from(simd, self.key[0]),
            u32x8::simd_from(simd, self.key[1]),
            u32x8::simd_from(simd, self.key[2]),
            u32x8::simd_from(simd, self.key[3]),
        ];
        let mut col_c = [
            u32x8::simd_from(simd, self.key[4]),
            u32x8::simd_from(simd, self.key[5]),
            u32x8::simd_from(simd, self.key[6]),
            u32x8::simd_from(simd, self.key[7]),
        ];
        let mut col_d = [
            u32x8::simd_from(simd, self.nonce[0]),
            u32x8::simd_from(simd, self.nonce[1]),
            u32x8::simd_from(simd, self.nonce[2]),
            u32x8::simd_from(simd, self.nonce[3]),
        ];
        for i in 1..8 {
            col_d[0][i] = col_d[0][i].wrapping_add(i as u32);
        }

        // Compute 20 rounds of ChaCha.
        for _ in 0..10 {
            #[rustfmt::skip]
            round!(
                simd,
                col_a[0], col_b[0], col_c[0], col_d[0],
                col_a[1], col_b[1], col_c[1], col_d[1],
                col_a[2], col_b[2], col_c[2], col_d[2],
                col_a[3], col_b[3], col_c[3], col_d[3]
            );
            #[rustfmt::skip]
            round!(
                simd,
                col_a[0], col_b[1], col_c[2], col_d[3],
                col_a[1], col_b[2], col_c[3], col_d[0],
                col_a[2], col_b[3], col_c[0], col_d[1],
                col_a[3], col_b[0], col_c[1], col_d[2]
            );
        }

        // Transpose a group of column-wise vectors into row-wise.
        fn cols_to_rows<S: Simd>(cols: &[u32x8<S>; 4]) -> [u32x8<S>; 4] {
            // Input:
            //   cols[0] = [x0_0, x1_0, x2_0, x3_0, x4_0, x5_0, x6_0, x7_0]
            //   cols[1] = [x0_1, x1_1, x2_1, x3_1, x4_1, x5_1, x6_1, x7_1]
            //   cols[2] = [x0_2, x1_2, x2_2, x3_2, x4_2, x5_2, x6_2, x7_2]
            //   cols[3] = [x0_3, x1_3, x2_3, x3_3, x4_3, x5_3, x6_3, x7_3]
            // Output:
            //   rows[0] = [x0_0, x0_1, x0_2, x0_3, x1_0, x1_1, x1_2, x1_3]
            //   rows[1] = [x2_0, x2_1, x2_2, x2_3, x3_0, x3_1, x3_2, x3_3]
            //   rows[2] = [x4_0, x4_1, x4_2, x4_3, x5_0, x5_1, x5_2, x5_3]
            //   rows[3] = [x6_0, x6_1, x6_2, x6_3, x7_0, x7_1, x7_2, x7_3]

            // zip0 = [(x0_0, x0_1), (x1_0, x1_1), (x2_0, x2_1), (x3_0, x3_1)]
            // zip1 = [(x4_0, x4_1), (x5_0, x5_1), (x6_0, x6_1), (x7_0, x7_1)]

            let (zip0, zip1) = cols[0].interleave(cols[1]);
            let zip0: u64x4<S> = zip0.bitcast();
            let zip1: u64x4<S> = zip1.bitcast();

            // zip2 = [(x0_2, x0_3), (x1_2, x1_3), (x2_2, x2_3), (x3_0, x3_3)]
            // zip3 = [(x4_2, x4_3), (x5_2, x5_3), (x6_2, x6_3), (x7_2, x7_3)]
            let (zip2, zip3) = cols[2].interleave(cols[3]);
            let zip2: u64x4<S> = zip2.bitcast();
            let zip3: u64x4<S> = zip3.bitcast();

            [
                zip0.zip_low(zip2).bitcast(),
                zip0.zip_high(zip2).bitcast(),
                zip1.zip_low(zip3).bitcast(),
                zip1.zip_high(zip3).bitcast(),
            ]
        }

        // Add the original value to each row to complete the ChaCha computation.
        let mut a_rows = cols_to_rows(&col_a);
        for a in a_rows.iter_mut() {
            *a = a.add(u32x8::block_splat(u32x4::simd_from(simd, Self::SIGMA)));
        }
        let (key_low, key_high) = self.key.split();
        let mut b_rows = cols_to_rows(&col_b);
        for b in b_rows.iter_mut() {
            *b = b.add(u32x8::block_splat(key_low));
        }
        let mut c_rows = cols_to_rows(&col_c);
        for c in c_rows.iter_mut() {
            *c = c.add(u32x8::block_splat(key_high));
        }
        let mut d_rows = cols_to_rows(&col_d);
        for d in d_rows.iter_mut() {
            *d = d.add(u32x8::block_splat(self.nonce));
            d[4] = d[4].wrapping_add(1);
            self.nonce[0] = self.nonce[0].wrapping_add(2);
        }

        (a_rows, b_rows, c_rows, d_rows)
    }

    // Compute four blocks of ChaCha20 and exclusive-or the results onto `buffer`.
    #[simd]
    fn process_block_x4_in_place(&mut self, simd: S, buffer: &mut [u8; 256]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x4(simd);
        for i in 0..4 {
            Self::xor_in_place(
                simd,
                a_rows[i],
                (&mut buffer[i * 64..i * 64 + 16]).try_into().unwrap(),
            );
            Self::xor_in_place(
                simd,
                b_rows[i],
                (&mut buffer[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
            );
            Self::xor_in_place(
                simd,
                c_rows[i],
                (&mut buffer[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
            );
            Self::xor_in_place(
                simd,
                d_rows[i],
                (&mut buffer[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
            );
        }
    }

    // Compute four blocks of ChaCha20, xor the result with the bytes from `input`, and write to `output`.
    fn process_block_x4(&mut self, simd: S, input: &[u8; 256], output: &mut [u8; 256]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x4(simd);
        for i in 0..4 {
            Self::xor(
                simd,
                a_rows[i],
                (&input[i * 64..i * 64 + 16]).try_into().unwrap(),
                (&mut output[i * 64..i * 64 + 16]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                b_rows[i],
                (&input[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
                (&mut output[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                c_rows[i],
                (&input[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
                (&mut output[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                d_rows[i],
                (&input[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
                (&mut output[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
            );
        }
    }

    // Compute four blocks of ChaCha20.
    #[allow(clippy::type_complexity)]
    #[simd]
    fn core_x4(&mut self, simd: S) -> ([u32x4<S>; 4], [u32x4<S>; 4], [u32x4<S>; 4], [u32x4<S>; 4]) {
        // Transpose the state into columns, which will make it more efficient to
        // compute the ChaCha rounds.
        let mut col_a = [
            u32x4::simd_from(simd, Self::SIGMA[0]),
            u32x4::simd_from(simd, Self::SIGMA[1]),
            u32x4::simd_from(simd, Self::SIGMA[2]),
            u32x4::simd_from(simd, Self::SIGMA[3]),
        ];
        let mut col_b = [
            u32x4::simd_from(simd, self.key[0]),
            u32x4::simd_from(simd, self.key[1]),
            u32x4::simd_from(simd, self.key[2]),
            u32x4::simd_from(simd, self.key[3]),
        ];
        let mut col_c = [
            u32x4::simd_from(simd, self.key[4]),
            u32x4::simd_from(simd, self.key[5]),
            u32x4::simd_from(simd, self.key[6]),
            u32x4::simd_from(simd, self.key[7]),
        ];
        let n0 = self.nonce[0];
        let mut col_d = [
            u32x4::from_slice(
                simd,
                &[
                    n0,
                    n0.wrapping_add(1),
                    n0.wrapping_add(2),
                    n0.wrapping_add(3),
                ],
            ),
            u32x4::simd_from(simd, self.nonce[1]),
            u32x4::simd_from(simd, self.nonce[2]),
            u32x4::simd_from(simd, self.nonce[3]),
        ];

        // Compute 20 rounds of ChaCha.
        for _ in 0..10 {
            #[rustfmt::skip]
            round!(
                simd,
                col_a[0], col_b[0], col_c[0], col_d[0],
                col_a[1], col_b[1], col_c[1], col_d[1],
                col_a[2], col_b[2], col_c[2], col_d[2],
                col_a[3], col_b[3], col_c[3], col_d[3]
            );
            // The operands are permuted differently for the odd-numbered rounds.
            #[rustfmt::skip]
            round!(
                simd,
                col_a[0], col_b[1], col_c[2], col_d[3],
                col_a[1], col_b[2], col_c[3], col_d[0],
                col_a[2], col_b[3], col_c[0], col_d[1],
                col_a[3], col_b[0], col_c[1], col_d[2]
            );
        }

        // Transpose a group of column-wise vectors into row-wise.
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

        // Add the original value to each row to complete the ChaCha computation.
        let mut a_rows = cols_to_rows(&col_a);
        for a in a_rows.iter_mut() {
            *a = a.add(u32x4::simd_from(simd, Self::SIGMA));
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
            self.nonce[0] = self.nonce[0].wrapping_add(1);
        }
        (a_rows, b_rows, c_rows, d_rows)
    }

    // Compute two blocks of ChaCha20 and exclusive-or the results onto `buffer`.
    #[simd]
    fn process_block_x2_in_place(&mut self, simd: S, buffer: &mut [u8; 128]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x2(simd);
        let mut offset = 0;
        for i in 0..2 {
            Self::xor_in_place(
                simd,
                a_rows[i],
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                b_rows[i],
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                c_rows[i],
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
            Self::xor_in_place(
                simd,
                d_rows[i],
                (&mut buffer[offset..offset + 16]).try_into().unwrap(),
            );
            offset += 16;
        }
    }

    // Compute one blocks of ChaCha20, xor the result with the contents of `input`, and write to `output`.
    #[simd]
    fn process_block_x2(&mut self, simd: S, input: &[u8; 128], output: &mut [u8; 128]) {
        let (a_rows, b_rows, c_rows, d_rows) = self.core_x2(simd);
        for i in 0..2 {
            Self::xor(
                simd,
                a_rows[i],
                (&input[i * 64..i * 64 + 16]).try_into().unwrap(),
                (&mut output[i * 64..i * 64 + 16]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                b_rows[i],
                (&input[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
                (&mut output[i * 64 + 16..i * 64 + 32]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                c_rows[i],
                (&input[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
                (&mut output[i * 64 + 32..i * 64 + 48]).try_into().unwrap(),
            );
            Self::xor(
                simd,
                d_rows[i],
                (&input[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
                (&mut output[i * 64 + 48..i * 64 + 64]).try_into().unwrap(),
            );
        }
    }

    // Compute two blocks of ChaCha20.
    #[allow(clippy::type_complexity)]
    #[simd]
    fn core_x2(&mut self, simd: S) -> ([u32x4<S>; 2], [u32x4<S>; 2], [u32x4<S>; 2], [u32x4<S>; 2]) {
        let mut a_rows = [u32x4::simd_from(simd, Self::SIGMA); 2];
        let (key0, key1) = self.key.split();
        let mut b_rows = [key0; 2];
        let mut c_rows = [key1; 2];
        let mut d_rows = [self.nonce; 2];
        d_rows[1][0] = d_rows[1][0].wrapping_add(1);

        for _ in 0..10 {
            #[rustfmt::skip]
            round!(
                simd,
                a_rows[0], b_rows[0], c_rows[0], d_rows[0],
                a_rows[1][0], b_rows[1][0], c_rows[1][0], d_rows[1][0],
                a_rows[1][1], b_rows[1][1], c_rows[1][1], d_rows[1][1],
                a_rows[1][2], b_rows[1][2], c_rows[1][2], d_rows[1][2],
                a_rows[1][3], b_rows[1][3], c_rows[1][3], d_rows[1][3]
            );
            b_rows[0] = b_rows[0].rotate_elements_left::<1>();
            c_rows[0] = c_rows[0].rotate_elements_left::<2>();
            d_rows[0] = d_rows[0].rotate_elements_left::<3>();
            #[rustfmt::skip]
            round!(
                simd,
                a_rows[0], b_rows[0], c_rows[0], d_rows[0],
                a_rows[1][0], b_rows[1][1], c_rows[1][2], d_rows[1][3],
                a_rows[1][1], b_rows[1][2], c_rows[1][3], d_rows[1][0],
                a_rows[1][2], b_rows[1][3], c_rows[1][0], d_rows[1][1],
                a_rows[1][3], b_rows[1][0], c_rows[1][1], d_rows[1][2]
            );
            b_rows[0] = b_rows[0].rotate_elements_left::<3>();
            c_rows[0] = c_rows[0].rotate_elements_left::<2>();
            d_rows[0] = d_rows[0].rotate_elements_left::<1>();
        }

        for i in 0..2 {
            a_rows[i] = a_rows[i].add(u32x4::simd_from(simd, Self::SIGMA));
            b_rows[i] = b_rows[i].add(key0);
            c_rows[i] = c_rows[i].add(key1);
            d_rows[i] = d_rows[i].add(self.nonce);
            self.nonce = self.nonce.add(u32x4::from_slice(simd, &[1, 0, 0, 0]));
        }

        (a_rows, b_rows, c_rows, d_rows)
    }

    // Compute one block of ChaCha20 and exclusive-or the results onto `buffer`.
    #[simd]
    fn process_block_x1_in_place(&mut self, simd: S, buffer: &mut [u8; 64]) {
        let (row_a, row_b, row_c, row_d) = self.core_x1(simd);
        Self::xor_in_place(simd, row_a, (&mut buffer[0..16]).try_into().unwrap());
        Self::xor_in_place(simd, row_b, (&mut buffer[16..32]).try_into().unwrap());
        Self::xor_in_place(simd, row_c, (&mut buffer[32..48]).try_into().unwrap());
        Self::xor_in_place(simd, row_d, (&mut buffer[48..64]).try_into().unwrap());
    }

    // Compute one block of ChaCha20, xor the result with the contents of `input`, and write to `output`.
    #[simd]
    fn process_block_x1(&mut self, simd: S, input: &[u8; 64], output: &mut [u8; 64]) {
        let (row_a, row_b, row_c, row_d) = self.core_x1(simd);
        Self::xor(
            simd,
            row_a,
            (&input[0..16]).try_into().unwrap(),
            (&mut output[0..16]).try_into().unwrap(),
        );
        Self::xor(
            simd,
            row_b,
            (&input[16..32]).try_into().unwrap(),
            (&mut output[16..32]).try_into().unwrap(),
        );
        Self::xor(
            simd,
            row_c,
            (&input[32..48]).try_into().unwrap(),
            (&mut output[32..48]).try_into().unwrap(),
        );
        Self::xor(
            simd,
            row_d,
            (&input[48..64]).try_into().unwrap(),
            (&mut output[48..64]).try_into().unwrap(),
        );
    }

    // Compute one block of ChaCha20.
    #[simd]
    fn core_x1(&mut self, simd: S) -> (u32x4<S>, u32x4<S>, u32x4<S>, u32x4<S>) {
        let mut row_a = u32x4::simd_from(simd, Self::SIGMA);
        let (mut row_b, mut row_c) = self.key.split();
        let mut row_d = self.nonce;
        let row_a_saved = row_a;
        let row_b_saved = row_b;
        let row_c_saved = row_c;
        let row_d_saved = row_d;

        for _ in 0..10 {
            #[rustfmt::skip]
            round!(
                simd,
                row_a[0], row_b[0], row_c[0], row_d[0],
                row_a[1], row_b[1], row_c[1], row_d[1],
                row_a[2], row_b[2], row_c[2], row_d[2],
                row_a[3], row_b[3], row_c[3], row_d[3]
            );
            #[rustfmt::skip]
            round!(
                simd,
                row_a[0], row_b[1], row_c[2], row_d[3],
                row_a[1], row_b[2], row_c[3], row_d[0],
                row_a[2], row_b[3], row_c[0], row_d[1],
                row_a[3], row_b[0], row_c[1], row_d[2]
            );
        }

        row_a = row_a.add(row_a_saved);
        row_b = row_b.add(row_b_saved);
        row_c = row_c.add(row_c_saved);
        row_d = row_d.add(row_d_saved);

        // Update the block counter.
        self.nonce[0] = self.nonce[0].wrapping_add(1);

        (row_a, row_b, row_c, row_d)
    }

    // Exclusive-or `value` onto the contents of `buffer`.
    #[simd]
    fn xor_in_place(simd: S, value: u32x4<S>, buffer: &mut [u8; 16]) {
        let current = u8x16::simd_from(value.simd, *buffer);
        let result = value.to_bytes().bitxor(current);
        result.store_array(buffer);
    }

    // Exclusive-or `value` with the contents of `input` and write to `output`.
    #[simd]
    fn xor(simd: S, value: u32x4<S>, input: &[u8; 16], output: &mut [u8; 16]) {
        let current = u8x16::simd_from(value.simd, *input);
        let result = value.to_bytes().bitxor(current);
        result.store_array(output);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, dispatch};

    // Test vectors from RFC 8439 appendix A.1
    #[test]
    fn chacha20_rfc8439_a1_test_vectors() {
        // Test vector 1
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xade0b876, 0x903df1a0, 0xe56a5d40, 0x28bd8653,
            0xb819d2bd, 0x1aed8da0, 0xccef36a8, 0xc70d778b,
            0x7c5941da, 0x8d485751, 0x3fe02477, 0x374ad8b8,
            0xf4b8436a, 0x1ca11815, 0x69b687c3, 0x8665eeb2,
        ]);
        test_chacha20(&[0; 32], &[0; 16], &[0; 64], expected.as_slice());

        // Test vector 2
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xbee7079f, 0x7a385155, 0x7c97ba98, 0x0d082d73,
            0xa0290fcb, 0x6965e348, 0x3e53c612, 0xed7aee32,
            0x7621b729, 0x434ee69c, 0xb03371d5, 0xd539d874,
            0x281fed31, 0x45fb0a51, 0x1f0ae1ac, 0x6f4d794b,
        ]);
        test_chacha20(
            &[0; 32],
            // Block counter starts at 1
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0; 64],
            expected.as_slice(),
        );

        // Test vectors 1 and 2, concatenated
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
        test_chacha20(&[0; 32], &[0; 16], &[0; 128], expected.as_slice());

        // Test vector 3
        let key = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 1,
        ];
        let nonce = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0x2452eb3a, 0x9249f8ec, 0x8d829d9b, 0xddd4ceb1,
            0xe8252083, 0x60818b01, 0xf38422b8, 0x5aaa49c9,
            0xbb00ca8e, 0xda3ba7b4, 0xc4b592d1, 0xfdf2732f,
            0x4436274e, 0x2561b3c8, 0xebdd4aa6, 0xa0136c00,
        ]);
        test_chacha20(&key, &nonce, &[0; 64], expected.as_slice());

        // Test vector 4
        #[rustfmt::skip]
        let key = [
            0, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ];
        let nonce = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0xfb4dd572, 0x4bc42ef1, 0xdf922636, 0x327f1394,
            0xa78dea8f, 0x5e269039, 0xa1bebbc1, 0xcaf09aae,
            0xa25ab213, 0x48a6b46c, 0x1b9d9bcb, 0x092c5be6,
            0x546ca624, 0x1bec45d5, 0x87f47473, 0x96f0992e,
        ]);
        test_chacha20(&key, &nonce, &[0; 64], expected.as_slice());

        // Test vector 5
        let nonce = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        #[rustfmt::skip]
        let expected = u32_to_bytes(&[
            0x374dc6c2, 0x3736d58c, 0xb904e24a, 0xcd3f93ef,
            0x88228b1a, 0x96a4dfb3, 0x5b76ab72, 0xc727ee54,
            0x0e0e978a, 0xf3145c95, 0x1b748ea8, 0xf786c297,
            0x99c28f5f, 0x628314e8, 0x398a19fa, 0x6ded1b53,
        ]);
        test_chacha20(&[0; 32], &nonce, &[0; 64], expected.as_slice());
    }

    // Test vectors from RFC 8439 appendix A.2
    #[test]
    fn chacha20_rfc8439_a2_test_vectors() {
        // Test vector 1 is already covered in the appendix A.1 tests.

        // Test vector 2
        let key = [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 1,
        ];
        let nonce = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        #[rustfmt::skip]
        let input = [
            0x41, 0x6e, 0x79, 0x20, 0x73, 0x75, 0x62, 0x6d, 0x69, 0x73, 0x73, 0x69, 0x6f, 0x6e, 0x20, 0x74,
            0x6f, 0x20, 0x74, 0x68, 0x65, 0x20, 0x49, 0x45, 0x54, 0x46, 0x20, 0x69, 0x6e, 0x74, 0x65, 0x6e,
            0x64, 0x65, 0x64, 0x20, 0x62, 0x79, 0x20, 0x74, 0x68, 0x65, 0x20, 0x43, 0x6f, 0x6e, 0x74, 0x72,
            0x69, 0x62, 0x75, 0x74, 0x6f, 0x72, 0x20, 0x66, 0x6f, 0x72, 0x20, 0x70, 0x75, 0x62, 0x6c, 0x69,
            0x63, 0x61, 0x74, 0x69, 0x6f, 0x6e, 0x20, 0x61, 0x73, 0x20, 0x61, 0x6c, 0x6c, 0x20, 0x6f, 0x72,
            0x20, 0x70, 0x61, 0x72, 0x74, 0x20, 0x6f, 0x66, 0x20, 0x61, 0x6e, 0x20, 0x49, 0x45, 0x54, 0x46,
            0x20, 0x49, 0x6e, 0x74, 0x65, 0x72, 0x6e, 0x65, 0x74, 0x2d, 0x44, 0x72, 0x61, 0x66, 0x74, 0x20,
            0x6f, 0x72, 0x20, 0x52, 0x46, 0x43, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x61, 0x6e, 0x79, 0x20, 0x73,
            0x74, 0x61, 0x74, 0x65, 0x6d, 0x65, 0x6e, 0x74, 0x20, 0x6d, 0x61, 0x64, 0x65, 0x20, 0x77, 0x69,
            0x74, 0x68, 0x69, 0x6e, 0x20, 0x74, 0x68, 0x65, 0x20, 0x63, 0x6f, 0x6e, 0x74, 0x65, 0x78, 0x74,
            0x20, 0x6f, 0x66, 0x20, 0x61, 0x6e, 0x20, 0x49, 0x45, 0x54, 0x46, 0x20, 0x61, 0x63, 0x74, 0x69,
            0x76, 0x69, 0x74, 0x79, 0x20, 0x69, 0x73, 0x20, 0x63, 0x6f, 0x6e, 0x73, 0x69, 0x64, 0x65, 0x72,
            0x65, 0x64, 0x20, 0x61, 0x6e, 0x20, 0x22, 0x49, 0x45, 0x54, 0x46, 0x20, 0x43, 0x6f, 0x6e, 0x74,
            0x72, 0x69, 0x62, 0x75, 0x74, 0x69, 0x6f, 0x6e, 0x22, 0x2e, 0x20, 0x53, 0x75, 0x63, 0x68, 0x20,
            0x73, 0x74, 0x61, 0x74, 0x65, 0x6d, 0x65, 0x6e, 0x74, 0x73, 0x20, 0x69, 0x6e, 0x63, 0x6c, 0x75,
            0x64, 0x65, 0x20, 0x6f, 0x72, 0x61, 0x6c, 0x20, 0x73, 0x74, 0x61, 0x74, 0x65, 0x6d, 0x65, 0x6e,
            0x74, 0x73, 0x20, 0x69, 0x6e, 0x20, 0x49, 0x45, 0x54, 0x46, 0x20, 0x73, 0x65, 0x73, 0x73, 0x69,
            0x6f, 0x6e, 0x73, 0x2c, 0x20, 0x61, 0x73, 0x20, 0x77, 0x65, 0x6c, 0x6c, 0x20, 0x61, 0x73, 0x20,
            0x77, 0x72, 0x69, 0x74, 0x74, 0x65, 0x6e, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x65, 0x6c, 0x65, 0x63,
            0x74, 0x72, 0x6f, 0x6e, 0x69, 0x63, 0x20, 0x63, 0x6f, 0x6d, 0x6d, 0x75, 0x6e, 0x69, 0x63, 0x61,
            0x74, 0x69, 0x6f, 0x6e, 0x73, 0x20, 0x6d, 0x61, 0x64, 0x65, 0x20, 0x61, 0x74, 0x20, 0x61, 0x6e,
            0x79, 0x20, 0x74, 0x69, 0x6d, 0x65, 0x20, 0x6f, 0x72, 0x20, 0x70, 0x6c, 0x61, 0x63, 0x65, 0x2c,
            0x20, 0x77, 0x68, 0x69, 0x63, 0x68, 0x20, 0x61, 0x72, 0x65, 0x20, 0x61, 0x64, 0x64, 0x72, 0x65,
            0x73, 0x73, 0x65, 0x64, 0x20, 0x74, 0x6f,
        ];
        #[rustfmt::skip]
        let expected = [
            0xa3, 0xfb, 0xf0, 0x7d, 0xf3, 0xfa, 0x2f, 0xde, 0x4f, 0x37, 0x6c, 0xa2, 0x3e, 0x82, 0x73, 0x70,
            0x41, 0x60, 0x5d, 0x9f, 0x4f, 0x4f, 0x57, 0xbd, 0x8c, 0xff, 0x2c, 0x1d, 0x4b, 0x79, 0x55, 0xec,
            0x2a, 0x97, 0x94, 0x8b, 0xd3, 0x72, 0x29, 0x15, 0xc8, 0xf3, 0xd3, 0x37, 0xf7, 0xd3, 0x70, 0x05,
            0x0e, 0x9e, 0x96, 0xd6, 0x47, 0xb7, 0xc3, 0x9f, 0x56, 0xe0, 0x31, 0xca, 0x5e, 0xb6, 0x25, 0x0d,
            0x40, 0x42, 0xe0, 0x27, 0x85, 0xec, 0xec, 0xfa, 0x4b, 0x4b, 0xb5, 0xe8, 0xea, 0xd0, 0x44, 0x0e,
            0x20, 0xb6, 0xe8, 0xdb, 0x09, 0xd8, 0x81, 0xa7, 0xc6, 0x13, 0x2f, 0x42, 0x0e, 0x52, 0x79, 0x50,
            0x42, 0xbd, 0xfa, 0x77, 0x73, 0xd8, 0xa9, 0x05, 0x14, 0x47, 0xb3, 0x29, 0x1c, 0xe1, 0x41, 0x1c,
            0x68, 0x04, 0x65, 0x55, 0x2a, 0xa6, 0xc4, 0x05, 0xb7, 0x76, 0x4d, 0x5e, 0x87, 0xbe, 0xa8, 0x5a,
            0xd0, 0x0f, 0x84, 0x49, 0xed, 0x8f, 0x72, 0xd0, 0xd6, 0x62, 0xab, 0x05, 0x26, 0x91, 0xca, 0x66,
            0x42, 0x4b, 0xc8, 0x6d, 0x2d, 0xf8, 0x0e, 0xa4, 0x1f, 0x43, 0xab, 0xf9, 0x37, 0xd3, 0x25, 0x9d,
            0xc4, 0xb2, 0xd0, 0xdf, 0xb4, 0x8a, 0x6c, 0x91, 0x39, 0xdd, 0xd7, 0xf7, 0x69, 0x66, 0xe9, 0x28,
            0xe6, 0x35, 0x55, 0x3b, 0xa7, 0x6c, 0x5c, 0x87, 0x9d, 0x7b, 0x35, 0xd4, 0x9e, 0xb2, 0xe6, 0x2b,
            0x08, 0x71, 0xcd, 0xac, 0x63, 0x89, 0x39, 0xe2, 0x5e, 0x8a, 0x1e, 0x0e, 0xf9, 0xd5, 0x28, 0x0f,
            0xa8, 0xca, 0x32, 0x8b, 0x35, 0x1c, 0x3c, 0x76, 0x59, 0x89, 0xcb, 0xcf, 0x3d, 0xaa, 0x8b, 0x6c,
            0xcc, 0x3a, 0xaf, 0x9f, 0x39, 0x79, 0xc9, 0x2b, 0x37, 0x20, 0xfc, 0x88, 0xdc, 0x95, 0xed, 0x84,
            0xa1, 0xbe, 0x05, 0x9c, 0x64, 0x99, 0xb9, 0xfd, 0xa2, 0x36, 0xe7, 0xe8, 0x18, 0xb0, 0x4b, 0x0b,
            0xc3, 0x9c, 0x1e, 0x87, 0x6b, 0x19, 0x3b, 0xfe, 0x55, 0x69, 0x75, 0x3f, 0x88, 0x12, 0x8c, 0xc0,
            0x8a, 0xaa, 0x9b, 0x63, 0xd1, 0xa1, 0x6f, 0x80, 0xef, 0x25, 0x54, 0xd7, 0x18, 0x9c, 0x41, 0x1f,
            0x58, 0x69, 0xca, 0x52, 0xc5, 0xb8, 0x3f, 0xa3, 0x6f, 0xf2, 0x16, 0xb9, 0xc1, 0xd3, 0x00, 0x62,
            0xbe, 0xbc, 0xfd, 0x2d, 0xc5, 0xbc, 0xe0, 0x91, 0x19, 0x34, 0xfd, 0xa7, 0x9a, 0x86, 0xf6, 0xe6,
            0x98, 0xce, 0xd7, 0x59, 0xc3, 0xff, 0x9b, 0x64, 0x77, 0x33, 0x8f, 0x3d, 0xa4, 0xf9, 0xcd, 0x85,
            0x14, 0xea, 0x99, 0x82, 0xcc, 0xaf, 0xb3, 0x41, 0xb2, 0x38, 0x4d, 0xd9, 0x02, 0xf3, 0xd1, 0xab,
            0x7a, 0xc6, 0x1d, 0xd2, 0x9c, 0x6f, 0x21, 0xba, 0x5b, 0x86, 0x2f, 0x37, 0x30, 0xe3, 0x7c, 0xfd,
            0xc4, 0xfd, 0x80, 0x6c, 0x22, 0xf2, 0x21,
        ];
        test_chacha20(&key, &nonce, &input, expected.as_slice());

        // Test vector 3
        #[rustfmt::skip]
        let key = [
            0x1c, 0x92, 0x40, 0xa5, 0xeb, 0x55, 0xd3, 0x8a, 0xf3, 0x33, 0x88, 0x86, 0x04, 0xf6, 0xb5, 0xf0,
            0x47, 0x39, 0x17, 0xc1, 0x40, 0x2b, 0x80, 0x09, 0x9d, 0xca, 0x5c, 0xbc, 0x20, 0x70, 0x75, 0xc0,
        ];
        let nonce = [42, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2];
        #[rustfmt::skip]
        let input = [
            0x27, 0x54, 0x77, 0x61, 0x73, 0x20, 0x62, 0x72, 0x69, 0x6c, 0x6c, 0x69, 0x67, 0x2c, 0x20, 0x61,
            0x6e, 0x64, 0x20, 0x74, 0x68, 0x65, 0x20, 0x73, 0x6c, 0x69, 0x74, 0x68, 0x79, 0x20, 0x74, 0x6f,
            0x76, 0x65, 0x73, 0x0a, 0x44, 0x69, 0x64, 0x20, 0x67, 0x79, 0x72, 0x65, 0x20, 0x61, 0x6e, 0x64,
            0x20, 0x67, 0x69, 0x6d, 0x62, 0x6c, 0x65, 0x20, 0x69, 0x6e, 0x20, 0x74, 0x68, 0x65, 0x20, 0x77,
            0x61, 0x62, 0x65, 0x3a, 0x0a, 0x41, 0x6c, 0x6c, 0x20, 0x6d, 0x69, 0x6d, 0x73, 0x79, 0x20, 0x77,
            0x65, 0x72, 0x65, 0x20, 0x74, 0x68, 0x65, 0x20, 0x62, 0x6f, 0x72, 0x6f, 0x67, 0x6f, 0x76, 0x65,
            0x73, 0x2c, 0x0a, 0x41, 0x6e, 0x64, 0x20, 0x74, 0x68, 0x65, 0x20, 0x6d, 0x6f, 0x6d, 0x65, 0x20,
            0x72, 0x61, 0x74, 0x68, 0x73, 0x20, 0x6f, 0x75, 0x74, 0x67, 0x72, 0x61, 0x62, 0x65, 0x2e,
        ];
        #[rustfmt::skip]
        let expected = [
            0x62, 0xe6, 0x34, 0x7f, 0x95, 0xed, 0x87, 0xa4, 0x5f, 0xfa, 0xe7, 0x42, 0x6f, 0x27, 0xa1, 0xdf,
            0x5f, 0xb6, 0x91, 0x10, 0x04, 0x4c, 0x0d, 0x73, 0x11, 0x8e, 0xff, 0xa9, 0x5b, 0x01, 0xe5, 0xcf,
            0x16, 0x6d, 0x3d, 0xf2, 0xd7, 0x21, 0xca, 0xf9, 0xb2, 0x1e, 0x5f, 0xb1, 0x4c, 0x61, 0x68, 0x71,
            0xfd, 0x84, 0xc5, 0x4f, 0x9d, 0x65, 0xb2, 0x83, 0x19, 0x6c, 0x7f, 0xe4, 0xf6, 0x05, 0x53, 0xeb,
            0xf3, 0x9c, 0x64, 0x02, 0xc4, 0x22, 0x34, 0xe3, 0x2a, 0x35, 0x6b, 0x3e, 0x76, 0x43, 0x12, 0xa6,
            0x1a, 0x55, 0x32, 0x05, 0x57, 0x16, 0xea, 0xd6, 0x96, 0x25, 0x68, 0xf8, 0x7d, 0x3f, 0x3f, 0x77,
            0x04, 0xc6, 0xa8, 0xd1, 0xbc, 0xd1, 0xbf, 0x4d, 0x50, 0xd6, 0x15, 0x4b, 0x6d, 0xa7, 0x31, 0xb1,
            0x87, 0xb5, 0x8d, 0xfd, 0x72, 0x8a, 0xfa, 0x36, 0x75, 0x7a, 0x79, 0x7a, 0xc1, 0x88, 0xd1,
        ];
        test_chacha20(&key, &nonce, &input, expected.as_slice());
    }

    // Verify both the `cipher` and the `cipher_in_place` functions of `ChaCha20`.
    fn test_chacha20(key: &[u8; 32], nonce: &[u8; 16], input: &[u8], expected: &[u8]) {
        let level = Level::new();
        dispatch!(level, simd => {
            let mut cipher = ChaCha20::new(simd, &key, &nonce);
            let mut output = vec![0; input.len()];
            let mut no_mac = NoMac {};
            cipher.cipher::<false, NoMac>(simd, &input, &mut output, &mut no_mac);
            assert_eq!(output, expected);

            let mut cipher = ChaCha20::new(simd, &key, &nonce);
            let mut inout = input.to_owned();
            let mut no_mac = NoMac {};
            cipher.cipher_in_place::<false, NoMac>(simd, &mut inout, &mut no_mac);
            assert_eq!(*inout, *expected);
        });
    }

    fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
        let mut result = Vec::with_capacity(vals.len() * 4);
        for val in vals {
            result.extend_from_slice(val.to_le_bytes().as_slice());
        }
        result
    }
}
