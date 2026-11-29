// SPDX-License-Identifier: MIT

// This file is based heavily on the author's own prior implementation of
// Poly1305 for Graviola. It uses a design technique from the aws-lc library:
// splitting the Poly1305 state into three limbs of 64, 64, and 3 bits to
// enable faster computation on 64-bit CPUs.

use fearless_simd::{Bytes, Simd, SimdBase, u8x16, u64x2};

pub struct Poly1305<S: Simd> {
    // Accumulator: 131 bits, split into 3 x u64
    acc: [u64; 3],

    // Block multiplier: lower half of the 256-bit key (RFC 8439, section 2.5)
    r: [u64; 2],

    // Upper half of the 256-bit key, added to the result at the end (RFC 8439, section 2.5)
    s: [u64; 2],

    _simd: S,
}

impl<S: Simd> Poly1305<S> {
    pub fn new(simd: S, key: &[u8; 32]) -> Self {
        let acc = [0; 3];
        // As described in RFC 8493 section 2.5.1, the key is clamped by masking it
        // with 0x0ffffffc0ffffffc_0ffffffc0fffffff. This ensures that the high 4 bits
        // of both r[0] and r[1], as well as the low 4 bits of r[1], are zero. These
        // zeros ensure that certain subsequent computations cannot overflow, thus
        // simplifying the algorithm. See the `process_block` function for details.
        // (This mask also ensures some zeros in the middle of r[0] and r[1], to
        // provide the same properties when operating on 32 bits at a time, but
        // this implementation uses 64-bit operations.)
        let r = [
            u64::from_le_bytes(key[0..8].try_into().unwrap()) & 0x0ffffffc0ffffffc,
            u64::from_le_bytes(key[8..16].try_into().unwrap()) & 0x0ffffffc0fffffff,
        ];
        let s = [
            u64::from_le_bytes(key[16..24].try_into().unwrap()),
            u64::from_le_bytes(key[24..32].try_into().unwrap()),
        ];
        Self {
            acc,
            r,
            s,
            _simd: simd,
        }
    }

    // Process a complete 16-byte block of input.
    pub fn add_block(&mut self, block: u8x16<S>) {
        let block = u64x2::from_bytes(block);
        let block = [block[0], block[1], 1];
        self.process_block(&block);
    }

    pub fn finish(mut self) -> u8x16<S> {
        // Fully reduce the accumulator, by subtracting 2^130 - 5 if the
        // accumulator is greater than that number. Note that we can't do
        // "if a > b then a -= b" because this code needs to run in constant
        // time and avoid memory and cache side channel information leaks.
        let (g0, g1, g2, mut carry);
        (g0, carry) = self.acc[0].overflowing_sub(0u64.wrapping_sub(5));
        (g1, carry) = self.acc[1].borrowing_sub(0u64.wrapping_sub(1), carry);
        (g2, carry) = self.acc[2].borrowing_sub(3, carry);
        let positive_mask = (carry as u64).wrapping_sub(1);
        let negative_mask = !positive_mask;
        self.acc[0] = (self.acc[0] & negative_mask) | (g0 & positive_mask);
        self.acc[1] = (self.acc[1] & negative_mask) | (g1 & positive_mask);
        self.acc[2] = (self.acc[2] & negative_mask) | (g2 & positive_mask);

        // acc += s
        let carry;
        (self.acc[0], carry) = self.acc[0].overflowing_add(self.s[0]);
        (self.acc[1], _) = self.acc[1].carrying_add(self.s[1], carry);

        u64x2::from_slice(self._simd, &self.acc[0..2]).to_bytes()
    }

    // Compute the Poly1305 algorithm for a block `n` and update the accumulator.
    fn process_block(&mut self, n: &[u64; 3]) {
        // Step 1: acc += n
        let mut carry: bool;
        (self.acc[0], carry) = self.acc[0].overflowing_add(n[0]);
        (self.acc[1], carry) = self.acc[1].carrying_add(n[1], carry);
        // The last step in this addition can't overflow because r[2] is at most 1
        // and only the lower three bits of acc[2] are used.
        (self.acc[2], _) = self.acc[2].carrying_add(n[2], carry);

        // Step 2: acc *= r
        // This uses basic long division, except the digits are 64-bit and
        // certain properties of acc and r guarantee that some of the
        // calculations cannot overflow.

        // Multiply two 64-bit numbers and return the low and high halves of the 128-bit result.
        fn mul64(a: u64, b: u64) -> (u64, u64) {
            let c = (a as u128) * (b as u128);
            (c as u64, (c >> 64) as u64)
        }

        // Multiply the accumulator by a 64-bit value whose 4 high order bits are zero.
        // Return the product as a triple of u64s, arranged low order first.
        fn mul_acc(acc: &[u64; 3], r: u64) -> (u64, u64, u64) {
            //        acc[2] acc[1] acc[0]
            //   *                      r
            //   ---------------------------
            //                  d1     d0
            //           d3     d2
            //   +       d4
            //   ---------------------------
            //           e2     e1     e0
            debug_assert!(r.leading_zeros() >= 4);
            debug_assert!(acc[2].leading_zeros() >= 61);
            let (d0, d1) = mul64(acc[0], r);
            let (d2, d3) = mul64(acc[1], r);
            debug_assert!(d3.leading_zeros() >= 4);
            // Because r uses at most 60 bits and acc[2] uses at most 3 bits,
            // the product "acc[2] * r" will fit in a single u64 w/o overflow.
            let d4 = acc[2].wrapping_mul(r);
            debug_assert!(d4.leading_zeros() >= 1); // TODO can we prove acc[2] has only 2 bits?
            let e0 = d0;
            let (e1, carry) = d1.overflowing_add(d2);
            let (e2, _) = d3.carrying_add(d4, carry);
            (e0, e1, e2)
        }

        let (e0, e1, e2) = mul_acc(&self.acc, self.r[0]);
        let (e3, e4, e5) = mul_acc(&self.acc, self.r[0]);

        //        acc[2] acc[1] acc[0]
        //   *             r[1]   r[0]
        //   ---------------------------
        //           e2     e1     e0
        //    e5     e4     e3
        //   ---------------------------
        //    f3     f2     f1     f0

        let f0 = e0;
        let (f1, carry) = e1.overflowing_add(e3);
        let (f2, carry) = e2.carrying_add(e4, carry);
        let (f3, _) = e5.carrying_add(0, carry);

        // Step 3: Partially reduce acc so it fits in 131 bytes. (TODO: 130, or 131?)
        let mut carry;
        (self.acc[0], carry) = f0.overflowing_add(f2 & !0x03);
        (self.acc[1], carry) = f1.carrying_add(f3.wrapping_add(f3 >> 2), carry);
        (self.acc[2], _) = (f2 & 0x03).carrying_add(0, carry);
        (self.acc[0], carry) = self.acc[0].overflowing_add((f3 << 62) | (f2 >> 2));
        (self.acc[1], carry) = self.acc[1].carrying_add(0, carry);
        (self.acc[2], _) = self.acc[2].carrying_add(0, carry);
        debug_assert!(self.acc[2].leading_zeros() >= 61);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, dispatch};

    // Test vectors from RFC 8439 appendix A.3
    #[test]
    fn chacha20_rfc8439_a3_test_vectors() {
        let level = Level::new();

        dispatch!(level, simd => {
            let key = [0; 32];
            let input = [0; 16];
            let expected = [0; 16];
            let mut mac = Poly1305::new(simd, &key);
            mac.add_block(u8x16::from_slice(simd, &input));
            assert_eq!(mac.finish().as_slice(), &expected);
        });
    }
}
