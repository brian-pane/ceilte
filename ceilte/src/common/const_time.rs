// SPDX-License-Identifier: MIT

use fearless_simd::{Bytes, Simd, u8x16, u64x2};
use std::ops::BitXor;

// Compare two instances of type T for equality in constant time.
pub(crate) trait ConstTimeEq<T = Self> {
    fn eq_ct(&self, other: &T) -> bool;
}

impl<S: Simd> ConstTimeEq for u8x16<S> {
    fn eq_ct(&self, other: &Self) -> bool {
        let xor = self.bitxor(*other);
        let xor = u64x2::from_bytes(xor);
        xor[0] | xor[1] == 0
    }
}
