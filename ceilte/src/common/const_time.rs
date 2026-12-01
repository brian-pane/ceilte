// SPDX-License-Identifier: MIT

#[cfg(feature = "ctgrind")]
use crabgrind::{memcheck, memcheck::MemState, valgrind};
use fearless_simd::{Bytes, Simd, u8x16, u64x2};
use std::ops::BitXor;

// Compare two instances of type T for equality in constant time.
pub trait ConstTimeEq<T = Self> {
    fn eq_ct(&self, other: &T) -> bool;
}

impl<S: Simd> ConstTimeEq for u8x16<S> {
    fn eq_ct(&self, other: &Self) -> bool {
        let xor = self.bitxor(*other);
        let xor = u64x2::from_bytes(xor);
        xor[0] | xor[1] == 0
    }
}

// Wrapper to mark regions of memory as "secret" (non-constant-time
// operations disallowed) or "public" (non-constant-time operations allowed)
// when built with the `ctgrind` feature and run under Valgrind.
pub struct CtGrind;

cfg_if::cfg_if! {
    if #[cfg(feature = "ctgrind")] {
        impl CtGrind {
            pub fn mark_secret<T: Sized>(value: &T) {
                Self::mark(value, true)
            }

            pub fn mark_public<T>(value: &T) {
                Self::mark(value, false)
            }

            pub fn mark_slice_secret<T: Sized>(value: &[T]) {
                Self::mark_slice(value, true)
            }

            pub fn mark_slice_public<T>(value: &[T]) {
                Self::mark_slice(value, false)
            }

            fn mark<T>(value: &T, secret: bool) {
                #[cfg(feature = "ctgrind")]
                {
                    if let valgrind::RunningMode::Valgrind = valgrind::running_mode() {
                        memcheck::mark_memory(
                            (value as *const T).cast(),
                            size_of_val(value),
                            if secret {
                                MemState::Undefined
                            } else {
                                MemState::Defined
                            }
                        ).unwrap();
                    }
                }
            }

            fn mark_slice<T>(value: &[T], secret: bool) {
                #[cfg(feature = "ctgrind")]
                {
                    if let valgrind::RunningMode::Valgrind = valgrind::running_mode() {
                        memcheck::mark_memory(
                            value.as_ptr().cast(),
                            size_of_val(value),
                            if secret {
                                MemState::Undefined
                            } else {
                                MemState::Defined
                            }
                        ).unwrap();
                    }
                }
            }
        }
    } else {
        impl CtGrind {
            pub fn mark_secret<T>(_: &T) {}
            pub fn mark_public<T>(_: &T) {}
            pub fn mark_slice_secret<T: Sized>(_: &[T]) {}
            pub fn mark_slice_public<T>(_: &[T]) {}

        }
    }
}
