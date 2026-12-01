// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
mod error;
pub use error::*;

#[forbid(unsafe_code)]
mod const_time;
pub use const_time::*;

#[forbid(unsafe_code)]
mod secret;
pub(crate) use secret::*;

// Wrapper for `debug_assert` that skips the check and assertion when compiled with the
// optional `ctgrind` feature. This allows otherwise constant-time code to use `debug_assert`.
macro_rules! debug_assert {
    ($($x:expr),*) => {
        #[cfg(not(feature = "ctgrind"))]
        core::debug_assert!($($x),*);
    }
}

pub(crate) use debug_assert;
