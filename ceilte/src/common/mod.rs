// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
pub mod error;

#[forbid(unsafe_code)]
pub mod const_time;
#[forbid(unsafe_code)]
mod secret_zone;
pub(crate) use secret_zone::*;
