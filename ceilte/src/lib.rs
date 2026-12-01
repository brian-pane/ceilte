// SPDX-License-Identifier: MIT

#[forbid(unsafe_code)]
pub mod symmetric;

#[forbid(unsafe_code)]
pub mod common;

// arch is the only module where unsafe code is allowed.
mod arch;
