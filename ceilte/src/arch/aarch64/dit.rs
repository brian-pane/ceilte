// SPDX-License-Identifier: MIT

use std::arch::is_aarch64_feature_detected;

// Implement the data-independent timing toggle for AArch64 by reading/writing
// the DIT system register:
// https://support.arm.com/documentation/ddi0601/2026-09/AArch64-Registers/DIT--Data-Independent-Timing
//
// This toggle is available to userspace programs in macOS, but not in Linux.
// The Rust compiler knows that, and won't compile inline assembly code that
// tries to read/write the corresponding Arm system register. That code is
// wrapped in `#[target_feature(enable = "dit")]`.

pub(crate) struct Dit;

// Per the Arm documentation, the DIT flag lives in bit 24 of its system register.
const MASK: u64 = 1u64 << 24;

impl Dit {
    pub fn is_enabled(&self) -> bool {
        if is_aarch64_feature_detected!("dit") {
            // SAFETY: This call only occurs if the "dit" CPU feature is detected.
            unsafe { Self::_is_enabled() }
        } else {
            false
        }
    }

    #[target_feature(enable = "dit")]
    fn _is_enabled() -> bool {
        let mut system_register: u64;
        // SAFETY: This block of inline assembly only reads a system register
        // into a general-purpose register managed by the compiler.
        unsafe {
            core::arch::asm!(
            "mrs {r}, DIT",
            r = out(reg) system_register,
            );
        }
        system_register &= MASK;
        system_register == 0
    }

    pub fn set_state(&self, enable: bool) {
        if is_aarch64_feature_detected!("dit") {
            // SAFETY: This call only occurs if the "dit" CPU feature is detected.
            unsafe { Self::_set_state(enable) }
        }
    }

    #[target_feature(enable = "dit")]
    fn _set_state(enable: bool) {
        if enable {
            unsafe {
                core::arch::asm!("msr DIT, #1",);
            }
        } else {
            unsafe {
                core::arch::asm!("msr DIT, #0",);
            }
        }
    }
}
