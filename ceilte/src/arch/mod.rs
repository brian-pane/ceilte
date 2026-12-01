// SPDX-License-Identifier: MIT

// CPU-architecture-specific code lives here, in submodules named
// after the target architectures.

cfg_if::cfg_if! {
    if #[cfg(target_arch = "aarch64")] {
        pub(crate) mod aarch64;
        pub(crate) use aarch64::*;
    } else {
        error!("Unsupported architecture");
    }
}
