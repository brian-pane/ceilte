// SPDX-License-Identifier: MIT

use crate::arch::dit::Dit;

/// RAII guard that handles the low-level CPU state management
/// needed when entering and leaving a block of code that processes
/// secret values. It encapsulates operations like toggling the
/// processor's data-independent timing mode.
pub(crate) struct SecretZone {
    dit: Dit,
    reset_dit: bool,
}

impl SecretZone {
    pub fn new() -> Self {
        let dit = Dit;
        let dit_enabled = dit.is_enabled();
        if !dit_enabled {
            dit.set_state(true);
        }
        Self {
            dit,
            reset_dit: !dit_enabled,
        }
    }
}

impl Drop for SecretZone {
    fn drop(&mut self) {
        if self.reset_dit {
            self.dit.set_state(false);
        }
    }
}
