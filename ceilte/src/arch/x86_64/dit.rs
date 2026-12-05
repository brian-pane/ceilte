// SPDX-License-Identifier: MIT

// x86_64 has a data-independent timing mode called Data Operand Independent Timing,
// but it is not configurable from userspace, so this module provides a no-op
// implementation with the same API as the AArch64 one.
// https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/best-practices/data-operand-independent-timing-isa-guidance.html

pub(crate) struct Dit;

impl Dit {
    pub fn is_enabled(&self) -> bool {
        false
    }

    pub fn set_state(&self, _enable: bool) {}
}
