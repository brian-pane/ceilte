// SPDX-License-Identifier: MIT

use crate::arch::dit::Dit;
use crate::common::CtGrind;
use std::ops::{Deref, DerefMut};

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

// RAII wrapper that marks its wrapped object as secret. When compiled
// with the ctgrind feature and run under Valgrind, this wrapper
// uses the Valgrind runtime API to tag the object's memory as
// uninitialised. If any subsequent code does conditional branching
// or array indexing based on the object's value, Valgrind will
// log an error. When the wrapper is dropped, it untags the memory.
pub struct Secret<T: Sized> {
    value: T,
}

impl<T: Sized> Secret<T> {
    pub fn new(value: T) -> Self {
        let wrapper = Self { value };
        CtGrind::mark_secret(&wrapper.value);
        wrapper
    }
}

impl<T> Drop for Secret<T> {
    fn drop(&mut self) {
        CtGrind::mark_public(&self.value);
    }
}

impl<T> Deref for Secret<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> DerefMut for Secret<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

// Variant of Secret that works on a reference to a slice.
pub struct SecretSlice<'a, T> {
    value: &'a [T],
}

impl<'a, T: Sized> SecretSlice<'a, T> {
    pub fn new(value: &'a [T]) -> Self {
        let wrapper = Self { value };
        CtGrind::mark_slice_secret(wrapper.value);
        wrapper
    }
}

impl<'a, T> Drop for SecretSlice<'a, T> {
    fn drop(&mut self) {
        CtGrind::mark_slice_public(self.value);
    }
}

impl<'a, T> Deref for SecretSlice<'a, T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        self.value
    }
}

pub struct SecretSliceMut<'a, T> {
    value: &'a mut [T],
}

impl<'a, T: Sized> SecretSliceMut<'a, T> {
    pub fn new(value: &'a mut [T]) -> Self {
        let wrapper = Self { value };
        CtGrind::mark_slice_secret(wrapper.value);
        wrapper
    }
}

impl<'a, T> Drop for SecretSliceMut<'a, T> {
    fn drop(&mut self) {
        CtGrind::mark_slice_public(self.value);
    }
}

impl<'a, T> Deref for SecretSliceMut<'a, T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        self.value
    }
}

impl<'a, T> DerefMut for SecretSliceMut<'a, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value
    }
}
