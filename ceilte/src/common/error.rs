// SPDX-License-Identifier: MIT

#[derive(Debug, PartialEq)]
pub enum Error {
    // Supplied buffer is too small for the operation (e.g., trying to
    // encrypt 10 bytes into a 5 byte destination slice)
    BufferTooSmall,

    // Invalid ciphertext could not be decrypted (e.g., tag mismatch)
    InvalidCiphertext,
}
