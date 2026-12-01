// SPDX-License-Identifier: MIT

use crate::common::SecretZone;
use crate::common::const_time::ConstTimeEq;
use crate::common::error::Error;
use crate::common::error::Error::*;
use crate::symmetric::chacha20::ChaCha20;
use crate::symmetric::poly1305::Poly1305;
use fearless_simd::{Bytes, Simd, SimdBase, SimdFrom, u8x16, u64x2};

pub struct ChaCha20Poly1305<S: Simd> {
    key: [u8; 32],
    simd: S,
}

impl<S: Simd> ChaCha20Poly1305<S> {
    pub fn new(simd: S, key: &[u8; 32]) -> ChaCha20Poly1305<S> {
        Self { key: *key, simd }
    }

    // Encrypt from `input` to `output`. Return the tag computed by Poly1305.
    pub fn encrypt(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        input: &[u8],
        output: &mut [u8],
    ) -> Result<u8x16<S>, Error> {
        let _secret_zone = SecretZone::new();
        if input.len() > output.len() {
            return Err(BufferTooSmall);
        }
        Ok(self.cipher::<true>(nonce, aad, input, output))
    }

    // Encrypt the content of `buffer` in-place. Return the tag computed by Poly1305.
    pub fn encrypt_in_place(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> Result<u8x16<S>, Error> {
        let _secret_zone = SecretZone::new();
        Ok(self.cipher_in_place::<true>(nonce, aad, buffer))
    }

    // Decrypt from `input` to `output` and verify that the Poly1305 output matches `tag`.
    pub fn decrypt(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        input: &[u8],
        output: &mut [u8],
        tag: u8x16<S>,
    ) -> Result<(), Error> {
        let _secret_zone = SecretZone::new();
        if input.len() > output.len() {
            return Err(BufferTooSmall);
        }
        let computed_tag = self.cipher::<false>(nonce, aad, input, output);
        if computed_tag.eq_ct(&tag) {
            Ok(())
        } else {
            Err(InvalidCiphertext)
        }
    }

    // Decrypt the content of `buffer` and verify that the Poly1305 output matches `tag`.
    pub fn decrypt_in_place(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
        tag: u8x16<S>,
    ) -> Result<(), Error> {
        let _secret_zone = SecretZone::new();
        let computed_tag = self.cipher_in_place::<false>(nonce, aad, buffer);
        if computed_tag.eq_ct(&tag) {
            Ok(())
        } else {
            Err(InvalidCiphertext)
        }
    }

    // Encrypt or decrypt, depending on the `ENCRYPT` parameter. Return the tag computed by Poly1305.
    fn cipher<const ENCRYPT: bool>(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        input: &[u8],
        output: &mut [u8],
    ) -> u8x16<S> {
        let (mut chacha20, mut poly1305) = self.init_cipher(nonce, aad);

        // FIXME stitch the MAC computation into the ChaCha20 loop for better cache locality.
        if ENCRYPT {
            chacha20.cipher(input, output);
            let (blocks, remainder) = output.as_chunks::<16>();
            for block in blocks {
                poly1305.add_block(u8x16::from_slice(self.simd, block));
            }
            if !remainder.is_empty() {
                poly1305.add_block(Self::pad(self.simd, remainder));
            }
        } else {
            let (blocks, remainder) = input.as_chunks::<16>();
            for block in blocks {
                poly1305.add_block(u8x16::from_slice(self.simd, block));
            }
            if !remainder.is_empty() {
                poly1305.add_block(Self::pad(self.simd, remainder));
            }
            chacha20.cipher(input, output);
        }
        let last_block = u64x2::simd_from(self.simd, [aad.len() as u64, input.len() as u64]);
        poly1305.add_block(last_block.to_bytes());

        poly1305.finish(&[])
    }

    // Encrypt or decrypt `buffer` in place, depending on the `ENCRYPT` parameter.
    // Return the tag computed by Poly1305.
    fn cipher_in_place<const ENCRYPT: bool>(
        &self,
        nonce: &[u8; 12],
        aad: &[u8],
        buffer: &mut [u8],
    ) -> u8x16<S> {
        let (mut chacha20, mut poly1305) = self.init_cipher(nonce, aad);

        // FIXME stitch the MAC computation into the ChaCha20 loop for better cache locality.
        if ENCRYPT {
            chacha20.cipher_in_place(buffer);
            let (blocks, remainder) = buffer.as_chunks::<16>();
            for block in blocks {
                poly1305.add_block(u8x16::from_slice(self.simd, block));
            }
            if !remainder.is_empty() {
                poly1305.add_block(Self::pad(self.simd, remainder));
            }
        } else {
            let (blocks, remainder) = buffer.as_chunks::<16>();
            for block in blocks {
                poly1305.add_block(u8x16::from_slice(self.simd, block));
            }
            if !remainder.is_empty() {
                poly1305.add_block(Self::pad(self.simd, remainder));
            }
            chacha20.cipher_in_place(buffer);
        }
        let last_block = u64x2::simd_from(self.simd, [aad.len() as u64, buffer.len() as u64]);
        poly1305.add_block(last_block.to_bytes());

        poly1305.finish(&[])
    }

    // Initialize the ChaCha20 and Poly1305 state using the supplied `nonce` and `aad`.
    // Upon return, the ChaCha20 block counter will be 1.
    fn init_cipher(&self, nonce: &[u8; 12], aad: &[u8]) -> (ChaCha20<S>, Poly1305<S>) {
        // Initialize the ChaCha20 cipher with the supplied key and nonce and an initial
        // block counter value of zero. (RFC 8439 section 2.6)
        let mut nonce_with_block_counter = [0; 16];
        nonce_with_block_counter[4..16].copy_from_slice(nonce);
        let mut chacha20 = ChaCha20::new(self.simd, &self.key, &nonce_with_block_counter);

        // Run the ChaCha20 block function once and use its output as the key for Poly1305.
        let mut poly1305_key = [0; 32];
        chacha20.cipher_in_place(&mut poly1305_key);
        let mut poly1305 = Poly1305::new(self.simd, &poly1305_key);

        // Process the AAD bytes through the Poly1305 function. If the number of AAD bytes
        // is not a multiple of 16, append enough zero bytes to round the total length up
        // to the next multiple of 16. (RFC 8439 section 2.8)
        let (aad_blocks, remainder) = aad.as_chunks::<16>();
        for aad_block in aad_blocks {
            poly1305.add_block(u8x16::from_slice(self.simd, aad_block));
        }
        if !remainder.is_empty() {
            poly1305.add_block(Self::pad(self.simd, remainder));
        }
        (chacha20, poly1305)
    }

    // Create a 128-bit value from `buf` by padding it with trailing zeros as needed.
    fn pad(simd: S, buf: &[u8]) -> u8x16<S> {
        if buf.len() >= 16 {
            u8x16::from_slice(simd, buf[0..16].try_into().unwrap())
        } else {
            let mut padded = [0; 16];
            padded[0..buf.len()].copy_from_slice(buf);
            u8x16::from_slice(simd, &padded)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fearless_simd::{Level, dispatch};
    use std::ops::BitXor;

    // Test vectors from RFC 8439 appendix A.5
    #[test]
    fn chacha20_rfc8439_a5_test_vectors() {
        let level = Level::new();
        dispatch!(level, simd => {
            #[rustfmt::skip]
            let key = [
                0x1c, 0x92, 0x40, 0xa5, 0xeb, 0x55, 0xd3, 0x8a, 0xf3, 0x33, 0x88, 0x86, 0x04, 0xf6, 0xb5, 0xf0,
                0x47, 0x39, 0x17, 0xc1, 0x40, 0x2b, 0x80, 0x09, 0x9d, 0xca, 0x5c, 0xbc, 0x20, 0x70, 0x75, 0xc0,
            ];
            let nonce = [
                0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
            ];
            let aad = [
                0xf3, 0x33, 0x88, 0x86, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x4e, 0x91,
            ];
            let plaintext = [
                0x49, 0x6e, 0x74, 0x65, 0x72, 0x6e, 0x65, 0x74, 0x2d, 0x44, 0x72, 0x61, 0x66, 0x74, 0x73, 0x20,
                0x61, 0x72, 0x65, 0x20, 0x64, 0x72, 0x61, 0x66, 0x74, 0x20, 0x64, 0x6f, 0x63, 0x75, 0x6d, 0x65,
                0x6e, 0x74, 0x73, 0x20, 0x76, 0x61, 0x6c, 0x69, 0x64, 0x20, 0x66, 0x6f, 0x72, 0x20, 0x61, 0x20,
                0x6d, 0x61, 0x78, 0x69, 0x6d, 0x75, 0x6d, 0x20, 0x6f, 0x66, 0x20, 0x73, 0x69, 0x78, 0x20, 0x6d,
                0x6f, 0x6e, 0x74, 0x68, 0x73, 0x20, 0x61, 0x6e, 0x64, 0x20, 0x6d, 0x61, 0x79, 0x20, 0x62, 0x65,
                0x20, 0x75, 0x70, 0x64, 0x61, 0x74, 0x65, 0x64, 0x2c, 0x20, 0x72, 0x65, 0x70, 0x6c, 0x61, 0x63,
                0x65, 0x64, 0x2c, 0x20, 0x6f, 0x72, 0x20, 0x6f, 0x62, 0x73, 0x6f, 0x6c, 0x65, 0x74, 0x65, 0x64,
                0x20, 0x62, 0x79, 0x20, 0x6f, 0x74, 0x68, 0x65, 0x72, 0x20, 0x64, 0x6f, 0x63, 0x75, 0x6d, 0x65,
                0x6e, 0x74, 0x73, 0x20, 0x61, 0x74, 0x20, 0x61, 0x6e, 0x79, 0x20, 0x74, 0x69, 0x6d, 0x65, 0x2e,
                0x20, 0x49, 0x74, 0x20, 0x69, 0x73, 0x20, 0x69, 0x6e, 0x61, 0x70, 0x70, 0x72, 0x6f, 0x70, 0x72,
                0x69, 0x61, 0x74, 0x65, 0x20, 0x74, 0x6f, 0x20, 0x75, 0x73, 0x65, 0x20, 0x49, 0x6e, 0x74, 0x65,
                0x72, 0x6e, 0x65, 0x74, 0x2d, 0x44, 0x72, 0x61, 0x66, 0x74, 0x73, 0x20, 0x61, 0x73, 0x20, 0x72,
                0x65, 0x66, 0x65, 0x72, 0x65, 0x6e, 0x63, 0x65, 0x20, 0x6d, 0x61, 0x74, 0x65, 0x72, 0x69, 0x61,
                0x6c, 0x20, 0x6f, 0x72, 0x20, 0x74, 0x6f, 0x20, 0x63, 0x69, 0x74, 0x65, 0x20, 0x74, 0x68, 0x65,
                0x6d, 0x20, 0x6f, 0x74, 0x68, 0x65, 0x72, 0x20, 0x74, 0x68, 0x61, 0x6e, 0x20, 0x61, 0x73, 0x20,
                0x2f, 0xe2, 0x80, 0x9c, 0x77, 0x6f, 0x72, 0x6b, 0x20, 0x69, 0x6e, 0x20, 0x70, 0x72, 0x6f, 0x67,
                0x72, 0x65, 0x73, 0x73, 0x2e, 0x2f, 0xe2, 0x80, 0x9d,
            ];
            let ciphertext = [
                0x64, 0xa0, 0x86, 0x15, 0x75, 0x86, 0x1a, 0xf4, 0x60, 0xf0, 0x62, 0xc7, 0x9b, 0xe6, 0x43, 0xbd,
                0x5e, 0x80, 0x5c, 0xfd, 0x34, 0x5c, 0xf3, 0x89, 0xf1, 0x08, 0x67, 0x0a, 0xc7, 0x6c, 0x8c, 0xb2,
                0x4c, 0x6c, 0xfc, 0x18, 0x75, 0x5d, 0x43, 0xee, 0xa0, 0x9e, 0xe9, 0x4e, 0x38, 0x2d, 0x26, 0xb0,
                0xbd, 0xb7, 0xb7, 0x3c, 0x32, 0x1b, 0x01, 0x00, 0xd4, 0xf0, 0x3b, 0x7f, 0x35, 0x58, 0x94, 0xcf,
                0x33, 0x2f, 0x83, 0x0e, 0x71, 0x0b, 0x97, 0xce, 0x98, 0xc8, 0xa8, 0x4a, 0xbd, 0x0b, 0x94, 0x81,
                0x14, 0xad, 0x17, 0x6e, 0x00, 0x8d, 0x33, 0xbd, 0x60, 0xf9, 0x82, 0xb1, 0xff, 0x37, 0xc8, 0x55,
                0x97, 0x97, 0xa0, 0x6e, 0xf4, 0xf0, 0xef, 0x61, 0xc1, 0x86, 0x32, 0x4e, 0x2b, 0x35, 0x06, 0x38,
                0x36, 0x06, 0x90, 0x7b, 0x6a, 0x7c, 0x02, 0xb0, 0xf9, 0xf6, 0x15, 0x7b, 0x53, 0xc8, 0x67, 0xe4,
                0xb9, 0x16, 0x6c, 0x76, 0x7b, 0x80, 0x4d, 0x46, 0xa5, 0x9b, 0x52, 0x16, 0xcd, 0xe7, 0xa4, 0xe9,
                0x90, 0x40, 0xc5, 0xa4, 0x04, 0x33, 0x22, 0x5e, 0xe2, 0x82, 0xa1, 0xb0, 0xa0, 0x6c, 0x52, 0x3e,
                0xaf, 0x45, 0x34, 0xd7, 0xf8, 0x3f, 0xa1, 0x15, 0x5b, 0x00, 0x47, 0x71, 0x8c, 0xbc, 0x54, 0x6a,
                0x0d, 0x07, 0x2b, 0x04, 0xb3, 0x56, 0x4e, 0xea, 0x1b, 0x42, 0x22, 0x73, 0xf5, 0x48, 0x27, 0x1a,
                0x0b, 0xb2, 0x31, 0x60, 0x53, 0xfa, 0x76, 0x99, 0x19, 0x55, 0xeb, 0xd6, 0x31, 0x59, 0x43, 0x4e,
                0xce, 0xbb, 0x4e, 0x46, 0x6d, 0xae, 0x5a, 0x10, 0x73, 0xa6, 0x72, 0x76, 0x27, 0x09, 0x7a, 0x10,
                0x49, 0xe6, 0x17, 0xd9, 0x1d, 0x36, 0x10, 0x94, 0xfa, 0x68, 0xf0, 0xff, 0x77, 0x98, 0x71, 0x30,
                0x30, 0x5b, 0xea, 0xba, 0x2e, 0xda, 0x04, 0xdf, 0x99, 0x7b, 0x71, 0x4d, 0x6c, 0x6f, 0x2c, 0x29,
                0xa6, 0xad, 0x5c, 0xb4, 0x02, 0x2b, 0x02, 0x70, 0x9b,
            ];
            let expected_tag = [
                0xee, 0xad, 0x9d, 0x67, 0x89, 0x0c, 0xbb, 0x22, 0x39, 0x23, 0x36, 0xfe, 0xa1, 0x85, 0x1f, 0x38,
            ];

            // Encrypt
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut output = vec![0; plaintext.len()];
            let result = chacha20poly1305.encrypt(&nonce, &aad, &plaintext, &mut output);
            assert!(result.is_ok());
            assert_eq!(&output, &ciphertext);
            if let Ok(tag) = result {
                assert_eq!(tag.as_slice(), &expected_tag);
            }

            // Encrypt with an output buffer that is too small
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut output = vec![0; plaintext.len() - 1];
            let result = chacha20poly1305.encrypt(&nonce, &aad, &plaintext, &mut output);
            assert!(result.is_err());
            if let Err(err) = result {
                assert_eq!(err, BufferTooSmall);
            }

            // Encrypt in place
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut inout = plaintext.to_owned();
            let result = chacha20poly1305.encrypt_in_place(&nonce, &aad, &mut inout);
            assert!(result.is_ok());
            assert_eq!(&inout, &ciphertext);
            if let Ok(tag) = result {
                assert_eq!(tag.as_slice(), &expected_tag);
            }

            // Decrypt
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let tag = u8x16::from_slice(simd, &expected_tag);
            let mut output = vec![0; ciphertext.len()];
            let result = chacha20poly1305.decrypt(&nonce, &aad, &ciphertext, &mut output, tag);
            assert!(result.is_ok());
            assert_eq!(&output, &plaintext);

            // Decrypt with an output buffer that is too small
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let tag = u8x16::from_slice(simd, &expected_tag);
            let mut output = vec![0; plaintext.len() - 1];
            let result = chacha20poly1305.decrypt(&nonce, &aad, &ciphertext, &mut output, tag);
            assert!(result.is_err());
            if let Err(err) = result {
                assert_eq!(err, BufferTooSmall);
            }

            // Decrypt in place
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut inout = ciphertext.to_owned();
            let result = chacha20poly1305.decrypt_in_place(&nonce, &aad, &mut inout, tag);
            assert!(result.is_ok());
            assert_eq!(&inout, &plaintext);

            // Decrypt with an invalid tag
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut output = [0; 265];
            let wrong_tag = tag.bitxor(u8x16::simd_from(simd, 0xff));
            let result = chacha20poly1305.decrypt(&nonce, &aad, &ciphertext, &mut output, wrong_tag);
            assert!(result.is_err());
            if let Err(err) = result {
                assert_eq!(err, InvalidCiphertext);
            }

            // Decrypt in place with an invalid tag
            let chacha20poly1305 = ChaCha20Poly1305::new(simd, &key);
            let mut inout = ciphertext.to_owned();
            let wrong_tag = tag.bitxor(u8x16::simd_from(simd, 0xff));
            let result = chacha20poly1305.decrypt_in_place(&nonce, &aad, &mut inout, wrong_tag);
            assert!(result.is_err());
            if let Err(err) = result {
                assert_eq!(err, InvalidCiphertext);
            }

        });
    }
}
