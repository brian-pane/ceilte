// SPDX-License-Identifier: MIT

#[cfg(test)]
mod tests {
    use ceilte::common::const_time::ConstTimeEq;
    use ceilte::symmetric::chacha20poly1305::ChaCha20Poly1305;
    use fearless_simd::{Level, SimdBase, dispatch, u8x16};
    use wycheproof;
    use wycheproof::TestResult;

    #[test]
    fn test_wycheproof_chacha20poly1305() {
        let level = Level::new();
        dispatch!(level, simd => {
            let test_set = wycheproof::aead::TestSet::load(wycheproof::aead::TestName::ChaCha20Poly1305).unwrap();
            for test_group in test_set.test_groups {
                for test in test_group.tests {
                    let key = test.key.as_slice();
                    let nonce = test.nonce.as_slice();
                    let tag = test.tag.as_slice();
                    if key.len() != 32 || nonce.len() != 12 || tag.len() != 16 {
                        continue;
                    }
                    let tag = u8x16::from_slice(simd, &tag);
                    let aad = test.aad.as_slice();
                    let plaintext = test.pt.as_slice();
                    let ciphertext = test.ct.as_slice();
                    let chacha20poly1305 = ChaCha20Poly1305::new(simd, key.try_into().unwrap());
                    let mut output = vec![0; plaintext.len()];

                    // Test encryption
                    let result = chacha20poly1305.encrypt(nonce.try_into().unwrap(), aad, plaintext, &mut output);
                    match test.result {
                        TestResult::Valid => {
                            if let Ok(actual_tag) = result {
                                assert!(tag.eq_ct(&actual_tag));
                            } else {
                                panic!("unexpected encrypt failure for {:?}", test);
                            }
                        }
                        TestResult::Invalid => {
                            // FIXME: encrypt will succeed in these cases, but we may be able to check for a tag mismatch
                        }
                        _ => panic!("unexpected wycheproof result type {:?} for {:?}", test.result, test)
                    };

                    // Test decryption
                    let mut output = vec![0; ciphertext.len()];
                    let result = chacha20poly1305.decrypt(nonce.try_into().unwrap(), aad, ciphertext, &mut output, tag);
                    match test.result {
                        TestResult::Valid => {
                            assert!(result.is_ok());
                        }
                        TestResult::Invalid => {
                            assert!(result.is_err());
                        }
                        _ => panic!("unexpected wycheproof result type {:?} for {:?}", test.result, test)
                    };
                }
            }
        });
    }
}
