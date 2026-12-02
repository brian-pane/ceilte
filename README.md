Ceilte
======

Ceilte is a Rust library that provides implementations of some standard encryption functions used by TLS.

At present, Ceilte is a research project: a way to explore whether cryptographic primitives written in portable, safe Rust can achieve speeds competitive with well-optimised assembly language implementations.

Platforms Supported
===================
- [x] AArch64 (little-endian only)
- [ ] x86_64 (planned)

Features
========

This project is being developed without AI assistance, so development may proceed slowly.

**AEAD**
- [x] ChaCha20-Poly1305
- [ ] AES-GCM (planned)

**Symmetric Encryption**
- [x] ChaCha20

**Message Authentication**
- [x] Poly1305

Acknowledgements
================

Ceilte was inspired by the libraries [Graviola](https://docs.rs/graviola/latest/graviola/) and [aws-lc](https://github.com/aws/aws-lc).

Ceilte uses:

* [fearless_simd](https://docs.rs/fearless_simd/latest/fearless_simd/) to implement performant vectorized code in portable Rust
* [Wycheproof](https://github.com/C2SP/wycheproof) test vectors to check the correctness of its implementations
* the [ctgrind](https://www.imperialviolet.org/2010/04/01/ctgrind.html) mode of (Valgrind)[https://valgrind.org/] to test that its cryptographic functions run in constant time without leaking information via memory or cache side channels
