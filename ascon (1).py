#!/usr/bin/env python3
"""
Ascon – Lightweight Cryptography
=================================
Implementation of Ascon, an authenticated cipher and hash function.
NIST SP 800-232  |  https://ascon.iaik.tugraz.at/

This file is a faithful port of the official Python reference implementation
by Maria Eichlseder et al., published at:
  https://github.com/meichlseder/pyascon

Algorithms implemented
----------------------
AEAD:
  ascon_encrypt / ascon_decrypt   (Ascon-AEAD128)

Hashing:
  ascon_hash                      (Ascon-Hash256, Ascon-XOF128, Ascon-CXOF128)

MAC / PRF:
  ascon_mac                       (Ascon-Mac, Ascon-Prf, Ascon-PrfShort)

Key differences vs the NIST Round-2 submission spec (v1.2):
  - Uses LITTLE-ENDIAN byte order throughout (not big-endian)
  - Primary AEAD variant is now Ascon-AEAD128 (rate=16, b=8, 128-bit key)
    replacing the older Ascon-128 / Ascon-128a naming
  - IV format updated to match NIST SP 800-232
  - Domain separation: S[4] ^= 1<<63  (MSB flag, not LSB)
  - Round constants computed inline: 0xf0 - r*0x10 + r*0x01
"""

from __future__ import annotations
import os
from typing import Optional


# ── debug flags ─────────────────────────────────────────────────────────────
debug            = False
debugpermutation = False


# ── low-level helpers ────────────────────────────────────────────────────────

def zero_bytes(n: int) -> bytes:
    return n * b"\x00"

def ff_bytes(n: int) -> bytes:
    return n * b"\xff"

def to_bytes(l) -> bytes:
    return bytes(l)

def bytes_to_int(b: bytes) -> int:
    """Little-endian bytes -> integer."""
    return int.from_bytes(b, "little")

def int_to_bytes(i: int, n: int) -> bytes:
    """Integer -> n-byte little-endian bytes."""
    return i.to_bytes(n, "little")

def bytes_to_state(b: bytes) -> list:
    """40 bytes -> list of 5 little-endian 64-bit words."""
    return [bytes_to_int(b[8*w : 8*(w+1)]) for w in range(5)]

def rotr(val: int, r: int) -> int:
    """Right-rotate a 64-bit word by r bits."""
    return (val >> r) | ((val & ((1 << r) - 1)) << (64 - r))

def get_random_bytes(n: int) -> bytes:
    return os.urandom(n)

def printstate(S, description=""):
    print(" " + description)
    print(" ".join(f"{s:016x}" for s in S))

def printwords(S, description=""):
    print(" " + description)
    print("\n".join(f"  x{i}={s:016x}" for i, s in enumerate(S)))


# ── core permutation ─────────────────────────────────────────────────────────

def ascon_permutation(S: list, rounds: int = 1) -> None:
    """
    Ascon core permutation (in-place).

    S      : Ascon state - list of 5 mutable 64-bit integers
    rounds : number of rounds to apply (<= 12)

    Each round: pC (constant addition) -> pS (S-box) -> pL (linear layer)
    Round constant for round r: 0xf0 - r*0x10 + r*0x01
    """
    assert rounds <= 12
    if debugpermutation:
        printwords(S, "permutation input:")

    for r in range(12 - rounds, 12):
        # pC: round constant addition
        S[2] ^= (0xf0 - r * 0x10 + r * 0x1)
        if debugpermutation:
            printwords(S, "round constant addition:")

        # pS: substitution layer (5-bit S-box applied bit-sliced across all 64 columns)
        S[0] ^= S[4];  S[4] ^= S[3];  S[2] ^= S[1]
        T = [(S[i] ^ 0xFFFFFFFFFFFFFFFF) & S[(i + 1) % 5] for i in range(5)]
        for i in range(5):
            S[i] ^= T[(i + 1) % 5]
        S[1] ^= S[0];  S[0] ^= S[4];  S[3] ^= S[2]
        S[2] ^= 0xFFFFFFFFFFFFFFFF
        if debugpermutation:
            printwords(S, "substitution layer:")

        # pL: linear diffusion layer
        S[0] ^= rotr(S[0], 19) ^ rotr(S[0], 28)
        S[1] ^= rotr(S[1], 61) ^ rotr(S[1], 39)
        S[2] ^= rotr(S[2],  1) ^ rotr(S[2],  6)
        S[3] ^= rotr(S[3], 10) ^ rotr(S[3], 17)
        S[4] ^= rotr(S[4],  7) ^ rotr(S[4], 41)
        if debugpermutation:
            printwords(S, "linear diffusion layer:")


# ── AEAD building blocks ─────────────────────────────────────────────────────

def ascon_initialize(S: list, k: int, rate: int, a: int, b: int,
                     version: int, key: bytes, nonce: bytes) -> None:
    """
    Ascon initialization phase (in-place).
    Loads IV || key || nonce into state, applies p^a, XORs key into last k bits.
    """
    taglen = 128
    iv = (to_bytes([version, 0, (b << 4) + a])
          + int_to_bytes(taglen, 2)
          + to_bytes([rate, 0, 0]))
    S[0], S[1], S[2], S[3], S[4] = bytes_to_state(iv + key + nonce)
    if debug:
        printstate(S, "initial value:")

    ascon_permutation(S, a)

    # XOR key into last k bits of the 320-bit state (zero-pad on the left)
    zero_key = bytes_to_state(zero_bytes(40 - len(key)) + key)
    for i in range(5):
        S[i] ^= zero_key[i]
    if debug:
        printstate(S, "initialization:")


def ascon_process_associated_data(S: list, b: int, rate: int,
                                  associateddata: bytes) -> None:
    """
    Ascon associated-data absorption phase (in-place).
    Pads AD, absorbs rate-byte blocks with p^b, applies domain-separation bit.
    """
    if len(associateddata) > 0:
        pad = (to_bytes([0x01])
               + zero_bytes(rate - (len(associateddata) % rate) - 1))
        a_padded = to_bytes(associateddata) + pad

        for block in range(0, len(a_padded), rate):
            S[0] ^= bytes_to_int(a_padded[block     : block + 8])
            if rate == 16:
                S[1] ^= bytes_to_int(a_padded[block + 8 : block + 16])
            ascon_permutation(S, b)

    S[4] ^= 1 << 63   # domain separation (MSB of last state word)
    if debug:
        printstate(S, "process associated data:")


def ascon_process_plaintext(S: list, b: int, rate: int,
                             plaintext: bytes) -> bytes:
    """
    Ascon plaintext encryption phase.
    XORs each padded block into the rate portion of the state to produce
    ciphertext blocks; applies p^b after each block except the last.
    Returns ciphertext (no tag).
    """
    p_lastlen = len(plaintext) % rate
    p_padding = to_bytes([0x01]) + zero_bytes(rate - p_lastlen - 1)
    p_padded  = to_bytes(plaintext) + p_padding

    ciphertext = b""
    # All blocks except the last
    for block in range(0, len(p_padded) - rate, rate):
        S[0] ^= bytes_to_int(p_padded[block     : block + 8])
        S[1] ^= bytes_to_int(p_padded[block + 8 : block + 16])
        ciphertext += int_to_bytes(S[0], 8) + int_to_bytes(S[1], 8)
        ascon_permutation(S, b)

    # Last block (truncate output to actual plaintext tail length)
    block = len(p_padded) - rate
    S[0] ^= bytes_to_int(p_padded[block     : block + 8])
    S[1] ^= bytes_to_int(p_padded[block + 8 : block + 16])
    ciphertext += (int_to_bytes(S[0], 8)[:min(8, p_lastlen)]
                   + int_to_bytes(S[1], 8)[:max(0, p_lastlen - 8)])
    if debug:
        printstate(S, "process plaintext:")
    return ciphertext


def ascon_process_ciphertext(S: list, b: int, rate: int,
                              ciphertext: bytes) -> bytes:
    """
    Ascon ciphertext decryption phase.
    Recovers plaintext by XORing with rate portion of state, injects
    ciphertext back into the state, applies p^b after each full block.
    Returns plaintext.
    """
    c_lastlen = len(ciphertext) % rate
    c_padded  = to_bytes(ciphertext) + zero_bytes(rate - c_lastlen)

    plaintext = b""
    # All blocks except the last
    for block in range(0, len(c_padded) - rate, rate):
        Ci = (bytes_to_int(c_padded[block     : block + 8]),
              bytes_to_int(c_padded[block + 8 : block + 16]))
        plaintext += int_to_bytes(S[0] ^ Ci[0], 8) + int_to_bytes(S[1] ^ Ci[1], 8)
        S[0] = Ci[0]
        S[1] = Ci[1]
        ascon_permutation(S, b)

    # Last block (partial)
    block  = len(c_padded) - rate
    c_padx = zero_bytes(c_lastlen) + to_bytes([0x01]) + zero_bytes(rate - c_lastlen - 1)
    c_mask = zero_bytes(c_lastlen) + ff_bytes(rate - c_lastlen)
    Ci = (bytes_to_int(c_padded[block     : block + 8]),
          bytes_to_int(c_padded[block + 8 : block + 16]))
    plaintext += (int_to_bytes(S[0] ^ Ci[0], 8)
                  + int_to_bytes(S[1] ^ Ci[1], 8))[:c_lastlen]
    S[0] = (S[0] & bytes_to_int(c_mask[0:8]))  ^ Ci[0] ^ bytes_to_int(c_padx[0:8])
    S[1] = (S[1] & bytes_to_int(c_mask[8:16])) ^ Ci[1] ^ bytes_to_int(c_padx[8:16])
    if debug:
        printstate(S, "process ciphertext:")
    return plaintext


def ascon_finalize(S: list, rate: int, a: int, key: bytes) -> bytes:
    """
    Ascon finalization phase.
    XORs key into capacity portion, applies p^a, XORs key into last two words,
    extracts and returns the 16-byte authentication tag.
    """
    assert len(key) == 16
    S[rate // 8 + 0] ^= bytes_to_int(key[0:8])
    S[rate // 8 + 1] ^= bytes_to_int(key[8:16])

    ascon_permutation(S, a)

    S[3] ^= bytes_to_int(key[-16:-8])
    S[4] ^= bytes_to_int(key[-8:])
    tag = int_to_bytes(S[3], 8) + int_to_bytes(S[4], 8)
    if debug:
        printstate(S, "finalization:")
    return tag


# ── AEAD public API ───────────────────────────────────────────────────────────

def ascon_encrypt(key: bytes, nonce: bytes, associateddata: bytes,
                  plaintext: bytes,
                  variant: str = "Ascon-AEAD128") -> bytes:
    """
    Ascon authenticated encryption.

    Parameters
    ----------
    key            : 16-byte secret key
    nonce          : 16-byte nonce (must never repeat for the same key!)
    associateddata : arbitrary-length associated data (authenticated, not encrypted)
    plaintext      : message to encrypt (arbitrary length)
    variant        : "Ascon-AEAD128"

    Returns
    -------
    bytes  -  ciphertext || 16-byte tag  (length = len(plaintext) + 16)
    """
    assert variant == "Ascon-AEAD128"
    assert len(key) == 16 and len(nonce) == 16

    S    = [0, 0, 0, 0, 0]
    k    = len(key) * 8   # 128 bits
    a    = 12
    b    = 8
    rate = 16             # bytes

    ascon_initialize(S, k, rate, a, b, 1, key, nonce)
    ascon_process_associated_data(S, b, rate, associateddata)
    ciphertext = ascon_process_plaintext(S, b, rate, plaintext)
    tag        = ascon_finalize(S, rate, a, key)
    return ciphertext + tag


def ascon_decrypt(key: bytes, nonce: bytes, associateddata: bytes,
                  ciphertext: bytes,
                  variant: str = "Ascon-AEAD128") -> Optional[bytes]:
    """
    Ascon verified decryption.

    Parameters
    ----------
    key            : 16-byte secret key
    nonce          : 16-byte nonce
    associateddata : arbitrary-length associated data
    ciphertext     : ciphertext || 16-byte tag  (as returned by ascon_encrypt)
    variant        : "Ascon-AEAD128"

    Returns
    -------
    bytes  - plaintext if tag verifies
    None   - if verification fails (returns bottom / error)
    """
    assert variant == "Ascon-AEAD128"
    assert len(key) == 16 and len(nonce) == 16 and len(ciphertext) >= 16

    S    = [0, 0, 0, 0, 0]
    k    = len(key) * 8
    a    = 12
    b    = 8
    rate = 16

    ascon_initialize(S, k, rate, a, b, 1, key, nonce)
    ascon_process_associated_data(S, b, rate, associateddata)
    plaintext    = ascon_process_ciphertext(S, b, rate, ciphertext[:-16])
    expected_tag = ascon_finalize(S, rate, a, key)

    if expected_tag == ciphertext[-16:]:
        return plaintext
    return None   # verification failed


# ── Hash / XOF / CXOF public API ─────────────────────────────────────────────

def ascon_hash(message: bytes,
               variant: str = "Ascon-Hash256",
               hashlength: int = 32,
               customization: bytes = b"") -> bytes:
    """
    Ascon hash function and extendable-output function.

    Parameters
    ----------
    message       : input bytes (arbitrary length)
    variant       : "Ascon-Hash256"  - fixed 256-bit output (128-bit security)
                    "Ascon-XOF128"   - variable-length output
                    "Ascon-CXOF128"  - variable-length output with customization
    hashlength    : output length in bytes
                    (must be 32 for Ascon-Hash256; arbitrary for XOF variants)
    customization : bytes <= 256  (Ascon-CXOF128 only)

    Returns
    -------
    bytes  -  digest of `hashlength` bytes
    """
    versions = {"Ascon-Hash256": 2, "Ascon-XOF128": 3, "Ascon-CXOF128": 4}
    assert variant in versions
    if variant == "Ascon-Hash256": assert hashlength == 32
    if variant == "Ascon-CXOF128": assert len(customization) <= 256
    else: assert len(customization) == 0

    a         = b = 12
    rate      = 8    # bytes
    taglen    = 256 if variant == "Ascon-Hash256" else 0
    customize = variant == "Ascon-CXOF128"

    # Initialization
    iv = (to_bytes([versions[variant], 0, (b << 4) + a])
          + int_to_bytes(taglen, 2)
          + to_bytes([rate, 0, 0]))
    S  = bytes_to_state(iv + zero_bytes(32))
    if debug: printstate(S, "initial value:")

    ascon_permutation(S, 12)
    if debug: printstate(S, "initialization:")

    # Customization (CXOF only)
    if customize:
        z_padding = to_bytes([0x01]) + zero_bytes(rate - (len(customization) % rate) - 1)
        z_length  = int_to_bytes(len(customization) * 8, 8)
        z_padded  = z_length + customization + z_padding

        for block in range(0, len(z_padded), rate):
            S[0] ^= bytes_to_int(z_padded[block : block + rate])
            ascon_permutation(S, 12)
        if debug: printstate(S, "customization:")

    # Message absorption
    m_padding = to_bytes([0x01]) + zero_bytes(rate - (len(message) % rate) - 1)
    m_padded  = to_bytes(message) + m_padding

    for block in range(0, len(m_padded), rate):
        S[0] ^= bytes_to_int(m_padded[block : block + rate])
        ascon_permutation(S, 12)
    if debug: printstate(S, "process message:")

    # Squeezing
    H = b""
    while len(H) < hashlength:
        H += int_to_bytes(S[0], rate)
        ascon_permutation(S, 12)
    if debug: printstate(S, "finalization:")
    return H[:hashlength]


# ── MAC / PRF public API ─────────────────────────────────────────────────────

def ascon_mac(key: bytes, message: bytes,
              variant: str = "Ascon-Mac",
              taglength: int = 16) -> bytes:
    """
    Ascon MAC and PRF.

    Parameters
    ----------
    key       : 16-byte secret key
    message   : input bytes (<= 16 bytes for Ascon-PrfShort)
    variant   : "Ascon-Mac"      - 128-bit tag, arbitrary input
                "Ascon-Prf"      - arbitrary tag length, arbitrary input
                "Ascon-PrfShort" - <=128-bit tag, <=128-bit input (single-call)
    taglength : output tag length in bytes (<= 16 for Mac / PrfShort)

    Returns
    -------
    bytes  -  authentication tag of `taglength` bytes
    """
    assert variant in ("Ascon-Mac", "Ascon-Prf", "Ascon-PrfShort")
    if variant == "Ascon-Mac":
        assert len(key) == 16 and taglength <= 16
    if variant == "Ascon-Prf":
        assert len(key) == 16
    if variant == "Ascon-PrfShort":
        assert len(key) == 16 and taglength <= 16 and len(message) <= 16

    a            = b = 12
    msgblocksize = 32   # input rate for Mac / Prf
    rate         = 16   # output rate

    if variant == "Ascon-PrfShort":
        IV = (to_bytes([len(key) * 8, len(message) * 8, a + 64, taglength * 8])
              + zero_bytes(4))
        S  = bytes_to_state(IV + key + message + zero_bytes(16 - len(message)))
        if debug: printstate(S, "initial value:")

        ascon_permutation(S, a)
        if debug: printstate(S, "process message:")

        T = (int_to_bytes(S[3] ^ bytes_to_int(key[0:8]), 8)
             + int_to_bytes(S[4] ^ bytes_to_int(key[8:16]), 8))
        return T[:taglength]

    else:   # Ascon-Prf / Ascon-Mac
        tagspec = int_to_bytes(16 * 8 if variant == "Ascon-Mac" else 0, 4)
        S = bytes_to_state(
            to_bytes([len(key) * 8, rate * 8, a + 128, a - b])
            + tagspec + key + zero_bytes(16)
        )
        if debug: printstate(S, "initial value:")

        ascon_permutation(S, a)
        if debug: printstate(S, "initialization:")

        # Message absorption
        m_padding = (to_bytes([0x01])
                     + zero_bytes(msgblocksize - (len(message) % msgblocksize) - 1))
        m_padded  = to_bytes(message) + m_padding

        for block in range(0, len(m_padded) - msgblocksize, msgblocksize):
            S[0] ^= bytes_to_int(m_padded[block      : block + 8])
            S[1] ^= bytes_to_int(m_padded[block + 8  : block + 16])
            S[2] ^= bytes_to_int(m_padded[block + 16 : block + 24])
            S[3] ^= bytes_to_int(m_padded[block + 24 : block + 32])
            ascon_permutation(S, b)

        block = len(m_padded) - msgblocksize
        S[0] ^= bytes_to_int(m_padded[block      : block + 8])
        S[1] ^= bytes_to_int(m_padded[block + 8  : block + 16])
        S[2] ^= bytes_to_int(m_padded[block + 16 : block + 24])
        S[3] ^= bytes_to_int(m_padded[block + 24 : block + 32])
        S[4] ^= 1
        if debug: printstate(S, "process message:")

        # Squeezing
        T = b""
        ascon_permutation(S, a)
        while len(T) < taglength:
            T += int_to_bytes(S[0], 8)
            T += int_to_bytes(S[1], 8)
            ascon_permutation(S, b)
        if debug: printstate(S, "finalization:")
        return T[:taglength]


# ── demo / self-test ──────────────────────────────────────────────────────────

def _demo_print(data: list) -> None:
    maxlen = max(len(text) for text, _ in data)
    for text, val in data:
        print(f"{text}:{' ' * (maxlen - len(text))} 0x{val.hex()} ({len(val)} bytes)")


if __name__ == "__main__":

    print("=== Ascon-AEAD128 ===")
    key   = get_random_bytes(16)
    nonce = get_random_bytes(16)
    ad    = b"ASCON"
    pt    = b"ascon"

    ct        = ascon_encrypt(key, nonce, ad, pt)
    recovered = ascon_decrypt(key, nonce, ad, ct)
    assert recovered == pt
    _demo_print([("key", key), ("nonce", nonce), ("plaintext", pt),
                 ("ass.data", ad), ("ciphertext", ct[:-16]),
                 ("tag", ct[-16:]), ("received", recovered)])
    tampered = ct[:-16] + bytes([ct[-16] ^ 0xFF]) + ct[-15:]
    assert ascon_decrypt(key, nonce, ad, tampered) is None
    print("  tampered tag correctly rejected")
    print()

    print("=== Ascon-Hash256 ===")
    msg = b"ascon"
    h   = ascon_hash(msg, "Ascon-Hash256")
    _demo_print([("message", msg), ("tag", h)])
    assert ascon_hash(msg) == h
    print()

    print("=== Ascon-XOF128 ===")
    xof32 = ascon_hash(msg, "Ascon-XOF128", 32)
    xof64 = ascon_hash(msg, "Ascon-XOF128", 64)
    _demo_print([("message", msg), ("xof-32", xof32), ("xof-64", xof64)])
    assert xof64[:32] == xof32
    print()

    print("=== Ascon-CXOF128 ===")
    cxof = ascon_hash(msg, "Ascon-CXOF128", 32, b"custom")
    _demo_print([("message", msg), ("custom", b"custom"), ("tag", cxof)])
    print()

    print("=== Ascon-Mac ===")
    mac_key = get_random_bytes(16)
    _demo_print([("key", mac_key), ("message", msg),
                 ("tag", ascon_mac(mac_key, msg, "Ascon-Mac"))])
    print()

    print("=== Ascon-Prf ===")
    _demo_print([("key", mac_key), ("message", msg),
                 ("tag", ascon_mac(mac_key, msg, "Ascon-Prf", 32))])
    print()

    print("=== Ascon-PrfShort ===")
    _demo_print([("key", mac_key), ("message", msg),
                 ("tag", ascon_mac(mac_key, msg, "Ascon-PrfShort", 16))])
    print()

    print("All tests passed.")
