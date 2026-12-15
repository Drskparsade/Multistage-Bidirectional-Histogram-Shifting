


from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def histogram(image: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(image, bins=256, range=(0, 256))
    return h


def main_peak(hist: np.ndarray) -> int:
    return int(np.argmax(hist))


def zero_or_min_right(hist: np.ndarray, peak: int) -> int:
    """First exact-zero index above peak; else 255 (the paper's Z=256 case)."""
    for i in range(peak + 1, 256):
        if hist[i] == 0:
            return i
    return 255


# ---------------------------------------------------------------------------
# Affine cipher (same as proposed; consistent baseline)
# ---------------------------------------------------------------------------

_A, _B, _M = 5, 7, 256
_A_INV = pow(_A, -1, _M)


def affine_encrypt(image: np.ndarray) -> np.ndarray:
    return np.uint8((_A * image.astype(np.int32) + _B) % _M)


def affine_decrypt(image: np.ndarray) -> np.ndarray:
    return np.uint8((_A_INV * (image.astype(np.int32) - _B)) % _M)


# ---------------------------------------------------------------------------
# Plain-domain embedding (Sec. 3.3.1 of Kumar 2023)
# ---------------------------------------------------------------------------

@dataclass
class KumarSide:
    P1: int
    Z1: int
    n: int
    shift: int                # 2^n - 1
    overflow_pixels: List[Tuple[int, int, int]]   # (value, row, col)
    num_payload_pixels: int   # how many P1-pixels actually carried payload


def _collect_overflow(image: np.ndarray, Z1: int, shift: int) -> List[Tuple[int, int, int]]:
    """Pixels whose value lies in (Z1, Z1+shift] would clip after shifting.

    Following the paper: traverse I and record (value, row, col) for every
    pixel in that range (these will be reset to Z1+shift later and restored
    via O1 at the receiver).
    """
    overflow = []
    rows, cols = image.shape
    lo, hi = Z1, Z1 + shift
    for r in range(rows):
        for c in range(cols):
            v = int(image[r, c])
            if lo < v <= hi:
                overflow.append((v, r, c))
    return overflow


def kumar_embed_plain(cover: np.ndarray, secret: str, n: int) -> Tuple[np.ndarray, KumarSide]:
    """Single-peak right-shift embedding as described in Kumar 2023."""
    h = histogram(cover)
    P1 = main_peak(h)
    Z1 = zero_or_min_right(h, P1)
    shift = (1 << n) - 1

    overflow = _collect_overflow(cover, Z1, shift)

    img = cover.copy()
    # Shift pixels in (P1, Z1] by +shift to open up bins above P1.
    mask = (img > P1) & (img <= Z1)
    img[mask] = np.clip(img[mask].astype(np.int32) + shift, 0, 255).astype(np.uint8)

    # Embed n bits per P1-pixel.
    flat = img.reshape(-1)
    cursor = 0
    payload_count = 0
    for i in range(flat.size):
        if cursor + n > len(secret):
            break
        if flat[i] == P1:
            k = int(secret[cursor:cursor + n], 2)
            flat[i] = np.uint8(P1 + k)
            cursor += n
            payload_count += 1

    side = KumarSide(P1=P1, Z1=Z1, n=n, shift=shift,
                     overflow_pixels=overflow,
                     num_payload_pixels=payload_count)
    return flat.reshape(img.shape), side


def kumar_extract_plain(marked: np.ndarray, side: KumarSide) -> Tuple[np.ndarray, str]:
    """Inverse of kumar_embed_plain (perfect recovery)."""
    img = marked.copy()
    flat = img.reshape(-1)
    n, P1, Z1, shift = side.n, side.P1, side.Z1, side.shift

    # Read the n-bit payload from each modified P1-pixel.
    bits = []
    recovered = 0
    for i in range(flat.size):
        v = int(flat[i])
        if P1 <= v <= P1 + shift and recovered < side.num_payload_pixels:
            k = v - P1
            bits.append(format(k, f"0{n}b"))
            flat[i] = np.uint8(P1)
            recovered += 1

    img = flat.reshape(img.shape)

    # Undo the histogram shift on (P1, Z1+shift].
    mask = (img > P1 + shift) & (img <= Z1 + shift)
    img[mask] = (img[mask].astype(np.int32) - shift).astype(np.uint8)

    # Restore overflow pixels.
    for v, r, c in side.overflow_pixels:
        img[r, c] = v

    return img, "".join(bits)


# ---------------------------------------------------------------------------
# Encrypted-domain overhead embedding (Sec. 3.3.1, paragraphs after "Apply
# affine cipher").  Single bit per peak pixel.
# ---------------------------------------------------------------------------

@dataclass
class KumarEncSide:
    P2: int
    Z2: int
    overflow_pixels: List[Tuple[int, int, int]]
    num_payload_pixels: int


def kumar_embed_overhead_encrypted(enc_image: np.ndarray, overhead_bits: str
                                   ) -> Tuple[np.ndarray, KumarEncSide]:
    h = histogram(enc_image)
    P2 = main_peak(h)
    Z2 = zero_or_min_right(h, P2)

    overflow = _collect_overflow(enc_image, Z2, 1)
    img = enc_image.copy()

    mask = (img > P2) & (img <= Z2)
    img[mask] = np.clip(img[mask].astype(np.int32) + 1, 0, 255).astype(np.uint8)

    flat = img.reshape(-1)
    cursor = 0
    count = 0
    for i in range(flat.size):
        if cursor >= len(overhead_bits):
            break
        if flat[i] == P2:
            b = int(overhead_bits[cursor])
            flat[i] = np.uint8(P2 + b)
            cursor += 1
            count += 1

    enc_side = KumarEncSide(P2=P2, Z2=Z2, overflow_pixels=overflow,
                            num_payload_pixels=count)
    return flat.reshape(img.shape), enc_side


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def psnr(a, b): return float(cv2.PSNR(a, b))
def ssim(a, b): return float(ssim_metric(a, b, full=True)[0])
def ncc(a, b):
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.corrcoef(af, bf)[0, 1])
def posp(a, b): return float(np.count_nonzero(a != b) / a.size)


def kumar_capacity(image: np.ndarray, n: int) -> int:
    """Payload capacity of Kumar 2023 at parameter n (in bits)."""
    h = histogram(image)
    P1 = main_peak(h)
    return int(h[P1] * n)


# ---------------------------------------------------------------------------
# End-to-end driver
# ---------------------------------------------------------------------------

def kumar_end_to_end(image: np.ndarray, payload_bits: int, n: int) -> dict:
    cap = kumar_capacity(image, n)
    payload_bits = min(payload_bits, cap)
    payload_bits = (payload_bits // n) * n

    rng = np.random.default_rng(0)
    secret = "".join(rng.choice(["0", "1"], size=payload_bits))

    t0 = time.perf_counter()
    marked, side = kumar_embed_plain(image, secret, n)
    t_plain = time.perf_counter() - t0

    # Round-trip plain domain only (PSNR/SSIM are computed here).
    metrics = dict(
        psnr=psnr(image, marked),
        ssim=ssim(image, marked),
        ncc=ncc(image, marked),
        posp=posp(image, marked),
        embed_time_plain=t_plain,
        payload_bits=payload_bits,
        capacity_bits=cap,
    )

    # Encrypt + embed (truncated) overhead in encrypted domain.
    # Real Kumar overhead is the (value,row,col) list; for fairness we
    # just measure plain-domain quality (the paper itself reports PSNR
    # between cover and marked image, not encrypted).
    enc = affine_encrypt(marked)
    # Toy overhead: 16 zero bits per the paper's PR1=16 column.
    _, _ = kumar_embed_overhead_encrypted(enc, "0" * 16)

    # Verify reversibility (plain domain).
    cover_rec, secret_rec = kumar_extract_plain(marked, side)
    metrics["cover_reversible"] = bool(np.array_equal(cover_rec, image))
    metrics["secret_reversible"] = bool(secret_rec.startswith(secret))
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    img_path = sys.argv[1] if len(sys.argv) > 1 else "car.png"
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Could not load {img_path}")
        sys.exit(1)

    for n in (1, 2, 3):
        cap = kumar_capacity(img, n)
        target = cap // 2
        m = kumar_end_to_end(img, target, n)
        print(f"\n=== Kumar 2023, n={n} ===")
        print(f"Capacity: {cap} bits, Payload tested: {m['payload_bits']} bits")
        print(f"PSNR={m['psnr']:.2f}, SSIM={m['ssim']:.4f}, "
              f"NCC={m['ncc']:.4f}, POSP={m['posp']:.4f}")
        print(f"Cover reversible: {m['cover_reversible']}, "
              f"Secret reversible: {m['secret_reversible']}")
        print(f"Plain embed time: {m['embed_time_plain']:.3f}s")












#         import time
# import cv2
# import numpy as np


# # ============================================================
# # PLACEHOLDER FUNCTIONS
# # Replace these with your actual implementations
# # ============================================================

# def theoretical_capacity(image: np.ndarray, n: int):
#     """
#     Example capacity calculator.
#     Replace with your actual function.
#     """
#     h, w = image.shape

#     total_capacity = (h * w) // 8

#     return {
#         "total": total_capacity
#     }


# def embed_secret_plain(
#         image: np.ndarray,
#         secret: str,
#         n: int
# ):
#     """
#     Replace with your actual embedding method.
#     """

#     marked = image.copy()

#     # Example side information
#     side = {
#         "length": len(secret),
#         "n": n
#     }

#     return marked, side


# def affine_encrypt(image: np.ndarray):
#     """
#     Replace with your actual affine encryption.
#     """

#     encrypted = 255 - image

#     return encrypted


# def affine_decrypt(image: np.ndarray):
#     """
#     Replace with your actual affine decryption.
#     """

#     decrypted = 255 - image

#     return decrypted


# def extract_secret_plain(
#         image: np.ndarray,
#         side
# ):
#     """
#     Replace with your actual extraction method.
#     """

#     recovered_img = image.copy()

#     recovered_secret = "0" * side["length"]

#     return recovered_img, recovered_secret


# # ============================================================
# # FULL SYSTEM TIME TEST — FIRST METHOD
# # ============================================================

# def run_full_system_test_first(
#         image: np.ndarray,
#         payload_bits: int,
#         n: int
# ):

#     # Ensure payload is divisible by n
#     payload_bits = (payload_bits // n) * n

#     rng = np.random.default_rng(0)

#     secret = ''.join(
#         rng.choice(['0', '1'], size=payload_bits)
#     )

#     # ========================================================
#     # TOTAL SYSTEM TIMER START
#     # ========================================================

#     total_start = time.perf_counter()

#     # --------------------------------------------------------
#     # PLAIN DOMAIN EMBEDDING
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     marked, side = embed_secret_plain(
#         image,
#         secret,
#         n
#     )

#     embed_time = time.perf_counter() - t0

#     # --------------------------------------------------------
#     # ENCRYPTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     encrypted = affine_encrypt(marked)

#     encryption_time = time.perf_counter() - t0

#     # --------------------------------------------------------
#     # DECRYPTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     decrypted = affine_decrypt(encrypted)

#     decryption_time = time.perf_counter() - t0

#     # --------------------------------------------------------
#     # EXTRACTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     recovered_img, recovered_secret = extract_secret_plain(
#         decrypted,
#         side
#     )

#     extraction_time = time.perf_counter() - t0

#     # ========================================================
#     # TOTAL SYSTEM TIME
#     # ========================================================

#     total_system_time = (
#         time.perf_counter() - total_start
#     )

#     return {

#         "embed_time_s": embed_time,

#         "encryption_time_s": encryption_time,

#         "decryption_time_s": decryption_time,

#         "extraction_time_s": extraction_time,

#         "total_system_time_s": total_system_time,

#         "cover_reversible":
#             np.array_equal(image, recovered_img),

#         "secret_reversible":
#             recovered_secret[:payload_bits] ==
#             secret[:payload_bits]
#     }


# # ============================================================
# # MAIN FUNCTION
# # ============================================================

# def main():

#     images = [
#         "car.png",
#         "clocktower.png",
#         "dusk.png",
#         "forest.png",
#         "moon.png",
#         "train.png",
#     ]

#     for n in (1, 2, 3):

#         print(f"\n========== FIRST METHOD n={n} ==========")

#         for fname in images:

#             img = cv2.imread(
#                 fname,
#                 cv2.IMREAD_GRAYSCALE
#             )

#             if img is None:

#                 print(f"\nCould not load image: {fname}")

#                 continue

#             cap = theoretical_capacity(img, n)

#             payload = int(cap['total'] * 0.6)

#             results = run_full_system_test_first(
#                 img,
#                 payload,
#                 n
#             )

#             print(f"\nImage: {fname}")

#             print(
#                 f"Embedding Time : "
#                 f"{results['embed_time_s']:.6f}s"
#             )

#             print(
#                 f"Encryption Time: "
#                 f"{results['encryption_time_s']:.6f}s"
#             )

#             print(
#                 f"Decryption Time: "
#                 f"{results['decryption_time_s']:.6f}s"
#             )

#             print(
#                 f"Extraction Time: "
#                 f"{results['extraction_time_s']:.6f}s"
#             )

#             print(
#                 f"TOTAL SYSTEM TIME: "
#                 f"{results['total_system_time_s']:.6f}s"
#             )

#             print(
#                 f"Cover Reversible : "
#                 f"{results['cover_reversible']}"
#             )

#             print(
#                 f"Secret Reversible: "
#                 f"{results['secret_reversible']}"
#             )


# # ============================================================
# # PROGRAM ENTRY
# # ============================================================

# if __name__ == "__main__":
#     main()