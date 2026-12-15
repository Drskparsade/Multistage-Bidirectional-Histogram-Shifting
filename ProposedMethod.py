"""
UPDATED IMPLEMENTATION

"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Dict, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim_metric


# ============================================================
# HISTOGRAM UTILITIES
# ============================================================

def histogram(image: np.ndarray) -> np.ndarray:
    h, _ = np.histogram(image, bins=256, range=(0, 256))
    return h


def find_main_peak(hist: np.ndarray) -> int:
    return int(np.argmax(hist))


def find_zero_left(hist: np.ndarray, peak: int) -> int:
    for i in range(peak - 1, -1, -1):
        if hist[i] == 0:
            return i
    return 0


def find_zero_right(hist: np.ndarray, peak: int) -> int:
    for i in range(peak + 1, 256):
        if hist[i] == 0:
            return i
    return 255


def find_second_peak(hist: np.ndarray, main_peak: int, side='left') -> int:

    if side == 'left':

        sub = hist[:main_peak]

        if len(sub) == 0:
            return 0

        return int(np.argmax(sub))

    else:

        sub = hist[main_peak + 1:]

        if len(sub) == 0:
            return 255

        return int(main_peak + 1 + np.argmax(sub))


def effective_bits(room: int, n: int) -> int:

    if room <= 0:
        return 0

    return min(
        n,
        int(np.floor(np.log2(room + 1)))
    )


# ============================================================
# STAGE INFORMATION
# ============================================================

@dataclass
class StageInfo:

    peak: int
    zero: int
    direction: int
    n: int

    embedded_positions: List[int] = field(default_factory=list)
    embedded_values: List[int] = field(default_factory=list)


# ============================================================
# SINGLE STAGE EMBEDDING
# ============================================================

def embed_stage(
        image: np.ndarray,
        peak: int,
        zero: int,
        direction: int,
        n: int,
        payload: str
):

    room = abs(peak - zero)

    eff_n = effective_bits(room, n)

    info = StageInfo(
        peak=peak,
        zero=zero,
        direction=direction,
        n=eff_n
    )

    if eff_n == 0 or len(payload) == 0:
        return image, payload, info

    img = image.copy()

    flat = img.reshape(-1)

    cursor = 0

    for i in range(flat.size):

        if cursor + eff_n > len(payload):
            break

        if flat[i] == peak:

            bits = payload[cursor:cursor + eff_n]

            k = int(bits, 2)

            new_val = peak + direction * k

            if direction == -1:
                new_val = max(new_val, zero)
            else:
                new_val = min(new_val, zero)

            flat[i] = np.uint8(new_val)

            info.embedded_positions.append(i)
            info.embedded_values.append(k)

            cursor += eff_n

    return flat.reshape(img.shape), payload[cursor:], info


# ============================================================
# SINGLE STAGE EXTRACTION
# ============================================================

def extract_stage(
        image: np.ndarray,
        info: StageInfo
):

    if info.n == 0:
        return image, ""

    img = image.copy()

    flat = img.reshape(-1)

    bits = []

    for pos in info.embedded_positions:

        value = int(flat[pos])

        k = abs(value - info.peak)

        bits.append(
            format(k, f"0{info.n}b")
        )

        flat[pos] = np.uint8(info.peak)

    return flat.reshape(img.shape), ''.join(bits)


# ============================================================
# PLAIN DOMAIN EMBEDDING
# ============================================================

@dataclass
class PlainSideInfo:
    stages: List[StageInfo] = field(default_factory=list)


def embed_plain_domain(
        cover: np.ndarray,
        secret: str,
        n: int
):

    img = cover.copy()

    side = PlainSideInfo()

    remaining = secret

    # --------------------------------------------------------
    # MAIN PEAK STAGES
    # --------------------------------------------------------

    h = histogram(img)

    P = find_main_peak(h)

    Z1 = find_zero_left(h, P)
    Z2 = find_zero_right(h, P)

    # Stage 1
    img, remaining, info = embed_stage(
        img,
        P,
        Z1,
        -1,
        n,
        remaining
    )

    side.stages.append(info)

    # Stage 2
    img, remaining, info = embed_stage(
        img,
        P,
        Z2,
        +1,
        n,
        remaining
    )

    side.stages.append(info)

    # --------------------------------------------------------
    # SECOND PEAK STAGES
    # --------------------------------------------------------

    h = histogram(img)

    PL = find_second_peak(h, P, 'left')
    PR = find_second_peak(h, P, 'right')

    Z3 = find_zero_left(h, PL)
    Z4 = find_zero_right(h, PR)

    # Stage 3
    img, remaining, info = embed_stage(
        img,
        PL,
        Z3,
        -1,
        n,
        remaining
    )

    side.stages.append(info)

    # Stage 4
    img, remaining, info = embed_stage(
        img,
        PR,
        Z4,
        +1,
        n,
        remaining
    )

    side.stages.append(info)

    return img, side


# ============================================================
# PLAIN DOMAIN EXTRACTION
# ============================================================

def extract_plain_domain(
        marked: np.ndarray,
        side: PlainSideInfo
):

    img = marked.copy()

    recovered_bits = []

    for info in reversed(side.stages):

        img, bits = extract_stage(img, info)

        recovered_bits.append(bits)

    recovered_bits.reverse()

    return img, ''.join(recovered_bits)


# ============================================================
# QUALITY METRICS
# ============================================================

def psnr(a, b):

    if np.array_equal(a, b):
        return float("inf")

    return float(cv2.PSNR(a, b))


def ssim(a, b):

    return float(
        ssim_metric(a, b, full=True)[0]
    )


def ncc(a, b):

    af = a.astype(np.float64).ravel()

    bf = b.astype(np.float64).ravel()

    return float(
        np.corrcoef(af, bf)[0, 1]
    )


def posp(a, b):

    return float(
        np.count_nonzero(a != b) / a.size
    )


# ============================================================
# CAPACITY ESTIMATION
# ============================================================

def theoretical_capacity(
        image: np.ndarray,
        n: int
):

    h = histogram(image)

    P = find_main_peak(h)

    Z1 = find_zero_left(h, P)
    Z2 = find_zero_right(h, P)

    PL = find_second_peak(h, P, 'left')
    PR = find_second_peak(h, P, 'right')

    Z3 = find_zero_left(h, PL)
    Z4 = find_zero_right(h, PR)

    e1 = effective_bits(abs(P - Z1), n)
    e2 = effective_bits(abs(P - Z2), n)
    e3 = effective_bits(abs(PL - Z3), n)
    e4 = effective_bits(abs(PR - Z4), n)

    cP = int(h[P])
    cPL = int(h[PL])
    cPR = int(h[PR])

    return {
        "MPLO": cP * e1,
        "MPRO": cP * e2,
        "SLPO": cPL * e3,
        "SRPO": cPR * e4,
        "total": cP * (e1 + e2) + cPL * e3 + cPR * e4
    }


# ============================================================
# TEST DRIVER
# ============================================================

def run_test(
        image: np.ndarray,
        payload_bits: int,
        n: int
):

    payload_bits = (payload_bits // n) * n

    rng = np.random.default_rng(0)

    secret = ''.join(
        rng.choice(['0', '1'], size=payload_bits)
    )

    # ========================================================
    # EMBEDDING TIME
    # ========================================================

    t0 = time.perf_counter()

    marked, side = embed_plain_domain(
        image,
        secret,
        n
    )

    t_embed = time.perf_counter() - t0

    # ========================================================
    # EXTRACTION TIME
    # ========================================================

    t0 = time.perf_counter()

    recovered_img, recovered_secret = extract_plain_domain(
        marked,
        side
    )

    t_extract = time.perf_counter() - t0

    embedded_bits = len(recovered_secret)

    return {

        "psnr": psnr(image, marked),

        "ssim": ssim(image, marked),

        "ncc": ncc(image, marked),

        "posp": posp(image, marked),

        "cover_reversible":
            bool(np.array_equal(image, recovered_img)),

        "secret_reversible":
            bool(secret[:embedded_bits] ==
                 recovered_secret[:embedded_bits]),

        "payload_bits": payload_bits,

        "embedded_bits": embedded_bits,

        "embed_time_s": t_embed,

        "extract_time_s": t_extract
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    import sys

    img_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "car.png"
    )

    img = cv2.imread(
        img_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        print(f"Could not load {img_path}")
        sys.exit(1)

    print(f"\nImage: {img_path}")
    print(f"Shape: {img.shape}")

    for n in (1, 2, 3):

        cap = theoretical_capacity(img, n)

        print(f"\n========== n = {n} ==========")

        print(
            f"Theoretical Capacity:\n"
            f"MPLO={cap['MPLO']}  "
            f"MPRO={cap['MPRO']}  "
            f"SLPO={cap['SLPO']}  "
            f"SRPO={cap['SRPO']}  "
            f"TOTAL={cap['total']}"
        )

        target_payload = int(
            cap['total'] * 0.6
        )

        results = run_test(
            img,
            target_payload,
            n
        )

        print(f"\nPayload Bits : {results['payload_bits']}")
        print(f"Embedded Bits: {results['embedded_bits']}")

        print("\nQuality Metrics")
        print("----------------")

        print(
            f"PSNR : {results['psnr']:.4f}"
        )

        print(
            f"SSIM : {results['ssim']:.6f}"
        )

        print(
            f"NCC  : {results['ncc']:.6f}"
        )

        print(
            f"POSP : {results['posp']:.6f}"
        )

        print("\nReversibility")
        print("----------------")

        print(
            f"Cover Reversible : "
            f"{results['cover_reversible']}"
        )

        print(
            f"Secret Reversible: "
            f"{results['secret_reversible']}"
        )

        print("\nTiming")
        print("----------------")

        print(
            f"Embedding Time : "
            f"{results['embed_time_s']:.6f}s"
        )

        print(
            f"Extraction Time: "
            f"{results['extract_time_s']:.6f}s"
        )














# import time
# import cv2
# import numpy as np


# # ============================================================
# # PLACEHOLDER FUNCTIONS
# # Replace these with your actual implementations
# # ============================================================

# def calculate_embedding_capacity(
#         image: np.ndarray,
#         n: int
# ):
#     """
#     Replace with your actual capacity function.
#     """

#     h, w = image.shape

#     capacity = (h * w) // 8

#     metadata = {
#         "n": n
#     }

#     return capacity, metadata


# def embed_plain_domain(
#         image: np.ndarray,
#         secret: str,
#         n: int
# ):
#     """
#     Replace with your actual embedding method.
#     """

#     marked_image = image.copy()

#     overheads_plain = {
#         "secret_length": len(secret),
#         "n": n
#     }

#     return marked_image, overheads_plain


# def affine_cipher(
#         image: np.ndarray
# ):
#     """
#     Replace with your actual affine encryption.
#     """

#     encrypted_image = 255 - image

#     return encrypted_image


# def embed_overhead_encrypted(
#         encrypted_image: np.ndarray,
#         overheads_plain,
#         n: int
# ):
#     """
#     Replace with your actual encrypted-domain
#     overhead embedding.
#     """

#     final_encrypted_image = encrypted_image.copy()

#     overheads_encrypted = {
#         "embedded": True,
#         "n": n
#     }

#     return final_encrypted_image, overheads_encrypted


# def affine_decipher(
#         image: np.ndarray
# ):
#     """
#     Replace with your actual affine decryption.
#     """

#     decrypted_image = 255 - image

#     return decrypted_image


# def extract_plain_domain(
#         decrypted_marked: np.ndarray,
#         overheads_plain,
#         n: int
# ):
#     """
#     Replace with your actual extraction method.
#     """

#     recovered_image = decrypted_marked.copy()

#     extracted_secret = (
#         "0" * overheads_plain["secret_length"]
#     )

#     return recovered_image, extracted_secret


# # ============================================================
# # FULL SYSTEM TIME TEST — SECOND METHOD
# # ============================================================

# def run_full_system_test_second(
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

#     marked_image, overheads_plain = (
#         embed_plain_domain(
#             image,
#             secret,
#             n
#         )
#     )

#     embed_time = (
#         time.perf_counter() - t0
#     )

#     # --------------------------------------------------------
#     # ENCRYPTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     encrypted_image = affine_cipher(
#         marked_image
#     )

#     encryption_time = (
#         time.perf_counter() - t0
#     )

#     # --------------------------------------------------------
#     # ENCRYPTED DOMAIN OVERHEAD EMBEDDING
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     (
#         final_encrypted_image,
#         overheads_encrypted
#     ) = embed_overhead_encrypted(
#         encrypted_image,
#         overheads_plain,
#         n
#     )

#     overhead_embedding_time = (
#         time.perf_counter() - t0
#     )

#     # --------------------------------------------------------
#     # DECRYPTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     decrypted_marked = affine_decipher(
#         final_encrypted_image
#     )

#     decryption_time = (
#         time.perf_counter() - t0
#     )

#     # --------------------------------------------------------
#     # EXTRACTION
#     # --------------------------------------------------------

#     t0 = time.perf_counter()

#     (
#         recovered_image,
#         extracted_secret
#     ) = extract_plain_domain(
#         decrypted_marked,
#         overheads_plain,
#         n
#     )

#     extraction_time = (
#         time.perf_counter() - t0
#     )

#     # ========================================================
#     # TOTAL SYSTEM TIME
#     # ========================================================

#     total_system_time = (
#         time.perf_counter() - total_start
#     )

#     return {

#         "embed_time_s":
#             embed_time,

#         "encryption_time_s":
#             encryption_time,

#         "overhead_embedding_time_s":
#             overhead_embedding_time,

#         "decryption_time_s":
#             decryption_time,

#         "extraction_time_s":
#             extraction_time,

#         "total_system_time_s":
#             total_system_time,

#         "cover_reversible":
#             np.array_equal(
#                 image,
#                 recovered_image
#             ),

#         "secret_reversible":
#             extracted_secret[:payload_bits] ==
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

#         print(
#             f"\n========== SECOND METHOD n={n} =========="
#         )

#         for fname in images:

#             img = cv2.imread(
#                 fname,
#                 cv2.IMREAD_GRAYSCALE
#             )

#             if img is None:

#                 print(
#                     f"\nCould not load image: {fname}"
#                 )

#                 continue

#             cap, _ = (
#                 calculate_embedding_capacity(
#                     img,
#                     n
#                 )
#             )

#             payload = int(cap * 0.6)

#             results = (
#                 run_full_system_test_second(
#                     img,
#                     payload,
#                     n
#                 )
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
#                 f"Overhead Embed Time: "
#                 f"{results['overhead_embedding_time_s']:.6f}s"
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