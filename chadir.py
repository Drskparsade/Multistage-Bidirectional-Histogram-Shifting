"""
Baseline MED + multi-position-PEH RDH (Islamy et al. 2023) - Cybersecurity 6:12, 2023.

Reference:
    C. C. Islamy, T. Ahmad, R. M. Ijtihadie,
    "Reversible data hiding based on histogram and prediction error for
     sharing secret data",
    Cybersecurity, 6:12, 2023.

Algorithm in one paragraph
--------------------------
Each pixel is predicted with the MEDIAN EDGE DETECTOR (MED, see Eqn. 8 of
the paper) using its top, left, and top-left neighbours.  The prediction
error E = I - pred is histogrammed and the peak value P is identified.
Each n-bit secret chunk selects ONE of 2^n target offsets around the
peak (paper uses n = 4, i.e. 16 offsets at P +/- 1, +/- 3, ..., +/- 15);
the first PE found at that target value is shifted by +1 (positive
offset) or -1 (negative offset) to encode the chunk.  This baseline omits
the paper's CRT-based Secret Image Sharing layer, which doesn't affect
single-image distortion metrics.

Mapping n -> number of target offsets
-------------------------------------
The paper's default is n = 4 (16 positions); for parity with the other
baselines' n = 1, 2, 3 columns we use:
   n=1: 2 target offsets   { -1, +1 }
   n=2: 4 target offsets   { -3, -1, +1, +3 }
   n=3: 8 target offsets   { -7, -5, -3, -1, +1, +3, +5, +7 }
Each chunk consumes one PE at its target offset and encodes n bits.

Numerical-safety conventions match the proposed script:
    - pixel updates run in int32, with a final np.clip(0, 255)
    - chunks whose target offset has no remaining PE are skipped
"""

import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ----- Metrics --------------------------------------------------------------
def ncc(a, b):
    a_mean = a.mean(); b_mean = b.mean()
    num = np.sum((a - a_mean) * (b - b_mean))
    den = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2))
    return float(num / den) if den != 0 else 0.0


def posp(original, marked):
    return float(np.sum(original != marked) / original.size)


# ----- MED predictor (paper Eq. 8) -----------------------------------------
def med_predict(image):
    """For each pixel I[i, j] with i,j >= 1 predict from
        a = I[i-1, j], b = I[i, j-1], c = I[i-1, j-1]
    via the Median Edge Detector rule:
        if c >= max(a, b): predict = min(a, b)
        elif c <= min(a, b): predict = max(a, b)
        else: predict = a + b - c
    The first row and column are left unpredicted (predictor = pixel).
    """
    img = image.astype(np.int32)
    pred = img.copy()
    a = img[:-1,  1:]                              # I[i-1, j]
    b = img[1:,  :-1]                              # I[i,   j-1]
    c = img[:-1, :-1]                              # I[i-1, j-1]
    max_ab = np.maximum(a, b)
    min_ab = np.minimum(a, b)
    inner = np.where(c >= max_ab, min_ab,
            np.where(c <= min_ab, max_ab, a + b - c))
    pred[1:, 1:] = inner
    return pred


# ----- Offsets for n bits/chunk --------------------------------------------
def get_offsets(n):
    """Return list of 2^n offsets around the peak: outward odd integers
    alternating sign (+1, -1, +3, -3, ...). Order matters: the chunk
    value k in [0, 2^n) maps to offsets[k]."""
    n_pos = 1 << n
    out = []
    k = 1
    while len(out) < n_pos:
        out.append(+k)
        out.append(-k)
        k += 2
    return out[:n_pos]


# ----- Capacity estimate ---------------------------------------------------
def embedding_capacity(image, n):
    """Upper bound: total count of PEs at the 2^n target offsets times n.
    Realised capacity for uniform-random bits is typically lower because
    chunks can exhaust individual offsets at different rates."""
    pred = med_predict(image)
    err = image.astype(np.int32) - pred
    P = _find_peak(err)
    offsets = get_offsets(n)
    counts = [int(np.sum(err == P + off)) for off in offsets]
    return sum(counts) * n


def _find_peak(err):
    """Argmax of the prediction-error histogram, shifted back into the
    signed PE range."""
    flat = err.flatten() + 255                    # values in [0, 510]
    hist = np.bincount(flat, minlength=511)
    return int(np.argmax(hist)) - 255


# ----- Embedding -----------------------------------------------------------
def embed_data(image, secret_bits, n):
    """Sequentially embed n-bit chunks of secret_bits.  Each chunk picks
    one of 2^n offsets around the PE peak P and consumes the next PE
    found at value P + offset (raster scan), shifting that pixel by +/- 1."""
    pred = med_predict(image)
    err = image.astype(np.int32) - pred
    P = _find_peak(err)
    offsets = get_offsets(n)

    # Per-offset queue of (row, col) positions, in raster order.
    queues = {}
    pointers = {}
    for off in offsets:
        positions = np.argwhere(err == P + off)
        queues[off] = positions                   # shape (k, 2) array
        pointers[off] = 0

    bits = np.asarray([int(b) for b in secret_bits], dtype=np.int32)
    n_chunks_possible = len(bits) // n
    marked = image.astype(np.int32).copy()
    bits_embedded = 0

    for ci in range(n_chunks_possible):
        chunk_bits = bits[ci * n:(ci + 1) * n]
        chunk_val = 0
        for b in chunk_bits:
            chunk_val = (chunk_val << 1) | int(b)
        off = offsets[chunk_val]

        ptr = pointers[off]
        if ptr >= len(queues[off]):
            continue                              # this target exhausted; drop chunk

        r, c = queues[off][ptr]
        pointers[off] = ptr + 1

        delta = +1 if off > 0 else -1
        new_pix = marked[r, c] + delta
        if 0 <= new_pix <= 255:
            marked[r, c] = new_pix
            bits_embedded += n

    marked = np.clip(marked, 0, 255).astype(np.uint8)
    return marked, bits_embedded


# ----- Main: same table form as the proposed script -------------------------
if __name__ == "__main__":
    images = [
        "car.png",
        "clocktower.png",
        "dusk.png",
        "forest.png",
        "moon.png",
        "train.png",
    ]
    ns = [1, 2, 3]

    for n in ns:
        n_pos = 1 << n
        print(f"\n===== Results for n = {n} bits/chunk ({n_pos} target offsets, "
              f"Islamy 2023 baseline) =====")
        for fname in images:
            img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  {fname}: file not found, skipping.")
                continue

            ec_est = embedding_capacity(img, n)
            if ec_est == 0:
                print(f"  {fname:14s} | no PEs at target offsets (skipping)")
                continue

            bits = np.random.randint(0, 2, ec_est)
            secret = "".join(map(str, bits))

            stego, ec_real = embed_data(img, secret, n)

            psnr_val = peak_signal_noise_ratio(img, stego)
            ssim_val = structural_similarity(img, stego)
            ncc_val  = ncc(img.astype(float), stego.astype(float))
            posp_val = posp(img, stego)

            print(
                f"  {fname:14s} | EC={ec_real:6d} bits | "
                f"PSNR={psnr_val:6.2f}dB | SSIM={ssim_val: .4f} | "
                f"NCC={ncc_val: .4f} | POSP={posp_val: .4f}"
            )




























# """
# Baseline block-prediction RDH (C.-T. Wang et al. 2012) - ICIEA 2012.

# Reference:
#     C.-T. Wang, C.-L. Wang, L.-C. Li, S.-Y. Guo,
#     "The Image High Capacity and Reversible Data Hiding Technique Based
#      on Pixel Frequency of Block",
#     2012 7th IEEE Conference on Industrial Electronics and Applications,
#     pp. 1048-1053.

# Algorithm in one paragraph
# --------------------------
# The image is partitioned into 3 x 3 non-overlapping blocks.  For each
# block B_k the *mode value* m_k (the most frequent pixel inside the block)
# is taken as the predictor for every pixel of that block.  The prediction
# difference image d = m_k - b_i is computed; because neighbouring pixels
# inside a block are correlated, d concentrates sharply around 0 with a
# secondary lobe near -1.  Two histogram peaks are then exploited: a
# positive peak PH (mode in d >= 0) and a negative peak NH (mode in
# d <= -1).  Bits are embedded by shifting differences in (PH, ...) right
# and (NH, ...) left, then writing one n-bit chunk per peak occurrence.

# Differences vs. the proposed two-peak method
# --------------------------------------------
#     Wang 2012                              Proposed (this submission)
#     ---------------------------------      --------------------------
#     Predictor is per-3x3-block mode        Bidirectional shift in pixel
#        (sent as side-info / key)             space, no per-block side info
#     Two peaks on DIFFERENCE histogram      Two peaks on PIXEL histogram
#     1 bit per peak in original paper       n bits per peak (same here)
#     No overflow handling in original       Pixel-level overflow tracked

# Numerical-safety conventions match the proposed script:
#     - shifts run in int32 with a final np.clip(0, 255)
#     - peak selection ignores diff values whose corresponding pixel
#       shift would overflow 8-bit range
# """

# import numpy as np
# import cv2
# from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# # ----- Metrics --------------------------------------------------------------
# def ncc(a, b):
#     a_mean = a.mean(); b_mean = b.mean()
#     num = np.sum((a - a_mean) * (b - b_mean))
#     den = np.sqrt(np.sum((a - a_mean) ** 2) * np.sum((b - b_mean) ** 2))
#     return float(num / den) if den != 0 else 0.0


# def posp(original, marked):
#     return float(np.sum(original != marked) / original.size)


# # ----- Block mode predictor -------------------------------------------------
# def block_mode_predictor(image, B=3):
#     """Return an (nrows, ncols) table whose (r, c) entry is the mode of
#     block image[r*B:(r+1)*B, c*B:(c+1)*B].  Image is truncated to a whole
#     number of B x B blocks (the paper assumes this is exact for 512x512
#     with B = 3; truncation matches the paper's behaviour)."""
#     H, W = image.shape
#     nrows, ncols = H // B, W // B
#     table = np.zeros((nrows, ncols), dtype=np.uint8)
#     for r in range(nrows):
#         for c in range(ncols):
#             blk = image[r * B:(r + 1) * B, c * B:(c + 1) * B]
#             vals, counts = np.unique(blk, return_counts=True)
#             table[r, c] = vals[np.argmax(counts)]   # mode (first occurrence on ties)
#     return table


# def expand_mode_table(mode_table, H, W, B=3):
#     """Tile mode_table into an H x W array via Kronecker product, padding
#     the remainder rows/columns (when H or W isn't a multiple of B) by
#     edge replication.  This matches how the paper handles 512x512 with
#     3x3 blocks - the trailing 2 pixels along each axis are predicted from
#     the nearest block's mode."""
#     full = np.kron(mode_table.astype(np.int16), np.ones((B, B), dtype=np.int16))
#     eH, eW = full.shape
#     if eH < H or eW < W:
#         full = np.pad(full, ((0, max(0, H - eH)), (0, max(0, W - eW))), mode="edge")
#     return full[:H, :W]


# def compute_diff(image, mode_full):
#     """Prediction difference d_i = m_k - b_i, range [-255, 255]."""
#     return mode_full.astype(np.int16) - image.astype(np.int16)


# # ----- Difference histogram & peak helpers ----------------------------------
# def diff_histogram(diff):
#     """511-bin histogram of difference values; index = diff + 255."""
#     h = np.zeros(511, dtype=np.int64)
#     vals, counts = np.unique(diff, return_counts=True)
#     h[vals + 255] = counts
#     return h


# def find_peak_positive(hist, n):
#     """Argmax of histogram restricted to diff values [0, 255-shift] so that
#     pixel = mode - diff still admits an n-bit embedding inside [0, 255]."""
#     shift = 2 ** n - 1
#     sub = hist[255: 511 - shift]            # diff values 0 .. 255-shift
#     return int(np.argmax(sub))               # PH = 0..255-shift


# def find_peak_negative(hist, n):
#     """Argmax restricted to diff values [-(255-shift), -1].  On ties we
#     prefer the value closest to 0 (tightest shift region)."""
#     shift = 2 ** n - 1
#     best_val, best_count = -1, -1
#     for v in range(-1, -(255 - shift) - 1, -1):
#         if hist[255 + v] > best_count:
#             best_count = int(hist[255 + v])
#             best_val = v
#     return best_val


# # ----- Overflow tracking ----------------------------------------------------
# def find_overflow(image, diff, PH, NH, shift):
#     """Pixels whose value would leave [0, 255] after embedding.

#     Positive peak / shift moves pixel DOWN by up to `shift` (pixel - delta).
#     Negative peak / shift moves pixel UP by up to `shift` (pixel + delta).
#     Anything that can't survive the worst-case delta is flagged here and
#     excluded from the shift / embed steps.
#     """
#     pos_affected = (diff >= PH)              # peak + positive shift band
#     neg_affected = (diff <= NH)              # peak + negative shift band
#     overflow_pos = pos_affected & (image < shift)
#     overflow_neg = neg_affected & (image > 255 - shift)
#     return overflow_pos | overflow_neg


# # ----- Capacity -------------------------------------------------------------
# def embedding_capacity(image, n, B=3):
#     """Wang 2012 capacity: (#PH pixels + #NH pixels) * n, excluding pixels
#     that would overflow 8-bit range on the embedding step."""
#     H, W = image.shape
#     mt   = block_mode_predictor(image, B)
#     mf   = expand_mode_table(mt, H, W, B)
#     diff = compute_diff(image, mf)
#     hist = diff_histogram(diff)
#     PH   = find_peak_positive(hist, n)
#     NH   = find_peak_negative(hist, n)
#     shift = 2 ** n - 1
#     of   = find_overflow(image, diff, PH, NH, shift)
#     pos_count = int(np.sum((diff == PH) & (~of)))
#     neg_count = int(np.sum((diff == NH) & (~of)))
#     return (pos_count + neg_count) * n


# # ----- Embedding ------------------------------------------------------------
# def embed_data(image, secret_data, n, B=3):
#     shift = 2 ** n - 1
#     H, W  = image.shape

#     mt   = block_mode_predictor(image, B)
#     mf   = expand_mode_table(mt, H, W, B)
#     diff = compute_diff(image, mf)
#     hist = diff_histogram(diff)

#     PH   = find_peak_positive(hist, n)
#     NH   = find_peak_negative(hist, n)

#     of   = find_overflow(image, diff, PH, NH, shift)

#     # Apply shifts: int32 throughout, clip at the end.
#     img = image.copy().astype(np.int32)
#     pos_shift_mask = (diff > PH) & (~of)
#     neg_shift_mask = (diff < NH) & (~of)
#     img[pos_shift_mask] -= shift              # diff += shift  ↔  pixel -= shift
#     img[neg_shift_mask] += shift              # diff -= shift  ↔  pixel += shift

#     # Split secret into per-peak n-bit chunks.
#     bits = np.asarray(list(map(int, secret_data)), dtype=int)
#     n_chunks_total = len(bits) // n
#     half = n_chunks_total // 2

#     def to_chunks(arr):
#         out = []
#         for i in range(0, len(arr) - n + 1, n):
#             out.append(int("".join(map(str, arr[i:i + n])), 2))
#         return out

#     pos_chunks = to_chunks(bits[: half * n])
#     neg_chunks = to_chunks(bits[half * n: 2 * half * n])

#     # Raster-order peak positions (excluding overflow).
#     pos_idx = np.argwhere((diff == PH) & (~of))
#     neg_idx = np.argwhere((diff == NH) & (~of))

#     for k, (r, c) in enumerate(pos_idx):
#         if k >= len(pos_chunks):
#             break
#         img[r, c] -= int(pos_chunks[k])       # diff += K ↔ pixel -= K
#     for k, (r, c) in enumerate(neg_idx):
#         if k >= len(neg_chunks):
#             break
#         img[r, c] += int(neg_chunks[k])       # diff -= K ↔ pixel += K

#     marked = np.clip(img, 0, 255).astype(np.uint8)
#     info = dict(PH=PH, NH=NH, mode_table=mt,
#                 pos_embedded=min(len(pos_chunks), len(pos_idx)),
#                 neg_embedded=min(len(neg_chunks), len(neg_idx)),
#                 overflow=int(of.sum()))
#     return marked, info


# # ----- Main: same table form as the proposed script -------------------------
# if __name__ == "__main__":
#     images = [
#         "car.png",
#         "clocktower.png",
#         "dusk.png",
#         "forest.png",
#         "moon.png",
#         "train.png",
#     ]
#     ns = [1, 2, 3]

#     for n in ns:
#         print(f"\n===== Results for n = {n} bits/peak (Wang 2012 baseline) =====")
#         for fname in images:
#             img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
#             if img is None:
#                 print(f"  {fname}: file not found, skipping.")
#                 continue

#             ec = embedding_capacity(img, n)
#             if ec == 0:
#                 print(f"  {fname:14s} | no usable peak (skipping)")
#                 continue

#             bits = np.random.randint(0, 2, ec)
#             secret = "".join(map(str, bits))

#             stego, info = embed_data(img, secret, n)

#             psnr_val = peak_signal_noise_ratio(img, stego)
#             ssim_val = structural_similarity(img, stego)
#             ncc_val  = ncc(img.astype(float), stego.astype(float))
#             posp_val = posp(img, stego)

#             print(
#                 f"  {fname:14s} | EC={ec:6d} bits | "
#                 f"PSNR={psnr_val:6.2f}dB | SSIM={ssim_val: .4f} | "
#                 f"NCC={ncc_val: .4f} | POSP={posp_val: .4f}"
#             )
































# #!/usr/bin/env python3
# import numpy as np
# from PIL import Image
# from skimage.metrics import peak_signal_noise_ratio as compute_psnr

# # ---------------------------------------------------------------------
# # 1. MED predictor (unchanged)
# # ---------------------------------------------------------------------
# def med_predictor(I: np.ndarray) -> np.ndarray:
#     H, W = I.shape
#     I_hat = np.zeros_like(I, dtype=int)
#     padded = np.pad(I, ((1, 0), (1, 0)), mode='constant', constant_values=0)
#     for i in range(H):
#         for j in range(W):
#             a = padded[i + 1, j]          # left
#             b = padded[i,     j + 1]      # up
#             c = padded[i,     j]          # upleft
#             if c >= max(a, b):
#                 I_hat[i, j] = min(a, b)
#             elif c <= min(a, b):
#                 I_hat[i, j] = max(a, b)
#             else:
#                 I_hat[i, j] = a + b - c
#     return I_hat


# # ---------------------------------------------------------------------
# # 2. Embedding routine  (now tolerates ec = 0)
# # ---------------------------------------------------------------------
# def embed_with_capacity(cover_path: str, ec: int, t: int = 1):
#     """
#     Embed exactly `ec` bits into `cover_path`.  If ec == 0, the image is
#     returned unmodified and PSNR will be ∞.
#     """
#     img = Image.open(cover_path).convert('L')
#     I = np.array(img, dtype=int)          # original (int32)
#     if ec == 0:
#         return I.astype(np.uint8), I.astype(np.uint8), 0   # no changes

#     # — prediction errors —
#     I_hat = med_predictor(I)
#     E = I - I_hat

#     # — most-frequent prediction error (the peak) —
#     vals, cnts = np.unique(E, return_counts=True)
#     P = vals[np.argmax(cnts)]

#     # — pixel positions with error == P and four neighbours —
#     H, W = I.shape
#     positions = [
#         (i, j)
#         for i in range(1, H-1)
#         for j in range(1, W-1)
#         if E[i, j] == P
#     ]

#     # — neighbour coordinates (each can carry 2 bits) —
#     neighbour_coords = []
#     for i, j in positions:
#         neighbour_coords.extend([
#             (i-1, j),      # top
#             (i,   j-1),    # left
#             (i+1, j),      # bottom
#             (i,   j+1),    # right
#         ])

#     # — secret payload —
#     secret_bits = np.random.randint(0, 2, size=ec).tolist()
#     bit_iter = iter(secret_bits)
#     bits_embedded = 0

#     # — embed —
#     E_prime = E.copy()
#     for ni, nj in neighbour_coords:
#         if bits_embedded >= ec:
#             break
#         # first bit
#         try:
#             b0 = next(bit_iter)
#         except StopIteration:
#             break
#         bits_embedded += 1

#         # second bit (0-pad if none left)
#         if bits_embedded < ec:
#             b1 = next(bit_iter)
#             bits_embedded += 1
#         else:
#             b1 = 0

#         cleared = E[ni, nj] - (E[ni, nj] % (2*t))
#         E_prime[ni, nj] = cleared + (b0 + 2*b1)

#     I_prime = I_hat + E_prime
#     I_prime = np.clip(I_prime, 0, 255).astype(np.uint8)
#     return I.astype(np.uint8), I_prime, bits_embedded


# # ---------------------------------------------------------------------
# # 3. Main – five fractions + full capacity
# # ---------------------------------------------------------------------
# if __name__ == "__main__":
#     capacities = {
#         "car.png":        16225,
#         "clocktower.png": 24573,
#         "dusk.png":       26478,
#         "forest.png":     25678,
#         "moon.png":       42758,
#         "train.png":      20458,
#     }

#     # headers
#     print("IMAGE                CAPACITY (bits)   PSNR (dB)")
#     print("--------------------------------------------------")

#     for img_path, max_ec in capacities.items():
#         # five intermediate payload sizes (0%,20%,40%,60%,80%) + full
#         frac = [0.0, 0.2, 0.4, 0.6, 0.8]
#         test_ecs = [int(round(f*max_ec)) for f in frac] + [max_ec]

#         for ec in test_ecs:
#             I, I_prime, _ = embed_with_capacity(img_path, ec)
#             psnr_val = compute_psnr(I, I_prime, data_range=255)
#             print(f"{img_path:<20} {ec:>8}           {psnr_val:6.2f}")
#         print()  # blank line between images
