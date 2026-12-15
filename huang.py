"""
Baseline pixel-partitioning RDH (Cheng-Ta Huang et al. 2024) - SIVP 2024.

Reference:
    C.-T. Huang, C.-Y. Weng, G.-T. Zheng, H.-Y. Weng,
    "Reversible data hiding based on pixel segmentation and prediction
     for improving hiding capacity",
    Signal, Image and Video Processing, 18, 5043-5059, 2024.

Algorithm in one paragraph
--------------------------
Each 8-bit cover pixel is SPLIT into pMSB (top 8-n bits) and pLSB (bottom
n bits).  A chessboard pattern partitions the image into 'black' pixels
((i+j) even) and 'white' pixels ((i+j) odd).  Each pixel is predicted from
the 4 neighbours of the opposite colour (averaged; 2 or 3 neighbours at
edges and corners).  TWO-LAYER EMBEDDING (TLE) is then run on each part:
First-Layer Embedding (FLE) on the pMSB error histogram and Second-Layer
Embedding (SLE) on the pLSB error histogram.  Black part is processed
first using the original neighbours; the marked black pixels then become
the prediction context for the white part.

Embedding rules (paper Eqns. 10-13):
  Black-FLE (peak e_MSB = 0): if e=0 -> pMSB - s ; if e<0 -> pMSB - 1
  Black-SLE (peak e_LSB = 0): if e=0 -> pLSB + s ; if e>0 -> pLSB + 1
  White-FLE (peak e_MSB = 1): if e=1 -> pMSB + s ; if e>1 -> pMSB + 1
  White-SLE (peak e_LSB = 0): if e=0 -> pLSB - s ; if e<0 -> pLSB - 1

Note on the n parameter
-----------------------
Here `n` is the LSB BIT COUNT (paper's parameter), NOT bits-per-peak as in
the other baselines.  Paper validates n in {2, 3, 4} with n = 3 as the
default balance point, so this script uses the same three settings.
The TLE itself always embeds one bit per peak occurrence; capacity scales
with n because larger n yields sharper LSB / wider MSB error histograms.

Numerical-safety conventions match the proposed script:
    - shifts run in int32, clipped to [0, 2^(8-n)-1] (HSB) or [0, 2^n-1] (LSB)
    - any pixel whose embedded / shifted value would leave the legal range
      for its sub-image is left intact (paper handles this with a location
      map; this baseline drops that bit to keep the implementation compact)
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


# ----- Pixel partitioning (Section 3.1) -------------------------------------
def split_pixel(image, n):
    """p -> (pMSB, pLSB) with pMSB the top 8-n bits and pLSB the bottom n bits."""
    pMSB = (image.astype(np.int32) >> n)
    pLSB = (image.astype(np.int32) & ((1 << n) - 1))
    return pMSB, pLSB


def merge_pixel(pMSB, pLSB, n):
    """Inverse of split_pixel."""
    return np.clip(pMSB.astype(np.int32) * (1 << n) + pLSB.astype(np.int32),
                   0, 255).astype(np.uint8)


# ----- Chessboard predictor (Section 3.2, Eqns. 6-8) ------------------------
def chessboard_predict(image_part):
    """Average of the 4 four-connected neighbours, with boundary correction:
    NaN-padding around the array means edge/corner pixels are predicted from
    just the 2 or 3 actual neighbours present (per paper's Case I/II)."""
    img = image_part.astype(np.float64)
    H, W = img.shape
    padded = np.full((H + 2, W + 2), np.nan)
    padded[1:-1, 1:-1] = img

    up    = padded[:-2, 1:-1]
    down  = padded[2:,  1:-1]
    left  = padded[1:-1, :-2]
    right = padded[1:-1,  2:]

    stack = np.stack([up, down, left, right], axis=0)
    pred = np.nanmean(stack, axis=0)
    return np.floor(pred).astype(np.int32)


# ----- One TLE layer --------------------------------------------------------
def _embed_layer(part, part_max, region_mask, bits,
                 peak_err, shift_direction, embed_sign):
    """Apply one of the four embedding layers.

    Parameters
    ----------
    part            : current pMSB or pLSB image (int32)
    part_max        : maximum legal value for `part` (e.g. 2^n - 1)
    region_mask     : boolean mask (black or white) of pixels to operate on
    bits            : remaining secret bits as an int32 array of 0/1
    peak_err        : the prediction-error value that carries one bit
                      (0 for black-FLE/SLE and white-SLE; 1 for white-FLE)
    shift_direction : -1 means "shift errors < peak_err by -1 in pixel space"
                      +1 means "shift errors > peak_err by +1"
    embed_sign      : -1 means "embedded pixel becomes part - s"
                      +1 means "embedded pixel becomes part + s"

    Returns
    -------
    new_part      : modified part image (int32)
    bits_used     : number of secret bits successfully embedded
    """
    pred = chessboard_predict(part)
    err  = part - pred                          # int32

    new_part = part.copy()

    # ---- Shift step: move non-peak errors away from peak by 1 pixel -------
    if shift_direction == -1:
        shift_mask = (err < peak_err) & region_mask
        candidate = part[shift_mask] - 1
        ok = (candidate >= 0) & (candidate <= part_max)
        idx_r, idx_c = np.where(shift_mask)
        new_part[idx_r[ok], idx_c[ok]] = candidate[ok]
    else:                                       # shift_direction == +1
        shift_mask = (err > peak_err) & region_mask
        candidate = part[shift_mask] + 1
        ok = (candidate >= 0) & (candidate <= part_max)
        idx_r, idx_c = np.where(shift_mask)
        new_part[idx_r[ok], idx_c[ok]] = candidate[ok]

    # ---- Embed step: one bit per pixel at err == peak_err -----------------
    embed_mask = (err == peak_err) & region_mask
    embed_idx_r, embed_idx_c = np.where(embed_mask)
    n_slots = len(embed_idx_r)
    if n_slots == 0 or len(bits) == 0:
        return new_part, 0

    budget = min(n_slots, len(bits))
    s = bits[:budget].astype(np.int32)
    deltas = embed_sign * s
    new_vals = part[embed_idx_r[:budget], embed_idx_c[:budget]] + deltas
    ok = (new_vals >= 0) & (new_vals <= part_max)
    new_part[embed_idx_r[:budget][ok], embed_idx_c[:budget][ok]] = new_vals[ok]
    return new_part, int(np.sum(ok))


# ----- Capacity estimate ----------------------------------------------------
def embedding_capacity(image, n):
    """Rough upper bound: count of pixels at the four layer peaks.
    The actual embed_data run may consume a slightly different number,
    because the white-part predictor changes after the black part is
    embedded; this estimate uses the ORIGINAL pMSB/pLSB throughout."""
    pMSB, pLSB = split_pixel(image, n)
    pred_msb = chessboard_predict(pMSB)
    pred_lsb = chessboard_predict(pLSB)
    e_msb = pMSB - pred_msb
    e_lsb = pLSB - pred_lsb

    rr, cc = np.indices(image.shape)
    black = (rr + cc) % 2 == 0
    white = ~black

    cap_bfle = int(np.sum((e_msb == 0) & black))    # Black-FLE  (peak 0)
    cap_bsle = int(np.sum((e_lsb == 0) & black))    # Black-SLE  (peak 0)
    cap_wfle = int(np.sum((e_msb == 1) & white))    # White-FLE  (peak 1)
    cap_wsle = int(np.sum((e_lsb == 0) & white))    # White-SLE  (peak 0)
    return cap_bfle + cap_bsle + cap_wfle + cap_wsle


# ----- Full embedding driver ------------------------------------------------
def embed_data(image, secret_bits, n):
    """Run all four TLE layers in order: Black-FLE, Black-SLE, White-FLE,
    White-SLE.  Black part finishes completely before white starts, so the
    white predictor uses already-marked black pixels (per the paper)."""
    pMSB, pLSB = split_pixel(image, n)
    pMSB_max = (1 << (8 - n)) - 1
    pLSB_max = (1 << n) - 1

    rr, cc = np.indices(image.shape)
    black_mask = (rr + cc) % 2 == 0
    white_mask = ~black_mask

    bits = np.asarray([int(b) for b in secret_bits], dtype=np.int32)
    total = 0

    # ----- Black part -----
    pMSB, b = _embed_layer(pMSB, pMSB_max, black_mask, bits[total:],
                           peak_err=0, shift_direction=-1, embed_sign=-1)
    total += b
    pLSB, b = _embed_layer(pLSB, pLSB_max, black_mask, bits[total:],
                           peak_err=0, shift_direction=+1, embed_sign=+1)
    total += b

    # ----- White part (predictor now sees marked black neighbours) -----
    pMSB, b = _embed_layer(pMSB, pMSB_max, white_mask, bits[total:],
                           peak_err=1, shift_direction=+1, embed_sign=+1)
    total += b
    pLSB, b = _embed_layer(pLSB, pLSB_max, white_mask, bits[total:],
                           peak_err=0, shift_direction=-1, embed_sign=-1)
    total += b

    marked = merge_pixel(pMSB, pLSB, n)
    return marked, total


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
    # ns = [2, 3, 4]      # paper's recommended n values (LSB bit count)
    ns = [1, 2, 3]      # paper's recommended n values (LSB bit count)

    for n in ns:
        print(f"\n===== Results for n = {n} LSB bits (Huang 2024 baseline) =====")
        for fname in images:
            img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  {fname}: file not found, skipping.")
                continue

            ec_est = embedding_capacity(img, n)
            if ec_est == 0:
                print(f"  {fname:14s} | no embeddable peaks (skipping)")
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






















# import numpy as np
# from PIL import Image
# import math
# from skimage.metrics import structural_similarity as ssim
# import os

# def load_image(path):
#     """Load a grayscale image as a NumPy array."""
#     img = Image.open(path).convert('L')
#     return np.array(img, dtype=np.uint8)

# def psnr(original, stego):
#     """Compute PSNR between two images."""
#     mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
#     if mse == 0:
#         return float('inf')
#     return 10 * math.log10((255 ** 2) / mse)

# def ncc(original, stego):
#     """Compute normalized cross-correlation between two images."""
#     orig = original.astype(np.float64)
#     stg  = stego.astype(np.float64)
#     o_mean = orig.mean()
#     s_mean = stg.mean()
#     num = np.sum((orig - o_mean) * (stg - s_mean))
#     den = math.sqrt(np.sum((orig - o_mean) ** 2) * np.sum((stg - s_mean) ** 2))
#     return num / den if den != 0 else 0

# def prosp(original, stego):
#     """Proportion of shifted pixels (POSP)."""
#     diff = (original != stego)
#     return np.sum(diff) / diff.size

# def predictor(img, i, j):
#     """Predict a pixel value as the integer average of its 4-connected neighbors."""
#     h, w = img.shape
#     neighbors = []
#     for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
#         ni, nj = i + di, j + dj
#         if 0 <= ni < h and 0 <= nj < w:
#             neighbors.append(int(img[ni, nj]))
#     return sum(neighbors) // len(neighbors) if neighbors else 0

# def embed(cover, n=3):
#     """
#     Two-layer (FLE + SLE) predictor-based embedding.
#     Returns the stego image and total embedding capacity in bits.
#     """
#     h, w = cover.shape
#     # Split into MSB and LSB bit-planes
#     msb = cover >> n
#     lsb = cover & ((1 << n) - 1)

#     # Checkerboard partition
#     black_mask = ((np.indices((h, w)).sum(axis=0) & 1) == 0)
#     white_mask = ~black_mask

#     stego_msb = msb.copy()
#     stego_lsb = lsb.copy()
#     ec = 0  # embedding-capacity counter

#     # ── First layer on MSB ────────────────────────────────────────────────
#     for mask in (black_mask, white_mask):
#         e_msb = np.zeros_like(msb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(msb, i, j)
#                     e_msb[i, j] = msb[i, j] - pred

#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_msb[i, j] == 0:           # embed “0”
#                         ec += 1
#                     elif e_msb[i, j] < 0:          # shift left
#                         stego_msb[i, j] = msb[i, j] - 1
#                     # e_msb > 0: unchanged (shift right could be done similarly)

#     # Combine MSB back with original LSB so predictors in layer 2
#     # see the right context.
#     combined = (stego_msb << n) | lsb

#     # ── Second layer on LSB ──────────────────────────────────────────────
#     for mask in (black_mask, white_mask):
#         e_lsb = np.zeros_like(lsb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(lsb, i, j)
#                     e_lsb[i, j] = lsb[i, j] - pred

#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_lsb[i, j] == 0:           # embed “0”
#                         ec += 1
#                     elif e_lsb[i, j] > 0:          # shift right
#                         stego_lsb[i, j] = lsb[i, j] + 1
#                     # e_lsb < 0: unchanged (shift left could be done too)

#     # Assemble final stego image
#     stego = ((stego_msb << n) | stego_lsb).astype(np.uint8)
#     return stego, ec

# if __name__ == "__main__":
#     # Updated list of cover images (ensure .png files exist in the working dir)
#     image_names = [
#         "car.png",
#         "clocktower.png",
#         "dusk.png",
#         "forest.png",
#         "moon.png",
#         "train.png",
#     ]

#     # Output directory for stego images
#     out_dir = "stego_outputs"
#     os.makedirs(out_dir, exist_ok=True)

#     # Process each image, embed, and print metrics
#     for name in image_names:
#         cover = load_image(name)
#         stego, ec = embed(cover, n=3)

#         p     = psnr(cover, stego)
#         s     = ssim(cover, stego)
#         nc    = ncc(cover, stego)
#         posp  = prosp(cover, stego)

#         print(f"Image: {name}")
#         print(f"  Embedding capacity (bits): {ec}")
#         print(f"  PSNR (dB):                {p:.2f}")
#         print(f"  SSIM:                     {s:.4f}")
#         print(f"  NCC:                      {nc:.4f}")
#         print(f"  POSP:                     {posp:.4f}")
#         print("-" * 40)

#         # Save stego image
#         Image.fromarray(stego).save(os.path.join(out_dir, f"stego_{name}"))

#     print("All done. Stego images saved in:", out_dir)


































# import numpy as np
# from PIL import Image
# import math

# def load_image(path):
#     """Load a grayscale image as a NumPy array."""
#     img = Image.open(path).convert('L')
#     return np.array(img, dtype=np.uint8)

# def psnr(original, stego):
#     """Compute PSNR between two images."""
#     mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
#     if mse == 0:
#         return float('inf')
#     return 10 * math.log10((255 ** 2) / mse)

# def predictor(img, i, j):
#     """Predict a pixel value as the integer average of its 4-connected neighbors."""
#     h, w = img.shape
#     neighbors = []
#     for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
#         ni, nj = i + di, j + dj
#         if 0 <= ni < h and 0 <= nj < w:
#             neighbors.append(int(img[ni, nj]))
#     return sum(neighbors) // len(neighbors) if neighbors else 0

# def embed(cover, n=3):
#     """
#     Embedding procedure implementing the FLE and SLE layers.
#     Returns the stego image and embedding capacity (in bits).
#     """
#     h, w = cover.shape
#     # Partition into MSB and LSB
#     msb = cover >> n
#     lsb = cover & ((1 << n) - 1)

#     # Checkerboard masks
#     black_mask = ((np.indices((h, w)).sum(axis=0) % 2) == 0)
#     white_mask = ~black_mask

#     stego_msb = msb.copy()
#     stego_lsb = lsb.copy()

#     ec = 0  # embedding capacity counter

#     # First‐layer embedding on MSB (black then white)
#     for mask in [black_mask, white_mask]:
#         # Calculate prediction errors
#         e_msb = np.zeros_like(msb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(msb, i, j)
#                     e_msb[i, j] = msb[i, j] - pred

#         # Embed into MSB
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_msb[i, j] == 0:
#                         # Embed a '0' bit (we use zeros for demonstration)
#                         stego_msb[i, j] = msb[i, j]
#                         ec += 1
#                     elif e_msb[i, j] < 0:
#                         stego_msb[i, j] = msb[i, j] - 1
#                     else:
#                         stego_msb[i, j] = msb[i, j]

#     # Combine MSB and original LSB for second‐layer context
#     combined = (stego_msb << n) | lsb

#     # Second‐layer embedding on LSB (black then white)
#     for mask in [black_mask, white_mask]:
#         e_lsb = np.zeros_like(lsb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(lsb, i, j)
#                     e_lsb[i, j] = lsb[i, j] - pred

#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_lsb[i, j] == 0:
#                         # Embed a '0' bit
#                         stego_lsb[i, j] = lsb[i, j]
#                         ec += 1
#                     elif e_lsb[i, j] > 0:
#                         stego_lsb[i, j] = lsb[i, j] + 1
#                     else:
#                         stego_lsb[i, j] = lsb[i, j]

#     # Form final stego image
#     stego = ((stego_msb << n) | stego_lsb).astype(np.uint8)
#     return stego, ec

# # Load cover image
# cover = load_image('sand.png')

# # Perform embedding
# stego, ec = embed(cover, n=3)

# # Compute PSNR
# score = psnr(cover, stego)

# # Display results
# print(f'Embedding capacity: {ec} bits')
# print(f'PSNR: {score:.2f} dB')

# # Save stego image
# Image.fromarray(stego).save('stego_medical.png')






































# import numpy as np
# from PIL import Image
# import math
# from skimage.metrics import structural_similarity as ssim
# import os

# def load_image(path):
#     """Load a grayscale image as a NumPy array."""
#     img = Image.open(path).convert('L')
#     return np.array(img, dtype=np.uint8)

# def psnr(original, stego):
#     """Compute PSNR between two images."""
#     mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
#     if mse == 0:
#         return float('inf')
#     return 10 * math.log10((255 ** 2) / mse)

# def ncc(original, stego):
#     """Compute normalized cross-correlation between two images."""
#     orig = original.astype(np.float64)
#     stg  = stego.astype(np.float64)
#     o_mean = orig.mean()
#     s_mean = stg.mean()
#     num = np.sum((orig - o_mean) * (stg - s_mean))
#     den = math.sqrt(np.sum((orig - o_mean) ** 2) * np.sum((stg - s_mean) ** 2))
#     return num / den if den != 0 else 0

# def prosp(original, stego):
#     """Proportion of shifted pixels (POSP)."""
#     diff = (original != stego)
#     return np.sum(diff) / diff.size

# def predictor(img, i, j):
#     """Predict a pixel value as the integer average of its 4-connected neighbors."""
#     h, w = img.shape
#     neighbors = []
#     for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
#         ni, nj = i+di, j+dj
#         if 0 <= ni < h and 0 <= nj < w:
#             neighbors.append(int(img[ni, nj]))
#     return sum(neighbors) // len(neighbors) if neighbors else 0

# def embed(cover, n=3):
#     """
#     Embedding procedure implementing the FLE and SLE layers.
#     Returns the stego image and embedding capacity (in bits).
#     """
#     h, w = cover.shape
#     # Partition into MSB and LSB
#     msb = cover >> n
#     lsb = cover & ((1 << n) - 1)

#     # Checkerboard masks
#     black_mask = ((np.indices((h, w)).sum(axis=0) % 2) == 0)
#     white_mask = ~black_mask

#     stego_msb = msb.copy()
#     stego_lsb = lsb.copy()

#     ec = 0  # embedding capacity counter

#     # First‐layer embedding on MSB (black then white)
#     for mask in (black_mask, white_mask):
#         # Compute prediction errors for MSB
#         e_msb = np.zeros_like(msb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(msb, i, j)
#                     e_msb[i, j] = msb[i, j] - pred

#         # Embed bits into MSB
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_msb[i, j] == 0:
#                         # embed a '0' bit
#                         stego_msb[i, j] = msb[i, j]
#                         ec += 1
#                     elif e_msb[i, j] < 0:
#                         stego_msb[i, j] = msb[i, j] - 1
#                     else:
#                         stego_msb[i, j] = msb[i, j]

#     # Combine MSB with original LSB for context
#     combined = (stego_msb << n) | lsb

#     # Second‐layer embedding on LSB (black then white)
#     for mask in (black_mask, white_mask):
#         e_lsb = np.zeros_like(lsb, int)
#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     pred = predictor(lsb, i, j)
#                     e_lsb[i, j] = lsb[i, j] - pred

#         for i in range(h):
#             for j in range(w):
#                 if mask[i, j]:
#                     if e_lsb[i, j] == 0:
#                         # embed a '0' bit
#                         stego_lsb[i, j] = lsb[i, j]
#                         ec += 1
#                     elif e_lsb[i, j] > 0:
#                         stego_lsb[i, j] = lsb[i, j] + 1
#                     else:
#                         stego_lsb[i, j] = lsb[i, j]

#     # Build final stego image
#     stego = ((stego_msb << n) | stego_lsb).astype(np.uint8)
#     return stego, ec

# if __name__ == "__main__":
#     # List of cover image filenames
#     image_names = ["car.png", "clocktower.png", "flower.png", "sand.png", "swan.png", "train.png"]

#     # Ensure output directory
#     out_dir = "stego_outputs"
#     os.makedirs(out_dir, exist_ok=True)

#     # Process each image
#     for name in image_names:
#         cover = load_image(name)
#         stego, ec = embed(cover, n=3)

#         # Metrics
#         p = psnr(cover, stego)
#         s = ssim(cover, stego)
#         nc = ncc(cover, stego)
#         posp = prosp(cover, stego)

#         # Print results
#         print(f"Image: {name}")
#         print(f"  Embedding capacity (bits): {ec}")
#         print(f"  PSNR (dB):                {p:.2f}")
#         print(f"  SSIM:                     {s:.4f}")
#         print(f"  NCC:                      {nc:.4f}")
#         print(f"  POSP:                     {posp:.4f}")
#         print("-" * 40)

#         # Save stego image
#         out_path = os.path.join(out_dir, f"stego_{name}")
#         Image.fromarray(stego).save(out_path)
#     print("All done. Stego images saved in:", out_dir)
