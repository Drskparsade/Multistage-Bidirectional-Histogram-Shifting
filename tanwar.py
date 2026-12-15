"""
Baseline hybrid PEE + HS RDH (L. Tanwar, J. Panda 2024) - MTAP 2024.

Reference:
    L. Tanwar, J. Panda,
    "Hybrid reversible watermarking algorithm using histogram shifting
     and pairwise prediction error expansion",
    Multimedia Tools and Applications, 83, 22075-22097, 2024.

Algorithm in one paragraph
--------------------------
The image is split in checkerboard fashion into two non-overlapping
regions ('+' pixels where (i+j) is even, '*' pixels where it is odd) so
each region's prediction context comes entirely from the other.  For
every candidate pixel a HYBRID PREDICTOR is run on its 4-neighbour
context c = [up, right, down, left]:
   - var(c) <= 10  : mean-of-four (rhombus)
   - 10 < var <= 20: modified checkerboard - average the pair (vertical
                      or horizontal) whose absolute difference is SMALLER
   - var > 20      : average of the two largest of sorted(c)
                      (paper's Eq. (7): cs(3) + cs(4) / 2)
Prediction errors are sorted by their context variance, then errors in
the central window [tn, tp] are PEE-embedded by e' = 2*e + b while
errors outside are HS-shifted (e + tp + 1 for e > tp, e + tn for
e < tn).  Region 1 is processed first using the original neighbours,
then region 2 is processed using region 1's already-modified pixels as
its prediction context.

Mapping n -> threshold window
-----------------------------
The paper widens [tn, tp] until the payload fits.  For an apples-to-apples
comparison with the other baselines (n = 1, 2, 3 bits/peak), we fix:
       n=1: [tn, tp] = [-1,  0]    (2 bins -> ~1 x capacity, shift 1)
       n=2: [tn, tp] = [-2,  1]    (4 bins -> ~2 x capacity, shift 2)
       n=3: [tn, tp] = [-4,  3]    (8 bins -> ~4 x capacity, shift 4)
PSNR drops with n exactly because the shift amount doubles each step.

Numerical-safety conventions match the proposed script:
    - shifts run in int32 with a final np.clip(0, 255)
    - any pixel whose embedded / shifted value would leave [0, 255] is
      left intact (the paper handles this via an explicit flowmap; this
      baseline drops that bit to keep the implementation compact)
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


# ----- Hybrid predictor (Eqns. 2-7 of the paper) ----------------------------
def compute_predictions(image):
    """Run the hybrid predictor over every interior pixel.

    Returns three arrays, each of shape (H-2, W-2):
        err  - integer prediction error  (image - predictor)
        var  - variance of 4-neighbour context (sample variance, /3)
        pred - rounded predictor value
    """
    img = image.astype(np.float64)
    up    = img[:-2, 1:-1]
    right = img[1:-1,  2:]
    down  = img[2:,  1:-1]
    left  = img[1:-1, :-2]

    mean = (up + right + down + left) / 4.0
    # Paper Eq.(3): sample variance with denominator n-1 = 3.
    var = ((up - mean) ** 2 + (right - mean) ** 2 +
           (down - mean) ** 2 + (left - mean) ** 2) / 3.0

    # Three predictor branches (Eqns. 5-7).
    pred_low = mean                             # var <= 10

    diff_vert  = np.abs(up - down)
    diff_horiz = np.abs(left - right)
    # Paper Eq.(6): use the SMALLER-difference pair (i.e. the more uniform
    # direction).  Note the paper writes the condition the opposite way,
    # which we treat as a typo - using the smaller difference matches the
    # 'modified checkerboard' intent (predict from the more uniform axis).
    pred_mid = np.where(
        diff_vert > diff_horiz, (right + left) / 2.0,
        np.where(diff_vert < diff_horiz, (up + down) / 2.0, mean),
    )

    stacked = np.stack([up, right, down, left], axis=0)
    s = np.sort(stacked, axis=0)
    pred_high = (s[2] + s[3]) / 2.0             # Eq.(7): mean of two largest

    pred = np.where(var <= 10, pred_low,
                    np.where(var <= 20, pred_mid, pred_high))

    interior = img[1:-1, 1:-1]
    err = interior - pred
    return np.round(err).astype(np.int32), var, np.round(pred).astype(np.int32)


# ----- Threshold window for n = 1, 2, 3 -------------------------------------
def get_thresholds(n):
    """Map n to (tn, tp) threshold window."""
    return {1: (-1, 0), 2: (-2, 1), 3: (-4, 3)}[n]


# ----- Capacity -------------------------------------------------------------
def embedding_capacity(image, n):
    """Approximate Tanwar 2024 capacity: count of prediction errors that fall
    inside [tn, tp], across both checkerboard regions."""
    tn, tp = get_thresholds(n)
    err, _, _ = compute_predictions(image)

    Hi, Wi = err.shape
    rr, cc = np.indices((Hi, Wi))
    rr += 1; cc += 1                              # back to image coords
    in_range = (err >= tn) & (err <= tp)

    cap0 = int(np.sum(in_range & ((rr + cc) % 2 == 0)))
    cap1 = int(np.sum(in_range & ((rr + cc) % 2 == 1)))
    return cap0 + cap1


# ----- Single-region embedding ----------------------------------------------
def _embed_region(image, region_id, bits, n):
    """Embed `bits` into pixels of region_id (0 = '+' positions, 1 = '*').

    Returns (marked image, bits_actually_embedded).
    """
    tn, tp = get_thresholds(n)
    H, W = image.shape
    err, var_arr, pred = compute_predictions(image)

    rr, cc = np.indices(err.shape)
    rr += 1; cc += 1
    region_mask = (rr + cc) % 2 == region_id

    # Flatten and restrict to region pixels.
    flat = lambda a: a.flatten()
    keep = flat(region_mask)
    err_v   = flat(err)[keep]
    var_v   = flat(var_arr)[keep]
    pred_v  = flat(pred)[keep]
    rows_v  = flat(rr)[keep]
    cols_v  = flat(cc)[keep]
    pix_v   = image[rows_v, cols_v].astype(np.int32)

    # Sort by variance (ascending) so low-distortion pixels carry the
    # earliest bits, per Section 3.1 of the paper.
    order = np.argsort(var_v, kind="stable")
    err_o   = err_v[order]
    pred_o  = pred_v[order]
    rows_o  = rows_v[order]
    cols_o  = cols_v[order]
    pix_o   = pix_v[order]

    in_range = (err_o >= tn) & (err_o <= tp)
    above    = err_o > tp
    below    = err_o < tn

    new_pix = pix_o.copy()

    # ----- in-range pixels carry one PEE bit each (Eq. 9, first branch) -----
    in_range_idx = np.flatnonzero(in_range)
    n_inrange = len(in_range_idx)
    bits_embedded = 0
    if n_inrange > 0:
        budget = min(n_inrange, len(bits))
        assigned = np.zeros(n_inrange, dtype=np.int32)
        assigned[:budget] = bits[:budget]
        new_err = 2 * err_o[in_range_idx] + assigned
        candidate = pred_o[in_range_idx] + new_err
        ok = (candidate >= 0) & (candidate <= 255)
        new_pix[in_range_idx[ok]] = candidate[ok]
        # only the first `budget` slots were actually trying to carry a bit
        bits_embedded = int(np.sum(ok[:budget]))

    # ----- HS shifts for the out-of-range errors (Eq. 9, branches 2/3) -----
    if np.any(above):
        new_err = err_o[above] + tp + 1
        candidate = pred_o[above] + new_err
        ok = (candidate >= 0) & (candidate <= 255)
        idx = np.flatnonzero(above)
        new_pix[idx[ok]] = candidate[ok]

    if np.any(below):
        new_err = err_o[below] + tn               # tn is <= 0
        candidate = pred_o[below] + new_err
        ok = (candidate >= 0) & (candidate <= 255)
        idx = np.flatnonzero(below)
        new_pix[idx[ok]] = candidate[ok]

    marked = image.copy().astype(np.int32)
    marked[rows_o, cols_o] = new_pix
    return np.clip(marked, 0, 255).astype(np.uint8), bits_embedded


# ----- Two-region driver ----------------------------------------------------
def embed_data(image, secret_bits, n):
    """Process region 0 first then region 1 (using region-0's marked pixels
    as the second region's prediction context).  Returns (marked, bits)."""
    bits_arr = np.asarray(list(map(int, secret_bits)), dtype=np.int32)

    marked_1, b1 = _embed_region(image, region_id=0, bits=bits_arr, n=n)
    remaining = bits_arr[b1:]
    marked_2, b2 = _embed_region(marked_1, region_id=1, bits=remaining, n=n)
    return marked_2, b1 + b2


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
        tn, tp = get_thresholds(n)
        print(f"\n===== Results for n = {n} bits/peak (Tanwar 2024 baseline, "
              f"[tn, tp] = [{tn}, {tp}]) =====")
        for fname in images:
            img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  {fname}: file not found, skipping.")
                continue

            ec_est = embedding_capacity(img, n)
            if ec_est == 0:
                print(f"  {fname:14s} | no in-range errors (skipping)")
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


















# #!/usr/bin/env python3
# import numpy as np
# import cv2
# import math
# from collections import Counter
# from typing import Tuple, List
# from skimage.metrics import structural_similarity as ssim

# def hybrid_predictor(img: np.ndarray, coords: List[Tuple[int,int]]) -> Tuple[np.ndarray, np.ndarray]:
#     h, w = img.shape
#     pred = np.zeros((h, w), dtype=int)
#     var_ctx = np.zeros((h, w), dtype=float)

#     for i, j in coords:
#         ctx = np.array([
#             img[i-1, j], img[i, j+1],
#             img[i+1, j], img[i, j-1]
#         ], dtype=float)
#         # paper uses var*4/3
#         v = ctx.var(ddof=1) * 4/3
#         var_ctx[i, j] = v

#         if v <= 10:
#             p = int(ctx.mean())
#         elif v <= 20:
#             # checkerboard predictor
#             if abs(ctx[0] - ctx[2]) > abs(ctx[3] - ctx[1]):
#                 p = int((ctx[1] + ctx[3]) / 2)
#             elif abs(ctx[0] - ctx[2]) < abs(ctx[3] - ctx[1]):
#                 p = int((ctx[0] + ctx[2]) / 2)
#             else:
#                 p = int(ctx.mean())
#         else:
#             sctx = np.sort(ctx)
#             p = int((sctx[1] + sctx[2]) // 2)

#         pred[i, j] = p

#     return pred, var_ctx

# def embed_watermark(
#     cover: np.ndarray,
#     message_bits: np.ndarray
# ) -> Tuple[np.ndarray, int]:
#     wm = cover.copy().astype(int)
#     h, w = wm.shape

#     coords1 = [(i, j) for i in range(1, h-1) for j in range(1, w-1) if (i+j)%2==0]
#     coords2 = [(i, j) for i in range(1, h-1) for j in range(1, w-1) if (i+j)%2==1]

#     total_embedded = 0
#     idx = 0
#     nbits = len(message_bits)

#     for coords in (coords1, coords2):
#         pred, var_ctx = hybrid_predictor(wm, coords)
#         errors = [(i, j, wm[i,j]-pred[i,j], var_ctx[i,j]) for (i,j) in coords]
#         errors.sort(key=lambda x: x[3])

#         e_vals = [e for (_,_,e,_) in errors]
#         hist = Counter(e_vals)
#         min_e, max_e = min(e_vals), max(e_vals)

#         tneg, tpos = 0, 0
#         cap = hist.get(0, 0)

#         # expand until we can embed remaining bits
#         while cap < (nbits - total_embedded) and (tneg > min_e or tpos < max_e):
#             if tneg > min_e:
#                 tneg -= 1
#             if cap < (nbits - total_embedded) and tpos < max_e:
#                 tpos += 1
#             cap = sum(hist.get(e, 0) for e in range(tneg, tpos+1))

#         # embed or shift
#         for i, j, e, _ in errors:
#             if idx >= nbits:
#                 break
#             if tneg <= e <= tpos:
#                 b = int(message_bits[idx])
#                 e2 = 2*e + b
#                 wm[i, j] = pred[i, j] + e2
#                 total_embedded += 1
#                 idx += 1
#             else:
#                 if e > tpos:
#                     wm[i, j] = pred[i, j] + e + tpos + 1
#                 elif e < tneg:
#                     wm[i, j] = pred[i, j] + e + tneg

#         if idx >= nbits:
#             break

#     wm = np.clip(wm, 0, 255).astype(np.uint8)
#     return wm, total_embedded

# def compute_psnr(orig: np.ndarray, stego: np.ndarray) -> float:
#     mse = np.mean((orig.astype(float) - stego.astype(float))**2)
#     return float('inf') if mse == 0 else 10*math.log10((255.0**2)/mse)

# def compute_ncc(orig: np.ndarray, stego: np.ndarray) -> float:
#     o = orig.flatten().astype(float)
#     s = stego.flatten().astype(float)
#     return float(np.corrcoef(o, s)[0,1])

# def compute_posp(orig: np.ndarray, stego: np.ndarray) -> float:
#     total = orig.size
#     changed = np.count_nonzero(orig != stego)
#     return changed / total

# if __name__ == "__main__":
#     # list your test images here (must be grayscale or will be converted)
#     image_list = ["car.png", "clocktower.png", "flower.png", "sand.png", "swan.png", "train.png"]
#     summary = []

#     for img_name in image_list:
#         cover = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
#         if cover is None:
#             print(f"  → could not load {img_name}, skipping")
#             continue

#         # generate a random payload = half the total pixels
#         total_pixels = cover.size
#         payload_len = total_pixels // 2
#         payload = np.random.randint(0, 2, size=payload_len, dtype=np.uint8)

#         watermarked, embedded = embed_watermark(cover, payload)
#         psnr_val = compute_psnr(cover, watermarked)
#         ssim_val = ssim(cover, watermarked)
#         ncc_val  = compute_ncc(cover, watermarked)
#         posp_val = compute_posp(cover, watermarked)

#         print(f"{img_name:12} | generated={payload_len:7}  embedded={embedded:7}  "
#               f"PSNR={psnr_val:6.2f}dB  SSIM={ssim_val:.4f}  "
#               f"NCC={ncc_val:.4f}  POSP={posp_val:.4%}")

#         summary.append((img_name, payload_len, embedded, psnr_val, ssim_val, ncc_val, posp_val))

#     # final table
#     print("\nSummary:")
#     print("Image        GenBits  EmbBits   PSNR(dB)   SSIM     NCC      POSP")
#     for (n, g, e, p, s, nc, o) in summary:
#         print(f"{n:12} {g:8} {e:8}   {p:8.2f}   {s:6.4f}  {nc:6.4f}  {o:8.4%}")

















# import numpy as np
# import cv2
# import math
# from collections import Counter
# from typing import Tuple, List
# from skimage.metrics import structural_similarity as ssim

# # -------------------------------------------------
# # Hybrid predictor from the referenced paper
# # -------------------------------------------------
# def hybrid_predictor(img: np.ndarray,
#                      coords: List[Tuple[int, int]]
#                      ) -> Tuple[np.ndarray, np.ndarray]:
#     h, w = img.shape
#     pred     = np.zeros((h, w), dtype=int)
#     var_ctx  = np.zeros((h, w), dtype=float)

#     for i, j in coords:
#         ctx = np.array([
#             img[i - 1, j], img[i, j + 1],      # top, right
#             img[i + 1, j], img[i, j - 1]       # bottom, left
#         ], dtype=float)

#         # variance term (× 4 / 3 as in the paper)
#         v = ctx.var(ddof=1) * 4 / 3
#         var_ctx[i, j] = v

#         # 3-region decision rule
#         if v <= 10:
#             p = int(ctx.mean())
#         elif v <= 20:
#             # checkerboard predictor
#             if abs(ctx[0] - ctx[2]) > abs(ctx[3] - ctx[1]):
#                 p = int((ctx[1] + ctx[3]) / 2)
#             elif abs(ctx[0] - ctx[2]) < abs(ctx[3] - ctx[1]):
#                 p = int((ctx[0] + ctx[2]) / 2)
#             else:
#                 p = int(ctx.mean())
#         else:
#             # trimmed mean of middle two after sorting
#             sctx = np.sort(ctx)
#             p    = int((sctx[1] + sctx[2]) // 2)

#         pred[i, j] = p

#     return pred, var_ctx


# # -------------------------------------------------
# # Data embedding (two-pass, adaptive threshold)
# # -------------------------------------------------
# def embed_watermark(cover: np.ndarray,
#                     message_bits: np.ndarray
#                     ) -> Tuple[np.ndarray, int]:
#     wm      = cover.copy().astype(int)
#     h, w    = wm.shape

#     coords1 = [(i, j) for i in range(1, h - 1) for j in range(1, w - 1)
#                if (i + j) % 2 == 0]
#     coords2 = [(i, j) for i in range(1, h - 1) for j in range(1, w - 1)
#                if (i + j) % 2 == 1]

#     total_embedded = 0
#     bit_idx        = 0
#     nbits          = len(message_bits)

#     for coords in (coords1, coords2):
#         pred, var_ctx = hybrid_predictor(wm, coords)
#         errors = [(i, j, wm[i, j] - pred[i, j], var_ctx[i, j]) for (i, j) in coords]
#         errors.sort(key=lambda x: x[3])  # ascending variance

#         e_vals       = [e for (_, _, e, _) in errors]
#         hist         = Counter(e_vals)
#         min_e, max_e = min(e_vals), max(e_vals)

#         # Start with only exact zero errors
#         tneg, tpos = 0, 0
#         cap        = hist.get(0, 0)

#         # Expand thresholds until capacity ≥ remaining bits or bounds hit
#         while cap < (nbits - total_embedded) and (tneg > min_e or tpos < max_e):
#             if tneg > min_e:
#                 tneg -= 1
#             if cap < (nbits - total_embedded) and tpos < max_e:
#                 tpos += 1
#             cap = sum(hist.get(e, 0) for e in range(tneg, tpos + 1))

#         # Perform embedding or shifting
#         for i, j, e, _ in errors:
#             if bit_idx >= nbits:
#                 break
#             if tneg <= e <= tpos:
#                 b      = int(message_bits[bit_idx])
#                 e2     = 2 * e + b           # embedding rule
#                 wm[i, j] = pred[i, j] + e2
#                 total_embedded += 1
#                 bit_idx        += 1
#             else:
#                 if e > tpos:
#                     wm[i, j] = pred[i, j] + e + tpos + 1
#                 elif e < tneg:
#                     wm[i, j] = pred[i, j] + e + tneg

#         if bit_idx >= nbits:
#             break

#     wm = np.clip(wm, 0, 255).astype(np.uint8)
#     return wm, total_embedded


# # -------------------------------------------------
# # Quality metrics
# # -------------------------------------------------
# def compute_psnr(orig: np.ndarray, stego: np.ndarray) -> float:
#     mse = np.mean((orig.astype(float) - stego.astype(float)) ** 2)
#     return float('inf') if mse == 0 else 10 * math.log10((255.0 ** 2) / mse)


# def compute_ncc(orig: np.ndarray, stego: np.ndarray) -> float:
#     o = orig.flatten().astype(float)
#     s = stego.flatten().astype(float)
#     return float(np.corrcoef(o, s)[0, 1])


# def compute_posp(orig: np.ndarray, stego: np.ndarray) -> float:
#     total   = orig.size
#     changed = np.count_nonzero(orig != stego)
#     return changed / total


# # -------------------------------------------------
# # Main routine – update image list here
# # -------------------------------------------------
# if __name__ == "__main__":
#     # Provide six input images (PNG, any resolution) in the same directory
#     image_list = [
#         "car.png",
#         "clocktower.png",
#         "dusk.png",
#         "forest.png",
#         "moon.png",
#         "train.png",
#     ]

#     summary = []

#     for img_name in image_list:
#         cover = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
#         if cover is None:
#             print(f"  → could not load {img_name}, skipping")
#             continue

#         total_pixels = cover.size
#         payload_len  = total_pixels // 2  # payload = ½ of pixel count
#         payload_bits = np.random.randint(0, 2, size=payload_len, dtype=np.uint8)

#         stego, embedded_bits = embed_watermark(cover, payload_bits)

#         # Save stego image next to original
#         out_name = f"{img_name.rsplit('.', 1)[0]}_wm.png"
#         cv2.imwrite(out_name, stego)

#         # Metrics
#         psnr_val = compute_psnr(cover, stego)
#         ssim_val = ssim(cover, stego)
#         ncc_val  = compute_ncc(cover, stego)
#         posp_val = compute_posp(cover, stego)

#         print(f"{img_name:12} | gen={payload_len:7}  emb={embedded_bits:7}  "
#               f"PSNR={psnr_val:6.2f}dB  SSIM={ssim_val:.4f}  "
#               f"NCC={ncc_val:.4f}  POSP={posp_val:.4%}")

#         summary.append((img_name, payload_len, embedded_bits,
#                         psnr_val, ssim_val, ncc_val, posp_val, out_name))

#     # -------------------------------------------------
#     # Final summary table
#     # -------------------------------------------------
#     if summary:
#         print("\nSummary:")
#         print("Image        GenBits  EmbBits   PSNR(dB)   SSIM     NCC      POSP   OutputFile")
#         for (n, g, e, p, s, nc, o, fname) in summary:
#             print(f"{n:12} {g:8} {e:8}   {p:8.2f}   {s:6.4f}  {nc:6.4f}  {o:8.4%}   {fname}")
