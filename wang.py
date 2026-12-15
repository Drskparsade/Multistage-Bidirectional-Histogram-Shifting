"""
Baseline enhanced-image RDH (J. Wang et al. 2024) - MTAP 2024.

Reference:
    J. Wang, Y. Zhang, L. Huang, C. Wang, J. Ni,
    "Reversible data hiding in enhanced images with anti-detection
     capability",
    Multimedia Tools and Applications, 83, 9853-9872, 2024.

Algorithm in one paragraph
--------------------------
The cover image is first ENHANCED via histogram equalisation (HE).  The
resulting image I_E has a very sparse histogram (many zero bins next to
tall peaks - the so-called 'stack' phenomenon described in the paper),
which is ideal for histogram-shifting RDH: the (P, Z) shift region is
usually short, so per-pixel distortion is tiny.  After HE, plain HS-based
RDH (Ni et al. 2006) is performed: select a (P, Z) pair, shift pixels in
(P, Z) by +shift to vacate space, then embed n bits at each P pixel by
adding K in [0, 2^n - 1].

Notes vs. the full paper
------------------------
The full paper additionally performs MULTI-FEATURE SORTING (variance,
left/right gradient magnitudes, neighbour-difference sum) with SQP-
optimised weights minimising a MiPOD-style distortion functional, to
choose complex texture regions for embedding and so improve resistance
to SPAM steganalysis.  That step affects ONLY undetectability, not the
rate-and-distortion metrics reported here, so this baseline omits it.
Cover image for all PSNR/SSIM/NCC/POSP measurements is the enhanced
image I_E (per the paper, see Section 5.1, Table 1).

Numerical-safety conventions match the proposed script:
    - shifts run in int32 with a final np.clip(0, 255)
    - peak P is restricted to [0, 255 - shift] so the +K embedding step
      never silently clips and produces inf PSNR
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


# ----- Histogram helpers ----------------------------------------------------
def hist_plot(image):
    h, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
    return h


def histogram_equalise(image):
    """Section 2.2 of the paper: standard HE.  We use OpenCV's
    implementation, which follows the cumulative-distribution mapping
    described in Eqns. (8)-(10)."""
    return cv2.equalizeHist(image)


def find_safe_peak(hist, n):
    """Argmax of hist over [0, 255-shift] so that adding K in [0, 2^n - 1]
    to a peak pixel never clips at 255."""
    shift = 2 ** n - 1
    return int(np.argmax(hist[: 256 - shift]))


def find_adjacent_zero_right(hist, peak):
    """Nearest zero bin strictly above peak (Section 2.1 of the paper:
    'one zero bin closest to the Pk is generally chosen to reduce the
    distortion').  Returns 256 if no zero exists above peak."""
    for i in range(peak + 1, 256):
        if hist[i] == 0:
            return i
    return 256


# ----- Overflow tracking ----------------------------------------------------
def find_overflow(enhanced, Z, shift):
    """Pixels in (Z, Z+shift] would clip past 255 when shifted by +shift,
    OR (when no clean zero exists) pixels in (255-shift, 255]."""
    if Z >= 256:
        lo, hi = 255 - shift, 255
    else:
        lo, hi = Z, Z + shift
    return (enhanced > lo) & (enhanced <= hi)


# ----- Capacity -------------------------------------------------------------
def embedding_capacity(image, n):
    """Wang 2024 capacity: count of peak pixels in the ENHANCED histogram
    times n."""
    enhanced = histogram_equalise(image)
    hist = hist_plot(enhanced)
    P = find_safe_peak(hist, n)
    return int(hist[P] * n)


# ----- Embedding ------------------------------------------------------------
def embed_data(image, secret_data, n):
    shift = 2 ** n - 1

    # Step 1: build enhanced cover via histogram equalisation.
    enhanced = histogram_equalise(image)

    # Step 2: select peak / adjacent-zero pair.
    hist = hist_plot(enhanced)
    P = find_safe_peak(hist, n)
    Z = find_adjacent_zero_right(hist, P)

    of_mask = find_overflow(enhanced, Z, shift)

    # Step 3: shift pixels in (P, Z) by +shift; protect overflow pixels.
    marked = enhanced.copy().astype(np.int32)
    if Z >= 256:
        sh_mask = (marked > P) & (~of_mask)
    else:
        sh_mask = (marked > P) & (marked <= Z) & (~of_mask)
    marked[sh_mask] += shift
    marked = np.clip(marked, 0, 255).astype(np.uint8)

    # Step 4: n-bit-chunk embedding at peak pixels (raster order).
    bits = np.asarray(list(map(int, secret_data)), dtype=int)
    chunks = []
    for i in range(0, len(bits) - n + 1, n):
        chunks.append(int("".join(map(str, bits[i:i + n])), 2))

    flat = marked.flatten().astype(np.int32)
    ptr = 0
    for i in range(flat.size):
        if ptr >= len(chunks):
            break
        if flat[i] == P:
            flat[i] += int(chunks[ptr])
            ptr += 1
    marked = np.clip(flat, 0, 255).reshape(marked.shape).astype(np.uint8)

    info = dict(P=P, Z=Z, n_chunks_embedded=ptr, enhanced=enhanced,
                overflow_count=int(of_mask.sum()))
    return marked, info, enhanced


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
        print(f"\n===== Results for n = {n} bits/peak (Wang 2024 baseline) =====")
        for fname in images:
            img = cv2.imread(fname, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"  {fname}: file not found, skipping.")
                continue

            ec = embedding_capacity(img, n)
            if ec == 0:
                print(f"  {fname:14s} | no usable peak (skipping)")
                continue

            bits = np.random.randint(0, 2, ec)
            secret = "".join(map(str, bits))

            stego, info, enhanced = embed_data(img, secret, n)

            # The paper measures distortion w.r.t. the ENHANCED cover image,
            # because that is the carrier the algorithm actually embeds in
            # (see Section 5.1, Table 1).
            psnr_val = peak_signal_noise_ratio(enhanced, stego)
            ssim_val = structural_similarity(enhanced, stego)
            ncc_val  = ncc(enhanced.astype(float), stego.astype(float))
            posp_val = posp(enhanced, stego)

            print(
                f"  {fname:14s} | EC={ec:6d} bits | "
                f"PSNR={psnr_val:6.2f}dB | SSIM={ssim_val: .4f} | "
                f"NCC={ncc_val: .4f} | POSP={posp_val: .4f}"
            )





































# """
# Histogram-shifting reversible data-hiding demo
# (updated image set: car, clocktower, dusk, forest, moon, train)
# """
# import numpy as np
# from PIL import Image
# from skimage.metrics import peak_signal_noise_ratio, structural_similarity
# from skimage import exposure
# import os

# # --------------------------- Helper Functions --------------------------- #

# def compute_ncc(img1: np.ndarray, img2: np.ndarray) -> float:
#     """
#     Normalized cross-correlation between two same-shaped arrays.
#     """
#     f1 = img1.ravel().astype(np.float64)
#     f2 = img2.ravel().astype(np.float64)
#     f1m = f1 - f1.mean()
#     f2m = f2 - f2.mean()
#     num = np.sum(f1m * f2m)
#     den = np.sqrt(np.sum(f1m**2) * np.sum(f2m**2))
#     return num / den if den != 0 else 0.0


# def process_image(path: str):
#     """
#     Perform histogram equalization, find zero–peak pair, shift histogram,
#     embed random payload bits, and compute metrics.
#     Returns:
#         results (dict)  – metrics and parameters
#         stego   (array) – stego image (uint8)
#     """
#     # ---------- 1) Load cover image (grayscale) ----------
#     cover = np.array(Image.open(path).convert('L'), dtype=np.uint8)
#     H, W = cover.shape
#     total_pixels = cover.size

#     # ---------- 2) Histogram equalization ----------
#     ie_float = exposure.equalize_hist(cover)          # float image in [0,1]
#     ie = (ie_float * 255).astype(np.uint8)

#     # ---------- 3) Build histogram of equalized image ----------
#     hist = np.bincount(ie.ravel(), minlength=256)

#     # ---------- 4) Find zero-bins Zk and adjacent peaks Pk ----------
#     zeros = np.where(hist == 0)[0]
#     candidates = []
#     for z in zeros:
#         if z + 1 < 256 and hist[z + 1] > 0:
#             candidates.append((z, z + 1))
#         if z - 1 >= 0 and hist[z - 1] > 0:
#             candidates.append((z, z - 1))
#     if not candidates:
#         raise RuntimeError(f"No zero–peak pairs found in {path}")

#     Zk, Pk = max(candidates, key=lambda pair: hist[pair[1]])

#     # ---------- 5) Embedding capacity ----------
#     EC = hist[Pk]
#     bpp = EC / total_pixels  # bits per pixel

#     # ---------- 6) Histogram shifting ----------
#     stamped = ie.astype(int).copy()
#     if Pk < Zk:
#         mask = (stamped > Pk) & (stamped <= Zk)
#         stamped[mask] += 1
#     else:
#         mask = (stamped >= Zk) & (stamped < Pk)
#         stamped[mask] -= 1

#     # ---------- 7) Embed random payload bits ----------
#     payload = np.random.randint(0, 2, size=EC, dtype=np.uint8)
#     stego_flat = stamped.ravel()
#     bit_idx = 0
#     for i in range(stego_flat.size):
#         if stego_flat[i] == Pk and bit_idx < EC:
#             if payload[bit_idx] == 1:
#                 stego_flat[i] += 1
#             bit_idx += 1
#     stego = stego_flat.reshape(H, W).astype(np.uint8)

#     # ---------- 8) Quality metrics ----------
#     psnr_val = peak_signal_noise_ratio(ie, stego, data_range=255)
#     ssim_val = structural_similarity(ie, stego, data_range=255)
#     ncc_val  = compute_ncc(ie, stego)
#     posp_val = np.count_nonzero(ie != stego) / total_pixels

#     return {
#         'image':   os.path.basename(path),
#         'Zk':      Zk,
#         'Pk':      Pk,
#         'EC_bits': EC,
#         'bpp':     bpp,
#         'PSNR_dB': psnr_val,
#         'SSIM':    ssim_val,
#         'NCC':     ncc_val,
#         'POSP':    posp_val,
#     }, stego

# # --------------------------- Main Routine --------------------------- #

# def main():
#     images = [
#         'car.png',
#         'clocktower.png',
#         'dusk.png',
#         'forest.png',
#         'moon.png',
#         'train.png',
#     ]

#     for img_path in images:
#         results, stego_img = process_image(img_path)

#         # Save stego image next to the original, prefixed with "stego_"
#         out_name = f"stego_{results['image']}"
#         Image.fromarray(stego_img).save(out_name)

#         # Print a concise summary
#         print(f"--- {results['image']} ---")
#         print(f"Zero bin (Zk) = {results['Zk']}, Peak (Pk) = {results['Pk']}")
#         print(f"Embedding capacity  : {results['EC_bits']} bits "
#               f"({results['bpp']:.4f} bpp)")
#         print(f"PSNR                : {results['PSNR_dB']:.2f} dB")
#         print(f"SSIM                : {results['SSIM']:.4f}")
#         print(f"NCC                 : {results['NCC']:.4f}")
#         print(f"Percentage of shifted pixels (POSP): "
#               f"{results['POSP']:.4f}")
#         print()

# if __name__ == "__main__":
#     main()


















# import numpy as np
# from PIL import Image
# from skimage.metrics import peak_signal_noise_ratio
# from skimage import exposure

# # Load medical.png as grayscale
# cover = np.array(Image.open('5162.png').convert('L'))

# # Step 1: Histogram equalization to create enhanced image IE
# ie_float = exposure.equalize_hist(cover)  # returns floats in [0,1]
# ie = (ie_float * 255).astype(np.uint8)

# # Step 2: Compute histogram of IE
# hist = np.bincount(ie.flatten(), minlength=256)

# # Step 3: Identify zero-frequency bins and adjacent peak bins
# zeros = np.where(hist == 0)[0]
# candidates = []
# for z in zeros:
#     if z + 1 < 256 and hist[z + 1] > 0:
#         candidates.append((z, z + 1))
#     if z - 1 >= 0 and hist[z - 1] > 0:
#         candidates.append((z, z - 1))

# # Choose the pair with the highest peak frequency
# if not candidates:
#     raise ValueError("No zero-peak bin pairs found.")
# best_z, best_p = max(candidates, key=lambda pair: hist[pair[1]])

# # Embedding capacity (in bits)
# EC = hist[best_p]

# # Generate a random payload of length EC
# payload = np.random.randint(0, 2, EC)

# # Step 4: Histogram shifting
# stamped = ie.copy().astype(int)
# z, p = best_z, best_p

# if p < z:
#     # shift bins (p, z]
#     mask = (stamped > p) & (stamped <= z)
#     stamped[mask] += 1
# else:
#     # shift bins [z, p)
#     mask = (stamped >= z) & (stamped < p)
#     stamped[mask] -= 1

# # Step 5: Embed payload bits
# stego = stamped.copy()
# bit_index = 0
# flat = stego.flatten()
# for i in range(flat.size):
#     if flat[i] == p and bit_index < EC:
#         if payload[bit_index] == 1:
#             flat[i] += 1
#         # else leave as-is for payload bit 0
#         bit_index += 1
# stego = flat.reshape(stego.shape).astype(np.uint8)

# # Step 6: Compute PSNR between IE and stego
# psnr_val = peak_signal_noise_ratio(ie, stego, data_range=255)

# # Save stego image
# Image.fromarray(stego).save('stego_medical.png')

# print(f"Chosen zero bin (Zk): {z}")
# print(f"Chosen peak bin (Pk): {p}")
# print(f"Embedding Capacity (EC): {EC} bits ({EC/cover.size:.4f} bpp)")
# print(f"PSNR between enhanced cover and stego: {psnr_val:.2f} dB")













# Finak MEtric Caculations




# import numpy as np
# from PIL import Image
# from skimage.metrics import peak_signal_noise_ratio, structural_similarity
# from skimage import exposure

# def compute_ncc(img1, img2):
#     """Normalized cross‐correlation between two same‐shaped arrays."""
#     f1 = img1.ravel().astype(np.float64)
#     f2 = img2.ravel().astype(np.float64)
#     f1m = f1 - f1.mean()
#     f2m = f2 - f2.mean()
#     num = np.sum(f1m * f2m)
#     den = np.sqrt(np.sum(f1m**2) * np.sum(f2m**2))
#     return num/den if den != 0 else 0.0

# def process_image(path):
#     # Load cover
#     cover = np.array(Image.open(path).convert('L'), dtype=np.uint8)
#     H, W = cover.shape
#     total_pixels = cover.size

#     # 1) Histogram equalization → IE
#     ie_float = exposure.equalize_hist(cover)      # floats in [0,1]
#     ie = (ie_float * 255).astype(np.uint8)

#     # 2) Build histogram of IE
#     hist = np.bincount(ie.ravel(), minlength=256)

#     # 3) Find zero‐bins Zk and adjacent peaks Pk
#     zeros = np.where(hist == 0)[0]
#     candidates = []
#     for z in zeros:
#         if z+1 < 256 and hist[z+1] > 0: candidates.append((z, z+1))
#         if z-1 >= 0 and hist[z-1] > 0: candidates.append((z, z-1))
#     if not candidates:
#         raise RuntimeError(f"No zero–peak pairs in {path}")
#     Zk, Pk = max(candidates, key=lambda pair: hist[pair[1]])

#     # Embedding capacity
#     EC = hist[Pk]
#     bpp = EC / total_pixels

#     # 4) Histogram shifting
#     stamped = ie.astype(int).copy()
#     if Pk < Zk:
#         mask = (stamped > Pk) & (stamped <= Zk)
#         stamped[mask] += 1
#     else:
#         mask = (stamped >= Zk) & (stamped < Pk)
#         stamped[mask] -= 1

#     # 5) Embed random payload bits
#     payload = np.random.randint(0, 2, size=EC)
#     stego_flat = stamped.ravel()
#     bit_idx = 0
#     for i in range(stego_flat.size):
#         if stego_flat[i] == Pk and bit_idx < EC:
#             if payload[bit_idx] == 1:
#                 stego_flat[i] += 1
#             bit_idx += 1
#     stego = stego_flat.reshape(H, W).astype(np.uint8)

#     # 6) Metrics
#     psnr_val = peak_signal_noise_ratio(ie, stego, data_range=255)
#     ssim_val = structural_similarity(ie, stego, data_range=255)
#     ncc_val  = compute_ncc(ie, stego)
#     posp_val = np.count_nonzero(ie != stego) / total_pixels

#     return {
#         'image':     path,
#         'Zk':        Zk,
#         'Pk':        Pk,
#         'EC_bits':   EC,
#         'bpp':       bpp,
#         'PSNR_dB':   psnr_val,
#         'SSIM':      ssim_val,
#         'NCC':       ncc_val,
#         'POSP':      posp_val
#     }, stego

# def main():
#     images = ['car.png', 'clocktower.png', 'flower.png',
#               'sand.png', 'swan.png', 'train.png']
#     for img in images:
#         results, stego = process_image(img)
#         # save stego
#         Image.fromarray(stego).save(f'stego_{img}')
#         # print summary
#         print(f"--- {img} ---")
#         print(f"Zk={results['Zk']}, Pk={results['Pk']}")
#         print(f"EC = {results['EC_bits']} bits  ({results['bpp']:.4f} bpp)")
#         print(f"PSNR = {results['PSNR_dB']:.2f} dB")
#         print(f"SSIM = {results['SSIM']:.4f}")
#         print(f"NCC  = {results['NCC']:.4f}")
#         print(f"POSP = {results['POSP']:.4f}")
#         print()

# if __name__ == "__main__":
#     main()



