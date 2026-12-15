# """
# Runtime Analysis for the Proposed Multistage Bidirectional Histogram Shifting Method
# =====================================================================================
# Measures wall-clock embedding time per image and shows how runtime varies
# image-to-image based on histogram shape (peak pixel count).
# """

# import numpy as np
# import cv2
# import time
# import os

# # ──────────────────────────────────────────────────────────────────────────────
# # Original Proposed Method (unchanged from paper)
# # ──────────────────────────────────────────────────────────────────────────────

# def calc_hist(image):
#     hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
#     return hist

# def find_main_peak(hist):
#     return int(np.argmax(hist))

# def find_zero_left(hist, peak):
#     for i in range(peak - 1, -1, -1):
#         if hist[i] == 0:
#             return i
#     return 0

# def find_zero_right(hist, peak):
#     for i in range(peak + 1, 256):
#         if hist[i] == 0:
#             return i
#     return 255

# def find_second_peak(hist, main_peak, side='left'):
#     if side == 'left':
#         sub_hist = hist[:main_peak]
#         if len(sub_hist) == 0:
#             return None
#         return int(np.argmax(sub_hist))
#     else:
#         sub_hist = hist[main_peak+1:]
#         if len(sub_hist) == 0:
#             return None
#         return int(main_peak + 1 + np.argmax(sub_hist))

# def embed_in_peak(image, target_val, secret_data, n, direction, zero_point):
#     capacity = (target_val - zero_point) if direction == -1 else (zero_point - target_val)
#     max_embed = 2**n - 1
#     effective_n = n
#     if max_embed > capacity:
#         bits = n
#         while bits > 0 and (2**bits - 1) > capacity:
#             bits -= 1
#         effective_n = bits
#         max_embed = 2**effective_n - 1

#     if effective_n == 0:
#         return image, secret_data, []

#     overhead = []
#     img_mod = image.copy()
#     flat = img_mod.flatten()
#     secret_idx = 0
#     total_secret_length = len(secret_data)

#     for i in range(len(flat)):
#         if flat[i] == target_val and secret_idx + effective_n <= total_secret_length:
#             bits_str = secret_data[secret_idx:secret_idx + effective_n]
#             k = int(bits_str, 2)
#             if k > max_embed:
#                 k = max_embed
#             new_val = target_val + direction * k
#             if direction == -1 and new_val < zero_point:
#                 new_val = zero_point
#             if direction == 1 and new_val > zero_point:
#                 new_val = zero_point
#             flat[i] = new_val
#             overhead.append(k)
#             secret_idx += effective_n
#             if secret_idx >= total_secret_length:
#                 break

#     modified_image = flat.reshape(img_mod.shape)
#     remaining_secret = secret_data[secret_idx:]
#     return modified_image, remaining_secret, overhead

# def embed_plain_domain(image, secret_data, n):
#     L = len(secret_data)
#     part_len = L // 4
#     mp_left_data  = secret_data[0:part_len]
#     mp_right_data = secret_data[part_len:2*part_len]
#     sl_data       = secret_data[2*part_len:3*part_len]
#     sr_data       = secret_data[3*part_len:]

#     hist = calc_hist(image)
#     main_peak = find_main_peak(hist)
#     z1 = find_zero_left(hist, main_peak)
#     z2 = find_zero_right(hist, main_peak)

#     mod_img = image.copy()
#     mod_img, rem1, MPLO = embed_in_peak(mod_img, main_peak, mp_left_data,  n, -1, z1)
#     mod_img, rem2, MPRO = embed_in_peak(mod_img, main_peak, mp_right_data, n,  1, z2)

#     second_left_peak  = find_second_peak(hist, main_peak, side='left')
#     second_right_peak = find_second_peak(hist, main_peak, side='right')
#     if second_left_peak  is None: second_left_peak  = z1
#     if second_right_peak is None: second_right_peak = z2

#     z3 = find_zero_left(hist,  second_left_peak)
#     z4 = find_zero_right(hist, second_right_peak)

#     mod_img, rem3, SLPO = embed_in_peak(mod_img, second_left_peak,  sl_data, n, -1, z3)
#     mod_img, rem4, SRPO = embed_in_peak(mod_img, second_right_peak, sr_data, n,  1, z4)

#     overheads = {
#         'MPLO': MPLO, 'MPRO': MPRO, 'SLPO': SLPO, 'SRPO': SRPO,
#         'main_peak': main_peak, 'z1': z1, 'z2': z2,
#         'second_left_peak': second_left_peak, 'z3': z3,
#         'second_right_peak': second_right_peak, 'z4': z4
#     }
#     return mod_img, overheads

# def calculate_embedding_capacity(image, n):
#     hist = calc_hist(image)
#     main_peak = find_main_peak(hist)
#     z1 = find_zero_left(hist, main_peak)
#     z2 = find_zero_right(hist, main_peak)
#     available_left  = main_peak - z1
#     available_right = z2 - main_peak

#     def eff_bits(avail):
#         max_val = 2**n - 1
#         if max_val > avail:
#             return int(np.floor(np.log2(avail + 1))) if avail > 0 else 0
#         return n

#     num_main = int(np.sum(image == main_peak))
#     cap_MPLO = num_main * eff_bits(available_left)
#     cap_MPRO = num_main * eff_bits(available_right)

#     sl = find_second_peak(hist, main_peak, side='left')
#     sr = find_second_peak(hist, main_peak, side='right')

#     if sl is not None:
#         z3 = find_zero_left(hist, sl)
#         cap_SLPO = int(np.sum(image == sl)) * eff_bits(sl - z3)
#     else:
#         cap_SLPO = 0

#     if sr is not None:
#         z4 = find_zero_right(hist, sr)
#         cap_SRPO = int(np.sum(image == sr)) * eff_bits(z4 - sr)
#     else:
#         cap_SRPO = 0

#     total = cap_MPLO + cap_MPRO + cap_SLPO + cap_SRPO
#     return total

# # ──────────────────────────────────────────────────────────────────────────────
# # Runtime Measurement
# # ──────────────────────────────────────────────────────────────────────────────

# def measure_runtime(image, n, reps=5):
#     """
#     Measure mean embedding time over `reps` repetitions.
#     Returns mean_ms, std_ms, capacity_bits, peak_pixel_count.
#     """
#     hist      = calc_hist(image)
#     main_peak = find_main_peak(hist)
#     sl        = find_second_peak(hist, main_peak, 'left')
#     sr        = find_second_peak(hist, main_peak, 'right')
#     h_P   = int(hist[main_peak])
#     h_PL  = int(hist[sl]) if sl is not None else 0
#     h_PR  = int(hist[sr]) if sr is not None else 0
#     peak_pixels = h_P + h_PL + h_PR

#     capacity = calculate_embedding_capacity(image, n)
#     secret_length = (capacity // 2 // 4) * 4          # half capacity, divisible by 4
#     secret_bits   = ''.join(np.random.choice(['0','1'], secret_length).tolist())

#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_plain_domain(image, secret_bits, n)
#         times.append((time.perf_counter() - t0) * 1000)

#     return np.mean(times), np.std(times), capacity, peak_pixels


# def print_separator(char='─', width=90):
#     print(char * width)


# # ──────────────────────────────────────────────────────────────────────────────
# # Main
# # ──────────────────────────────────────────────────────────────────────────────

# if __name__ == "__main__":

#     # ── Section 1: Runtime across image sizes (synthetic) ────────────────────
#     print("\n" + "=" * 90)
#     print("  SECTION 1 — Runtime vs Image Size  (synthetic images, n=1)")
#     print("=" * 90)
#     print(f"{'Size':>10}  {'Pixels':>10}  {'Peak pixels':>12}  "
#           f"{'Capacity (bits)':>16}  {'Mean (ms)':>10}  {'Std (ms)':>9}")
#     print_separator()

#     for s in [64, 128, 256, 512, 1024]:
#         img = np.random.randint(100, 160, (s, s), dtype=np.uint8)
#         flat = img.flatten()
#         flat[:int(s*s*0.15)] = 128          # force 15% of pixels to peak 128
#         np.random.shuffle(flat)
#         img = flat.reshape(s, s)

#         mean_ms, std_ms, cap, peak_px = measure_runtime(img, n=1, reps=5)
#         print(f"{s:>5}×{s:<5}  {s*s:>10,}  {peak_px:>12,}  "
#               f"{cap:>16,}  {mean_ms:>9.2f}ms  {std_ms:>8.2f}ms")

#     # ── Section 2: Runtime varies image to image (same size, different content)
#     print("\n" + "=" * 90)
#     print("  SECTION 2 — Runtime Varies Image-to-Image  (all 256×256, n=1)")
#     print("  Demonstrates that peak pixel count — not just image size — drives runtime")
#     print("=" * 90)
#     print(f"{'Image type':>22}  {'Peak px':>10}  {'Capacity (bits)':>16}  "
#           f"{'Mean (ms)':>10}  {'Std (ms)':>9}")
#     print_separator()

#     test_cases = {
#         "Uniform (flat)"     : np.full((256,256), 128, dtype=np.uint8),
#         "Nearly uniform"     : np.clip(np.random.randint(120,137,(256,256)),0,255).astype(np.uint8),
#         "Smooth (15% peak)"  : None,   # built below
#         "Natural (10% peak)" : None,
#         "Textured (5% peak)" : None,
#         "High-contrast"      : (np.random.rand(256,256) > 0.5).astype(np.uint8) * 255,
#     }

#     def make_peaked(size, frac, spread=40):
#         img  = np.random.randint(100, 100+spread, (size,size), dtype=np.uint8)
#         flat = img.flatten()
#         flat[:int(size*size*frac)] = 128
#         np.random.shuffle(flat)
#         return flat.reshape(size,size)

#     test_cases["Smooth (15% peak)"]  = make_peaked(256, 0.15)
#     test_cases["Natural (10% peak)"] = make_peaked(256, 0.10)
#     test_cases["Textured (5% peak)"] = make_peaked(256, 0.05)

#     for name, img in test_cases.items():
#         mean_ms, std_ms, cap, peak_px = measure_runtime(img, n=1, reps=5)
#         print(f"{name:>22}  {peak_px:>10,}  {cap:>16,}  "
#               f"{mean_ms:>9.2f}ms  {std_ms:>8.2f}ms")

#     # ── Section 3: Effect of n on runtime ────────────────────────────────────
#     print("\n" + "=" * 90)
#     print("  SECTION 3 — Effect of n (bits per peak pixel)  [256×256, 15% peak]")
#     print("=" * 90)
#     print(f"{'n':>5}  {'Capacity (bits)':>16}  {'Mean (ms)':>10}  "
#           f"{'Std (ms)':>9}  {'Time ratio vs n=1':>20}")
#     print_separator()

#     img256 = make_peaked(256, 0.15)
#     base_time = None
#     for nv in [1, 2, 3]:
#         mean_ms, std_ms, cap, _ = measure_runtime(img256, n=nv, reps=5)
#         if base_time is None:
#             base_time = mean_ms
#         ratio = mean_ms / base_time
#         print(f"{nv:>5}  {cap:>16,}  {mean_ms:>9.2f}ms  "
#               f"{std_ms:>8.2f}ms  {ratio:>18.2f}×")

#     # ── Section 4: Real images (if available) ────────────────────────────────
#     image_paths = {
#         'Car'        : 'car.png',
#         'Clocktower' : 'clocktower.png',
#         'Dusk'       : 'dusk.png',
#         'Forest'     : 'forest.png',
#         'Moon'       : 'moon.png',
#         'Train'      : 'train.png',
#     }

#     real_images = {k: cv2.imread(v, cv2.IMREAD_GRAYSCALE)
#                    for k, v in image_paths.items()
#                    if os.path.exists(v)}

#     if real_images:
#         print("\n" + "=" * 90)
#         print("  SECTION 4 — Real Images from Paper (n=1)")
#         print("=" * 90)
#         print(f"{'Image':>12}  {'Size':>10}  {'Peak pixels':>12}  "
#               f"{'Capacity (bits)':>16}  {'Mean (ms)':>10}  {'Std (ms)':>9}")
#         print_separator()

#         for name, img in real_images.items():
#             mean_ms, std_ms, cap, peak_px = measure_runtime(img, n=1, reps=5)
#             h, w = img.shape
#             print(f"{name:>12}  {w:>4}×{h:<5}  {peak_px:>12,}  "
#                   f"{cap:>16,}  {mean_ms:>9.2f}ms  {std_ms:>8.2f}ms")
#     else:
#         print("\n  (Place car.png / train.png / etc. in the same folder to see "
#               "results on the paper's actual images.)")

#     # ── Summary ───────────────────────────────────────────────────────────────
#     print("\n" + "=" * 90)
#     print("  COMPLEXITY SUMMARY")
#     print("=" * 90)
#     print("""
#   Time Complexity  :  O(n · N)
#       where  N = W × H  (total pixels)
#              n = bits embedded per peak pixel (1, 2, or 3)

#   The runtime is NOT uniform across images of the same size.
#   It depends on:
#     1. Peak pixel count  (h_P + h_PL + h_PR)  — the dominant factor
#        More pixels at the histogram peak  →  more loop iterations  →  slower
#     2. n (bits per pixel)  — scales capacity linearly; runtime barely changes
#        because the loop count stays the same; only bit-decode work increases
#     3. Zero-point distance  — affects capacity but not loop count

#   Practical implication:
#     A 256×256 "sky" image (tall, narrow histogram) embeds ~10× more bits
#     and takes ~10× longer than a 256×256 "textured" image of the same size.
# """)


















import numpy as np
import cv2
import time
import os

# ── Original Proposed Method (unchanged) ─────────────────────────────────────

def calc_hist(image):
    hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
    return hist

def find_main_peak(hist):
    return int(np.argmax(hist))

def find_zero_left(hist, peak):
    for i in range(peak - 1, -1, -1):
        if hist[i] == 0:
            return i
    return 0

def find_zero_right(hist, peak):
    for i in range(peak + 1, 256):
        if hist[i] == 0:
            return i
    return 255

def find_second_peak(hist, main_peak, side='left'):
    if side == 'left':
        sub_hist = hist[:main_peak]
        if len(sub_hist) == 0:
            return None
        return int(np.argmax(sub_hist))
    else:
        sub_hist = hist[main_peak+1:]
        if len(sub_hist) == 0:
            return None
        return int(main_peak + 1 + np.argmax(sub_hist))

def embed_in_peak(image, target_val, secret_data, n, direction, zero_point):
    capacity = (target_val - zero_point) if direction == -1 else (zero_point - target_val)
    max_embed = 2**n - 1
    effective_n = n
    if max_embed > capacity:
        bits = n
        while bits > 0 and (2**bits - 1) > capacity:
            bits -= 1
        effective_n = bits
        max_embed = 2**effective_n - 1
    if effective_n == 0:
        return image, secret_data, []
    overhead = []
    img_mod = image.copy()
    flat = img_mod.flatten()
    secret_idx = 0
    total_secret_length = len(secret_data)
    for i in range(len(flat)):
        if flat[i] == target_val and secret_idx + effective_n <= total_secret_length:
            bits_str = secret_data[secret_idx:secret_idx + effective_n]
            k = int(bits_str, 2)
            if k > max_embed:
                k = max_embed
            new_val = target_val + direction * k
            if direction == -1 and new_val < zero_point:
                new_val = zero_point
            if direction == 1 and new_val > zero_point:
                new_val = zero_point
            flat[i] = new_val
            overhead.append(k)
            secret_idx += effective_n
            if secret_idx >= total_secret_length:
                break
    return flat.reshape(img_mod.shape), secret_data[secret_idx:], overhead

def embed_plain_domain(image, secret_data, n):
    L = len(secret_data)
    part_len = L // 4
    hist = calc_hist(image)
    main_peak = find_main_peak(hist)
    z1 = find_zero_left(hist, main_peak)
    z2 = find_zero_right(hist, main_peak)
    mod_img = image.copy()
    mod_img, _, _ = embed_in_peak(mod_img, main_peak, secret_data[0:part_len],          n, -1, z1)
    mod_img, _, _ = embed_in_peak(mod_img, main_peak, secret_data[part_len:2*part_len], n,  1, z2)
    sl = find_second_peak(hist, main_peak, side='left')
    sr = find_second_peak(hist, main_peak, side='right')
    if sl is None: sl = z1
    if sr is None: sr = z2
    z3 = find_zero_left(hist, sl)
    z4 = find_zero_right(hist, sr)
    mod_img, _, _ = embed_in_peak(mod_img, sl, secret_data[2*part_len:3*part_len], n, -1, z3)
    mod_img, _, _ = embed_in_peak(mod_img, sr, secret_data[3*part_len:],           n,  1, z4)
    return mod_img

def calculate_embedding_capacity(image, n):
    hist = calc_hist(image)
    main_peak = find_main_peak(hist)
    z1 = find_zero_left(hist, main_peak)
    z2 = find_zero_right(hist, main_peak)
    def eff(avail):
        if (2**n - 1) > avail:
            return int(np.floor(np.log2(avail + 1))) if avail > 0 else 0
        return n
    cap = int(np.sum(image == main_peak)) * (eff(main_peak - z1) + eff(z2 - main_peak))
    sl = find_second_peak(hist, main_peak, 'left')
    sr = find_second_peak(hist, main_peak, 'right')
    if sl is not None:
        cap += int(np.sum(image == sl)) * eff(sl - find_zero_left(hist, sl))
    if sr is not None:
        cap += int(np.sum(image == sr)) * eff(find_zero_right(hist, sr) - sr)
    return cap

# ── Runtime Measurement ───────────────────────────────────────────────────────

def measure_time(image, n, reps=5):
    capacity = calculate_embedding_capacity(image, n)
    secret_length = (capacity // 2 // 4) * 4
    secret_bits = ''.join(np.random.choice(['0', '1'], secret_length).tolist())
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        embed_plain_domain(image, secret_bits, n)
        times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times)

# ── Main ──────────────────────────────────────────────────────────────────────

image_files = {
    'Car'        : 'car.png',
    'Clocktower' : 'clocktower.png',
    'Dusk'       : 'dusk.png',
    'Forest'     : 'forest.png',
    'Moon'       : 'moon.png',
    'Train'      : 'train.png',
}

available = {k: v for k, v in image_files.items() if os.path.exists(v)}
if not available:
    print("No images found.")
    exit()

print(f"\n{'Image':<14} {'n=1 (ms)':>10} {'n=2 (ms)':>10} {'n=3 (ms)':>10}")
print("-" * 46)
for name, path in available.items():
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    t1 = measure_time(img, n=1)
    t2 = measure_time(img, n=2)
    t3 = measure_time(img, n=3)
    print(f"{name:<14} {t1:>9.2f}ms {t2:>9.2f}ms {t3:>9.2f}ms")
print("-" * 46)

















# import numpy as np
# import cv2
# import time
# import os

# def calc_hist(image):
#     hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
#     return hist

# def find_main_peak(hist):
#     return int(np.argmax(hist))

# def find_zero_left(hist, peak):
#     for i in range(peak - 1, -1, -1):
#         if hist[i] == 0:
#             return i
#     return 0

# def find_zero_right(hist, peak):
#     for i in range(peak + 1, 256):
#         if hist[i] == 0:
#             return i
#     return 255

# def find_second_peak(hist, main_peak, side='left'):
#     if side == 'left':
#         sub_hist = hist[:main_peak]
#         if len(sub_hist) == 0:
#             return None
#         return int(np.argmax(sub_hist))
#     else:
#         sub_hist = hist[main_peak+1:]
#         if len(sub_hist) == 0:
#             return None
#         return int(main_peak + 1 + np.argmax(sub_hist))

# def embed_in_peak(image, target_val, secret_data, n, direction, zero_point):
#     capacity = (target_val - zero_point) if direction == -1 else (zero_point - target_val)
#     max_embed = 2**n - 1
#     effective_n = n
#     if max_embed > capacity:
#         bits = n
#         while bits > 0 and (2**bits - 1) > capacity:
#             bits -= 1
#         effective_n = bits
#         max_embed = 2**effective_n - 1
#     if effective_n == 0:
#         return image, secret_data, []
#     overhead = []
#     img_mod = image.copy()
#     flat = img_mod.flatten()
#     secret_idx = 0
#     total_secret_length = len(secret_data)
#     for i in range(len(flat)):
#         if flat[i] == target_val and secret_idx + effective_n <= total_secret_length:
#             bits_str = secret_data[secret_idx:secret_idx + effective_n]
#             k = int(bits_str, 2)
#             if k > max_embed:
#                 k = max_embed
#             new_val = target_val + direction * k
#             if direction == -1 and new_val < zero_point:
#                 new_val = zero_point
#             if direction == 1 and new_val > zero_point:
#                 new_val = zero_point
#             flat[i] = new_val
#             overhead.append(k)
#             secret_idx += effective_n
#             if secret_idx >= total_secret_length:
#                 break
#     return flat.reshape(img_mod.shape), secret_data[secret_idx:], overhead

# def embed_plain_domain(image, secret_data, n):
#     L = len(secret_data)
#     part_len = L // 4
#     hist = calc_hist(image)
#     main_peak = find_main_peak(hist)
#     z1 = find_zero_left(hist, main_peak)
#     z2 = find_zero_right(hist, main_peak)
#     mod_img = image.copy()
#     mod_img, _, _ = embed_in_peak(mod_img, main_peak, secret_data[0:part_len],           n, -1, z1)
#     mod_img, _, _ = embed_in_peak(mod_img, main_peak, secret_data[part_len:2*part_len],  n,  1, z2)
#     sl = find_second_peak(hist, main_peak, 'left')
#     sr = find_second_peak(hist, main_peak, 'right')
#     if sl is None: sl = z1
#     if sr is None: sr = z2
#     z3 = find_zero_left(hist, sl)
#     z4 = find_zero_right(hist, sr)
#     mod_img, _, _ = embed_in_peak(mod_img, sl, secret_data[2*part_len:3*part_len], n, -1, z3)
#     mod_img, _, _ = embed_in_peak(mod_img, sr, secret_data[3*part_len:],           n,  1, z4)
#     return mod_img

# def get_capacity(image, n):
#     hist = calc_hist(image)
#     main_peak = find_main_peak(hist)
#     z1 = find_zero_left(hist, main_peak)
#     z2 = find_zero_right(hist, main_peak)
#     def eff(avail):
#         return int(np.floor(np.log2(avail + 1))) if (2**n - 1) > avail and avail > 0 else (0 if avail == 0 else n)
#     cap = int(np.sum(image == main_peak)) * (eff(main_peak - z1) + eff(z2 - main_peak))
#     sl = find_second_peak(hist, main_peak, 'left')
#     sr = find_second_peak(hist, main_peak, 'right')
#     if sl is not None:
#         cap += int(np.sum(image == sl)) * eff(sl - find_zero_left(hist, sl))
#     if sr is not None:
#         cap += int(np.sum(image == sr)) * eff(find_zero_right(hist, sr) - sr)
#     return cap

# def measure_time(image, n, reps=5):
#     capacity = get_capacity(image, n)
#     secret_length = (capacity // 2 // 4) * 4
#     secret_bits = ''.join(np.random.choice(['0', '1'], secret_length).tolist())
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_plain_domain(image, secret_bits, n)
#         times.append((time.perf_counter() - t0) * 1000)
#     return np.mean(times)

# # ── Main ──────────────────────────────────────────────────────────────────────

# image_files = {
#     'Car'        : 'car.png',
#     'Clocktower' : 'clocktower.png',
#     'Dusk'       : 'dusk.png',
#     'Forest'     : 'forest.png',
#     'Moon'       : 'moon.png',
#     'Train'      : 'train.png',
# }

# images = {}
# for name, path in image_files.items():
#     if os.path.exists(path):
#         img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if img is not None:
#             images[name] = img

# if not images:
#     print("No images found. Place car.png, clocktower.png, etc. in the same folder.")
#     exit()

# print(f"\n{'Image':<14} {'n=1 (ms)':>10} {'n=2 (ms)':>10} {'n=3 (ms)':>10}")
# print("-" * 46)
# for name, img in images.items():
#     t1 = measure_time(img, n=1)
#     t2 = measure_time(img, n=2)
#     t3 = measure_time(img, n=3)
#     print(f"{name:<14} {t1:>9.2f}  {t2:>9.2f}  {t3:>9.2f}")
# print("-" * 46)





















# # // Tanwar et

# import numpy as np
# import time
# import os
# from PIL import Image
# from skimage import exposure

# # ── Original Method One (unchanged) ──────────────────────────────────────────

# def process_image(path):
#     cover = np.array(Image.open(path).convert('L'), dtype=np.uint8)
#     H, W = cover.shape
#     ie = (exposure.equalize_hist(cover) * 255).astype(np.uint8)
#     hist = np.bincount(ie.ravel(), minlength=256)
#     zeros = np.where(hist == 0)[0]
#     candidates = []
#     for z in zeros:
#         if z + 1 < 256 and hist[z + 1] > 0:
#             candidates.append((z, z + 1))
#         if z - 1 >= 0 and hist[z - 1] > 0:
#             candidates.append((z, z - 1))
#     if not candidates:
#         return
#     Zk, Pk = max(candidates, key=lambda pair: hist[pair[1]])
#     EC = hist[Pk]
#     stamped = ie.astype(int).copy()
#     if Pk < Zk:
#         mask = (stamped > Pk) & (stamped <= Zk)
#         stamped[mask] += 1
#     else:
#         mask = (stamped >= Zk) & (stamped < Pk)
#         stamped[mask] -= 1
#     payload = np.random.randint(0, 2, size=EC, dtype=np.uint8)
#     stego_flat = stamped.ravel()
#     bit_idx = 0
#     for i in range(stego_flat.size):
#         if stego_flat[i] == Pk and bit_idx < EC:
#             if payload[bit_idx] == 1:
#                 stego_flat[i] += 1
#             bit_idx += 1
#     stego = stego_flat.reshape(H, W).astype(np.uint8)
#     return stego

# # ── Runtime Measurement ───────────────────────────────────────────────────────

# def measure_time(path, reps=5):
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         process_image(path)
#         times.append((time.perf_counter() - t0) * 1000)
#     return np.mean(times)

# # ── Main ──────────────────────────────────────────────────────────────────────

# image_files = {
#     'Car'        : 'car.png',
#     'Clocktower' : 'clocktower.png',
#     'Dusk'       : 'dusk.png',
#     'Forest'     : 'forest.png',
#     'Moon'       : 'moon.png',
#     'Train'      : 'train.png',
# }

# available = {k: v for k, v in image_files.items() if os.path.exists(v)}
# if not available:
#     print("No images found.")
#     exit()

# print(f"\n{'Image':<14} {'Time (ms)':>10}")
# print("-" * 26)
# for name, path in available.items():
#     t = measure_time(path)
#     print(f"{name:<14} {t:>9.2f}ms")
# print("-" * 26)














# S.kumar.et.l



# import numpy as np
# import cv2
# import time
# import os

# # ── Original Method Three (unchanged) ────────────────────────────────────────

# def hist_plot(image):
#     hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
#     return hist

# def format_data(data_list, n):
#     dec_arr = []
#     rem = len(data_list) % n
#     if rem:
#         data_list = np.concatenate((np.zeros(n - rem, dtype=int), data_list))
#     for i in range(0, len(data_list), n):
#         chunk = data_list[i:i+n]
#         dec_arr.append(int("".join(map(str, chunk)), 2))
#     return dec_arr

# def find_overflow(image, z, n, left=0):
#     o = []
#     shift = 2**n - 1
#     values = list(range(z-shift+1, z+1)) if left else list(range(z, z+shift))
#     shape = int(np.ceil(np.log2(image.shape[0])))
#     for i in range(image.shape[0]):
#         for j in range(image.shape[1]):
#             if image[i, j] in values:
#                 pix = list(map(int, bin(image[i,j])[2:].zfill(8)))
#                 row = list(map(int, bin(i)[2:].zfill(shape)))
#                 col = list(map(int, bin(j)[2:].zfill(shape)))
#                 o.extend(pix + row + col)
#     return o

# def mark_image(image, data_list, p, dirn, start_index=0):
#     img_flat = image.flatten()
#     ptr = 0
#     last_marked = 0
#     for i in range(start_index, len(img_flat)):
#         if img_flat[i] == p and ptr < len(data_list):
#             img_flat[i] += data_list[ptr] * dirn
#             last_marked = i
#             ptr += 1
#             if ptr >= len(data_list):
#                 break
#     return img_flat.reshape(image.shape), last_marked

# def affine_cipher_image(image, a=5, b=7, m=256):
#     return np.uint8((a * image + b) % m)

# def find_adjacent_peaks(hist, main_peak):
#     left_hist = hist[:main_peak]
#     right_hist = hist[main_peak+1:]
#     p1_left  = np.argmax(left_hist)  if left_hist.size  else 0
#     p1_right = main_peak + 1 + np.argmax(right_hist) if right_hist.size else 255
#     return p1_left, p1_right

# def find_min_left(hist, peak):
#     left_hist = hist[:peak]
#     return int(np.argmin(left_hist)) if left_hist.size else 0

# def find_min_right(hist, peak):
#     right_hist = hist[peak+1:]
#     return int(peak + 1 + np.argmin(right_hist)) if right_hist.size else 255

# def embedding_capacity(image, n):
#     hist = hist_plot(image)
#     p = int(np.argmax(hist))
#     p_left, p_right = find_adjacent_peaks(hist, p)
#     return int(np.sum(image == p_left)*n + np.sum(image == p_right)*n)

# def embed_data(image, secret_data, n, FLAG_SIZE=20):
#     hist = hist_plot(image)
#     p1 = int(np.argmax(hist))
#     p1_left, p1_right = find_adjacent_peaks(hist, p1)
#     z1_left  = find_min_left(hist, p1_left)
#     z1_right = find_min_right(hist, p1_right)
#     shift = 2**n - 1
#     marked = image.copy()
#     marked[(marked > p1_right) & (marked <= z1_right)] += shift
#     marked[(marked < p1_left)  & (marked >= z1_left)]  -= shift
#     o1_left  = find_overflow(image, z1_left,  n, left=1)
#     o1_right = find_overflow(image, z1_right, n, left=0)
#     half = len(secret_data) // 2
#     sL = np.array(list(map(int, secret_data[:half])))
#     sR = np.array(list(map(int, secret_data[half:])))
#     dL = format_data(sL, n)
#     dR = format_data(sR, n)
#     plain_marked, _ = mark_image(marked, dR, p1_right,  1)
#     plain_marked, _ = mark_image(plain_marked, dL, p1_left, -1)
#     encrypted_image  = affine_cipher_image(plain_marked)
#     hist2 = hist_plot(encrypted_image)
#     p2 = int(np.argmax(hist2))
#     p2_left, p2_right = find_adjacent_peaks(hist2, p2)
#     z2_left  = find_min_left(hist2, p2_left)
#     z2_right = find_min_right(hist2, p2_right)
#     encrypted_marked = encrypted_image.copy()
#     encrypted_marked[(encrypted_marked > p2_right) & (encrypted_marked <= z2_right)] += 1
#     encrypted_marked[(encrypted_marked < p2_left)  & (encrypted_marked >= z2_left)]  -= 1
#     flag = [1] * FLAG_SIZE
#     oL = format_data(np.array(o1_left  + flag), 1)
#     oR = format_data(np.array(o1_right + flag), 1)
#     encrypted_marked, _ = mark_image(encrypted_marked, oR, p2_right,  1)
#     encrypted_marked, _ = mark_image(encrypted_marked, oL, p2_left,  -1)
#     return encrypted_marked, plain_marked

# # ── Runtime Measurement ───────────────────────────────────────────────────────

# def measure_time(path, n, reps=5):
#     img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#     ec = embedding_capacity(img, n)
#     if ec % 2 != 0:
#         ec -= 1
#     secret = "".join(map(str, np.random.randint(0, 2, ec)))
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_data(img, secret, n)
#         times.append((time.perf_counter() - t0) * 1000)
#     return np.mean(times)

# # ── Main ──────────────────────────────────────────────────────────────────────

# image_files = {
#     'Car'        : 'car.png',
#     'Clocktower' : 'clocktower.png',
#     'Dusk'       : 'dusk.png',
#     'Forest'     : 'forest.png',
#     'Moon'       : 'moon.png',
#     'Train'      : 'train.png',
# }

# available = {k: v for k, v in image_files.items() if os.path.exists(v)}
# if not available:
#     print("No images found.")
#     exit()

# print(f"\n{'Image':<14} {'n=1 (ms)':>10} {'n=2 (ms)':>10} {'n=3 (ms)':>10}")
# print("-" * 46)
# for name, path in available.items():
#     t1 = measure_time(path, n=1)
#     t2 = measure_time(path, n=2)
#     t3 = measure_time(path, n=3)
#     print(f"{name:<14} {t1:>9.2f}ms {t2:>9.2f}ms {t3:>9.2f}ms")
# print("-" * 46)







# import numpy as np
# import time
# import os
# from PIL import Image

# # ── Original Method (unchanged) ───────────────────────────────────────────────

# def med_predictor(I: np.ndarray) -> np.ndarray:
#     H, W = I.shape
#     I_hat = np.zeros_like(I, dtype=int)
#     padded = np.pad(I, ((1, 0), (1, 0)), mode='constant', constant_values=0)
#     for i in range(H):
#         for j in range(W):
#             a = padded[i + 1, j]
#             b = padded[i,     j + 1]
#             c = padded[i,     j]
#             if c >= max(a, b):
#                 I_hat[i, j] = min(a, b)
#             elif c <= min(a, b):
#                 I_hat[i, j] = max(a, b)
#             else:
#                 I_hat[i, j] = a + b - c
#     return I_hat

# def embed_with_capacity(cover_path: str, ec: int, t: int = 1):
#     img = Image.open(cover_path).convert('L')
#     I = np.array(img, dtype=int)
#     if ec == 0:
#         return I.astype(np.uint8), I.astype(np.uint8), 0
#     I_hat = med_predictor(I)
#     E = I - I_hat
#     vals, cnts = np.unique(E, return_counts=True)
#     P = vals[np.argmax(cnts)]
#     H, W = I.shape
#     positions = [
#         (i, j)
#         for i in range(1, H-1)
#         for j in range(1, W-1)
#         if E[i, j] == P
#     ]
#     neighbour_coords = []
#     for i, j in positions:
#         neighbour_coords.extend([(i-1,j),(i,j-1),(i+1,j),(i,j+1)])
#     secret_bits = np.random.randint(0, 2, size=ec).tolist()
#     bit_iter = iter(secret_bits)
#     bits_embedded = 0
#     E_prime = E.copy()
#     for ni, nj in neighbour_coords:
#         if bits_embedded >= ec:
#             break
#         try:
#             b0 = next(bit_iter)
#         except StopIteration:
#             break
#         bits_embedded += 1
#         if bits_embedded < ec:
#             b1 = next(bit_iter)
#             bits_embedded += 1
#         else:
#             b1 = 0
#         cleared = E[ni, nj] - (E[ni, nj] % (2*t))
#         E_prime[ni, nj] = cleared + (b0 + 2*b1)
#     I_prime = np.clip(I_hat + E_prime, 0, 255).astype(np.uint8)
#     return I.astype(np.uint8), I_prime, bits_embedded

# # ── Runtime Measurement ───────────────────────────────────────────────────────

# def measure_time(cover_path, ec, reps=5):
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_with_capacity(cover_path, ec)
#         times.append((time.perf_counter() - t0) * 1000)
#     return np.mean(times)

# # ── Main ──────────────────────────────────────────────────────────────────────

# image_files = {
#     'Car'        : ('car.png',        16225),
#     'Clocktower' : ('clocktower.png', 24573),
#     'Dusk'       : ('dusk.png',       26478),
#     'Forest'     : ('forest.png',     25678),
#     'Moon'       : ('moon.png',       42758),
#     'Train'      : ('train.png',      20458),
# }

# available = {k: v for k, v in image_files.items() if os.path.exists(v[0])}

# if not available:
#     print("No images found.")
#     exit()

# print(f"\n{'Image':<14} {'Time (ms)':>10}")
# print("-" * 26)
# for name, (path, ec) in available.items():
#     t = measure_time(path, ec)
#     print(f"{name:<14} {t:>9.2f}ms")
# print("-" * 26)











# chadir

# #!/usr/bin/env python3
# """
# Runtime measurement for MED-predictor reversible data-hiding (Paper 2).
# Times the embedding at the published per-image capacity.
# """
# import numpy as np
# from PIL import Image
# import time
# import os

# # ── Original MED predictor (unchanged) ───────────────────────────────────────
# def med_predictor(I: np.ndarray) -> np.ndarray:
#     H, W = I.shape
#     I_hat = np.zeros_like(I, dtype=int)
#     padded = np.pad(I, ((1, 0), (1, 0)), mode='constant', constant_values=0)
#     for i in range(H):
#         for j in range(W):
#             a = padded[i + 1, j]
#             b = padded[i,     j + 1]
#             c = padded[i,     j]
#             if c >= max(a, b):
#                 I_hat[i, j] = min(a, b)
#             elif c <= min(a, b):
#                 I_hat[i, j] = max(a, b)
#             else:
#                 I_hat[i, j] = a + b - c
#     return I_hat


# # ── Embedding (ndarray-input variant for fair timing, file I/O excluded) ─────
# def embed_from_array(I: np.ndarray, ec: int, t: int = 1):
#     if ec == 0:
#         return I.astype(np.uint8), 0

#     I_hat = med_predictor(I)
#     E = I - I_hat

#     vals, cnts = np.unique(E, return_counts=True)
#     P = vals[np.argmax(cnts)]

#     H, W = I.shape
#     positions = [
#         (i, j)
#         for i in range(1, H - 1)
#         for j in range(1, W - 1)
#         if E[i, j] == P
#     ]

#     neighbour_coords = []
#     for i, j in positions:
#         neighbour_coords.extend([(i - 1, j), (i, j - 1),
#                                  (i + 1, j), (i, j + 1)])

#     secret_bits = np.random.randint(0, 2, size=ec).tolist()
#     bit_iter = iter(secret_bits)
#     bits_embedded = 0

#     E_prime = E.copy()
#     for ni, nj in neighbour_coords:
#         if bits_embedded >= ec:
#             break
#         try:
#             b0 = next(bit_iter)
#         except StopIteration:
#             break
#         bits_embedded += 1

#         if bits_embedded < ec:
#             b1 = next(bit_iter)
#             bits_embedded += 1
#         else:
#             b1 = 0

#         cleared = E[ni, nj] - (E[ni, nj] % (2 * t))
#         E_prime[ni, nj] = cleared + (b0 + 2 * b1)

#     I_prime = I_hat + E_prime
#     I_prime = np.clip(I_prime, 0, 255).astype(np.uint8)
#     return I_prime, bits_embedded


# # ── Runtime measurement ──────────────────────────────────────────────────────
# def measure_time(image: np.ndarray, ec: int, reps: int = 3) -> float:
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_from_array(image, ec)
#         times.append((time.perf_counter() - t0) * 1000)
#     return float(np.mean(times))


# # ── Main ─────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     capacities = {
#         "car.png":        16225,
#         "clocktower.png": 24573,
#         "dusk.png":       26478,
#         "forest.png":     25678,
#         "moon.png":       42758,
#         "train.png":      20458,
#     }

#     available = {k: v for k, v in capacities.items() if os.path.exists(k)}
#     if not available:
#         print("No images found.")
#         exit()

#     print(f"\n{'Image':<14} {'Capacity':>10} {'Time (ms)':>14}")
#     print("-" * 42)
#     for name, ec in available.items():
#         img = np.array(Image.open(name).convert('L'), dtype=int)
#         t = measure_time(img, ec)
#         print(f"{name:<14} {ec:>10} {t:>12.2f}ms")
#     print("-" * 42)














# #chengtahuang

# #!/usr/bin/env python3
# """
# Runtime measurement for two-layer FLE + SLE predictor RDH (Paper 3).
# Times the embedding for n = 1, 2, 3 bit-planes split, matching the
# n=1/n=2/n=3 table style of the reference (Paper 1) timing script.
# """
# import numpy as np
# from PIL import Image
# import time
# import os

# # ── Original code (unchanged) ────────────────────────────────────────────────
# def load_image(path):
#     img = Image.open(path).convert('L')
#     return np.array(img, dtype=np.uint8)


# def predictor(img, i, j):
#     h, w = img.shape
#     neighbors = []
#     for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
#         ni, nj = i + di, j + dj
#         if 0 <= ni < h and 0 <= nj < w:
#             neighbors.append(int(img[ni, nj]))
#     return sum(neighbors) // len(neighbors) if neighbors else 0


# def embed(cover, n=3):
#     h, w = cover.shape
#     msb = cover >> n
#     lsb = cover & ((1 << n) - 1)

#     black_mask = ((np.indices((h, w)).sum(axis=0) & 1) == 0)
#     white_mask = ~black_mask

#     stego_msb = msb.copy()
#     stego_lsb = lsb.copy()
#     ec = 0

#     # First layer (MSB)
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
#                     if e_msb[i, j] == 0:
#                         ec += 1
#                     elif e_msb[i, j] < 0:
#                         stego_msb[i, j] = msb[i, j] - 1

#     # Second layer (LSB)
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
#                         ec += 1
#                     elif e_lsb[i, j] > 0:
#                         stego_lsb[i, j] = lsb[i, j] + 1

#     stego = ((stego_msb << n) | stego_lsb).astype(np.uint8)
#     return stego, ec


# # ── Runtime measurement ──────────────────────────────────────────────────────
# def measure_time(image: np.ndarray, n: int, reps: int = 3) -> float:
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed(image, n=n)
#         times.append((time.perf_counter() - t0) * 1000)
#     return float(np.mean(times))


# # ── Main ─────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     image_files = {
#         'Car':        'car.png',
#         'Clocktower': 'clocktower.png',
#         'Dusk':       'dusk.png',
#         'Forest':     'forest.png',
#         'Moon':       'moon.png',
#         'Train':      'train.png',
#     }

#     available = {k: v for k, v in image_files.items() if os.path.exists(v)}
#     if not available:
#         print("No images found.")
#         exit()

#     print(f"\n{'Image':<14} {'n=1 (ms)':>12} {'n=2 (ms)':>12} {'n=3 (ms)':>12}")
#     print("-" * 52)
#     for name, path in available.items():
#         img = load_image(path)
#         t1 = measure_time(img, n=1)
#         t2 = measure_time(img, n=2)
#         t3 = measure_time(img, n=3)
#         print(f"{name:<14} {t1:>11.2f}ms {t2:>11.2f}ms {t3:>11.2f}ms")
#     print("-" * 52)












# #junxiang


# #!/usr/bin/env python3
# """
# Runtime measurement for histogram-shifting RDH after equalization (Paper 4).
# The original `process_image` mixes embedding with metrics (PSNR/SSIM/NCC/POSP).
# For timing we strip those out and time only the equalize + zero-peak pair +
# shift + embed pipeline.
# """
# import numpy as np
# from PIL import Image
# from skimage import exposure
# import time
# import os


# # ── Embedding-only pipeline (extracted from process_image, metrics removed) ──
# def embed_only(cover: np.ndarray):
#     H, W = cover.shape

#     # 1) histogram equalization
#     ie_float = exposure.equalize_hist(cover)
#     ie = (ie_float * 255).astype(np.uint8)

#     # 2) histogram of the equalized image
#     hist = np.bincount(ie.ravel(), minlength=256)

#     # 3) zero-bins Zk and adjacent peaks Pk
#     zeros = np.where(hist == 0)[0]
#     candidates = []
#     for z in zeros:
#         if z + 1 < 256 and hist[z + 1] > 0:
#             candidates.append((z, z + 1))
#         if z - 1 >= 0 and hist[z - 1] > 0:
#             candidates.append((z, z - 1))
#     if not candidates:
#         raise RuntimeError("No zero–peak pairs found")
#     Zk, Pk = max(candidates, key=lambda pair: hist[pair[1]])

#     EC = int(hist[Pk])

#     # 4) histogram shifting
#     stamped = ie.astype(int).copy()
#     if Pk < Zk:
#         mask = (stamped > Pk) & (stamped <= Zk)
#         stamped[mask] += 1
#     else:
#         mask = (stamped >= Zk) & (stamped < Pk)
#         stamped[mask] -= 1

#     # 5) embed random payload bits
#     payload = np.random.randint(0, 2, size=EC, dtype=np.uint8)
#     stego_flat = stamped.ravel()
#     bit_idx = 0
#     for i in range(stego_flat.size):
#         if stego_flat[i] == Pk and bit_idx < EC:
#             if payload[bit_idx] == 1:
#                 stego_flat[i] += 1
#             bit_idx += 1

#     stego = stego_flat.reshape(H, W).astype(np.uint8)
#     return stego, EC


# # ── Runtime measurement ──────────────────────────────────────────────────────
# def measure_time(image: np.ndarray, reps: int = 5) -> float:
#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_only(image)
#         times.append((time.perf_counter() - t0) * 1000)
#     return float(np.mean(times))


# # ── Main ─────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     image_files = {
#         'Car':        'car.png',
#         'Clocktower': 'clocktower.png',
#         'Dusk':       'dusk.png',
#         'Forest':     'forest.png',
#         'Moon':       'moon.png',
#         'Train':      'train.png',
#     }

#     available = {k: v for k, v in image_files.items() if os.path.exists(v)}
#     if not available:
#         print("No images found.")
#         exit()

#     print(f"\n{'Image':<14} {'Time (ms)':>14}")
#     print("-" * 30)
#     for name, path in available.items():
#         img = np.array(Image.open(path).convert('L'), dtype=np.uint8)
#         t = measure_time(img)
#         print(f"{name:<14} {t:>12.2f}ms")
#     print("-" * 30)
































# Tanwar

# #!/usr/bin/env python3
# """
# Runtime measurement for hybrid-predictor watermark embedding (Paper 5).
# Times the two-pass adaptive embedding with a payload of half the pixel count,
# matching the original script's payload sizing.
# """
# import numpy as np
# import cv2
# from collections import Counter
# import time
# import os
# from typing import Tuple, List


# # ── Original hybrid predictor (unchanged) ────────────────────────────────────
# def hybrid_predictor(img: np.ndarray,
#                      coords: List[Tuple[int, int]]
#                      ) -> Tuple[np.ndarray, np.ndarray]:
#     h, w = img.shape
#     pred    = np.zeros((h, w), dtype=int)
#     var_ctx = np.zeros((h, w), dtype=float)

#     for i, j in coords:
#         ctx = np.array([
#             img[i - 1, j], img[i, j + 1],
#             img[i + 1, j], img[i, j - 1]
#         ], dtype=float)

#         v = ctx.var(ddof=1) * 4 / 3
#         var_ctx[i, j] = v

#         if v <= 10:
#             p = int(ctx.mean())
#         elif v <= 20:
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


# # ── Original embedding (unchanged) ───────────────────────────────────────────
# def embed_watermark(cover: np.ndarray,
#                     message_bits: np.ndarray
#                     ) -> Tuple[np.ndarray, int]:
#     wm = cover.copy().astype(int)
#     h, w = wm.shape

#     coords1 = [(i, j) for i in range(1, h - 1) for j in range(1, w - 1)
#                if (i + j) % 2 == 0]
#     coords2 = [(i, j) for i in range(1, h - 1) for j in range(1, w - 1)
#                if (i + j) % 2 == 1]

#     total_embedded = 0
#     bit_idx = 0
#     nbits = len(message_bits)

#     for coords in (coords1, coords2):
#         pred, var_ctx = hybrid_predictor(wm, coords)
#         errors = [(i, j, wm[i, j] - pred[i, j], var_ctx[i, j]) for (i, j) in coords]
#         errors.sort(key=lambda x: x[3])

#         e_vals = [e for (_, _, e, _) in errors]
#         hist = Counter(e_vals)
#         min_e, max_e = min(e_vals), max(e_vals)

#         tneg, tpos = 0, 0
#         cap = hist.get(0, 0)

#         while cap < (nbits - total_embedded) and (tneg > min_e or tpos < max_e):
#             if tneg > min_e:
#                 tneg -= 1
#             if cap < (nbits - total_embedded) and tpos < max_e:
#                 tpos += 1
#             cap = sum(hist.get(e, 0) for e in range(tneg, tpos + 1))

#         for i, j, e, _ in errors:
#             if bit_idx >= nbits:
#                 break
#             if tneg <= e <= tpos:
#                 b = int(message_bits[bit_idx])
#                 e2 = 2 * e + b
#                 wm[i, j] = pred[i, j] + e2
#                 total_embedded += 1
#                 bit_idx += 1
#             else:
#                 if e > tpos:
#                     wm[i, j] = pred[i, j] + e + tpos + 1
#                 elif e < tneg:
#                     wm[i, j] = pred[i, j] + e + tneg

#         if bit_idx >= nbits:
#             break

#     wm = np.clip(wm, 0, 255).astype(np.uint8)
#     return wm, total_embedded


# # ── Runtime measurement ──────────────────────────────────────────────────────
# def measure_time(image: np.ndarray, reps: int = 3) -> float:
#     total_pixels = image.size
#     payload_len = total_pixels // 2
#     payload = np.random.randint(0, 2, size=payload_len, dtype=np.uint8)

#     times = []
#     for _ in range(reps):
#         t0 = time.perf_counter()
#         embed_watermark(image, payload)
#         times.append((time.perf_counter() - t0) * 1000)
#     return float(np.mean(times))


# # ── Main ─────────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     image_files = {
#         'Car':        'car.png',
#         'Clocktower': 'clocktower.png',
#         'Dusk':       'dusk.png',
#         'Forest':     'forest.png',
#         'Moon':       'moon.png',
#         'Train':      'train.png',
#     }

#     available = {k: v for k, v in image_files.items() if os.path.exists(v)}
#     if not available:
#         print("No images found.")
#         exit()

#     print(f"\n{'Image':<14} {'Time (ms)':>14}")
#     print("-" * 30)
#     for name, path in available.items():
#         img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
#         if img is None:
#             print(f"  → could not load {path}, skipping")
#             continue
#         t = measure_time(img)
#         print(f"{name:<14} {t:>12.2f}ms")
#     print("-" * 30)








#Sk kumar


#!/usr/bin/env python3
"""
Runtime measurement for two-domain (plain + encrypted) histogram-shifting
RDH with affine cipher (Paper 6). Times the full embed_data pipeline for
n = 1, 2, 3 bits/peak, matching the n=1/n=2/n=3 table style of Paper 1.
"""
import numpy as np
import cv2
import time
import os
from typing import List, Tuple

# ── Original helpers (unchanged) ─────────────────────────────────────────────
def hist_plot(image: np.ndarray):
    hist, _ = np.histogram(image.flatten(), bins=256, range=[0, 256])
    return hist


def format_data(data_list: np.ndarray, n: int):
    dec_arr = []
    rem = len(data_list) % n
    if rem:
        data_list = np.concatenate((np.zeros(n - rem, dtype=int), data_list))
    for i in range(0, len(data_list), n):
        chunk = data_list[i: i + n]
        dec_arr.append(int("".join(map(str, chunk)), 2))
    return dec_arr


def find_overflow(image, z, n, left=0):
    o = []
    shift = 2 ** n - 1
    if left:
        values = list(range(z - shift + 1, z + 1))
    else:
        values = list(range(z, z + shift))
    shape = int(np.ceil(np.log2(image.shape[0])))
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            if image[i, j] in values:
                pix = list(map(int, bin(image[i, j])[2:].zfill(8)))
                row = list(map(int, bin(i)[2:].zfill(shape)))
                col = list(map(int, bin(j)[2:].zfill(shape)))
                o.extend(pix + row + col)
    return o


def mark_image(image, data_list, p, dirn, start_index=0):
    img_flat = image.flatten()
    ptr = 0
    last_marked = 0
    for i in range(start_index, len(img_flat)):
        if img_flat[i] == p and ptr < len(data_list):
            img_flat[i] += data_list[ptr] * dirn
            last_marked = i
            ptr += 1
            if ptr >= len(data_list):
                break
    return img_flat.reshape(image.shape), last_marked


def affine_cipher_image(image, a=5, b=7, m=256):
    return np.uint8((a * image + b) % m)


def find_adjacent_peaks(hist, main_peak):
    left_hist = hist[:main_peak]
    right_hist = hist[main_peak + 1:]
    p1_left = np.argmax(left_hist) if left_hist.size else 0
    p1_right = main_peak + 1 + np.argmax(right_hist) if right_hist.size else 255
    return p1_left, p1_right


def find_min_left(hist, peak):
    left_hist = hist[:peak]
    return int(np.argmin(left_hist)) if left_hist.size else 0


def find_min_right(hist, peak):
    right_hist = hist[peak + 1:]
    return int(peak + 1 + np.argmin(right_hist)) if right_hist.size else 255


def embedding_capacity(image: np.ndarray, n: int) -> int:
    hist = hist_plot(image)
    p = int(np.argmax(hist))
    p_left, p_right = find_adjacent_peaks(hist, p)
    cap_left = int(np.sum(image == p_left) * n)
    cap_right = int(np.sum(image == p_right) * n)
    return cap_left + cap_right


def embed_data(image: np.ndarray, secret_data: str, n: int, FLAG_SIZE: int = 20):
    # 1) plain-domain shift & embed
    hist = hist_plot(image)
    p1 = int(np.argmax(hist))
    p1_left, p1_right = find_adjacent_peaks(hist, p1)
    z1_left = find_min_left(hist, p1_left)
    z1_right = find_min_right(hist, p1_right)
    shift = 2 ** n - 1

    marked = image.copy()
    marked[(marked > p1_right) & (marked <= z1_right)] += shift
    marked[(marked < p1_left) & (marked >= z1_left)] -= shift

    o1_left = find_overflow(image, z1_left, n, left=1)
    o1_right = find_overflow(image, z1_right, n, left=0)

    half = len(secret_data) // 2
    sL = np.array(list(map(int, secret_data[:half])))
    sR = np.array(list(map(int, secret_data[half:])))
    dL = format_data(sL, n)
    dR = format_data(sR, n)

    plain_marked, _ = mark_image(marked, dR, p1_right, 1)
    plain_marked, _ = mark_image(plain_marked, dL, p1_left, -1)

    # 2) encrypted-domain overhead
    encrypted_image = affine_cipher_image(plain_marked)
    hist2 = hist_plot(encrypted_image)
    p2 = int(np.argmax(hist2))
    p2_left, p2_right = find_adjacent_peaks(hist2, p2)
    z2_left = find_min_left(hist2, p2_left)
    z2_right = find_min_right(hist2, p2_right)

    encrypted_marked = encrypted_image.copy()
    encrypted_marked[(encrypted_marked > p2_right) & (encrypted_marked <= z2_right)] += 1
    encrypted_marked[(encrypted_marked < p2_left)  & (encrypted_marked >= z2_left)]  -= 1

    flag = [1] * FLAG_SIZE
    overhead_left  = o1_left  + flag
    overhead_right = o1_right + flag
    oL = format_data(np.array(overhead_left),  1)
    oR = format_data(np.array(overhead_right), 1)

    encrypted_marked, _ = mark_image(encrypted_marked, oR, p2_right, 1)
    encrypted_marked, _ = mark_image(encrypted_marked, oL, p2_left, -1)

    return encrypted_marked, plain_marked


# ── Runtime measurement ──────────────────────────────────────────────────────
def measure_time(image: np.ndarray, n: int, reps: int = 3) -> float:
    ec = embedding_capacity(image, n)
    if ec % 2 != 0:
        ec -= 1
    bits = np.random.randint(0, 2, ec)
    secret = "".join(map(str, bits))

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        embed_data(image, secret, n)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(times))


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    image_files = {
        'Car':        'car.png',
        'Clocktower': 'clocktower.png',
        'Dusk':       'dusk.png',
        'Forest':     'forest.png',
        'Moon':       'moon.png',
        'Train':      'train.png',
    }

    available = {k: v for k, v in image_files.items() if os.path.exists(v)}
    if not available:
        print("No images found.")
        exit()

    print(f"\n{'Image':<14} {'n=1 (ms)':>12} {'n=2 (ms)':>12} {'n=3 (ms)':>12}")
    print("-" * 52)
    for name, path in available.items():
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  → could not load {path}, skipping")
            continue
        t1 = measure_time(img, n=1)
        t2 = measure_time(img, n=2)
        t3 = measure_time(img, n=3)
        print(f"{name:<14} {t1:>11.2f}ms {t2:>11.2f}ms {t3:>11.2f}ms")
    print("-" * 52)