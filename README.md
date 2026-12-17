# Multistage Bidirectional Histogram Shifting for Reversible Data Hiding

**High Capacity Reversible Data Hiding using Multistage Bidirectional Histogram Shifting Without Communication Overhead**

Python reference implementation of the proposed RDH method, together with Python re-implementations of the five state-of-the-art baselines used for comparison in the paper.

> Authors: Sanjay Kumar, K V Surendra, K J Shruthikeerthi, Gurjit Singh Walia (Senior Member, IEEE), Kanwalpreet Singh
> Affiliations: SAG, DRDO (Delhi); Panjab University SSG Regional Centre (Hoshiarpur); ER & DCI Institute of Technology (Thiruvananthapuram)

---

## Table of Contents

1. [Overview](#1-overview)
2. [Key Contributions](#2-key-contributions)
3. [How the Method Works](#3-how-the-method-works)
4. [Repository Structure](#4-repository-structure)
5. [Requirements and Installation](#5-requirements-and-installation)
6. [Quick Start](#6-quick-start)
7. [Code Walkthrough: `ProposedMethod.py`](#7-code-walkthrough-proposedmethodpy)
8. [Baseline Implementations](#8-baseline-implementations)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Results Reported in the Paper](#10-results-reported-in-the-paper)
11. [Test Images](#11-test-images)
12. [Implementation Scope and Notes](#12-implementation-scope-and-notes)
13. [Reproducing the Experiments](#13-reproducing-the-experiments)
14. [Troubleshooting](#14-troubleshooting)
15. [Citation](#15-citation)
16. [Contact and License](#16-contact-and-license)

---

## 1. Overview

**Reversible Data Hiding (RDH)** embeds secret data into a cover medium so that, at the receiver, both the secret data **and** the exact original cover image can be recovered with zero loss. This matters in areas such as medical imaging, defense, law enforcement, cloud storage and secure communication.

Classic histogram-shifting RDH (Ni et al., 2006) has three well-known limitations:

| Limitation | Consequence |
|---|---|
| Embedding uses only one peak of the histogram | Low embedding capacity |
| Overhead (location map, overflow/underflow info) must be sent separately | Extra communication channel, security risk |
| Embedding happens either in the plain or in the encrypted domain | Weaker security / capacity trade-off |

This work proposes a **multistage, bidirectional histogram shifting** scheme that:

- uses the **main peak** plus the **second-left** and **second-right** peaks of the histogram,
- shifts in **both directions** (left and right) around each peak,
- embeds the secret message in the **plain domain**, then encrypts the marked image with an **affine cipher**, and embeds the resulting **overhead inside the encrypted image itself**, so **no separate overhead channel** is required,
- offers a **tunable capacity** through `n`, the number of bits embedded per peak pixel (the paper evaluates n = 1, 2, 3).

---

## 2. Key Contributions

- **High capacity via multistage bidirectional embedding.** Four embedding locations are used: main peak (left), main peak (right), second-left peak, second-right peak.
- **Two-domain embedding without a side channel.** The secret message goes into the plain image; the overhead (MPLO, MPRO, SLPO, SRPO) goes into the encrypted image, separated from its encrypted counterpart by a flag of 20 consecutive zero bits.
- **Tunable embedding capacity.** `n` bits per peak pixel can be chosen according to payload size.
- **Balanced distortion.** Shifting on both sides of each peak spreads the distortion, which gives a lower Proportion of Shifted Pixels (POSP) and higher PSNR.
- **Comparison against five state-of-the-art methods** (Chaidir/Islamy 2023, Huang 2024, Wang 2024, Tanwar 2024, Kumar 2025) on PSNR, SSIM, NCC, POSP and capacity.

---

## 3. How the Method Works

### 3.1 Histogram notation

For a grayscale cover image `I` with pixel values in `[0, 255]`:

| Symbol | Meaning |
|---|---|
| `P` | Main peak: most frequent pixel value |
| `PL` | Second-left peak: highest bin strictly left of `P` |
| `PR` | Second-right peak: highest bin strictly right of `P` |
| `Z1` | Zero point left of `P` (edge value `0` if none) |
| `Z2` | Zero point right of `P` (edge value `255` if none) |
| `Z3` | Zero point left of `PL` (edge value `0` if none) |
| `Z4` | Zero point right of `PR` (edge value `255` if none) |
| `n` | Bits embedded per peak pixel |
| `MPLO, MPRO, SLPO, SRPO` | Overhead of Main-Peak-Left, Main-Peak-Right, Second-Left-Peak, Second-Right-Peak |

### 3.2 Sender side (embedding)

```
Stage 1  Pre-process      Histogram of cover -> find P, PL, PR and zero points Z1..Z4
Stage 2  Plain-domain     Split secret S into S1..S4
                          S1 -> main peak, shift LEFT  toward Z1   (overhead MPLO)
                          S2 -> main peak, shift RIGHT toward Z2   (overhead MPRO)
                          S3 -> second-left peak,  shift LEFT  toward Z3 (overhead SLPO)
                          S4 -> second-right peak, shift RIGHT toward Z4 (overhead SRPO)
                          => marked image
Stage 3  Encryption       Marked image -> affine cipher  I_enc = (a * I_marked + b) mod 256
Stage 4  Overhead embed   Histogram of encrypted image -> find Pe, PeL, PeR, EZ1..EZ4
                          Embed MPLO | flag | EMPLO | flag  (and the same for MPRO, SLPO, SRPO)
                          => final marked encrypted image (sent to receiver)
```

Embedding one peak pixel (Eq. 3 of the paper): a peak pixel with value `p` carrying the `n`-bit chunk with integer value `k` becomes `p - k` (left shift) or `p + k` (right shift), bounded by the zero point.

### 3.3 Receiver side (extraction and recovery)

```
1. Histogram of marked encrypted image -> locate peaks
2. Extract overhead (find the 2 flag markers of 20 zero bits) -> MPLO.., EMPLO..
3. Reverse-shift to restore the intermediate encrypted image
4. Affine decryption: I_marked = a^-1 * (I_enc - b) mod 256
5. Extract S1..S4 from the four peaks, reverse-shift using the plain overhead
6. Output: secret message S  +  original cover image I (bit-exact)
```

### 3.4 Capacity

For each of the four stages, the number of usable bits is limited by both `n` and the room between the peak and its zero point:

```
effective_bits(room, n) = min(n, floor(log2(room + 1)))
capacity = count(P)  * (e1 + e2) + count(PL) * e3 + count(PR) * e4
```

This is exactly what `theoretical_capacity()` computes in `ProposedMethod.py`.

---

## 4. Repository Structure

```
Multistage-Bidirectional-Histogram-Shifting/
├── ProposedMethod.py     # Proposed multistage bidirectional HS method (this paper)
├── testtime.py           # Runtime (embedding time) analysis of the proposed method
├── Skkumar.py            # Baseline: Kumar et al. (single-peak HS + affine-encrypted overhead)
├── chadir.py             # Baseline: Chaidir / Islamy et al. 2023 (MED + prediction-error histogram)
├── huang.py              # Baseline: Huang et al. 2024 (pixel segmentation + chessboard prediction)
├── tanwar.py             # Baseline: Tanwar & Panda 2024 (HS + pairwise PEE)
├── wang.py               # Baseline: Wang et al. 2024 (HE-enhanced image + HS)
├── Car.png, Clocktower.png, Dusk.png, Forest.png, moon.png, Train.png   # 6 benchmark images from the paper
├── Church.png, Flower.png, Fountain.png, Human.png, Sculpture.png,
│   UBS.png, hen.png, waterfalls.png                                      # additional test images
├── "* copy.png"          # duplicate copies of Car, Forest, moon, Train
└── README.md
```

All test images are **256 x 256, 8-bit grayscale PNG**.

---

## 5. Requirements and Installation

- Python **3.9+**
- Packages: `numpy`, `opencv-python`, `scikit-image`

```bash
git clone https://github.com/Drskparsade/Multistage-Bidirectional-Histogram-Shifting.git
cd Multistage-Bidirectional-Histogram-Shifting

# (optional) virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install numpy opencv-python scikit-image
```

Or create a `requirements.txt`:

```
numpy
opencv-python
scikit-image
```

and run `pip install -r requirements.txt`.

---

## 6. Quick Start

Run the proposed method on a single image (it tests n = 1, 2 and 3):

```bash
python ProposedMethod.py Car.png
```

Example output (for `Car.png`, n = 1):

```
Image: Car.png
Shape: (256, 256)

========== n = 1 ==========
Theoretical Capacity:
MPLO=6838  MPRO=0  SLPO=2819  SRPO=0  TOTAL=9657

Payload Bits : 5794
Embedded Bits: 5794

Quality Metrics
----------------
PSNR : 61.6746
SSIM : 0.999700
NCC  : 0.999998
POSP : 0.044220

Reversibility
----------------
Cover Reversible : True
Secret Reversible: True

Timing
----------------
Embedding Time : 0.012548s
Extraction Time: 0.004029s
```

If no argument is given the script looks for `car.png` in the working directory. File names are case-sensitive on Linux/macOS, so use `Car.png` explicitly (see [Troubleshooting](#14-troubleshooting)).

By default the driver embeds a random payload equal to **60 % of the theoretical capacity** for each `n` (fixed seed `0`), then embeds, extracts, and verifies both reversibility conditions.

### Using it as a library

```python
import cv2
from ProposedMethod import (
    embed_plain_domain, extract_plain_domain,
    theoretical_capacity, run_test
)
import numpy as np

cover = cv2.imread("Car.png", cv2.IMREAD_GRAYSCALE)
n = 2                                           # bits per peak pixel

cap = theoretical_capacity(cover, n)            # dict: MPLO, MPRO, SLPO, SRPO, total
secret = "01" * (cap["total"] // 4)             # any '0'/'1' string

marked, side = embed_plain_domain(cover, secret, n)
recovered, bits = extract_plain_domain(marked, side)

assert np.array_equal(cover, recovered)         # cover recovered bit-exactly
assert bits[:len(secret)] == secret[:len(bits)] # secret recovered
```

---

## 7. Code Walkthrough: `ProposedMethod.py`

| Function / class | Purpose |
|---|---|
| `histogram(image)` | 256-bin histogram |
| `find_main_peak(hist)` | `argmax` of the histogram, the main peak `P` |
| `find_zero_left(hist, peak)` / `find_zero_right(hist, peak)` | Nearest empty bin to the left / right of a peak; falls back to the edge values `0` / `255` (Eq. 1, 2) |
| `find_second_peak(hist, main_peak, side)` | Highest bin to the left (`'left'`) or right (`'right'`) of the main peak |
| `effective_bits(room, n)` | Bits that can actually be embedded given the distance to the zero point |
| `StageInfo` (dataclass) | Per-stage record: peak, zero point, direction, effective `n`, embedded positions and values (this is the overhead needed for reversal) |
| `embed_stage(image, peak, zero, direction, n, payload)` | Embeds into one stage: for each pixel equal to `peak`, reads `eff_n` bits as integer `k`, writes `peak + direction * k` (clipped at the zero point) |
| `extract_stage(image, info)` | Reads `k = |value - peak|` at the recorded positions, returns the bits and restores the pixel to `peak` |
| `embed_plain_domain(cover, secret, n)` | Runs the four stages in order: **(1)** main peak left, **(2)** main peak right, **(3)** second-left peak, **(4)** second-right peak. The histogram is recomputed after stage 2 before the second peaks are located |
| `extract_plain_domain(marked, side)` | Undoes the stages in **reverse order** and concatenates the recovered bits |
| `psnr`, `ssim`, `ncc`, `posp` | Quality metrics (see Section 9) |
| `theoretical_capacity(image, n)` | Per-stage and total capacity for a given `n` |
| `run_test(image, payload_bits, n)` | Full embed, extract, verify, time round trip; returns a metrics dictionary |

The returned dictionary of `run_test` contains: `psnr`, `ssim`, `ncc`, `posp`, `cover_reversible`, `secret_reversible`, `payload_bits`, `embedded_bits`, `embed_time_s`, `extract_time_s`.

### `testtime.py`

Runtime analysis. For each of the six benchmark images and each `n` in {1, 2, 3} it embeds a payload of half the theoretical capacity 5 times and prints the mean embedding time in milliseconds. It expects the lowercase file names `car.png`, `clocktower.png`, `dusk.png`, `forest.png`, `moon.png`, `train.png` in the working directory. The file also contains many commented-out experimental blocks kept for reference.

```bash
python testtime.py
```

---

## 8. Baseline Implementations

The five comparison methods are re-implemented in compact form under a common interface so that all of them can be evaluated with the same metrics on the same images. Each script documents its algorithm and the way the parameter `n` is mapped in its module docstring.

| File | Method | Reference | Notes on this implementation |
|---|---|---|---|
| `chadir.py` | MED prediction + multi-position prediction-error histogram | Islamy, Ahmad, Ijtihadie, *Cybersecurity* 6:12, 2023 | n = 1, 2, 3 map to 2, 4, 8 target offsets around the peak. The CRT secret-sharing layer is omitted (it does not affect single-image distortion) |
| `huang.py` | Pixel segmentation (MSB/LSB) + chessboard prediction + two-layer embedding | Huang et al., *Signal, Image and Video Processing* 18, 2024 | Here `n` is the number of LSB bits (the paper's own parameter), not bits per peak. Out-of-range pixels are left intact instead of using a location map |
| `wang.py` | Histogram equalisation (enhanced image) + HS | Wang et al., *Multimedia Tools and Applications* 83, 2024 | The multi-feature sorting / MiPOD optimisation (anti-detection) is omitted. Quality metrics are measured against the enhanced image |
| `tanwar.py` | Hybrid predictor + HS + pairwise PEE (checkerboard regions) | Tanwar and Panda, *Multimedia Tools and Applications* 83, 2024 | The threshold window `[tn, tp]` is fixed per `n`: [-1,0], [-2,1], [-4,3]. Flowmap is omitted |
| `Skkumar.py` | Single-peak right-shift HS + overflow list + affine-encrypted overhead | S. Kumar et al. (earlier bidirectional / multistage RDH work) | Affine cipher with a = 5, b = 7, m = 256. Plain-domain round trip is verified |

Run any baseline (they process the six benchmark images automatically and print one line per image):

```bash
python chadir.py
python huang.py
python tanwar.py
python wang.py
python Skkumar.py Car.png     # takes an image path
```

The baselines expect lowercase file names (`car.png`, `clocktower.png`, `dusk.png`, `forest.png`, `moon.png`, `train.png`) in the current folder.

Output format of the baseline scripts:

```
===== Results for n = 1 bits/chunk (...) =====
  car.png | EC= 13687 bits | PSNR= 54.93dB | SSIM= 0.9986 | NCC= 1.0000 | POSP= 0.2088
  ...
```

---

## 9. Evaluation Metrics

| Metric | Meaning | Better |
|---|---|---|
| **EC** (Embedding Capacity) | Number of secret bits embedded | Higher |
| **PSNR** (dB) | Peak signal-to-noise ratio between cover and marked image (`cv2.PSNR`); `inf` when images are identical | Higher |
| **SSIM** | Structural similarity index (`skimage.metrics.structural_similarity`) | Closer to 1 |
| **NCC** | Normalised cross-correlation between cover and marked image | Closer to 1 |
| **POSP** | Proportion of Shifted Pixels = (number of pixels that differ) / (total pixels) | Lower |
| **Reversibility** | `cover_reversible` (cover recovered exactly) and `secret_reversible` (secret bits recovered exactly) | Both `True` |

---

## 10. Results Reported in the Paper

All results are for 256 x 256 grayscale BOSSBase images (more than 40 images evaluated; six shown in the tables). Numbers below are copied from the paper.

### 10.1 Proposed method, per image and per n

| Image | n=1 capacity (bits) | PSNR | SSIM | NCC | POSP |
|---|---:|---:|---:|---:|---:|
| Car | 23,333 | 63.51 | 0.999 | 1.000 | 0.0141 |
| Clocktower | 48,370 | 64.34 | 0.999 | 1.000 | 0.024 |
| Dusk | 54,033 | 58.64 | 0.997 | 0.999 | 0.089 |
| Forest | 30,279 | 65.00 | 0.999 | 1.000 | 0.020 |
| Moon | 190,754 | 56.29 | 0.990 | 0.999 | 0.061 |
| Train | 32,059 | 65.97 | 0.999 | 1.000 | 0.016 |

Capacity roughly doubles with n = 2 and triples with n = 3, while PSNR decreases. For n = 3, capacity ranges from 69,999 bits (Car) to 572,262 bits (Moon), with PSNR between 44.15 dB and 49.78 dB.

### 10.2 Comparison with state of the art (averages)

| Metric | Chaidir [33] | Huang [34] | Wang [35] | Tanwar [36] | Kumar [37] | **Proposed** |
|---|---:|---:|---:|---:|---:|---:|
| Capacity (bits, avg) | 26,028 | 79,632 | 21,115 | 32,768 | 62,852 | **189,414** (n = 3) |
| PSNR (dB, avg) | 57.61 | 28.11 | 25.32 | 39.91 | 10.00 | **62.29** (n = 1) |
| SSIM (avg) | 0.995 | 0.935 | 0.806 | 0.981 | 0.740 | **0.997** |
| NCC (avg) | 0.998 | 0.956 | 0.706 | 0.998 | 0.523 | **0.999** |
| POSP (avg, lower is better) | 0.034 | 0.337 | 0.161 | 0.320 | 0.521 | 0.037 |

Chaidir et al. has a marginally lower average POSP, but at a far lower capacity.

> The paper's PSNR remark: PSNR is less critical for this scheme because the receiver receives the encrypted marked image, not the plain marked image.

---

## 11. Test Images

| Group | Files | Used in |
|---|---|---|
| Six benchmark images (paper Tables I to VIII, Figs. 10 to 12) | `Car.png`, `Clocktower.png`, `Dusk.png`, `Forest.png`, `moon.png`, `Train.png` | All scripts |
| Additional images | `Church.png`, `Flower.png`, `Fountain.png`, `Human.png`, `Sculpture.png`, `UBS.png`, `hen.png`, `waterfalls.png` | Extra experiments |
| Duplicates with lowercase-friendly naming | `Car copy.png`, `Forest copy.png`, `moon copy.png`, `Train copy.png` | Copies of the originals |

The benchmark images are taken from the BOSSBase dataset: <https://www.kaggle.com/datasets/lijiyu/bossbase>.

---

## 12. Implementation Scope and Notes

Please read this section before comparing the output of the scripts with the paper.

1. **`ProposedMethod.py` implements the plain-domain core** of the scheme: the four-stage bidirectional / multistage embedding (main peak left and right, second-left peak, second-right peak), the exact extraction, and the metric / reversibility checks. The per-stage overhead (embedded positions and values) is kept in memory in `StageInfo` objects.
2. **The affine encryption and the encrypted-domain overhead embedding (paper Algorithms 2 and 3, flags of 20 zero bits)** are described in the paper. In this repository the affine cipher (a = 5, b = 7) appears in `Skkumar.py`, and a placeholder end-to-end timing pipeline is kept as commented-out code in `ProposedMethod.py`.
3. **Payload used by the scripts.** `ProposedMethod.py` embeds 60 % of the theoretical capacity with a random bit string (seed 0), and `testtime.py` embeds 50 %. The paper tables report *maximum capacity*. Consequently the numbers printed by the scripts will not be identical to the paper tables.
4. **Peak selection.** Peaks are taken on the current histogram: the main peak and its zero points first, then the histogram is recomputed (after stages 1 and 2) before the second-left / second-right peaks are located.
5. **Edge cases.** If a zero point does not exist, the edge value (0 or 255) is used. `effective_bits` automatically reduces the number of bits per pixel when the distance between peak and zero point is too small.
6. **Baselines are simplified re-implementations** (see the docstring at the top of each baseline file) made to compare on identical images and metrics. They are not the authors' original code.
7. Many files contain large **commented-out blocks** of earlier experiments. They are harmless and kept for reference.

---

## 13. Reproducing the Experiments

1. Place the six benchmark images in the working directory, with lowercase names for the baselines and `testtime.py`:
   `car.png, clocktower.png, dusk.png, forest.png, moon.png, train.png`
   (on Windows, `Car.png` and `car.png` are the same file; on Linux/macOS copy or rename them).
2. Proposed method:
   ```bash
   python ProposedMethod.py car.png
   python ProposedMethod.py clocktower.png
   python ProposedMethod.py dusk.png
   python ProposedMethod.py forest.png
   python ProposedMethod.py moon.png
   python ProposedMethod.py train.png
   ```
3. Baselines: `python chadir.py`, `python huang.py`, `python tanwar.py`, `python wang.py`, `python Skkumar.py car.png`.
4. Runtime: `python testtime.py`.
5. To test other images, pass any 8-bit grayscale PNG as the argument to `ProposedMethod.py` or edit the image list at the bottom of the baseline scripts.

---

## 14. Troubleshooting

| Problem | Cause / Fix |
|---|---|
| `Could not load car.png` | The default file name is lowercase and paths are case-sensitive on Linux/macOS. Run `python ProposedMethod.py Car.png` or rename the file |
| Baseline scripts print nothing / skip images | They look for lowercase `car.png`, `clocktower.png`, ... in the current folder |
| `OverflowError: Python integer 256 out of bounds for uint8` in `Skkumar.py` | With NumPy 2.x, `np.uint8(P1 + k)` raises when the value exceeds 255 (this happens when the main peak lies close to 255). Use `np.uint8(min(P1 + k, 255))` or run with NumPy < 2 |
| `RuntimeWarning: overflow encountered in scalar add` in `testtime.py` | Same cause: uint8 arithmetic overflow in the later experimental section; cast to `int` before adding |
| PSNR printed as `inf` | Marked image equals the cover (no bits were embedded) |

---

## 15. Citation

If you use this code, please cite the paper:

```bibtex
@article{kumar2025multistage,
  title   = {High Capacity Reversible Data Hiding using Multistage Bidirectional Histogram Shifting Without Communication Overhead},
  author  = {Kumar, Sanjay and Surendra, K V and Shruthikeerthi, K J and Walia, Gurjit Singh and Singh, Kanwalpreet},
  journal = {Signal Processing:Image Communication},
  note    = {Update volume, pages and year after publication}
}
```

Related earlier work by the same group:

- S. Kumar, G. S. Walia, A. Gupta, "An efficient technique for reversible data hiding using bidirectional histogram shifting and multistage embedding," *Engineering Applications of Artificial Intelligence*, 2025.
- DOI  : 10.1016/j.engappai.2025.110986
- S. Kumar, G. S. Walia, A. Gupta, "A multistage high-capacity reversible data hiding technique without overhead communication," *Defence Science Journal*, vol. 73, no. 6, pp. 688-698, 2023.
- DOI  :  10.14429/dsj.73.5.18991

---

## 16. Contact and License

- Repository: <https://github.com/Drskparsade/Multistage-Bidirectional-Histogram-Shifting>
- For questions, please open a GitHub Issue.
- License: add a `LICENSE` file (for example MIT) to state the terms of use.

*Declaration: the authors declare that they have no competing interests.*
