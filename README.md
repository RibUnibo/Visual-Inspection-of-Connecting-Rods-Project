# Visual Inspection of Connecting Rods

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A classical computer-vision system that inspects **backlit images of connecting rods**: it finds every rod, tells whether it is **Type A (one hole)** or **Type B (two holes)**, and measures its pose and dimensions. It works on clean images with separated rods, and also on harder ones where rods **touch each other**, **screws and washers** appear as distractors, and the background is dirty with **iron powder**.

No machine learning is used. The whole system is built from OpenCV primitives (filtering, Otsu thresholding, contour hierarchy, moments, watershed, convexity defects), and each choice is explained below.

<p align="center">
  <img src="docs/images/t2_annotated.png" width="850" alt="Final annotated output on the Task 2 dataset">
  <br><em>Task 2 output: blue = Type A, red = Type B, orange "x" = distractor (screw or washer) that is flagged but not measured.</em>
</p>

---

## Contents

- [What the system measures](#what-the-system-measures)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [How the code is organised](#how-the-code-is-organised)
- [Task 1: separated rods](#task-1-separated-rods)
- [Task 2: touching rods, distractors and iron powder](#task-2-touching-rods-distractors-and-iron-powder)
- [Parameters and how they were chosen](#parameters-and-how-they-were-chosen)
- [Results](#results)
- [Limitations and possible improvements](#limitations-and-possible-improvements)
- [Full report](#full-report)

---

## What the system measures

For every rod in every image the system reports:

| Output | Definition | How it is computed |
|---|---|---|
| **Type** | A = one hole, B = two holes | Number of inner contours (holes) in the contour hierarchy |
| **Position** | Barycenter of the rod silhouette | Image moments: `(m10/m00, m01/m00)` |
| **Orientation** | Angle of the rod's long axis, modulo 180° | `cv2.minAreaRect`, re-aligned to the longer side |
| **Length L** | Longer side of the minimum-area enclosing rectangle | `cv2.minAreaRect` |
| **Width W** | Shorter side of the same rectangle | `cv2.minAreaRect` |
| **Width at barycenter WB** | Rod width across its waist, through the barycenter, perpendicular to the long axis | Chord between a perpendicular line and the filled rod mask |
| **Holes** | Center and diameter of each hole | `cv2.minEnclosingCircle` on each hole contour |

All values are in **pixels**, in the image frame (origin top-left, x to the right, y downward). Converting to millimetres would only need a scale factor from camera calibration.

The system must also be **robust to illumination changes**, because the backlight power varies between acquisitions. That requirement drives the choice of an automatic threshold (Otsu) over a fixed one.

---

## Repository structure

```
.
├── Visual_Inspection_Connecting_Rods.ipynb   # Full pipeline for Task 1 and Task 2, with outputs
├── requirements.txt
├── docs/
│   ├── Report_Visual_Inspection_of_Connecting_Rods.pdf   # Written report (design choices in detail)
│   ├── assignment/                                       # Original assignment text
│   └── images/                                           # Figures used in this README
├── results/
│   ├── task1_results.csv     # Per-rod measurements, Task 1 dataset
│   └── task2_results.csv     # Per-rod measurements, Task 2 dataset
├── immagini-task1/           # Task 1 images (.bmp)
├── immagini-task2/           # Task 2 images (.bmp)
└── development/              # Archive of experiments and intermediate versions
```

**Development history.** The [`development/`](development/) folder keeps the experiments that led to the final pipeline (watershed versions, filtering tests, first notebooks), with a short guide to each file. The full step-by-step history is in the [commit list](https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project/commits/main), and the repository as it was before this restructuring is kept under the tag [`v1-original`](https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project/tree/v1-original).

---

## Getting started

```bash
git clone https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project.git
cd Visual-Inspection-of-Connecting-Rods-Project
pip install -r requirements.txt
jupyter notebook Visual_Inspection_Connecting_Rods.ipynb
```

The images are already in the repository, in `immagini-task1/` (6 images) and `immagini-task2/` (9 images). Run all cells top to bottom. The notebook shows every intermediate step for the whole dataset and writes two Excel reports, `Report_Bielle_Task1.xlsx` and `Report_Bielle_Task2.xlsx` (with an automatic CSV fallback if `openpyxl` is missing or the file is open elsewhere).

---

## How the code is organised

Every image lives in a single dictionary, `pipeline`, keyed by file name. Each step reads its input from that dictionary and writes its result back (`raw` → `denoised` → `thresh` → `objects` → `geometry` → `annotated`, …).

This keeps the flow linear and easy to follow, lets any step be re-run on its own as long as its inputs are already stored, and makes it possible to display any intermediate stage for the whole dataset with one call to `show_image_grid`.

The core functions are written once and **shared by both tasks**: the geometry extraction (`get_geometry_info`), the hole-count classification logic, and the export (`save_results_to_excel`). Task 2 only adds what its harder images actually require.

```mermaid
flowchart LR
    A[Load .bmp] --> B[Denoise]
    B --> C[Otsu binarization]
    C --> D[Segmentation]
    D --> E[Classify by hole count]
    E --> F[Geometry: moments + minAreaRect + WB]
    F --> G[Annotate + export Excel]

    subgraph T2 [Task 2 additions]
      B2[Iterated median filter]
      D2[4x upsampling + watershed + recursive surgical cut]
      E2[Area gate: reject screws and washers]
      F2[Rescale to original pixels]
    end
    B -.-> B2
    D -.-> D2
    E -.-> E2
    F -.-> F2
```

---

## Task 1: separated rods

### 1. Preprocessing: bilateral filter

```python
cv2.bilateralFilter(gray_img, d=7, sigmaColor=35, sigmaSpace=35)
```

The images are already fairly clean thanks to backlighting, so the goal is a **gentle, edge-preserving** pass. A Gaussian blur would also remove noise, but it would soften the rod boundaries, which are exactly what the geometry step measures. The bilateral filter averages neighbouring pixels only when their intensity is similar, so it smooths inside the rod and inside the background without blurring across the dark-to-bright edge.

<p align="center"><img src="docs/images/t1_preprocessing.png" width="800"><br><em>Raw, filtered, and difference map. The changes concentrate on the noise along the edges, while the shapes are untouched.</em></p>

### 2. Binarization: Otsu's threshold

```python
otsu_t, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
```

Backlighting makes every histogram **strongly bimodal**: a dark peak (rods) and a bright peak (background) separated by a wide valley. Otsu's method picks the threshold that minimises the within-class variance, so it lands in that valley automatically.

This is what makes the system **illumination-independent**: across the dataset the threshold moves from **74 to 126** as the backlight changes, and Otsu finds it again on each image without any hardcoded value. `THRESH_BINARY_INV` makes the rods white on black, which is what the contour functions expect.

<p align="center"><img src="docs/images/t1_histograms.png" width="800"><br><em>Histograms with the Otsu threshold (red). The threshold adapts to each image.</em></p>

### 3. Segmentation and classification: contour hierarchy

```python
contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
```

`RETR_CCOMP` returns a **two-level hierarchy**: outer boundaries (rods) on one level and the contours nested inside them (holes) on the level below. For each rod (a contour with no parent) the code walks its children with `First_Child` and `Next` and counts the holes, ignoring children smaller than 50 px² (residual noise).

- 1 hole → **Type A**, 2 holes → **Type B**, anything else → **Unknown**
- Each hole's center and diameter come from `cv2.minEnclosingCircle`, a natural fit because the holes are round.

So rods and holes come out of a single call, with no extra hole search.

<p align="center"><img src="docs/images/t1_classification.png" width="800"><br><em>Blue = Type A, red = Type B, green = detected holes.</em></p>

### 4. Geometric features

- **Barycenter** from the contour moments.
- **L, W and orientation** from `cv2.minAreaRect`. Since `minAreaRect` may report the short side as its "width", the angle is corrected by +90° when needed, so the orientation **always refers to the long axis**. A rod has no head or tail, so its orientation is meaningful only **modulo 180°**; the reported values lie in a 180° window (roughly −90° to +90°).
- **WB** is measured directly instead of being approximated by W: a line through the barycenter, perpendicular to the long axis, is ANDed with the filled rod mask, and WB is the distance between the first and last surviving pixels. If the line misses the rod, WB falls back to W.

WB is the most useful number for a robot gripper, and on these rods it is clearly different from W (about 18 px against 43 px on average), because W is set by the wide ends while WB measures the thin shaft.

<p align="center"><img src="docs/images/t1_geometry.png" width="800"><br><em>Green = barycenter, blue = orientation (long axis), yellow = direction along which WB is measured.</em></p>

### 5. Annotation and export

The final step reuses the stored objects and geometry (nothing is recomputed), draws a box and a label (`A.1`, `B.2`, …) for each rod, and writes one row per rod to Excel.

<p align="center"><img src="docs/images/t1_annotated.png" width="800"></p>

---

## Task 2: touching rods, distractors and iron powder

Same goal and same outputs, on harder images. Only the parts that change are described here.

### 1. Preprocessing: iterated 3×3 median filter

```python
denoised = cv2.medianBlur(gray_img, 3)
denoised = cv2.medianBlur(denoised, 3)
```

Iron powder is **impulsive noise**: small dark specks on a bright background. The median filter is the right tool because a lone speck is a minority in its window and gets replaced, and since the median is an order statistic, not an average, real edges are not blurred.

**Why twice 3×3 and not one 5×5?** A larger median (or an extra Gaussian pass) was found to erode the thin rims around the holes, which can make a Type B rod lose a hole and be misclassified as Type A. Two small passes remove the clusters that a single pass leaves behind while keeping the hole rims intact.

<p align="center"><img src="docs/images/t2_preprocessing.png" width="800"><br><em>The difference map highlights the powder specks removed by the filter; the rod edges are unchanged.</em></p>

### 2. Binarization at 4× working resolution

The denoised frame is **upsampled ×4** (Lanczos) before Otsu thresholding. The higher resolution gives the distance transform and the watershed finer detail to separate rods that touch only at a narrow point. The histograms stay bimodal even with the powder, so Otsu still works as in Task 1.

### 3. Separating touching rods: watershed + recursive surgical cut

If two rods touch, a plain contour pass sees them as **one blob** and would measure a single, wrong rod. `segment_rods_from_dict` solves this in stages:

```mermaid
flowchart TD
    A[Otsu mask at 4x] --> B[Opening + fill holes + erode/dilate<br/>solid silhouettes]
    B --> C[Distance transform]
    C --> D["Seeds: dist > 0.35 · max(dist)"]
    D --> E[Add a seed to any blob without one<br/>so thin screws are not lost]
    E --> F[Marker-controlled watershed]
    F --> G{Piece area > 100,000 px?}
    G -- no --> H[Accept piece]
    G -- yes --> I[Surgical cut between the two<br/>deepest convexity defects]
    I --> G
```

**a) Solid silhouettes.** Watershed works on filled shapes: after a morphological opening, every contour is filled (holes closed) so the holes do not act as internal boundaries, then a light erosion/dilation thins the bridges between touching rods.

<p align="center"><img src="docs/images/t2_solid_silhouettes.png" width="650"></p>

**b) Distance transform.** Each foreground pixel gets its distance to the background. A rod's central spine forms a bright ridge, while the contact point between two rods stays dark because it is close to the background on both sides.

<p align="center"><img src="docs/images/t2_distance_transform.png" width="650"></p>

**c) Markers and watershed.** Thresholding the distance transform at **0.35 × max** keeps only the rod cores as separate seeds; the watershed then grows them until they meet, and the meeting line becomes the cut.

The 0.35 value was tuned empirically between two failure modes:

- **below ~0.30** the cores of a touching pair stay connected into one seed, so nothing is split;
- **above ~0.40** the narrow waist of a single rod produces two seeds, so a good rod is cut in two.

**Keeping the distractors.** The threshold is relative to the global maximum, which is set by the widest rod. A screw is thin, so it would get no seed and **disappear** before classification. Since distractors must be flagged, not silently ignored, every connected blob without a seed receives one (its eroded core).

<p align="center"><img src="docs/images/t2_watershed_markers.png" width="650"></p>

**d) Fallback: recursive surgical cut.** When the watershed still leaves a piece larger than **100,000 px** (at 4×), it is treated as a fused group. Where two rods meet, the outline pinches inward on both sides, producing two deep **convexity defects** facing each other. The code takes the deepest defect, looks for a matching one nearby, and erases a line between them. Each fragment is checked again and **cut recursively**, so groups of three or more rods are handled too. If no matching defect is found, the piece is left uncut rather than cut arbitrarily.

<p align="center"><img src="docs/images/t2_segmentation.png" width="650"><br><em>Final pieces after watershed and surgical cut.</em></p>

### 4. Classification and distractor rejection

Hole counting is the same as in Task 1, applied to each piece after isolating it on its own mask. Two filters reject non-rods:

- **Area gate (first).** Pieces under **30,000 px** cannot be rods: on this dataset distractors reach at most ~23,000 px and the smallest real rod is ~42,000 px. This check must come first because **a washer has exactly one hole**, so without it it would be reported as a Type A rod.
- **Hole count.** Pieces that pass the area gate but have neither 1 nor 2 holes are tagged `Unknown`.

Distractors and Unknowns are **drawn on the output but excluded from the report**.

<p align="center"><img src="docs/images/t2_classification.png" width="650"><br><em>Blue = A, red = B, green = holes, orange = distractor.</em></p>

### 5. Geometry and rescaling

`get_geometry_info` from Task 1 is **reused unchanged**. The only addition is `rescale_geometry`, which divides positions, L, W, WB and hole data by the upsampling factor (4), so the Task 2 numbers are in original pixels and directly comparable with Task 1. The orientation does not change because the scaling is the same on both axes.

<p align="center"><img src="docs/images/t2_geometry.png" width="650"></p>

---

## Parameters and how they were chosen

| Parameter | Value | Where | Rationale |
|---|---|---|---|
| Bilateral `d`, `sigmaColor`, `sigmaSpace` | 7, 35, 35 | Task 1 preprocessing | Gentle pass: images are already clean, edges must stay sharp |
| Median filter | 3×3, twice | Task 2 preprocessing | Removes powder clusters; a 5×5 eroded the hole rims |
| Binarization threshold | Otsu (automatic) | Both | Illumination independence; ranges 74 to 126 on Task 1 |
| Minimum hole area | 50 px² | Both | Ignore tiny noise contours |
| `RESIZE_FACTOR` | 4 | Task 2 | Finer detail for the distance transform and watershed |
| Watershed seed fraction | 0.35 × max(dist) | Task 2 | Between under-splitting (< 0.30) and over-splitting (> 0.40) |
| `area_max_single_rod` | 100,000 px (at 4×) | Task 2 | Single rods ≤ ~87,000 px, touching pairs ≥ ~136,000 px |
| `cut_distance_threshold` | 200 px (at 4×) | Task 2 | Max distance between two matching convexity defects |
| `min_rod_area` | 30,000 px (at 4×) | Task 2 | Distractors ≤ ~23,000 px, smallest rod ~42,000 px |

---

## Results

| | Task 1 | Task 2 |
|---|---|---|
| Images processed | 6 | 9 |
| Rods detected | 15 (10 A, 5 B) | 19 (11 A, 8 B) |
| Distractors flagged | none present | 7 (screws and washers) |
| Mean L / W / WB (px) | 160.8 / 42.9 / 17.6 | 151.4 / 45.2 / 19.7 |
| Otsu threshold range | 74 – 126 | automatic per image |

On the provided images every rod is found and correctly typed, the touching rods in Task 2 (e.g. `TESI50`, `TESI51`) are separated, and every screw and washer is flagged instead of being measured. The complete per-rod measurements are in [`results/task1_results.csv`](results/task1_results.csv) and [`results/task2_results.csv`](results/task2_results.csv).

Columns of the report: `Image, Label, Type, Barycenter_X, Barycenter_Y, Orientation_Deg, Length_L, Width_W, Width_WB, Hole1_X, Hole1_Y, Hole1_Diameter, Hole2_X, Hole2_Y, Hole2_Diameter` (holes sorted by decreasing diameter).

---

## Limitations and possible improvements

- **Dataset-specific thresholds.** The watershed seed fraction and the area limits (`area_max_single_rod`, `min_rod_area`, `cut_distance_threshold`) were measured on this dataset at 4× resolution. A different camera, distance or rod size would require re-measuring them. A natural next step is to express them relative to the image size or to estimate them automatically from the area distribution of the detected blobs.
- **Measurements in pixels.** Real-world units would need a camera calibration (scale factor in mm/px).
- **Distractor rejection by area only.** It works here because distractors are much smaller than rods; shape descriptors (elongation, Hu moments, convexity) would make it more general.
- **Watershed + cut on strongly overlapping rods.** The method is designed for rods that *touch*; rods lying on top of each other would hide holes and break the hole-count classification.

---

## Full report

The written report with the complete reasoning behind each step (including the Otsu formulation and the convexity-defect cut) is in [`docs/Report_Visual_Inspection_of_Connecting_Rods.pdf`](docs/Report_Visual_Inspection_of_Connecting_Rods.pdf). The original assignment text is in [`docs/assignment/`](docs/assignment/).

**Author:** Matteo Ribichini
