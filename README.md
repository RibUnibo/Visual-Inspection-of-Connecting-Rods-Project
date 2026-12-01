# Visual Inspection of Connecting Rods

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

A classical computer-vision system that inspects **backlit images of motorcycle connecting rods**: it finds every rod, tells whether it is **Type A (one hole)** or **Type B (two holes)**, and measures its pose and dimensions, so that a vision-guided robot could pick and sort the rods. It works on clean images with separated rods, and also on harder ones where rods **touch each other**, **screws and washers** appear as distractors, and the background is dirty with **iron powder**.

No machine learning is used. The system is built from OpenCV primitives (bilateral filtering, Otsu thresholding, contour hierarchy, image moments, morphology, distance transform and watershed), and each choice is explained below.

<p align="center">
  <img src="docs/images/t2_annotated.png" width="850" alt="Final annotated output on the Task 2 dataset">
  <br><em>Task 2 output: blue = Type A, red = Type B, gray = distractor (screw or washer), detected and flagged but not measured.</em>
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
- [How the solution evolved](#how-the-solution-evolved)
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
| **Width at barycenter WB** | Rod width through the barycenter, perpendicular to the long axis | Chord between a perpendicular line and the filled rod mask |
| **Holes** | Center and diameter of each hole | `cv2.minEnclosingCircle` on each hole contour |

All values are in **pixels**, in the image frame (origin top-left, x to the right, y downward). Converting them to millimetres would only need a scale factor from camera calibration.

The system must also be **robust to illumination changes**, because the backlight power varies between acquisitions. That requirement drives the choice of an automatic threshold (Otsu) over a fixed one.

---

## Repository structure

```
.
├── Visual_Inspection_Connecting_Rods.ipynb   # Final pipeline for Task 1 and Task 2, with outputs
├── requirements.txt
├── immagini-task1/            # Task 1 images (6 .bmp files)
├── immagini-task2/            # Task 2 images (9 .bmp files)
├── results/
│   ├── task1_results.csv      # Per-rod measurements, Task 1
│   └── task2_results.csv      # Per-rod measurements, Task 2
├── docs/
│   ├── Report_Visual_Inspection_of_Connecting_Rods.pdf   # Written report
│   ├── assignment/            # Original assignment text
│   └── images/                # Figures used in this README
└── development/               # Earlier versions and experiments (see "How the solution evolved")
```

---

## Getting started

```bash
git clone https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project.git
cd Visual-Inspection-of-Connecting-Rods-Project
pip install -r requirements.txt
jupyter notebook Visual_Inspection_Connecting_Rods.ipynb
```

The images are already in the repository. Run all cells from top to bottom: every intermediate step is shown for the whole dataset, and each task ends with a table holding one row per rod (the same data as the CSV files in [`results/`](results/)).

---

## How the code is organised

Every image lives in a single dictionary, `pipeline`, keyed by file name. Each step reads its input from that dictionary and writes its result back (`raw` → `denoised` → `thresh` → `objects` → `geometry` → `annotated`, …).

This keeps the flow linear and easy to follow, lets any step be re-run on its own as long as its inputs are already stored, and makes it possible to display any intermediate stage for the whole dataset with one call to `show_image_grid`.

The two tasks share the same backbone. The denoising filter, the Otsu binarization, the geometry extraction (`get_geometry_info`) and the annotation (`plot_annotated`) are written once and reused. Task 2 adds only what its harder images require.

```mermaid
flowchart LR
    A[Load .bmp] --> B[Bilateral filter]
    B --> C[Otsu binarization]
    C --> D[Segmentation]
    D --> E[Classify by hole count]
    E --> F[Geometry: moments + minAreaRect + WB]
    F --> G[Annotate + results table]

    subgraph T2 [Task 2 additions]
      C2[4x upsampling before Otsu]
      D2[Morphological cleanup + watershed]
      E2[Area check: flag screws and washers]
      F2[Rescale to original pixels]
    end
    C -.-> C2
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

<p align="center"><img src="docs/images/t1_preprocessing.png" width="800"><br><em>Raw image, filtered image and difference map: the filter acts on the noise along the edges and in the background, and leaves the shapes untouched.</em></p>

### 2. Binarization: Otsu's threshold

```python
otsu_t, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
```

Backlighting makes every histogram **strongly bimodal**: a dark peak (rods) and a bright peak (background) separated by a wide valley. Otsu's method picks the threshold that minimises the within-class variance, so it lands in that valley automatically.

This is what makes the system **independent of the illumination**: across the Task 1 images the threshold moves from **74 to 126** as the backlight changes, and Otsu finds it again on each image without any hardcoded value. `THRESH_BINARY_INV` makes the rods white on black, which is what the contour functions expect.

<p align="center"><img src="docs/images/t1_histograms.png" width="800"><br><em>Histograms with the Otsu threshold (red line), which adapts to each image.</em></p>

### 3. Segmentation and classification: contour hierarchy

```python
contours, hierarchy = cv2.findContours(thresh_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
```

`RETR_CCOMP` returns a **two-level hierarchy**: outer boundaries (rods) on one level and the contours nested inside them (holes) on the level below. For each rod (a contour with no parent) the code walks its children with `First_Child` and `Next` and counts the holes, ignoring children smaller than 50 px² (residual noise).

- 1 hole → **Type A**, 2 holes → **Type B**, anything else → **Distractor**
- Each hole's center and diameter come from `cv2.minEnclosingCircle`, a natural fit because the holes are round.

Rods and holes come out of a single call, without a separate search for the holes.

<p align="center"><img src="docs/images/t1_classification.png" width="800"><br><em>Blue = Type A, red = Type B, green = detected holes.</em></p>

### 4. Geometric features

- **Barycenter** from the contour moments: `m00` is the area, and `m10/m00`, `m01/m00` give the center of mass.
- **L, W and orientation** from `cv2.minAreaRect`. Since `minAreaRect` may report the short side as its "width", the angle is corrected by +90° when needed, so the orientation **always refers to the long axis**. A rod has no head or tail, so its orientation is meaningful only **modulo 180°**: the reported values lie in a 180° window (−90° to +90°).
- **WB** is measured directly instead of being approximated by W: a line through the barycenter, perpendicular to the long axis, is ANDed with the filled rod mask, and WB is the distance between the first and last surviving pixels. If the line misses the rod, WB falls back to W.

WB is the most useful number for a robot gripper, and it is clearly different from W (about 18 px against 43 px on average): W is set by the wide ends of the rod, WB by its thin shaft.

<p align="center"><img src="docs/images/t1_geometry.png" width="800"><br><em>Green = barycenter, blue = long axis (orientation), yellow = direction along which WB is measured.</em></p>

### 5. Annotation

The final step reuses the stored objects and geometry (nothing is recomputed), draws a box and a label for each rod, and collects one row per rod in a results table.

<p align="center"><img src="docs/images/t1_annotated.png" width="800"></p>

---

## Task 2: touching rods, distractors and iron powder

Same goal and same outputs, on harder images. Only the parts that change are described here.

### 1. Preprocessing: same bilateral filter, powder removed later

The Task 1 bilateral filter is kept as it is. The iron powder is **not** removed at this stage, but after binarization, with morphological operations (step 3).

**Why not a median filter?** A median filter is the textbook choice for this kind of impulsive noise, and an earlier version of the project used one (two 3×3 passes). Even at its lightest it changed the rod outlines enough to cause problems in the watershed step, so it was dropped. Removing the specks on the binary image is easier to control: they are small isolated blobs, and an opening deletes them without touching the rods.

<p align="center"><img src="docs/images/t2_preprocessing.png" width="800"><br><em>The bilateral filter smooths the image but leaves most of the powder. The powder is cleaned up after binarization.</em></p>

### 2. Binarization at 4× working resolution

The filtered image is **upsampled ×4** (Lanczos) before Otsu thresholding. At the higher resolution the distance transform and the watershed have more pixels to work with, which matters where two rods touch only at a narrow point. The histograms stay bimodal even with the powder, so Otsu works as in Task 1. All measurements are scaled back to the original resolution at the end.

### 3. Separating touching rods: watershed

If two rods touch, a plain contour pass sees them as **one blob** and would measure a single, wrong rod. `segment_rods_from_dict` solves this with a **marker-controlled watershed**, prepared so that one seed lands inside each rod:

```mermaid
flowchart TD
    A[Otsu mask at 4x] --> B[Opening: remove iron powder]
    B --> C[Fill holes: solid silhouettes]
    C --> D[Erode + dilate: thin the contact points]
    D --> E[Distance transform]
    E --> F["Seeds: dist > 0.34 · max(dist)"]
    F --> G[Add a seed to any blob without one<br/>so screws and washers are not lost]
    G --> H[Marker-controlled watershed]
    H --> I{Piece area > 100,000 px?}
    I -- no --> J[Accept piece]
    I -- yes --> K[Flag: separation failed]
```

**a) Solid silhouettes.** An opening with a small elliptical kernel removes the powder specks. Then every outer contour is filled, so the holes do not act as internal boundaries, and a final erosion/dilation (4 iterations each) thins the bridges between touching rods.

<p align="center"><img src="docs/images/t2_binarization.png" width="650"><br><em>Otsu mask at working resolution: the powder appears as small white specks.</em></p>

<p align="center"><img src="docs/images/t2_solid_silhouettes.png" width="650"><br><em>After cleanup and hole filling: the specks are gone and every object is a solid blob.</em></p>

**b) Distance transform.** Each foreground pixel gets its distance to the background. A rod's central spine forms a bright ridge, while the contact point between two rods stays dark because it is close to the background on both sides. Filling the holes beforehand makes the ridge stronger in the core of the rod.

<p align="center"><img src="docs/images/t2_distance_transform.png" width="650"></p>

**c) Markers and watershed.** Thresholding the distance transform at **0.34 × max** keeps only the rod cores, one per rod, as seeds. The sure background is a slightly dilated version of the mask, and the band in between is left for the watershed to decide: it grows each seed outward until the regions meet, and the meeting line becomes the cut between two touching rods.

The 0.34 value was found by trial and error. Sweeping it on this dataset shows how narrow the working range is:

| Seed fraction | Result |
|---|---|
| ≤ 0.33 | The cores of the touching rods in `TESI50` and `TESI51` stay connected: the pair becomes one piece |
| **0.34 – 0.36** | **All rods separated and correctly classified** |
| ≥ 0.38 | The thin shaft of a single rod is cut: one rod produces two pieces |

**Keeping the distractors.** The threshold is relative to the global maximum, which is set by the widest rod. A screw is thin, so its distance values never reach 34% of that maximum and it would get no seed: the watershed would erase it before classification. Since distractors must be detected and flagged, every connected blob without a seed receives one (its eroded core).

<p align="center"><img src="docs/images/t2_watershed_markers.png" width="650"><br><em>Watershed regions: each color is one region grown from one seed.</em></p>

**d) Safety check.** Any piece still larger than **100,000 px** (at 4×) would mean that two rods were not separated, and it is reported with a warning instead of being passed on silently. The largest single rod is about 87,000 px, so the check never fires on this dataset: **the watershed alone separates all the touching rods**.

<p align="center"><img src="docs/images/t2_segmentation.png" width="650"><br><em>Final pieces after the watershed.</em></p>

### 4. Classification and distractor rejection

Hole counting works as in Task 1, applied to each piece after isolating it on its own mask. Two checks reject non-rods:

- **Area check (first).** Pieces under **30,000 px** cannot be rods: on this dataset the distractors are at most ~23,000 px and the smallest rod is ~41,000 px. This check must come first because **a washer has exactly one hole**: without it, it would be counted as a Type A rod.
- **Hole count.** A piece that passes the area check but has neither 1 nor 2 holes is not a rod either.

Distractors are **drawn on the output but excluded from the measurements**.

**Reading the holes reliably.** To read the holes of a piece, the code takes the binary image inside that piece's watershed region. The region can be a few pixels thinner than the real rod and cut through the thin rim around a hole: the hole then opens to the outside and disappears from the contour hierarchy. This happened to the Type B rod in `TESI92` (the one next to the powder), which was read as Type A. The region mask is therefore **dilated by a few pixels** before isolating the piece, so the whole rim is kept. With this fix every rod in the dataset is classified correctly, and no other result changes.

<p align="center"><img src="docs/images/t2_classification.png" width="650"><br><em>Blue = A, red = B, green = holes, orange = distractor.</em></p>

### 5. Geometry and rescaling

`get_geometry_info` from Task 1 is **reused unchanged**. The only addition is `rescale_geometry`, which divides positions, L, W, WB and the hole data by the upsampling factor (4), so that the Task 2 numbers are in original pixels and directly comparable with Task 1. The orientation does not change, because the scaling is the same on both axes.

<p align="center"><img src="docs/images/t2_geometry.png" width="650"></p>

---

## Parameters and how they were chosen

| Parameter | Value | Where | Rationale |
|---|---|---|---|
| Bilateral `d`, `sigmaColor`, `sigmaSpace` | 7, 35, 35 | Both tasks | Gentle pass: smooths noise, keeps edges sharp |
| Binarization threshold | Otsu (automatic) | Both tasks | Independence from illumination: 74 to 126 on Task 1 |
| Minimum hole area | 50 px² (Task 1), 100 px² at 4× (Task 2) | Classification | Ignore tiny noise contours |
| `RESIZE_FACTOR` | 4 | Task 2 | More detail for the distance transform and the watershed |
| Opening / erosion-dilation | elliptical 3×3 × 2, then square 3×3 × 4 | Task 2 segmentation | Remove powder specks, thin the contact points |
| Watershed seed fraction | 0.34 × max(dist) | Task 2 | Works between 0.34 and 0.36 (see sweep above) |
| `area_max_single_rod` | 100,000 px (at 4×) | Task 2 | Safety check: largest single rod ≈ 87,000 px |
| `min_rod_area` | 30,000 px (at 4×) | Task 2 | Distractors ≤ ~23,000 px, smallest rod ~41,000 px |
| Mask dilation before reading holes | 3×3 × 6 | Task 2 | Keep the thin rim around each hole inside the piece |

---

## Results

| | Task 1 | Task 2 |
|---|---|---|
| Images processed | 6 | 9 |
| Rods detected | 15 (10 A, 5 B) | 19 (11 A, 8 B) |
| Distractors flagged | none present | 7 (screws and washers) |
| Mean L / W / WB (px) | 160.8 / 42.9 / 17.6 | 151.4 / 45.3 / 19.7 |

On the provided images every rod is found and correctly typed, the touching rods (`TESI50`, `TESI51`) are separated by the watershed alone, and every screw and washer is flagged instead of being measured. The complete per-rod measurements are in [`results/task1_results.csv`](results/task1_results.csv) and [`results/task2_results.csv`](results/task2_results.csv).

Columns: `Image, Type, Barycenter_X, Barycenter_Y, Orientation_Deg, Length_L, Width_W, Width_WB, Hole1_X, Hole1_Y, Hole1_Diameter, Hole2_X, Hole2_Y, Hole2_Diameter` (holes sorted by decreasing diameter).

---

## Limitations and possible improvements

- **Narrow watershed margin.** The seed fraction works only between 0.34 and 0.36 on this dataset. Images with rods touching along a longer stretch could need a different value, or a fallback that splits pieces flagged by the area check.
- **Dataset-specific thresholds.** The area limits (`min_rod_area`, `area_max_single_rod`) were measured on this dataset at 4× resolution. A different camera, distance or rod size would require measuring them again; they could be expressed relative to the image size or estimated from the area distribution of the detected blobs.
- **Distractor rejection based on area only.** It works here because the distractors are much smaller than the rods. Shape descriptors (elongation, Hu moments, convexity) would make it more general.
- **Measurements in pixels.** Real-world units need a camera calibration (mm/px).
- **Overlapping rods.** The method handles rods that *touch*. Rods lying on top of each other would hide holes and break the hole-count classification.

---

## How the solution evolved

The project went through several approaches before the final version:

1. **First watershed tests** on example images, then on the rods, with hole filling and an opening before the seeds (`development/Task_2/Touching_bielles/…V2.x`).
2. **Convex hull and convexity defects**, used to find the contact points between rods and cut along them.
3. **First complete version (July)**: iterated median filter against the powder, watershed with a 0.35 seed fraction, and a recursive **"surgical cut"** between the two deepest convexity defects as a fallback for pieces that the watershed could not split. On this dataset the fallback was actually needed twice. It is kept in [`development/Visual_Inspection_Connecting_Rods_v1_surgical_cut.ipynb`](development/Visual_Inspection_Connecting_Rods_v1_surgical_cut.ipynb).
4. **Final version**: the median filter was replaced by the bilateral filter followed by morphological cleanup of the binary mask, and the seed fraction was tuned to 0.34. With these changes **the watershed alone separates every touching pair**, the surgical cut became unnecessary and was removed, and the pipeline is simpler.

The [`development/`](development/) folder keeps the experiments with a short guide to each file. The full step-by-step history is in the [commit list](https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project/commits/main), and the repository as it was before the restructuring is kept in the branch [`v1-original`](https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project/tree/v1-original).

---

## Full report

The written report with the complete reasoning behind each step (including the Otsu formulation and the image moments) is in [`docs/Report_Visual_Inspection_of_Connecting_Rods.pdf`](docs/Report_Visual_Inspection_of_Connecting_Rods.pdf). The original assignment text is in [`docs/assignment/`](docs/assignment/).

**Author:** Matteo Ribichini
