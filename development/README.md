# Development archive

This folder keeps the **experiments and intermediate versions** written while building the final pipeline. They are not needed to run the project: the final, cleaned-up implementation is [`Visual_Inspection_Connecting_Rods.ipynb`](../Visual_Inspection_Connecting_Rods.ipynb) in the repository root.

The files are kept as they were, so they show how the solution evolved. Comments are mostly in Italian, and some scripts still point to the old image folder `ispezione-bielle-immagini/`, which was removed because it duplicated `immagini-task1/` and `immagini-task2/`. To run them exactly as they were, check out the tag [`v1-original`](https://github.com/RibUnibo/Visual-Inspection-of-Connecting-Rods-Project/tree/v1-original).

## Contents

| Path | What it is |
|---|---|
| `Visual_Inspection_Connecting_Rods_v1_surgical_cut.ipynb` | First complete version (July): iterated median filter, watershed with a 0.35 seed fraction and a recursive "surgical cut" along convexity defects for pieces the watershed could not split. Replaced by the final notebook, where the watershed alone separates every rod |
| `Task_1/Task1.ipynb` | First notebook for Task 1 (separated rods) |
| `Task_1/Report_Bielle_Labelled.xlsx` | Report produced by that notebook |
| `Task_2/Task2.ipynb` | First notebook for Task 2, later merged into the final notebook |
| `Task_2/Report_Bielle_Task2.xlsx` | Report produced by that notebook |
| `Task_2/Filtering_bielles/` | Tests on removing the iron-powder ("salt & pepper") noise and first attempts at rejecting screws and washers |
| `Task_2/Touching_bielles/convex_hull.py` | First approach to touching rods based on the convex hull and convexity defects |
| `Task_2/Touching_bielles/watershedV2.py`, `pills.jpg` | Watershed example found online, tested on a sample image of pills |
| `Task_2/Touching_bielles/Bielle_task2_watershed_V2.1…V2.5.py` | Successive versions of the watershed on the rods (hole filling, opening before the sure foreground, CLAHE, adaptive variant) |
| `Task_2/Touching_bielles/Watershed_fixed.py` | Watershed with 4× upsampling and an area limit for single rods: the basis of the final segmentation |
| `Task_2/Touching_bielles/Bielle_task2_test_V3.1.py`, `V3.2.py` | Tests of the "surgical cut" between contact points, used as the fallback when the watershed fails |
| `Task_2/Touching_bielles/Watershed.ipynb`, `test.py` | Scratch notebook and adaptive-threshold test |

## Commit history

The full step-by-step history is on GitHub under **Commits**. Each commit message (in Italian) describes what changed, from the first watershed tests to the final notebook.
