# Polygon-derived boundary targets for touching buildings

This report documents Canopy's controlled research experiment for [issue #7](https://github.com/imharrisonking/canopy/issues/7): testing whether adding a polygon-derived boundary/contact target channel and seed-and-grow post-processing separates touching SpaceNet 2 buildings better than binary connected components, and whether the gain earns its complexity. For a narrative step-by-step walkthrough with architecture diagrams, see [Tutorial 05: Separating Touching Buildings with Polygon-Derived Boundary Targets](../tutorials/05-separating-touching-buildings-with-boundary-targets.md).

## Executive summary and verdict

- **Clear instance-separation gain on held-out Paris test tiles (`146` tiles, `2,123` GT buildings $\ge 10\text{ m}^2$):** Replacing binary connected components with a 2-channel `foreground_boundary` target (`ConvNeXt-Tiny U-Net`, `bce_dice`, **+33 parameters**, identical `3.42 / 4.33 GiB` VRAM) raised overall instance **F1@0.50 from `0.7236` to `0.7588` (`+3.52 pp`)**, adjoining-tiles **F1@0.50 from `0.7133` to `0.7588` (`+4.55 pp`)**, and interior-only **F1@0.50 from `0.6964` to `0.7500` (`+5.36 pp`)**.
- **Substantial drop in touching-building merges:** Merge events fell **35.6%** (`180 → 116`) and merged ground-truth buildings fell **40.2%** (`403 → 241`). Specifically on the `305` verified adjoining GT buildings, instance **recall@0.50 jumped `+15.74 pp`** (`33.44% → 49.18%`) and the merge rate dropped **`-19.67 pp`** (`57.38% → 37.70%`).
- **Semantic IoU improved slightly too:** Held-out Paris semantic micro IoU rose **`+0.59 pp`** (`0.7262 → 0.7321`), showing that joint boundary supervision sharpens roof edges without hurting pixel-level foreground quality.
- **Honest trade-off (over-splitting):** Split events rose from `50` (`2.4%` of GT) to `94` (`4.4%` of GT), mainly on large multi-wing or stepped-roof complexes where internal roof ridges resemble party walls. Net excess instance errors (excess merges + excess splits) still fell **13.7%** (`277 → 239`).
- **Recommendation — earns its complexity; defer a dedicated instance model:**
  1. **Keep the 2-channel boundary target in Canopy** as the recommended low-cost upgrade whenever per-building instance identity matters (building counts, rowhouse separation, per-rooftop attribution). Adding 1 output channel costs `+33` parameters and ~1.8 min extra training time per 30 epochs on a Modal A10.
  2. **Defer a dedicated instance segmentation architecture** (such as Mask R-CNN or Mask2Former) for now. Area-based solar PV screening ([#9](https://github.com/imharrisonking/canopy/issues/9)) primarily depends on total usable footprint area rather than parcel-level party-wall splits, and the 2-channel U-Net already captures most of the low-hanging separation gain without adding anchor/query heads, NMS, or heavy inference dependencies.
  3. **Keep the published `v0.7.0` 4-AOI 1-channel bundle as the default inference artifact** until a multi-city (4-AOI) 2-channel checkpoint is trained and wired into `canopy infer`.

## Experimental protocol

### Dataset, verified adjoining subset, and tile-border clipping policy

Both models trained and evaluated on the exact same frozen SpaceNet 2 `AOI_3_Paris` 1 km spatial split (`paris-full-1km`, snapshot `a8145f16dfbe754a38c25f5c2a88638acb40512d71bff4fc12f467132089c05b`, `802` train / `200` validation / `146` test tiles). Individual building polygons are read directly from each tile's preserved SpaceNet 2 GeoJSON (`manifest.json["samples"][*]["labels"]`) without mutating the snapshot.

- **Verified adjoining-buildings subset:** A tile is included in the adjoining subset if at least two distinct ground-truth building polygons lie within `1.0 m` in local UTM metres or collapse into the same 8-connected component under standard binary rasterization. On the held-out Paris test split (`146` tiles), **`49` tiles** (`1,811` GT buildings) contain **`174` verified adjoining pairs** (`305` adjoining GT buildings), including `17` tiles (`22` pairs, `41` GT buildings) where the ground-truth binary mask itself merges distinct buildings.
- **Tile-border clipping and minimum-area policy:**
  - All observed pixels remain scored in semantic IoU / Dice / Precision / Recall (`nodata = 255` excluded).
  - Ground-truth polygons are clipped to each tile's observed image pixels (`dataset_mask() > 0`) so buildings wholly hidden under image nodata are not counted as false negatives.
  - For instance evaluation, all ground-truth and predicted buildings below `min_area_m2 = 10.0 m²` (including tiny clipped tile-border slivers and tiny interior structures, matching Canopy's `--min-area-m2 10` convention) are excluded from matching.
  - Substantial edge-clipped buildings (`area_m2 >= 10.0 m²`) remain in the primary `All tiles` and `Adjoining tiles` metrics, and a separate **`Interior only`** breakdown excludes every border-touching building (`1,473` of `2,123` test buildings) so edge-clipping effects stay transparent.

### Controlled model and target comparison

| Setting | Binary CC baseline (`#41`) | Boundary seed-grow (`#7`) |
| --- | --- | --- |
| **Config** | [`spacenet2-convnext-tiny-unet-bce-dice.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-bce-dice.toml) | [`spacenet2-convnext-tiny-unet-boundary.toml`](../configs/experiments/spacenet2-convnext-tiny-unet-boundary.toml) |
| **Architecture & params** | `ConvNeXt-Tiny U-Net` (`out_channels = 1`, `31,935,713`) | `ConvNeXt-Tiny U-Net` (`out_channels = 2`, `31,935,746`, **`+33`**) |
| **Training recipe** | 30 ep, AdamW (`lr=2e-4`, cosine + 2-ep warmup), BF16, NHWC, `bce_dice`, seed `42` | Identical (`boundary_weight = 1.0`, `boundary_positive_weight = 1.0`) |
| **Targets** | Ch 0: binary building foreground | Ch 0: binary foreground; Ch 1: `2 px` polygon perimeter stroke + `2 px` inter-polygon contact zone |
| **Modal A10 training run** | `20261227T213512.160449Z-spacenet2-convnext-tiny-unet-bce-dice` (best epoch `29`) | `20261230T111647.283457Z-spacenet2-convnext-tiny-unet-boundary` (`19.4 min`, `3.42 / 4.33 GiB` VRAM, best epoch `23`) |
| **Post-processing** | 8-connected components of `p_fg >= t_fg` | 4-connected interior seeds `p_fg >= t_fg & p_bnd < t_bnd` (`>= 25 px`), vectorized simultaneous region growing back into `p_fg >= t_fg`, plus unseeded foreground component fallback |

### Instance matching and merge/split error definitions

- **Instance Precision / Recall / F1:** Optimal 1-to-1 matching maximizing total polygon IoU in local UTM metres (exact Kuhn–Munkres assignment) at **IoU $\ge 0.50$** (matching the SpaceNet 2 building F1 standard) and **IoU $\ge 0.75$** (stricter geometric alignment).
- **Merge error:** One predicted instance overlaps $\ge 2$ distinct GT buildings by at least `25%` of each GT building's area (`merge_events` counts merged predictions; `merged_gt_count` counts GT buildings absorbed into merges; `excess_merges = sum(k - 1)`).
- **Split error:** One GT building is overlapped by $\ge 2$ distinct predicted instances by at least `25%` of each prediction's area (`split_events` counts fragmented GT buildings; `split_pred_count` counts split predictions; `excess_splits = sum(k - 1)`).

## Validation threshold calibration

Thresholds were tuned strictly on the `200`-tile Paris validation split (`canopy evaluate-instances --split validation --tune-thresholds`) by maximizing validation instance **F1@0.50** (ties broken by adjoining-tile F1@0.50, fewest total merge + split events, then semantic IoU) and frozen before running a single held-out test comparison:

- **Binary CC baseline (`issue7-baseline-val-sweep`):** Best `fg = 0.45` → validation **F1@0.50 = `0.7440`** (`P = 0.7885`, `R = 0.7043`), adjoining-tiles F1@0.50 = `0.7375`, `227` merges, `62` splits, semantic IoU = `0.7182`. Raising `fg` from `0.40` to `0.60` barely reduced adjoining-building merge rate (`54.1% → 52.4%`), confirming that binary thresholding alone cannot separate touching roofs.
- **Boundary seed-grow (`issue7-boundary-val-sweep`):** Best **`fg = 0.60, bnd = 0.45`** → validation **F1@0.50 = `0.7647`** (`+2.07 pp`, `P = 0.7775`, `R = 0.7522`), adjoining-tiles F1@0.50 = `0.7640` (`+2.65 pp`), `136` merges (`-40.1%`), `128` splits, semantic IoU = `0.7176`.

## Held-out Paris test results (`146` tiles)

![Held-out Paris test semantic and instance comparison and validation merge-split trade-off](images/boundary-targets-summary.png)

*Figure 1: Left — held-out Paris test semantic IoU, instance F1@0.50 across all tiles, adjoining tiles, and interior-only buildings, and recall@0.50 on verified adjoining GT buildings. Right — validation merge vs split trade-off as the boundary separation threshold varies at `fg = 0.60`.*

| Metric (held-out Paris test, `146` tiles) | Binary CC (`fg=0.45`) | Boundary Seed-Grow (`fg=0.60, bnd=0.45`) | Delta |
| --- | ---: | ---: | ---: |
| **Semantic IoU** (all observed pixels) | `0.7262` | **`0.7321`** | **`+0.59 pp`** |
| **Semantic Dice / Precision / Recall** | `0.8414` / `0.8390` / `0.8437` | **`0.8454`** / `0.8557` / `0.8352` | `+0.40 pp` Dice |
| **All tiles F1@0.50** (`2,123` GT) | `0.7236` (`P=0.7804`, `R=0.6745`) | **`0.7588`** (`P=0.7817`, `R=0.7372`) | **`+3.52 pp`** |
| **All tiles F1@0.75** (`2,123` GT) | `0.4007` (`P=0.4322`, `R=0.3735`) | **`0.4112`** (`P=0.4236`, `R=0.3994`) | **`+1.04 pp`** |
| **Adjoining tiles F1@0.50** (`49` tiles, `1,811` GT) | `0.7133` (`P=0.7739`, `R=0.6615`) | **`0.7588`** (`P=0.7824`, `R=0.7366`) | **`+4.55 pp`** |
| **Interior-only F1@0.50** (`1,473` non-border GT) | `0.6964` (`P=0.7682`, `R=0.6368`) | **`0.7500`** (`P=0.7791`, `R=0.7230`) | **`+5.36 pp`** |
| **Adjoining GT Recall@0.50** (`305` GT) | `0.3344` (`102 / 305`) | **`0.4918`** (`150 / 305`) | **`+15.74 pp`** |
| **Adjoining GT Merge Rate** (`305` GT) | `57.38%` (`175 / 305`) | **`37.70%`** (`115 / 305`) | **`-19.67 pp`** |
| **Binary-Merged GT Recall@0.50** (`41` GT) | `0.3659` (`15 / 41`) | **`0.4146`** (`17 / 41`) | **`+4.88 pp`** |
| **Merge events / Merged GT buildings** | `180` / `403` (`19.0%` of GT) | **`116`** / **`241`** (`11.4%` of GT) | **`-64` (`-35.6%`) / `-162` (`-40.2%`)** |
| **Split events / Split predictions** | **`50`** / `104` (`2.4%` of GT) | `94` / `207` (`4.4%` of GT) | `+44` (`+2.0 pp`) |
| **Net excess errors** (`excess_merges + excess_splits`) | `223 + 54 = 277` | **`125 + 114 = 239`** | **`-38` (`-13.7%`)** |

Two secondary findings stand out from the breakdowns:

1. **Tile-border clipping dampened the binary baseline's apparent penalty:** Interior-only F1@0.50 jumped **`+5.36 pp`** (`0.6964 → 0.7500`) vs `+3.52 pp` across all buildings, because clipped border buildings are less likely to belong to complete multi-building rows inside the tile.
2. **Recall drove almost the entire F1 gain without sacrificing precision:** Overall precision stayed flat (`0.7804 → 0.7817`) while recall rose **`+6.27 pp`** (`0.6745 → 0.7372`), because breaking one merged blob covering 3 rowhouses into 3 valid footprints turns 1 FP + 3 FNs into 3 TPs.

## Paired qualitative examples

### Separation gains on dense Paris rowhouses and urban blocks

![Paired qualitative comparison showing boundary separation gains on held-out Paris test tiles](images/boundary-paired-instances-wins.jpg)

*Figure 2: Four held-out Paris test tiles (`img781`, `img735`, `img913`, `img691`) where polygon-derived boundary targets cleanly split merged terrace rows and adjacent houses. Fill colors are arbitrary categorical instance IDs (so distinct colors side-by-side indicate separated buildings, while one shared fill color indicates a merged blob); gold outlines in column 2 mark verified adjoining GT polygons, and red outlines in columns 3 and 5 mark predicted merge errors.*

- **`AOI_3_Paris_img913`:** Binary CC produced `5` merge events (`F1@50 = 0.72`); boundary seed-grow reduced merges to **`1`** with **`0` splits** and raised **`F1@50 = 0.82` (`+10.6 pp`)**.
- **`AOI_3_Paris_img691`:** Dense terraced rows where Binary CC merged `6` clusters (`Pred = 58` vs `GT = 71`, `F1@50 = 0.73`); boundary seed-grow recovered `64` individual roofs (`F1@50 = 0.83`, `+10.1 pp`, `1` split).
- **`AOI_3_Paris_img781` and `img735`:** Cut merges from `10 → 6` and `9 → 4`, raising F1@50 from `0.69 → 0.74` and `0.62 → 0.70`.

### Honest failure modes: over-splitting and persistent merges

![Paired qualitative comparison showing over-split regressions and persistent merges on held-out Paris test tiles](images/boundary-paired-instances-failures.jpg)

*Figure 3: Four held-out Paris test tiles highlighting the remaining error modes: over-splitting multi-wing or stepped-roof buildings (`img1311`, `img551`) and persistent merges on continuous shadow-obscured terrace blocks (`img870`, `img825`). Note that boundary seed-grow still improved per-tile F1@0.50 on all four tiles (`+5.3` to `+13.5 pp`), while exposing where the approach stops.*

- **Over-splitting (`img1311`, `img551`):** Splits increased (`1 → 5` and `0 → 4`) on elongated residential blocks with internal roof height steps, dormer shadows, or L-shaped courtyard wings that visually resemble parcel party walls in 0.3 m RGB.
- **Persistent merges (`img870`, `img825`):** Continuous urban terraces sharing flat or uniformly coloured roof materials still lacked a strong enough visual seam in 0.3 m RGB (`p_bnd` remained weak or broken along the shared wall), leaving `4–6` merge events per tile.

## Reproducing the experiment

```sh
# 1. Local CPU smoke check (4-tile Paris fixture)
uv run --locked --extra training canopy train \
  --manifest data/prepared/paris-tiny-smoke/manifest.json \
  --config configs/experiments/spacenet2-unet-boundary-smoke.toml \
  --device cpu

# 2. Train 30-epoch Paris ConvNeXt-Tiny boundary model on Modal A10
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action train \
  --manifest datasets/paris-full-1km/manifest.json \
  --config spacenet2-convnext-tiny-unet-boundary.toml \
  --run-id issue7-convnext-tiny-boundary-30ep

# 3. Tune thresholds on validation only
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate-instances \
  --manifest datasets/paris-full-1km/manifest.json \
  --run-path runs/issue7-convnext-tiny-boundary-30ep/<RUN-FOLDER> \
  --split validation \
  --tune-threshold \
  --run-id issue7-boundary-val-sweep

# 4. Run single frozen held-out test comparison against the binary baseline
uv run --locked --extra workflows modal run -m workflows.backends.modal \
  --action evaluate-instances \
  --manifest datasets/paris-full-1km/manifest.json \
  --baseline-run-path runs/issue41-convnext-tiny-bce-dice-30ep/<BASELINE-FOLDER> \
  --boundary-run-path runs/issue7-convnext-tiny-boundary-30ep/<BOUNDARY-FOLDER> \
  --split test \
  --baseline-fg-threshold 0.45 \
  --boundary-fg-threshold 0.60 \
  --boundary-threshold 0.45 \
  --gallery-count 8 \
  --run-id issue7-paris-test-comparison
```
