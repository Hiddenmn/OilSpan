# OilSpan

OilSpan estimates three-dimensional connectivity from a few equally spaced two-dimensional sections. It returns a probability for each pair of observed islands. If the sections have form labels, it also estimates 25 joint probabilities. Each is the chance that two independently drawn oil voxels belong to one body and have the indicated forms. The sum is the chance of sharing a body. The output does not require a voxel reconstruction.

## Start with one field

Run the following inside `OilSpan/` with Python 3.12. Install PyTorch for your device first. We used PyTorch 2.11.0 with CUDA 12.8. The CPU version also works for prediction. The remaining versions are in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
python example_sections.py --output example
python predict_oil.py example/five_forms.npy --marked --pitch 8 --ask pairs --output out --device cpu
python predict_oil.py example/oil_mask.npy --pitch 8 --output out --device cpu
```

The two files are encodings of one artificial field. In the CPU example the section estimate is about 0.40111. The marked input also gives a volume estimate of about 0.39525. These are probabilities, not percentages. Check the result directly in Python.

```python
import numpy as np

with np.load("out/five_forms.npz", allow_pickle=False) as f:
    w, p = f["weights"], f["pair"]
    m, u = f["island_form_shares"], f["connected_forms"]
    print(f["names"], u)
    print(f["question"], f.get("link_probability"))
    np.testing.assert_allclose(w @ p @ w, f["section_connectivity"])
    np.testing.assert_allclose(m.T @ p @ m, u)
    np.testing.assert_allclose(u.sum(), f["volume_connectivity"])
```

## Reproduce the measured example in Section S8

With the [OilSpan label archive](https://github.com/Hiddenmn/OilSpan/releases/tag/v1.0.0), run the following with a new output directory.

```sh
python example_field.py OilSpan_labels_v1.0.0.zip --output water_injection
```

The program reads only sections 625, 633, 641, 649 and 657 from the water-injection stack for the 16 predictions and both possible answers. It then opens the complete 33-section interval to score them. The mean Brier score and matrix error are 0.018947 and 0.113348. After one simulated check per field they are 0.006653 and 0.108180. In `squares.csv`, first and second are zero-based island indices for the question. The answer is 1 if the islands share a body. In `matrices.csv`, the 25 entries per field are ordered form pairs. These are individual field averages for one group of sections.

## Use measured sections

Supply a NumPy `.npy` array ordered by plane, row and column. Each plane is square. Stack only the measured planes, in order. With planes 0, 8, 16, 24 and 32 supply five planes and `--pitch 8`. The pitch is a count of native voxels. The measurements in the paper use isotropic voxels. A path can turn back in depth but must stay in the field.

| Input | Values | Outputs |
|---|---|---|
| Binary | 0 background, 1 oil | Island map, pair probabilities and section connectivity |
| Marked, with `--marked` | 0–2 non-oil, 3 film, 4 corner, 5 droplet, 6 column, 7 cluster | Also the joint matrix and volume connectivity |

A directory of inputs activates lateral matching for marked fields. For the main comparison put **only the squares from one region on the same five sections of one stack** in that directory. The command reads all its `.npy` files. `--match scan` requests the common multipliers explicitly. Use `--match none` for independent fields. `--match field` fits multipliers within each field. The default `auto` chooses none for a single field and scan for several. Fields with one island do not contribute to fitting the common multipliers. Use `--skip-empty` to report and skip fields without visible oil.

Each `.npz` uses zero-based island indices. In `island_map`, −1 means background. Each row of `centres` gives the measured plane index, row and column. `area` counts pixels. `weights` gives end planes half weight and sums to one. `pair[i,j]` is the probability that two islands share a body. `connected_forms[r,t]` is the probability that independent oil voxels sampled with replacement have forms r and t, in that order, **and** share a body. Its indices follow `names`. Divide the matrix by its sum only to condition on a connection.

## Check a connection

Choose `--ask pairs` for the pair score, `--ask sum` for volume connectivity with marked input or section connectivity with binary input or `--ask forms` for the volume matrix. The last option needs marked input. The question maximises expected reduction in a squared loss under the fitted distribution. A question of `[-1,-1]` means no eligible pair. When a question is available, index 0 of `pair_given_answer` or `matrix_given_answer` assumes separation and index 1 assumes connection. The form counts stay fixed.

```sh
python inspect_oil.py out/five_forms.npz partial.npy update.npz --initialise
```

On real data, read the next rectangle printed by the program. Fill only that area in `partial.npy` from the native oil mask. Keep signed int8 codes −1 for unknown, 0 for background and 1 for oil. Array slices exclude the upper limits. Save the array and repeat without `--initialise`. Stop at a definite answer or an exhausted area budget. A partial path need not decide the question.

## Check the results in one command

Run `python run_checks.py` inside `OilSpan/` with the complete distribution. This verifies the files, recalculates the spatial comparisons from the stored field measurements and checks the published numbers. It prints the four comparisons with the residual U-Net, including the corners. Temporary tables are removed when the command finishes. Add `--algorithms` to check the algorithms and verify spatial tests by direct sign enumeration. Use `--files` alone for a checksum check with only the Python standard library. The file list in `../SHA256SUMS.txt` covers the core files. Each optional weights archive has its own manifest. The download helper checks the archive and the extracted weights. Run the checks on an unedited copy, with Python assertions enabled.

## Recalculate the tables

These commands need neither images nor training. The first four use the stored measurements. The remaining commands test the bounds, inference and inspection algorithms.

```sh
python verify_benchmark.py --ledger-only
python summarize.py --output tables
python verify_tables.py tables
python spatial_tests.py tables
python bounds.py --triangles --output bounds.csv
python test_theory.py
python test_forest_sweep.py
python test_certified.py
python test_inspect_oil.py
python test_oil.py --device cpu
```

`spatial_tests.py` independently groups fields by specimen and depth. It computes the mean effects and bootstrap intervals, counts all sign patterns up to global sign reversal and applies Holm adjustment within each family and block length. This second calculation covers the matrix comparisons, omission tests, component changes, path models and responses to one answer.

`tables/paired.csv` includes effects by rock, numbers of blocks, signs, raw probabilities and Holm adjustments. `benchmark/comparisons.csv` contains the primary two-level interval estimates. See [DATA.md](DATA.md) for the field keys, outcomes and scope of the other files. Use a fresh output directory for each run. For Table 2, filter `paired.csv` to `family=main`, `length=2`, `region=centre` and `control=resunet`. The errors are 0.078380 and 0.086643. The relative reduction is 9.5%. `verify_tables.py` compares the calculations with the printed entries under `paper_values/`. These include the main and supplementary tables and the crop coordinates. The checks also compare selected values in the figures and text. See `paper_values/figures/` for the plotting data.

## Redraw the figures

The [drawing instructions](figures/README.md) cover all ten main figures and four supplementary figures. For a quick check, install the extra packages in `requirements-figures.txt` and run `python figures/draw.py --only 03 05 06 S3 --output from_tables`. For the other figures, the scripts reconstruct the section views from the two cited label archives. The [field 97 viewer](figures/README.md#explore-field-97) links the five input sections, a path through the volume and the effect of checking one pair on the predicted matrix.

## Rebuild from the reference masks

Download [OilSpan_labels_v1.0.0.zip](https://github.com/Hiddenmn/OilSpan/releases/tag/v1.0.0) and put it in this directory. Keep the archive closed. Its SHA-256 is `91321a886edd71acb578ae93bc5e1c730683b61753951699e7ca56d737eaaecc`. The code crops the supplied planes and calculates the target from the complete field independently. The packaged predictor works without the archive.

```sh
python verify_benchmark.py OilSpan_labels_v1.0.0.zip --device cpu --output replay.csv
```

To repeat the selection and update experiment on the same fields, run `python replay_questions.py OilSpan_labels_v1.0.0.zip --output questions.csv`. The program recomputes the six graph choices and uses the recorded external U-Net question. It scores each new choice and also checks the update at the original index. Use `--first-group` for one set of lateral fields.

To compare path rules on the same network outputs, run `python replay_path_rules.py OilSpan_labels_v1.0.0.zip --device cpu --output paths.csv`. Use `--test` on its own to check all three rules by listing the simple paths in 35 small graphs. On the full fields the script checks the pairwise bounds for each fit, the resulting matrix bounds, and all three sets of scores against the field records.

For the matrix in Table 5, run `python replay_questions.py OilSpan_labels_v1.0.0.zip --matrix --output matrix.csv`. The same five counts per island enter all four estimates. The command compares the initial prediction, a correction for the queried pair alone, an update for all pairs sharing at least one queried island, and the full conditional prediction. Both orders of every pair are updated. The `fixed_` columns repeat the comparison at the saved question indices and are checked against `observations/matrix_update.csv`.

The prediction replay scores all 3,370 evaluations. It checks the stored Brier score and three ways of estimating the form matrix. `weights/` holds the P fits used on the three marked rocks. Its subdirectories `HP`, `HB` and `HK` hold fits that omitted P, B1 and K respectively. To use one directly, specify, for example, `--weights weights/HK`.

## Train on the original folds

The preparation step reuses groups already written to the cache. Reserve several GB for it. The small run uses `--smoke` on both preparation and fitting and writes a separate cache. To repeat the study, prepare all four folds and run the second command for P, HP, HB and HK in turn. Run the last command only after all four are complete.

```sh
python training_data.py OilSpan_labels_v1.0.0.zip --folds P HP HB HK --work work
python train_oil.py --fold P --work work --device cuda --seeds 23 67 109
python verify_benchmark.py OilSpan_labels_v1.0.0.zip --device cpu --refitted work/fitted --output refit.csv
```

A new fit can select a different checkpoint even with the original seeds. Compare the field errors and specimen means. To repeat the second ensemble, pass `--seeds 137 181 223` to training and verification and use a separate `--output-root` for training and that path as `--refitted` for verification.

Run `python replay_routes.py OilSpan_labels_v1.0.0.zip --work work --sensitivity` to check reversals in the central volumes under face contacts, diagonal contacts and a one-voxel opening of the hidden support. The program uses forward reachability and interval components, independently of the shortest-path calculation in the paper. The field counts and weighted masses yield the specimen percentages in `reversals.csv` from `summarize.py`.

To reproduce the four stages of the flooding sequence, run `python replay_sequence.py OilSpan_labels_v1.0.0.zip --work work`. This uses the original three graph fits. It checks all 384 fields against the archived estimates and verifies the two components of the composition variance independently by counting the voxels of each body. The endpoint frequencies and the variance components from the stage matrices are reported by `summarize.py` in `mixing.csv`.

Use `python replay_contacts.py OilSpan_labels_v1.0.0.zip` to rebuild the matrix targets for all three contact rules. This reads full sections from the archive, including fields outside the central training crop. The replay checks 3,370 original references and 6,740 variants. The `contacts` rows produced by `summarize.py` compare the same five stored estimates with each changed reference.

## Comparison models

The original three volume predictors and two sets of boosted trees have separate weights in the sibling directory `ComparisonWeights/`. Their dependencies are in `requirements-controls.txt`. These predictors use their own models and output rules. Each receives the same observed planes. Add `--first-group` to either evaluation for a quick check.

```sh
python -m pip install -r requirements-controls.txt
python replay_volume.py OilSpan_labels_v1.0.0.zip --output volumes.csv --device cuda
python replay_trees.py evaluate OilSpan_labels_v1.0.0.zip --output trees.csv
```

After data preparation, the following commands train one fold. Repeat for the other folds. Both tree modes are needed for evaluation.

```sh
python replay_trees.py fit --fold P --work work
python replay_trees.py fit --fold P --work work --lateral
python fit_volume.py OilSpan_labels_v1.0.0.zip unet --fold P --work work --device cuda
python fit_volume.py OilSpan_labels_v1.0.0.zip maximin --fold P --work work --device cuda
python fit_volume.py OilSpan_labels_v1.0.0.zip resunet --fold P --work work --device cuda
```

Choose thresholds and residual mixture weights on the validation fields only. To calibrate the archived models, omit `--weights` from the first command. To fit and compare only the residual model, use `--models resunet` in both volume commands.

```sh
python calibrate_volume.py OilSpan_labels_v1.0.0.zip --work work --weights work/volume_fitted --output work/calibration --models unet maximin resunet --device cuda
python replay_volume.py OilSpan_labels_v1.0.0.zip --weights work/volume_fitted --calibration work/calibration --output new_volumes.csv --device cuda
python replay_trees.py evaluate OilSpan_labels_v1.0.0.zip --weights work/trees_fitted --output new_trees.csv
```

With newly fitted models, `saved` is the original comparison score. The difference column measures the change from that fit.

### GATv2 and GPS

These graph predictors construct their own nearest-neighbour graphs from the measured islands. They learn pair probabilities directly. In the two modes that use form labels they also regress the matrix. To score the archived models from the masks, run

```sh
python replay_graphs.py OilSpan_labels_v1.0.0.zip --output graphs.csv --device cuda
```

The output contains ten scores per eligible field. To train from the fields prepared by `training_data.py`, run the following commands with each of the four folds (`P HP HB HK`). The first fit uses the five labels within one field, the second adds lateral summaries and the nearest-section estimate, and the third uses binary masks alone.

```sh
python graph_controls.py --work work --fold P --device cuda
python graph_controls.py --work work --fold P --device cuda --lateral
python graph_controls.py --work work --fold P --device cuda --binary
```

Once a mode has been fitted for all four folds, replay it with `--weights work/graph_controls`. For instance, use

```sh
python replay_graphs.py OilSpan_labels_v1.0.0.zip --modes lateral --weights work/graph_controls --output lateral.csv --device cuda
```

## Repeated fits

The sibling folder `RepeatedFits/` contains the graph retrained from the label archive with seeds 23, 67 and 109 in `fitted/`. It also contains the second graph and residual ensembles in `graph_b/` and `volume_b/` (seeds 137, 181 and 223). The training histories are stored next to the weights. To replay the evaluations, start inside `OilSpan/`.

```sh
python verify_benchmark.py OilSpan_labels_v1.0.0.zip --device cpu --refitted ../RepeatedFits/fitted --output graph_refit.csv
python verify_benchmark.py OilSpan_labels_v1.0.0.zip --device cpu --refitted ../RepeatedFits/graph_b --seeds 137 181 223 --output graph_b.csv
python replay_volume.py OilSpan_labels_v1.0.0.zip --models resunet --weights ../RepeatedFits/volume_b --calibration benchmark/seeds_137_181_223 --seeds 137 181 223 --device cuda --output volume_b.csv
```

Match the graph columns `B` and `band_error` with `error` and `mixture` in the volume output by `part,field`. The graph replay carries over the original control columns and the volume replay carries over the original score in `saved`. The results of joining the new predictions are in `benchmark/new_seeds.csv`. To rebuild the second ensembles, set `--seeds 137 181 223` when fitting and calibrating as well. Keep the resulting weights, thresholds and output files in separate directories.

## Component tests and changes to the input

Keep `ComparisonWeights/` next to `OilSpan/`. Install the control dependencies before replaying volume predictions. Run each command with a fresh output path.

```sh
python ablations.py evaluate OilSpan_labels_v1.0.0.zip --output variants.csv --device cuda
python replay_exchange.py OilSpan_labels_v1.0.0.zip --output exchange.csv --device cpu
python replay_exchange.py OilSpan_labels_v1.0.0.zip --recompute --output exchange_raw.csv --device cuda
python replay_templates.py OilSpan_labels_v1.0.0.zip --check-only
python replay_templates.py OilSpan_labels_v1.0.0.zip --output templates.csv --device cuda
python replay_volume.py OilSpan_labels_v1.0.0.zip --models resunet --sequence --device cuda --output sequence_mixture.csv
```

- The first command scores the fitted variants on 2,510 fields. To refit them, prepare fold P as above and run `python ablations.py fit --work work --device cuda`, then add `--weights work/ablations` to evaluation. The unaltered branch keeps its original weights.
- Both exchange commands keep the estimated masses fixed as the connections change. The first uses the saved levels in `benchmark/merges.npz`. The second recomputes those levels from sections. The output also records forms and bodies that none of the measured sections reveal.
- The template check counts regions affected by nearby reference examples during preparation of the masks. The full command replaces these labels with the initial within-section proposals in memory and recalculates both inputs and targets. The source archive is read only.
- The final command checks all 576 matrices from the three later flooding states in the original and P-omitted comparisons. Use the supplied residual weights with the calibrated threshold mixture.
- The question replay above also writes errors for the matrix with true grouping and estimated masses, and the interaction term that converts those changes to the observed change against the full volume.

### Testing the components on an omitted specimen

```sh
python replay_omission.py OilSpan_labels_v1.0.0.zip --output omitted.csv --device cuda
```

This reproduces the omission columns of Table 4 and the per-rock results in Section S8. The script checks the two source specimens, the altered settings and the selected validation epoch for each saved fit. It reads the original labels to rebuild all 508 fields. To check just one fold add `--folds HP` for P, `--folds HB` for B1 or `--folds HK` for K. Use `--original` for the full network from Tables 2 and 3.

For a fresh comparison, first prepare HP, HB and HK with `training_data.py`. Each fold uses three seeds for six link and four composition networks, including the complete model fitted in the same run as the variants. The two commands below use a new output folder. Use `--resume` on the training command to keep completed fits if interrupted.

```sh
python fit_omission.py --work work --device cuda --output work/omitted
python replay_omission.py OilSpan_labels_v1.0.0.zip --weights work/omitted --output fresh.csv --device cuda
```

The published scores are tied to the supplied weights. Refitting can change the numerical predictions, particularly where validation scores at successive epochs are close.

### Changing the field or the measured planes

Use the same archive, with `ComparisonWeights/` in place. Start with `--smoke` for a small run. Add `--model graph` or `--model volume` to check one side at a time, with a different output name for each run. The default checks both. Use an otherwise free GPU for the widest fields.

```sh
python replay_windows.py OilSpan_labels_v1.0.0.zip --output windows.csv --device cuda
python replay_density.py OilSpan_labels_v1.0.0.zip --output density.csv --device cuda
```

The first command compares 2,319 estimates with `observations/windows.csv`. Select one or more groups with `--regions rim end wide`. The rim contains 2,002 outer fields and the ends contain 190 shorter fields. Both use fits excluding the target rock. The 127 wider fields use the original fits. The graph run also counts which island pairs in the wider volumes remain connected inside the smaller windows.

The second compares 4,569 results with `observations/density.csv`. Use `--settings spacing` to compare three, five and nine sections. The matched comparison uses the 505 fields eligible at all three spacings. Use `--settings noise` for five sections with unchanged labels or with random changes at two rates. The three draws per rate reuse the same 508 central fields. Each volume prediction uses the saved validation threshold for its spacing. The five-section observations without perturbation occur in both subsets and only once in the full output.

## Oil masks from the binary series

The 1,849 fields in Supplementary Section S6 come from 16 stacks. Five have an additional grid around the centre. The 21 group keys map to 11 reporting conditions. These are repeated measurements when they share a specimen.

To start from the archived files, place the downloads in a directory called `raw`. Give the files the short names below or change the arguments to their original paths. Either select a subset or run all four preparation steps in order.

| Argument | File from the source archive |
|---|---|
| `--b1` | [DRP 229](https://doi.org/10.17612/kt0b-sz28), `Core_1_imbFo0_3_45_zoom_segmented.am` |
| `--b2` | [DRP 229](https://doi.org/10.17612/kt0b-sz28), `Core_2_imbFo0_3_5_zoom_segmented.raw` |
| `--ketton` | [Water-wet Ketton](https://doi.org/10.17612/p7ht11), `WF1_5um_1030x1033x3051_8b_segmented.raw` |
| `--ww`, `--mw` | [DRP 1131](https://doi.org/10.17612/43x3-w788), Drainage 2 from each Bentheimer plug. Supply `8bit/0.tif` from each `segmented.tar.gz`, or the two tar files. |
| `--bgs` | [BGS 84189](https://doi.org/10.5285/4097dcae-a37e-4636-8711-a68f497e8826), `Imbibition_time_series_oil_seged.zip`, frames 001, 208 and 416 |
| `--berea` | [Berea](https://doi.org/10.5281/zenodo.1100984), `Khanamiri et al 2016.zip`, oil images 0078 through 1123 for each state |

```sh
python prepare_masks.py --b1 raw/B.am --b2 raw/B2.raw --ketton raw/WF1.raw --output masks
python prepare_masks.py --ww raw/WW.tif --mw raw/MW.tif --output masks
python prepare_masks.py --bgs raw/S.zip --output masks
python prepare_masks.py --berea raw/R.zip --output masks
python replay_binary.py masks --format cropped --device cuda --output binary_scores.csv
```

Preparation takes about 7.5 GB for all stacks. The converter writes 0/1 arrays in section, row, column order. It hashes the packed oil bits against `benchmark/oil_masks.json`. The `ring_` arrays preserve the native origins of the margin squares and leave unrelated pixels zero. For a short test, add `--groups B --smoke` to the replay. For OilSpan alone, add `--graph-only`. To reproduce the comparison of two question choices without fitting or loading the remaining controls, add `--answers-only`. The full run needs the comparison dependencies. A single field can have hundreds of islands. The replay evaluates each graph separately, so the final digits of the graph controls may differ from a batch calculation.

With your own arrays you can skip conversion. Use `--format native` for the original integer codes or `--format binary` for 0/1. Use the names in `benchmark/grids.csv` followed by `.npy`. Each file must start at the original origin. For K1 to K3, all three identifiers refer to the same complete WF1 stack. The `ring_` groups then reuse the full central source. The index origin for the six Berea arrays is image 0078. Use local coordinates only with `--format cropped`.

## A check in hydrogen and brine

From [Jangda et al. (2024), Zenodo version 2](https://doi.org/10.5281/zenodo.10500728), download the eight wet segmented volumes with file prefixes 07, 10, 13, 16, 19, 22, 25 and 28. Keep the zip files intact in `clashach/`. The replay verifies their MD5 checksums against the archive record and reads the section stacks in native order. It needs the comparison network weights and the original calibration for P.

```sh
python replay_transfer.py clashach --device cuda --output transfer.csv
```

For a short run use `--scans 7 10 --smoke` and a different output file. The complete grid covers 324 locations at each of eight visits to the same sandstone plug. The four drainage scans contribute 1,119 visits with at least two islands and the four imbibition scans 1,131. The models receive only masks of hydrogen on five planes. Within each selection rule the four predictors use the same question and answer. If there is no candidate the score stays unchanged. The full stack supplies the reference. The sampling and comparisons are in `benchmark/analysis_clashach.md`. The summaries include results by scan, both block lengths and a second calculation excluding any field that touches the exterior.

To recreate the illustrated fields using just files 07 and 10, run `python clashach_example.py clashach --output example_hydrogen`. It picks index 30 from the central squares using observed hydrogen counts alone. Each NumPy archive contains the section view, phase block, island labels, complete-body IDs, question, answer and conditional probabilities. The ID for a body is local to a field.

## Numerical precision

The three marked volume networks and the two hydrogen volume networks used CUDA bfloat16 autocast for their convolutions. To compare them with single-precision inference, add `--fp32` to the commands for the main comparisons. This also disables TensorFloat-32. Keep the same fitted weights, thresholds and calibration. For both runs, use the complete inputs listed above and a fresh output file.

```sh
python replay_volume.py OilSpan_labels_v1.0.0.zip --models resunet maximin unet --device cuda --fp32 --output volumes_fp32.csv
python replay_transfer.py clashach --device cuda --fp32 --output transfer_fp32.csv
```

The long volume table gives one row per field and network. The `saved` column uses the original evaluation and `error` gives the new matrix error for that field. To work from the supplied results, run `summarize.py` as above. In its output directory, `precision.csv` gives equal-rock means. The `precision` family in `paired.csv` uses the same groups as the main analysis. In `precision_transfer.csv`, each selection rule uses one question for all four predictors per field. Read `changed` once per phase and rule to count the questions that changed. The original scores have the suffix `_mixed`.

## Data credit

The [OilSpan five-form labels](https://github.com/Hiddenmn/OilSpan/releases/tag/v1.0.0) reproduce the research team’s existing reviewed section annotations at their native resolution. We retained codes 3–7 and assigned all other pixels to background. The carbonate masks come from the MM-PoreFormer contributors’ reviewed annotations of [Pak et al.](https://doi.org/10.6084/m9.figshare.c.4190738). The Bentheimer and Ketton masks come from the team’s annotations of [Jackson et al.](https://doi.org/10.17612/kt0b-sz28) and [Scanziani et al.](https://doi.org/10.17612/p7ht11). The derived masks retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected windows, extracted island and component statistics and fitted the connectivity models. Separate terms apply to the scans and phase masks in the original repositories.

For the hydrogen check, we used Z. Jangda, H. Menke, A. Busch, S. Geiger, T. Bultreys and K. Singh (2024), [X-ray microcomputed tomography (µCT) datasets of hydrogen (H₂) drainage and imbibition in a layered sandstone at reservoir pressure and temperature conditions](https://doi.org/10.5281/zenodo.10500728), version 2, Zenodo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We took subvolumes from the segmented scans, isolated hydrogen, coloured selected sections and calculated connectivity and the effect of one check. See also the [associated study](https://doi.org/10.1016/j.ijhydene.2024.02.233).
