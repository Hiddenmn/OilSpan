# Measurements and tables

## Units and indexing

Join the main records on `(part, field)`. A field number alone is not unique. Do not join by row order. In the location table, `section0` is the native index of the first section in the public archive. `depth` subtracts that stack's index origin. The zero-based row and column offsets use the original image. In some secondary tables `z, y, x` are local to a cropped grid. Use the location table for raw-image replay. Use `width` for both sides of a square and `pitch` for the distance between measured planes in native voxels. There are `4*pitch + 1` native planes in a standard five-section window, including both endpoints.

A reference body consists of face-connected oil voxels inside the entire window. An island is a four-connected set on a measured plane. The labels of individual sections do not encode a persistent body identifier. Only the complete volume supplies such identifiers. OilSpan reads form codes on individual planes without propagating them. Some preliminary annotations in two source stacks used nearby examples. The origin and template records below describe that part of the source workflow.

The matrix is symmetric. Columns `u00` through `u44` store its upper triangle in order film, corner, droplet, column and cluster. Restore the lower triangle by reflection. Count each off-diagonal entry twice when taking the full sum or the absolute error. Each cell is a joint probability. A zero is a measured or estimated zero. An empty entry denotes a quantity that was unavailable or did not apply.

## benchmark/

- **locations.csv** contains 508 centre rows (parts te8 and an16), 2,002 outer rows (side8 and side16), 352 corners (corn8 and corn16) and 508 evaluations of the central windows after excluding a specimen from fitting (foPe, foBe and foKe). The last group reuses physical windows. There are 2,862 distinct locations. The initial state in P enters the sequence experiment separately.
- **B** is the Brier score for distinct islands, with weight proportional to the product of trapezoidal areas. The matrix errors are sums of absolute differences across 25 entries. For OilSpan, `field_error` uses one field, `band_error` uses the lateral fields at the same five depths and `stack_error` uses the sampled region across depths in that stack.
- **trees, unet, maximin, resunet** are the lateral errors of the boosted trees, three-dimensional U-Net, U-Net with a maximin loss and residual encoder U-Net, respectively. **extra_controls.csv** adds refitted lateral trees, GATv2, GPS, and two residual threshold mixtures, lateral and single.
- **training.csv** identifies the 9,360 candidate fitting and validation views. Folds and inclusion rules are in `training_data.py`. P trains on the carbonate only. HP trains on B1 and K, HB on P and K, and HK on P and B1.
- **thresholds.csv** gives validation errors and choices at the five levels. **threshold_mixture.csv** gives the lateral residual weights. The level codes 64, 96, 128, 160 and 192 index the occupancy cutoffs defined in `volume_models.py`. The `best` field is the selected code and `one` is the error at that code. `error` uses the fitted convex mixture.
- **comparisons.csv** records the primary effects and 95% two-level intervals. **epochs.csv** and **retraining.csv** record the original training choices and the independent rerun of OilSpan using the same seed list. **new_seeds.csv** and **seeds_137_181_223/** describe the second ensembles of both OilSpan and the residual control. Keep repeated fits separate from the original fits.

- **grids.csv** gives the native origin, shape and oil codes for each stack in Table S1.
- **origins.csv** counts oil pixels in the assisted stacks and the subset classified with nearby examples. **templates.csv** identifies each such eight-connected region. `original` is the archived code and `local` is the earlier within-plane proposal.
- **merges.npz** stores levels of pair merges for the signed-distance and residual estimates. **bounds.csv** contains lower bounds under the specified mass assignments.
- **binary_calibration.json** gives the mapping used for binary connection estimates.

- **oil_masks.json** records the shapes, margin coordinates and packed-bit SHA-256 digests of the 21 sampled grids. `prepare_masks.py` packs the last axis in little-endian bit order.

## observations/

The following files provide numerical measurements on which the supplemental analyses are based. Recalculating a summary from these records is different from retraining a model. The included training programs cover OilSpan, the three volume controls, both lateral tree models, GATv2 and GPS. The package also includes refitting and replay for the component variants and a complete replay of the gas experiment. For the other binary series, `prepare_masks.py` decodes the source files and `replay_binary.py` regenerates the field scores.

| File | Interpretation |
|---|---|
| census | All fields in the main sampling table, including excluded empty and single-island fields. n_pairs counts distinct pairs. p_pairs counts connected pairs. |
| delineations | Overlap and connection agreement for two segmentations of B1 and K, with the two volume totals and their absolute gap. |
| islands | Measured plane number (0–4), area in pixels, form code and full-volume body identifier for each island. Body IDs have meaning only inside a field. |
| matrices | Reference and five lateral estimates for each location and fold. |
| contacts | Two alternate reference matrices for each evaluation, with the oil voxel count and number of bodies under each rule. The diagonal rule uses 26 neighbours. The opening rule restores the five measured planes before using six neighbours. The estimated matrices are unchanged. |
| individual | Single-field matrix (U_) and pair (B_) errors, the stack controls and lateral GATv2 and GPS pair scores. The suffix 5 indicates the form inputs and 2 a binary input. |
| validation_mixtures | Single-field (direct) and lateral (matched) choices in the validation experiments. |
| lateral_sensitivity | Reductions and intervals from the lateral deletion and crossed spatial resampling calculations. These are summaries. |
| ablations | Pair (B_) and matrix (C_) errors after replacing one component. Direct uses only candidate edges. Local changes supervision. |
| mixtures | Shrinkage and measured-form matrix errors, interior squared errors (mark_), and individual fit results (seed_ and pair_). Two fields have no interior count for scoring. |
| split | The first letter w or z chooses the island weights. The suffix s retains sampled forms, p uses predicted compositions, base inserts the correct links, and per is the field optimum at the fitted Brier budget. gs is the error for the section target. obs_vol and gv score the volume total with weights w and z. |
| stages | Four states of P at the same 96 central positions. Matrices use all voxels, measured forms with fitted links, or OilSpan. |
| density | Number m of observed planes, spacing, relabelling rate and draw, realised changed fraction, matrix error (err), matched pair score (fixed) and residual error (res). The common-island comparison uses 505 fields, the label experiment 508. |
| reversals | Counts and probability mass of original central island pairs. n_direct and n_back count connected pairs on different planes with and without a monotone path, respectively. n_beyond counts those that must leave the interval. positive, back and outside are weighted masses of connected, reversing and excursion pairs. |
| routes | Alternative path restrictions on cross-plane pairs in the centre. The last three columns partition contributions to pair error by the type of reference path. |
| context | The same island pairs viewed with two boundaries. The first part of each score names the input width. The second names the reference window. n_touch and n_turn count additional connections in the wide window. Among n_turn pairs, divide the summed small_pos_turn and wide_pos_turn by the summed mass_turn to obtain conditional predictions for each rock. |
| windows | Outer fields with the specimen left out, wider central fields and short terminal windows. d is the axial span and s the sampling step. C is the matrix error. For wide fields, all_pairs counts connected ordered voxel pairs, same_square retains pairs within a quadrant and local_pairs retains those connected within that quadrant. Missing counts for other geometries are intentional. |
| other_masks | One row per field in an oil-mask series. prior and the control columns ending in _B give initial Brier scores. With the OilSpan (pairs) or binary U-Net (vol) choice, the suffixes _d, _t and _b give OilSpan scores after updating the queried pair, all pairs touching either island and all pairs, respectively. _q indexes strict upper-triangular pairs from zero in row order. _answer is 0 or 1. Both are −1 when no question is available. The 1,849 fields contain 1,841 choices by OilSpan and 1,849 by the U-Net. The eight fields without a graph question keep their original score. err uses complete-volume connectivity as the reference, section_err the observed islands with their true grouping. gat and gps use binary masks. |
| calibration | Within-field weighted sums per probability bin. Divide aggregated forecast and observed by the corresponding mass to obtain each plotted point. |
| omission_modules | 508 central fields. B_ is the pair score and C_ the absolute matrix error. The main columns use the matched full refits. C_both combines direct links with measured fractions while holding each island’s total mass fixed. |
| answers | Question choices, realised answers and gains. See below. |
| path_rules | Three ways to extend identical edge probabilities to island pairs. Forest multiplies along the selected forest path. Route takes the largest product over all candidate paths. Threshold uses one uniform threshold on the forest. B_ is the pair score, C_ the sum of absolute matrix errors and total_ the estimated connected fraction. |
| matrix_update | The forms question in each of 3,370 evaluations. For the 24 entries with no question, the estimates stay fixed. The prior, direct, incident and full errors refer to the same answer. The terms mae and sq denote sums across all 25 entries, without division by 25. movement_disjoint is the sum of absolute differences between the incident and full matrices. |
| joints | Alternative joint laws, updates from earlier or external models, feasible interval widths and four-outcome scores for disjoint pairs. |
| questions | Counts, screening performance and timing of the exact searches. |
| one_search | One trace, its cost in full-section areas and its outcome. condition uses the answer, project uses the relations proved directly, and both uses both sources. |
| several_searches | Budget allowance, area used, depths touched and scores after successive searches or four additional sections (nine). |
| exchange | Controlled swaps of grouping rules. The prefixes fitted, observed and fixed use predicted counts, measured counts and predicted island totals with observed form fractions, respectively. Missing mass is the sum of target entries involving unobserved forms. |
| proxy | Squared matrix error against true grouping at fixed estimated masses, the interaction and the observed change in error against the complete volume. |
| sequence_mixture | Fifteen upper-triangle entries for each of the later states, from the calibrated mixture in P and HP. |
| relabel | Sensitivity to restoring the initial proposals for the measured sections or the whole target, including the number of changed labels. |
| transfer | One row per eligible visit to a sandstone field, choice and predictor. A row with fewer than two islands records an excluded visit. scan is the Zenodo file number. field repeats at the same position across scans. outside counts exterior voxels in the field. question indexes upper-triangular pairs from zero. A value of −1 denotes no question. before, incident and full are area-weighted Brier scores. disjoint flags a change above 1e−12 for any pair sharing neither queried island. |

For the independent pairing in Section S5, take each predicted matrix, compute its row vector of marginal probabilities s, and use its outer product divided by the sum of s. The family `endpoints_only` reports the change in absolute error by method and grid, as specified in [analysis_endpoints.md](benchmark/analysis_endpoints.md).

The [path comparison](benchmark/analysis_path_rules.md) uses all four grids. The `path_rules` family in `paired.csv` groups both alternatives for both scores across the grids. The corresponding `path_rules.csv` in the output of `summarize.py` gives the equally weighted mean connected fractions.

The comparisons in Tables 4 and 5 follow the designs in [analysis_omission_modules.md](benchmark/analysis_omission_modules.md) and [analysis_matrix_update.md](benchmark/analysis_matrix_update.md). In `paired.csv`, use the families `omission_links` and `omission_matrix` for the new fits. For one answer, `matrix_update_mae` and `matrix_update_sq` give unscaled effects (restricted or initial error minus full error).

- `precision.csv` holds the single-precision matrix errors for each of the three volume predictors and the threshold mixture. Match the fixed OilSpan estimate and tree baseline by `part, field` in `benchmark/locations.csv`.
- `precision_transfer.csv` holds the single-precision checks in hydrogen and brine for fields with at least two islands. Its key is `scan, field, policy, method`. The order and coding of questions, answers and scores follow `transfer.csv`. The same selection appears for each predictor in a field, and a question index of −1 means no check was chosen.

## Selected questions

The zero-based `query` is an index into the upper triangle of the island pair array, excluding its diagonal, in NumPy row order. A value of −1 indicates no question. `eligible` counts non-negligible variances for the graph. `observed` records the actual binary answer and is −1 for no question. The external U-Net can choose a question that has negligible variance under the graph.

The policies `pairs`, `forms`, and `sum` maximise expected reductions in the pair score, squared Frobenius error and squared error in the volume total. `uncertainty` uses Bernoulli variance, `weighted` uses area-weighted variance and `variance` uses variation across fits. `unet` uses the question supplied by the independent binary U-Net. The columns direct, touch and B are pair scores after changing the selected probability alone, updating all incident pairs or updating the full field. The columns mae, sq, total and vsq give absolute and squared matrix and total errors. The prefix prior_ denotes the initial estimate.

## Statistics

The first average is across fields within each specimen. The second gives equal weight to P, B1 and K. Repeated stages and lateral locations stay together at each depth. An odd trailing level joins the previous block for a two-level analysis. In `paired.csv`, model and control identify the two score columns. The effect is control minus model. Positive effects favour the first method. P, B1 and K are the signed differences by specimen, lowercase p the unadjusted two-sided sign-flip probability and adjusted the Holm value within the named family and block length. These tests describe spatial variation within the measured rocks. The three specimens remain the independent material samples.

In `mixing.csv`, `mixed` is the probability of different forms given a connected pair. `independent` re-pairs endpoints drawn from the pooled distribution. `same_field` re-pairs them within each field, with fields weighted by connected fraction. `between` and `within` report the two differences in this order. Each term named after a form is that form's share among endpoints of connected pairs. All values are in probability units. For a transition, the final two columns give the range over six omissions of one matched depth interval.

In `composition.csv`, normalize each field's matrix by its sum to obtain C. Its row sums u give the form distribution at an endpoint of a connected pair. For actual bodies, V = C − uuᵀ is the covariance of the body compositions under weights proportional to squared body size. The errors `tv`, `endpoints`, `covariance` and `spread` are the total variation distances for C and u, the Frobenius norm of the difference in V and the absolute difference of its trace. All four compare with the complete volume on that field. They do not project a predicted matrix onto a constraint set. The `association` family in `paired.csv` compares the last three errors against the residual U-Net on four grids. The `new_seeds` family compares the repeated ensembles for two residual readouts and four grids for each block length.

## Figure data

The filenames in `paper_values/figures/` follow the corresponding scripts in `figures/`. For Figure 2, `flow_activations.npz` contains the fitted node and edge features, message weights, link probabilities, island masses and predicted matrix of field 97. In `conditional_97.npz`, `given_qr[0]` and `given_qr[1]` are the pair probability matrices conditional on Q and R belonging to separate bodies or the same body, respectively. Each uses the island order of Figure 2. For Figure S4, `area_exposed.npz` stores the Boolean mask of inspected locations. The plotting program applies it to the labelled volume. The [drawing instructions](figures/README.md) list the inputs for each figure.
