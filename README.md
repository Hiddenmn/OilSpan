# OilSpan

**OilSpan estimates three-dimensional connectivity between residual oil forms from sparse sections**

A droplet on one section and a cluster on another may be part of the same oil body. OilSpan estimates which visible regions connect through the unobserved volume and how often each pair of oil forms shares a body.

- **Input** · Equally spaced binary oil masks or section labels for film, corner, droplet, column and cluster. The main experiment uses five observed planes per field.
- **Pair probabilities** · One probability for each pair of visible oil regions. A spanning forest allows paths to turn back in depth.
- **Form matrix** · With form labels, a graph neural network estimates the mixture of forms between planes. Each entry of the 5 × 5 matrix gives the probability that two independent oil voxels share a body and have the specified forms, in order. Summing all entries gives total connectivity.
- **One trace** · The model ranks pairs for inspection and updates other probabilities after a connection is confirmed or ruled out.

## Run a real example

The checkout includes the fitted OilSpan models, field measurements, statistical checks and figure code. Use Python 3.12 with a compatible PyTorch 2.11 installation. The example runs on CPU.

~~~sh
git clone https://github.com/Hiddenmn/OilSpan.git
cd OilSpan
python -m pip install -r OilSpan/requirements.txt
python resources.py labels
cd OilSpan
python example_field.py OilSpan_labels_v1.0.0.zip --output water
~~~

This example reads sections 625, 633, 641, 649 and 657 after water injection. It predicts the matrix for each of 16 squares, then uses the complete stack to check one selected connection per square. The mean Brier score changes from 0.018947 to 0.006653 and the mean matrix error from 0.113348 to 0.108180. The two outputs are `water/squares.csv` and `water/matrices.csv`.

For an offline example with synthetic sections, see [Start with one field](OilSpan/README.md#start-with-one-field).

## Reproduce the comparisons

From the inner `OilSpan/` directory, run `python run_checks.py --algorithms` to reproduce the statistical summaries from stored measurements and test the algorithms. To run all 3,370 predictions from the five-form labels, use the following command.

~~~sh
python verify_benchmark.py OilSpan_labels_v1.0.0.zip --device cpu --output replay.csv
~~~

| Evaluation | Fields | OilSpan | Residual 3D U-Net | Relative reduction |
| --- | ---: | ---: | ---: | ---: |
| Central | 508 | 0.07838 | 0.08664 | 9.5% |
| Outer | 2,002 | 0.26821 | 0.29771 | 9.9% |
| Corners | 352 | 0.54773 | 0.57469 | 4.7% |
| Held-out rock | 508 | 0.08415 | 0.09231 | 8.8% |

Matrix error sums the absolute differences across all 25 entries. Each rock receives equal weight. The held-out experiment uses the central fields again, fitting on the other two rocks each time.

## Data and weights

[Release v1.0.0](https://github.com/Hiddenmn/OilSpan/releases/tag/v1.0.0) provides the following files. Run the download commands from the repository root. The helper verifies [SHA-256 checksums](ASSET_SHA256SUMS.txt). Use `python resources.py all` for all three optional assets.

| Asset | Contents | How to use |
| --- | --- | --- |
| [Five-form labels](https://github.com/Hiddenmn/OilSpan/releases/download/v1.0.0/OilSpan_labels_v1.0.0.zip) | 7,130 single-plane masks, eight stacks, three rocks and a section index | `python resources.py labels` |
| [Comparison weights](https://github.com/Hiddenmn/OilSpan/releases/download/v1.0.0/OilSpan_ComparisonWeights_v1.0.0.zip) | Volume, graph, tree and component controls | `python resources.py comparisons` |
| [Repeated fits](https://github.com/Hiddenmn/OilSpan/releases/download/v1.0.0/OilSpan_RepeatedFits_v1.0.0.zip) | Independent refits and the second set of seeds | `python resources.py repeats` |
| [Core package](https://github.com/Hiddenmn/OilSpan/releases/download/v1.0.0/OilSpan_core_v1.0.0.zip) | Standalone copy of the inner OilSpan directory and its file manifest | Optional alternative to cloning for manual setup |

For manual setup, keep the labels ZIP intact in the inner `OilSpan/` folder and unpack each optional weights archive beside that folder. The [label guide](LABELS.md) gives the section ranges, class codes and scan sources. The binary oil and hydrogen experiments use additional source data from the original providers.

## Documentation

- [Prediction, training, baselines and ablations](OilSpan/README.md)
- [Fields, error metrics and data tables](OilSpan/DATA.md)
- [Redraw the figures and build the interactive field example](OilSpan/figures/README.md)
- [Source data and attribution](OilSpan/README.md#data-credit)
