# Redraw the figures

Run the commands in `OilSpan/` with Python 3.12. Use a new output directory for each run. The drawing programs use the CPU and can run without a display. Install the PyTorch build for your machine first, as described in the [main instructions](../README.md).

```sh
python -m pip install -r requirements-figures.txt
python figures/draw.py --only 03 05 06 S3 --output from_tables
```

These four figures need only the supplied files. For all fourteen figures, download the [OilSpan v1.0.0](https://github.com/Hiddenmn/OilSpan/releases/tag/v1.0.0) label zip. Place the wet segmented stacks with prefixes 07 and 10 from [Jangda et al., Zenodo version 2](https://doi.org/10.5281/zenodo.10500728) in `clashach/`, keeping the original zip files intact. Keep the trained weights in the layout described in the main instructions.

```sh
python clashach_example.py clashach --output selected_hydrogen
python figures/draw.py --labels OilSpan_labels_v1.0.0.zip --hydrogen selected_hydrogen --output all_figures
```

To draw just the examples shown in Figures 1 and 2, use the label zip alone.

```sh
python figures/draw.py --only 01 02 --labels OilSpan_labels_v1.0.0.zip --output examples
```

For editable SVG files and 600 dpi PNG previews alongside the PDFs, add `--extra` to the drawing command.

## Explore field 97

The same field appears in Figures 1, 2, 4 and 9. Run the command below to make an offline viewer for its five measured planes and the full volume. It needs only the oil labels and the installed plotting packages.

```sh
python figures/field97.py --labels OilSpan_labels_v1.0.0.zip --output field97.html
```

Open the generated file in a browser. Select a plane to see the original section and the three-dimensional bodies, or follow D and A on the perpendicular cut. Each section is marked as input or reference. The model chose Q and R to reduce pair error. In the full volume they share a body. The alternate answer is hypothetical. Switch between the two answers to see how the predicted probability for S and T and the matrix change. Use `--language zh` for Chinese or switch languages on the page.

The script recomputes the form matrices from stored pair probabilities and island masses. It checks the predicted matrix against Figure 2, the probabilities against Figure 9 and the error against field 97 in `benchmark/locations.csv`. The 33 labelled sections determine the reference matrix and whether an oil path can reach A from D within the last interval. The generated viewer contains those local crops and should retain its linked data credits.

The separate file `paper_values/figures/field97_background.npz` retains non-oil context for Figures 1, 4 and 8 and the interactive view. It contains the background codes from the same reviewed carbonate sections of [Pak et al.](https://doi.org/10.6084/m9.figshare.c.4190738), cropped to field 97. All oil pixels are zero in this layer. The plotting code adds the background after extracting the graph inputs from the five-form masks.

## Sources

| Figures | Inputs beyond the files in this package | What the drawing program uses |
|---|---|---|
| 01, 02, 04, 09, S1 | OilSpan | The same five sections of field 97 and its intervening slices, saved network responses, a traced path and a pair of conditional predictions |
| 03 | None | The chain in Proposition 1, evaluated with fractions |
| 05, 06, S3 | None | Field errors, form matrices and probability bins |
| 07 | OilSpan | Oil surfaces at the same location in four scans, with statistics by depth and stage |
| 08, S4 | OilSpan | Sampling patterns from field 97, observed pixels and errors by sampling budget |
| 10 | Jangda et al., files 07 and 10 | The selected hydrogen masks, predicted links at two visits and stored scores from all eight scans |
| S2 | OilSpan | The water injection example and its wider surroundings |

The source of each plot is in `figures/draw_*.py`. The files in `paper_values/figures/` hold the numerical series, the hidden responses of the fitted graph for Figure 2 and the locations inspected for Figure S4. The script reads the labelled pixels from the original archives. It uses the stored results for the comparisons. The [main instructions](../README.md) explain how to repeat those comparisons.

The PDFs use vector text and lines with embedded images for the sections and surfaces. The paper used Arial. If that font is unavailable, Matplotlib tries Liberation Sans and then DejaVu Sans. Font selection and library versions can affect layout.

Both source archives are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data credits](../README.md#data-credit) identify the sources and describe the crops, masks and measurements.
