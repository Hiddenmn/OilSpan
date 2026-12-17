# OilSpan five-form section labels · v1.0.0

The archive holds 7,130 single-section annotations from eight image stacks of three specimens. Each grayscale PNG stores native integer codes. Zero is background. Oil is coded as 3 film, 4 corner, 5 droplet, 6 column and 7 cluster. The conversion combines all non-oil classes into zero and keeps the original oil labels, resolution and section order. Each label describes a region in one plane. There are no persistent 3D object IDs.

The file `index.json` lists the stack, native section number, path, SHA-256, height and width for every plane. File names use four digits. The OilSpan scripts read this ZIP directly.

| Specimen | Stack | Sections (inclusive) | Number |
| --- | --- | --- | ---: |
| Carbonate plug | Oil, WI, NPI-006, NPI-012 | 0–844 each | 3,380 |
| Bentheimer core 1 | bentheimer_core1 | 50–949 | 900 |
| Ketton limestone | wf1_base | 100–999 | 900 |
| Ketton limestone | wf1_middle | 0–999 | 1,000 |
| Ketton limestone | wf1_top | 0–949 | 950 |

## Sources

These masks were exported from the research team's existing reviewed section annotations. The carbonate masks use the MM-PoreFormer contributors' reviewed eight-class labels. The sandstone and limestone masks use the team's reviewed Bentheimer and Ketton section annotations. The following datasets supplied the scans.

- Pak et al. (2019), [Nanoparticle-based oil removal from porous media](https://doi.org/10.6084/m9.figshare.c.4190738).
- Jackson, Lin and Krevor (2020), [Steady-state multiphase flow](https://doi.org/10.17612/kt0b-sz28).
- Scanziani, Singh and Blunt (2018), [Water-wet three-phase flow micro-CT tomograms](https://doi.org/10.17612/p7ht11).

The derived section labels retain the [Creative Commons Attribution 4.0 licence](https://creativecommons.org/licenses/by/4.0/). Credit the annotation contributors and the relevant source datasets when reusing them. The OilSpan release includes the processed masks only.
