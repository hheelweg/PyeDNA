# Example Libraries

This directory contains example molecular-library entries that match the runtime configuration model:

- `libraries/dye_lib` can be used as an example `libraries.dye_dir`.
- `libraries/lnk_lib` can be used as an example `libraries.linker_dir`.
- An example `libraries/dna_lib` still needs to be added for `libraries.dna_dir`.

These entries show the expected layout for reusable dye and linker components. The listed attachment sites are taken from the `.attach` files present in the example library.

## Dyes

| Code | Structure | Description | Attachment sites |
| --- | --- | --- | --- |
| `CY3` | <img src="libraries/dye_lib/CY3/CY3.png" alt="CY3 structure" width="160"> | DFT-refitted Cy3 dye with custom `y*` atom types (`.atc`/`.leap`/`.frcmod`). Pair with linker `CK`. | `N1`, `N2` |
| `CY5` | <img src="libraries/dye_lib/CY5/CY5.png" alt="CY5 structure" width="160"> | DFT-refitted Cy5 dye with custom `z*` atom types (`.atc`/`.leap`/`.frcmod`). Pair with linker `ZK`. | `N1`, `N2` |
| `C3G` | <img src="libraries/dye_lib/C3G/C3G.png" alt="C3G structure" width="160"> | Stock GAFF2 Cy3 dye library entry (MOL2/FRCMOD). Pair with stock linkers (`C3`, `C6`, `DE`). | `N1`, `N2` |
| `C5G` | <img src="libraries/dye_lib/C5G/C5G.png" alt="C5G structure" width="160"> | Stock GAFF2 Cy5 dye library entry (MOL2/FRCMOD). Pair with stock linkers (`C3`, `C6`, `DE`). | `N1`, `N2` |
| `PDI` | <img src="libraries/dye_lib/PDI/PDI.png" alt="PDI structure" width="160"> | Dye library entry with GAFF2 MOL2/FRCMOD files. | `N1`, `N2` |
| `SQA` | <img src="libraries/dye_lib/SQA/SQA.png" alt="SQA structure" width="160"> | Dye library entry with GAFF2 MOL2/FRCMOD files. | `N2`, `N1` |

## Linkers

| Code | Structure | Description | Attachment sites |
| --- | --- | --- | --- |
| `CK` | <img src="libraries/lnk_lib/CK/CK.png" alt="CK structure" width="160"> | C3 linker with custom `yk` boundary type for refitted `CY3` (`CK3`/`CK5`, OL24/OL21/OL15). | `CK3`: `P1`, `C3`; `CK5`: `C3`, `O2` |
| `ZK` | <img src="libraries/lnk_lib/ZK/ZK.png" alt="ZK structure" width="160"> | C3 linker with custom `zk` boundary type for refitted `CY5` (`ZK3`/`ZK5`, OL24/OL21/OL15). | `ZK3`: `P1`, `C3`; `ZK5`: `C3`, `O2` |
| `C3` | <img src="libraries/lnk_lib/C3/C3.png" alt="C3 structure" width="160"> | Linker library entry with `C33` and `C35` GAFF2/OL24 (plus OL21/OL15) variants. | `C33`: `P1`, `C3`; `C35`: `C3`, `O2` |
| `C6` | <img src="libraries/lnk_lib/C6/C6.png" alt="C6 structure" width="160"> | Linker library entry with `C63` and `C65` GAFF2/OL24 (plus OL21/OL15) variants. | `C63`: `P1`, `C3`; `C65`: `C3`, `O2` |
| `DE` | <img src="libraries/lnk_lib/DE/DE.png" alt="DE structure" width="160"> | Linker library entry with `DE3` and `DE5` GAFF2/OL24 (plus OL21/OL15) variants. | `DE3`: `P1`, `C3`; `DE5`: `C3`, `O3` |

The linker library also contains curated DNA-linker compatibility parameter files under `libraries/lnk_lib/connect/gaff2/<dna_forcefield>/` (`OL24/connectparams.frcmod`, `OL21/connectparams.frcmod`, and legacy `OL15/connectparms.frcmod`) used by dye-linker assembly.
