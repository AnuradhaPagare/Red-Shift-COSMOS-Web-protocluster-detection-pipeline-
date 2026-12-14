# Redshift COSMOS-Web Protocluster Detection Pipeline

A research-oriented pipeline for identifying candidate galaxy protocluster cores in the COSMOS-Web field near redshift **z ≈ 9** and comparing their sky positions with previously reported candidates.

## Overview

The project investigates potential large-scale structures in the early universe through redshift-selected candidate cores and spatial comparison with a reference manuscript. The reported experiment identifies ten cores and evaluates their angular separation from the nearest published candidate.

## Objectives

- Identify candidate protocluster cores in the COSMOS-Web field.
- Investigate structures within the redshift interval 8.90–9.10.
- Compare detected core positions with the seven candidates in the reference manuscript.
- Assess spatial agreement and document potential counterparts.

## Reported experimental configuration

| Parameter | Value |
| --- | --- |
| Survey field | COSMOS-Web |
| Core-center redshift interval | 8.90–9.10 |
| Monte Carlo random realizations (`N_MC_RANDOM`) | 1,000 |
| Reference linking scale | 7.5 cMpc (approximately 2.74 arcmin) |
| Detected cores | 10 |
| Reference candidates | 7 |

## Analysis workflow

The reported analysis can be summarized as follows:

1. Restrict candidate centers to the selected redshift interval.
2. Perform the detection experiment with the stated Monte Carlo configuration.
3. Record candidate identifiers, right ascension (RA), declination (Dec), and median redshift.
4. Identify the nearest reference candidate and calculate angular separation.
5. Classify spatial agreement using the thresholds below.

| Classification | Angular separation |
| --- | --- |
| MATCH | ≤ 3 arcmin |
| NEARBY | > 3 and ≤ 8 arcmin |
| FAR | > 8 arcmin |

## Results

| My core | (RA, Dec) deg | z_med | nearest paper cand. | sep [arcmin] | verdict |
| --- | --- | --- | --- | --- | --- |
| COSMOSWeb_PCz9-7 | 150.3731, +1.9617 | 9.0226 | PC-5 | 2.15 | ✅ MATCH (≤3′) |
| COSMOSWeb_PCz9-8 | 150.2611, +1.9013 | 9.0976 | PC-5 | 5.57 | NEARBY (3–8′) |
| COSMOSWeb_PCz9-1 | 150.0988, +2.2711 | 8.9245 | PC-3 | 5.57 | NEARBY (3–8′) |
| COSMOSWeb_PCz9-9 | 149.9006, +2.1879 | 8.9385 | PC-3 | 7.60 | NEARBY (3–8′) |
| COSMOSWeb_PCz9-5 | 149.7318, +1.9843 | 9.0650 | PC-6 | 7.57 | NEARBY (3–8′) |
| COSMOSWeb_PCz9-2 | 150.1571, +2.4649 | 9.0347 | PC-3 | 16.93 | FAR (>8′) |
| COSMOSWeb_PCz9-3 | 150.3747, +2.3494 | 9.0827 | PC-7 | 21.77 | FAR (>8′) |
| COSMOSWeb_PCz9-4 | 150.2091, +2.3439 | 8.9434 | PC-3 | 13.49 | FAR (>8′) |
| COSMOSWeb_PCz9-6 | 149.9524, +2.6257 | 8.9272 | PC-3 | 24.96 | FAR (>8′) |
| COSMOSWeb_PCz9-10 | 149.9737, +2.5285 | 9.0884 | PC-3 | 18.99 | FAR (>8′) |

### Key findings

- **1 spatial match (10%):** COSMOSWeb_PCz9-7 lies 2.15 arcmin from PC-5, within the approximate reference linking scale.
- **4 nearby candidates (40%):** PCz9-8, PCz9-1, PCz9-9 and PCz9-5 may warrant further investigation.
- **5 distant candidates (50%):** These lie more than 8 arcmin from their nearest reference candidate.

The strongest positional correspondence is COSMOSWeb_PCz9-7, located at RA = 150.3731°, Dec = +1.9617°, with median redshift 9.0226.

## Limitations

- The experiment evaluates centers only within 8.90 ≤ z ≤ 9.10, whereas the reference manuscript covers candidate bins of z = 9–10 and z = 10–11.
- Angular proximity alone does not establish physical association or confirm a protocluster.
- Nearby candidates may represent different core selections within extended structures; additional redshift and membership validation is needed.
- The proximity to PC-6 should be interpreted cautiously because PC-6 belongs to the higher-redshift bin.

## Getting started

Clone the repository:

```bash
git clone https://github.com/AnuradhaPagare/Red-Shift-COSMOS-Web-protocluster-detection-pipeline-.git
cd Red-Shift-COSMOS-Web-protocluster-detection-pipeline-
```

Inspect the repository's scripts, notebooks and configuration (as available) before running the analysis. Exact dependencies, dataset paths and execution commands are not established by the accompanying results document.

## Future work

- Extend the search to additional redshift intervals.
- Validate candidate membership and redshift consistency.
- Evaluate sensitivity to linking scales and Monte Carlo settings.
- Quantify detection significance and reproducibility.

## Author

**Anuradha Pagare** — [GitHub](https://github.com/AnuradhaPagare)

## Acknowledgments

COSMOS-Web survey and the reference manuscript used for candidate comparison. The manuscript's bibliographic details were not supplied with the results; add the full citation and dataset acknowledgment before publication.
