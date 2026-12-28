# SLIC

Python implementation of Stress Likelihood Inversion by Coulomb Failure Criticality (SLIC), accompanying:

> Guan, Z., et al., *Robust Stress Likelihood Inversion Based on Coulomb Failure Criticality: Resolving Genuine Spatial Heterogeneity in Complex Tectonic Environments*.

SLIC estimates the reduced tectonic stress tensor (principal stress axes `S1`, `S2`, `S3` and stress shape ratio `Phi`) from earthquake focal mechanisms. Both conjugate nodal planes are retained in a mixture likelihood weighted by Monte Carlo Coulomb failure criticality (`C`), accounting for slip-direction consistency and focal-mechanism angular uncertainty.

## Installation

Python 3.10 or newer with `numpy`, `pandas`, `matplotlib`, and `numba`:

```bash
pip install numpy pandas matplotlib numba
```

## Usage

Run the inversion on the example 40-event catalog (`input.dat`) with 100 bootstrap replicates:

```bash
python SLIC.py
```

By default, `SLIC.py` uses 80% of available CPU cores (via Numba) and writes two CSV files to `output/`:

- `output/SLIC_results.csv`: optimal stress solution and bootstrap replicates
- `output/SLIC_summary.csv`: bootstrap mean, standard deviation, median, and 95% confidence bounds

Generate diagnostic figures in a separate step (600 DPI `.tif` and `.eps` in `output/`):

```bash
python plot_slic.py
```

This outputs `SLIC_stress_axes.*`, `SLIC_R_distribution.*`, `SLIC_focal_mechanism_PT_axes.*`, and `SLIC_Mohr_plane_perturbations.*`.

### Input format

`input.dat` is a headerless whitespace-delimited text file (lines starting with `#` are ignored) with one focal mechanism per row in one of four column layouts:

- 3 columns: `strike dip rake` (degrees; auxiliary plane computed automatically)
- 4 columns: `strike dip rake uncertainty_deg`
- 6 columns: `strike1 dip1 rake1 strike2 dip2 rake2`
- 7 columns: `strike1 dip1 rake1 strike2 dip2 rake2 uncertainty_deg`

### Main options

`SLIC.py`:

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | `input.dat` | Input focal-mechanism file |
| `--output` | `./output` | Output directory |
| `--search-mode` | `two_stage` | `two_stage` (5 deg / 0.1 coarse grid + 1 deg / 0.01 local refinement) or `one_stage` |
| `--friction-mu` | `0.6` | Static friction coefficient `mu` |
| `--uncertainty-deg` | `10.0` | Uniform angular perturbation half-width (degrees) for strike, dip, and rake |
| `--draws` | `100` | Monte Carlo perturbations per event |
| `--bootstrap` | `100` | Number of event-bootstrap replicates (`0` skips bootstrapping) |
| `--numba-threads` | `0` | Numba threads (`0` = 80% of available cores, `1` = single-threaded) |
| `--workers` | `1` | Worker processes for Stage-2 bootstrap refinement |
| `--seed` | `20251201` | Random seed |

`plot_slic.py`:

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | `input.dat` | Input focal-mechanism file |
| `--results` | `./output` | Directory containing `SLIC_results.csv` (or path to the CSV) |
| `--output` | same as `--results` | Output directory for figures |
| `--formats` | `tif,eps` | Comma-separated formats (`png`, `pdf`, `tif`, `eps`) |
| `--dpi` | `600` | Output resolution in DPI |

## Runtime

On `input.dat` (40 events, 16-core desktop CPU, after the first Numba JIT compilation):

- Single inversion, 1 thread (`--bootstrap 0 --numba-threads 1`): ~3.1 s
- Single inversion, 12 threads (`--bootstrap 0`): ~0.5 s
- 100 bootstraps, 12 threads (`--bootstrap 100`): ~0.8 s
- 1,000 bootstraps, 12 threads (`--bootstrap 1000`): ~3.5 s
- Plotting 4 figures at 600 DPI (`.tif` + `.eps`): ~6.3 s

All bootstrap replicates reuse per-event coarse-grid evaluations in a single pass, and replicates sharing the same coarse optimum are refined together.

## Python usage

```python
import SLIC as sc

catalog = sc.read_input_dat("input.dat")
config = sc.SLICConfig(friction_mu=0.6, search_mode="two_stage", numba_threads=0)
sol = sc.invert(catalog, config)
boot = sc.bootstrap(catalog, config, repeats=100)
```

To build a catalog directly from arrays, use `sc.FocalMechanismCatalog.from_single_planes(strike, dip, rake, uncertainty_deg=10.0)`.

## Files

- `SLIC.py`: stress inversion solver, bootstrap resampling, and CLI
- `plot_slic.py`: diagnostic figure plotting script
- `input.dat`: 40-event example focal-mechanism catalog
