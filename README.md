# SLIC

**Stress Likelihood Inversion by Coulomb Failure Criticality**

Companion Python implementation for:

> Zhaoxuan Guan et al., *Robust Stress Likelihood Inversion Based on Coulomb Failure Criticality: Resolving Genuine Spatial Heterogeneity in Complex Tectonic Environments*

SLIC estimates the reduced tectonic stress tensor (principal stress axes `S1`, `S2`, `S3` and stress shape ratio `Phi`) from earthquake focal mechanisms. Instead of deterministically selecting one nodal plane prior to inversion, SLIC retains both conjugate nodal planes in a mixture likelihood weighted by Monte Carlo Coulomb failure criticality (`C`) win frequencies while jointly accounting for slip-direction consistency and focal-mechanism angular uncertainty.

Multi-core CPU parallelism is enabled automatically at 80% of available cores (respecting Linux `sched_getaffinity` limits when present). Stress inversion (`SLIC.py`) and diagnostic plotting (`plot_slic.py`) run as separate commands so computation time can be benchmarked cleanly without plotting overhead.

## Requirements

Requires **Python >= 3.10** with `numpy`, `pandas`, `matplotlib`, and `numba`:

```bash
pip install numpy pandas matplotlib numba
```

## Quickstart

### 1. Run SLIC Inversion

Run SLIC on the bundled 40-event example catalog (`input.dat`) with 100 nonparametric event-bootstrap replicates:

```bash
python SLIC.py
```

CSV outputs written directly to `output/` (no subfolders):
- `output/SLIC_results.csv`: optimal stress tensor and all bootstrap replicates
- `output/SLIC_summary.csv`: bootstrap mean, standard deviation, median, and 95% quantile bounds

### 2. Generate Diagnostic Figures

Plot the inversion results in a separate step (default: 600-DPI `.tif` and `.eps` written directly to `output/`):

```bash
python plot_slic.py
```

Generated figures: `SLIC_stress_axes.*`, `SLIC_R_distribution.*`, `SLIC_focal_mechanism_PT_axes.*`, and `SLIC_Mohr_plane_perturbations.*` (use `--formats png --dpi 300` for fast preview exports).

## Command-Line Options

### `SLIC.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | `input.dat` | Headerless whitespace-delimited file: 3 (`strike dip rake`), 4 (`+ uncertainty`), 6 (`s1 d1 r1 s2 d2 r2`), or 7 (`+ uncertainty`) columns |
| `--output` | `./output` | Output directory for CSV result tables |
| `--search-mode` | `two_stage` | `two_stage` (global 5 deg / 0.1 coarse grid + 1 deg / 0.01 local refinement) or `one_stage` |
| `--friction-mu` | `0.6` | Assumed static friction coefficient `mu` |
| `--uncertainty-deg` | `10.0` | Uniform angular perturbation half-width (degrees) for strike, dip, and rake |
| `--draws` | `100` | Monte Carlo focal-mechanism perturbations per event |
| `--bootstrap` | `100` | Number of nonparametric event-bootstrap replicates (`0` = optimal inversion only) |
| `--numba-threads` | `0` | Numba CPU threads (`0` = automatic 80% of available cores, `1` = single-threaded serial) |
| `--workers` | `1` | Worker processes for Stage-2 bootstrap refinement (`>1` splits thread budget evenly across processes) |
| `--seed` | `20251201` | Random seed for reproducible perturbations and bootstrap resampling |

### `plot_slic.py`

| Flag | Default | Description |
| --- | --- | --- |
| `--input` | `input.dat` | Focal-mechanism catalog file used for inversion |
| `--results` | `./output` | Directory containing `SLIC_results.csv` (or direct path to the CSV file) |
| `--output` | same as `--results` | Output directory for generated figures |
| `--formats` | `tif,eps` | Comma-separated output formats from `{png, pdf, tif, eps}` |
| `--dpi` | `600` | Output resolution in DPI |

## Performance & Algorithmic Optimizations

SLIC uses exact, zero-approximation algorithmic optimizations on the full 3D orientation domain (`a1 in [0, 360)`, `a2 in [0, 90]`, `a3 in [0, 180)`):

1. **Mixed-precision `float32` SoA SIMD kernel**: perturbed unit normals are packed in contiguous `float32` Structure-of-Arrays layout, orientation-invariant `n . s` products are precomputed once before grid search, and `Phi`-independent projections are hoisted out of the branchless inner draw loop so Numba/LLVM auto-vectorizes 8 draws per AVX2 instruction while outer angle grids and log-likelihood summation remain in `float64`.
2. **Square-root-free criticality comparison**: comparing `C1` vs. `C2` reduces to an exact linear combination of traction invariants with an explicit `1e-6` tie tolerance band (and `1e-5` zero-shear cutoff).
3. **Exact global symmetry deduplication**: redundant polar (`a2 = 0` deg) and equatorial (`a2 = 90` deg) grid evaluations are skipped in the global scan (disabled during local refinement).
4. **Shared coarse-grid & grouped refinement bootstrap**: all bootstrap replicates share per-event log-likelihood evaluations across the global coarse grid in one pass, and replicates landing on the same coarse center share a single Stage-2 refinement pass over their union of active events.

Measured steady-state runtimes on `input.dat` (40 events, 16-core desktop CPU, after one-time Numba JIT compilation):

| Task (`input.dat`, 40 events) | Command | Threads | Wall-clock time |
| --- | --- | :---: | :---: |
| Single `two_stage` inversion (serial) | `python SLIC.py --bootstrap 0 --numba-threads 1` | 1 | **~3.1 s** |
| Single `two_stage` inversion (auto 80%) | `python SLIC.py --bootstrap 0` | 12 | **~0.5 s** |
| **100 bootstraps** (`two_stage`, auto 80%) | `python SLIC.py --bootstrap 100` | 12 | **~0.8 s** |
| **1,000 bootstraps** (`two_stage`, auto 80%) | `python SLIC.py --bootstrap 1000` | 12 | **~3.5 s** |
| 4 diagnostic figures (600-DPI `.tif` + `.eps`) | `python plot_slic.py` | — | **~6.3 s** |

## Python API

```python
import SLIC as sc

# Load from file
catalog = sc.read_input_dat("input.dat")

# Or construct directly from arrays
catalog = sc.FocalMechanismCatalog.from_single_planes(
    strike=[10.0, 120.0, 250.0],
    dip=[30.0, 60.0, 45.0],
    rake=[90.0, -45.0, 10.0],
    uncertainty_deg=15.0,
)

config = sc.SLICConfig(friction_mu=0.6, search_mode="two_stage", numba_threads=0)
solution = sc.invert(catalog, config)
boot = sc.bootstrap(catalog, config, repeats=100, workers=1)
```

## Files

| File | Role |
| --- | --- |
| `SLIC.py` | Self-contained SLIC stress-inversion engine, shared-coarse & grouped-refinement bootstrap, CLI, and Python API |
| `plot_slic.py` | Standalone diagnostic figure generator (`.png`, `.pdf`, `.tif`, `.eps`) |
| `input.dat` | Bundled 40-event example focal-mechanism catalog |
| `README.md` | Documentation |
