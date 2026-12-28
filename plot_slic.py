"""Standalone diagnostic figure generator for SLIC stress inversions.

Usage:
    python plot_slic.py
    python plot_slic.py --input input.dat --results output --formats tif,eps --dpi 600
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

from SLIC import (
    BootstrapResult,
    FocalMechanismCatalog,
    SLICConfig,
    SLICResult,
    _traction_for_normals,
    basis_phi_to_tensor,
    canonicalize_basis,
    euler_basis,
    make_perturbation_ensemble,
    optimal_failure_point,
    prepare_catalog,
    read_input_dat,
    strike_dip_rake_to_vectors,
    vector_to_azimuth_plunge,
)

FORMAT_SPECS = {
    "png": (".png", "png"),
    "pdf": (".pdf", "pdf"),
    "tif": (".tif", "tiff"),
    "tiff": (".tif", "tiff"),
    "eps": (".eps", "eps"),
}


def _configure_plots() -> None:
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _parse_formats(formats: str | tuple[str, ...] | list[str]) -> tuple[tuple[str, str], ...]:
    items = formats.split(",") if isinstance(formats, str) else list(formats)
    resolved = []
    seen = set()
    for raw in items:
        key = str(raw).strip().lower().lstrip(".")
        if not key:
            continue
        if key not in FORMAT_SPECS:
            raise ValueError(f"Unsupported format '{raw}'. Choose from: png, pdf, tif, eps.")
        spec = FORMAT_SPECS[key]
        if spec not in seen:
            seen.add(spec)
            resolved.append(spec)
    if not resolved:
        raise ValueError("At least one output format must be specified.")
    return tuple(resolved)


def _save_figure(
    fig: plt.Figure,
    stem: str,
    output_dir: str | Path,
    *,
    formats: tuple[tuple[str, str], ...],
    dpi: int,
) -> None:
    path = Path(output_dir) / stem
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix, image_format in formats:
        target = (
            path.with_suffix(suffix)
            if path.suffix.lower() in {".png", ".tif", ".tiff", ".pdf", ".eps"}
            else path.parent / f"{path.name}{suffix}"
        )
        fig.savefig(
            target, format=image_format, dpi=dpi, bbox_inches="tight", facecolor="white"
        )
    plt.close(fig)


def _disk_xy(azimuth_deg, plunge_deg) -> tuple[np.ndarray, np.ndarray]:
    azimuth = np.deg2rad(np.asarray(azimuth_deg, dtype=float))
    plunge = np.clip(np.asarray(plunge_deg, dtype=float), 0.0, 90.0)
    radius = np.sqrt(2.0) * np.sin(np.deg2rad(90.0 - plunge) / 2.0)
    return radius * np.sin(azimuth), radius * np.cos(azimuth)


def _draw_projection_disk(ax: plt.Axes) -> None:
    ax.add_patch(
        plt.Circle((0.0, 0.0), 1.0, facecolor="#FAFAFA", edgecolor="#222222", linewidth=1.1, zorder=0)
    )
    for plunge in (30.0, 60.0):
        radius = np.sqrt(2.0) * np.sin(np.deg2rad(90.0 - plunge) / 2.0)
        ax.add_patch(
            plt.Circle((0.0, 0.0), radius, fill=False, edgecolor="#D9D9D9", linewidth=0.55, zorder=0)
        )
    for azimuth in (0.0, 45.0, 90.0, 135.0):
        angle = np.deg2rad(azimuth)
        dx, dy = np.sin(angle), np.cos(angle)
        ax.plot([-dx, dx], [-dy, dy], color="#E3E3E3", linewidth=0.5, zorder=0)
    ax.text(0.0, 1.055, "N", ha="center", va="bottom", fontsize=9)
    ax.text(1.055, 0.0, "E", ha="left", va="center", fontsize=9)
    ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal")
    ax.axis("off")


def plot_stress_axes(
    optimal_axes: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    bootstrap_runs: pd.DataFrame | None,
    output_dir: str | Path,
    *,
    formats: tuple[tuple[str, str], ...],
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5.0), constrained_layout=True)
    _draw_projection_disk(ax)
    colors = ("#C44E52", "#4C9F70", "#4C78A8")
    markers = ("o", "s", "^")
    labels = (r"$S_1$", r"$S_2$", r"$S_3$")
    for index, (color, marker, label) in enumerate(zip(colors, markers, labels), 1):
        if bootstrap_runs is not None and not bootstrap_runs.empty:
            x, y = _disk_xy(
                bootstrap_runs[f"sigma{index}_azimuth_deg"],
                bootstrap_runs[f"sigma{index}_plunge_deg"],
            )
            ax.scatter(
                x, y, s=24, marker=marker, color=color, alpha=0.28, edgecolors="none", rasterized=True
            )
        az0, pl0 = optimal_axes[index - 1]
        x0, y0 = _disk_xy(az0, pl0)
        ax.scatter(
            x0, y0, s=115, marker=marker, color=color,
            edgecolors="black", linewidths=0.8, zorder=5, label=label,
        )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=3)
    _save_figure(fig, "SLIC_stress_axes", output_dir, formats=formats, dpi=dpi)


def _compute_perturbed_tractions(
    catalog: FocalMechanismCatalog,
    config: SLICConfig,
    basis: np.ndarray,
    phi: float,
    seed: int,
):
    prepared = prepare_catalog(catalog, config)
    normal1, normal2, _, _ = make_perturbation_ensemble(prepared, config, seed=seed)
    tensor = basis_phi_to_tensor(basis, phi)
    sigma_n1, tau1, shear1 = _traction_for_normals(normal1, tensor)
    sigma_n2, tau2, shear2 = _traction_for_normals(normal2, tensor)
    return sigma_n1, tau1, shear1, sigma_n2, tau2, shear2


def plot_r_distribution(
    shear1: np.ndarray,
    shear2: np.ndarray,
    seed: int,
    output_dir: str | Path,
    *,
    formats: tuple[tuple[str, str], ...],
    dpi: int,
) -> None:
    r1 = np.linalg.norm(shear1.mean(axis=1), axis=1)
    r2 = np.linalg.norm(shear2.mean(axis=1), axis=1)

    fig, ax = plt.subplots(figsize=(5.2, 4.2), constrained_layout=True)
    colors = ("#4C9F70", "#4C78A8")
    parts = ax.violinplot(
        [r1, r2], positions=[1, 2], widths=0.72, showmeans=False, showmedians=True, showextrema=False
    )
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.32)
    parts["cmedians"].set_color("#222222")
    parts["cmedians"].set_linewidth(1.4)
    rng = np.random.default_rng(seed)
    for position, values, color in zip((1, 2), (r1, r2), colors):
        jitter = rng.uniform(-0.11, 0.11, size=values.size)
        ax.scatter(
            position + jitter, values, s=21, color=color, alpha=0.72,
            edgecolor="white", linewidth=0.35, zorder=3,
        )
    ax.set_xticks([1, 2], ["NP1", "NP2"])
    ax.set_ylabel("Mean resultant length, R")
    lower = max(0.0, np.floor((min(r1.min(), r2.min()) - 0.05) * 10.0) / 10.0)
    ax.set_ylim(lower, 1.01)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    _save_figure(fig, "SLIC_R_distribution", output_dir, formats=formats, dpi=dpi)


def _downward_axis(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    vector = vector / np.linalg.norm(vector)
    return -vector if vector[2] < 0.0 else vector


def plot_focal_mechanism_pt_axes(
    catalog: FocalMechanismCatalog,
    output_dir: str | Path,
    *,
    formats: tuple[tuple[str, str], ...],
    dpi: int,
) -> None:
    p_axes, t_axes = [], []
    for strike, dip, rake in zip(catalog.s1, catalog.d1, catalog.r1):
        normal, slip = strike_dip_rake_to_vectors(strike, dip, rake)
        p_axes.append(_downward_axis((normal - slip) / np.sqrt(2.0)))
        t_axes.append(_downward_axis((normal + slip) / np.sqrt(2.0)))

    def project(vectors):
        directions = [vector_to_azimuth_plunge(v) for v in vectors]
        return _disk_xy([d[0] for d in directions], [d[1] for d in directions])

    px, py = project(p_axes)
    tx, ty = project(t_axes)
    fig, ax = plt.subplots(figsize=(5.2, 5.0), constrained_layout=True)
    _draw_projection_disk(ax)
    ax.scatter(px, py, s=34, marker="^", color="#C44E52", alpha=0.72, edgecolor="white", linewidth=0.4, label="P axis")
    ax.scatter(tx, ty, s=32, marker="o", color="#4C78A8", alpha=0.72, edgecolor="white", linewidth=0.4, label="T axis")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.04), ncol=2)
    _save_figure(fig, "SLIC_focal_mechanism_PT_axes", output_dir, formats=formats, dpi=dpi)


def plot_mohr_perturbations(
    sigma_n1: np.ndarray,
    tau1: np.ndarray,
    sigma_n2: np.ndarray,
    tau2: np.ndarray,
    phi: float,
    friction_mu: float,
    output_dir: str | Path,
    *,
    formats: tuple[tuple[str, str], ...],
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    principal = (-1.0, 2.0 * phi - 1.0, 1.0)
    theta = np.linspace(0.0, np.pi, 360)
    for low, high, width in (
        (principal[0], principal[2], 1.25),
        (principal[0], principal[1], 0.85),
        (principal[1], principal[2], 0.85),
    ):
        center, radius = 0.5 * (low + high), 0.5 * (high - low)
        ax.plot(center + radius * np.cos(theta), radius * np.sin(theta), color="#444444", linewidth=width, zorder=1)
    ax.scatter(sigma_n1.ravel(), tau1.ravel(), s=11, color="#4C9F70", alpha=0.20, edgecolors="none", rasterized=True, label="NP1")
    ax.scatter(sigma_n2.ravel(), tau2.ravel(), s=11, color="#4C78A8", alpha=0.20, edgecolors="none", rasterized=True, label="NP2")
    sigma_c, tau_c = optimal_failure_point(friction_mu)
    ax.scatter(sigma_c, tau_c, marker="*", s=125, color="#D55E00", edgecolor="black", linewidth=0.55, zorder=5, label="Optimal failure point")
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    ax.set_xlabel(r"Normalized normal stress, $\sigma_n$")
    ax.set_ylabel(r"Normalized shear stress, $\tau$")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.02, 1.08)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    _save_figure(fig, "SLIC_Mohr_plane_perturbations", output_dir, formats=formats, dpi=dpi)


def plot_all_diagnostics(
    catalog: FocalMechanismCatalog,
    config: SLICConfig,
    solution: SLICResult,
    output_dir: str | Path,
    *,
    bootstrap_results: BootstrapResult | None = None,
    formats: str | tuple[str, ...] = "tif,eps",
    dpi: int = 600,
) -> None:
    _configure_plots()
    fmt_specs = _parse_formats(formats)
    sigma_n1, tau1, shear1, sigma_n2, tau2, shear2 = _compute_perturbed_tractions(
        catalog, config, solution.basis, solution.phi, solution.perturbation_seed
    )
    optimal_axes = (
        (solution.sigma1_azimuth_deg, solution.sigma1_plunge_deg),
        (solution.sigma2_azimuth_deg, solution.sigma2_plunge_deg),
        (solution.sigma3_azimuth_deg, solution.sigma3_plunge_deg),
    )
    runs_df = None if bootstrap_results is None else bootstrap_results.runs
    plot_stress_axes(optimal_axes, runs_df, output_dir, formats=fmt_specs, dpi=dpi)
    plot_r_distribution(shear1, shear2, config.random_seed, output_dir, formats=fmt_specs, dpi=dpi)
    plot_focal_mechanism_pt_axes(catalog, output_dir, formats=fmt_specs, dpi=dpi)
    plot_mohr_perturbations(
        sigma_n1, tau1, sigma_n2, tau2, solution.phi, solution.friction_mu,
        output_dir, formats=fmt_specs, dpi=dpi,
    )


def _load_results_csv(results_path: Path) -> tuple[pd.Series, pd.DataFrame | None]:
    csv_path = results_path / "SLIC_results.csv" if results_path.is_dir() else results_path
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Results table not found: {csv_path}. Run `python SLIC.py` first."
        )
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Results table is empty: {csv_path}")
    if "result_type" in df.columns:
        opt_rows = df[df["result_type"] == "optimal"]
        optimal = opt_rows.iloc[0] if not opt_rows.empty else df.iloc[0]
        boot_df = df[df["result_type"] == "bootstrap"].copy()
        return optimal, (boot_df if not boot_df.empty else None)
    return df.iloc[0], None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate diagnostic figures from SLIC inversion CSV outputs."
    )
    parser.add_argument(
        "--input", type=Path, default=Path(__file__).resolve().parent / "input.dat",
        help="Path to the focal-mechanism input file used for inversion.",
    )
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parent / "output",
        help="Directory containing SLIC_results.csv (default: ./output).",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output directory for figures (default: same directory as --results).",
    )
    parser.add_argument(
        "--formats", type=str, default="tif,eps",
        help="Comma-separated image formats from {png,pdf,tif,eps} (default: tif,eps).",
    )
    parser.add_argument(
        "--dpi", type=int, default=600,
        help="Output resolution in DPI (default: 600).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.perf_counter()
    _configure_plots()
    fmt_specs = _parse_formats(args.formats)

    catalog = read_input_dat(args.input)
    optimal, boot_df = _load_results_csv(args.results.resolve())
    out_dir = (
        args.output.resolve()
        if args.output is not None
        else (args.results.resolve() if args.results.is_dir() else args.results.resolve().parent)
    )

    friction_mu = float(optimal.get("friction_mu", 0.6))
    unc_deg = float(optimal.get("mechanism_uncertainty_deg", 10.0))
    draws = int(optimal.get("perturbation_draws", 100))
    seed = int(optimal.get("perturbation_seed", 20251201))
    phi = float(optimal["Phi"])
    basis = canonicalize_basis(
        euler_basis(float(optimal["a1_deg"]), float(optimal["a2_deg"]), float(optimal["a3_deg"]))
    )
    config = SLICConfig(
        friction_mu=friction_mu,
        perturbation_draws=draws,
        random_seed=seed,
        mechanism_uncertainty_deg=unc_deg,
    ).validate()

    sigma_n1, tau1, shear1, sigma_n2, tau2, shear2 = _compute_perturbed_tractions(
        catalog, config, basis, phi, seed
    )
    optimal_axes = (
        (float(optimal["sigma1_azimuth_deg"]), float(optimal["sigma1_plunge_deg"])),
        (float(optimal["sigma2_azimuth_deg"]), float(optimal["sigma2_plunge_deg"])),
        (float(optimal["sigma3_azimuth_deg"]), float(optimal["sigma3_plunge_deg"])),
    )

    plot_stress_axes(optimal_axes, boot_df, out_dir, formats=fmt_specs, dpi=int(args.dpi))
    plot_r_distribution(shear1, shear2, seed, out_dir, formats=fmt_specs, dpi=int(args.dpi))
    plot_focal_mechanism_pt_axes(catalog, out_dir, formats=fmt_specs, dpi=int(args.dpi))
    plot_mohr_perturbations(
        sigma_n1, tau1, sigma_n2, tau2, phi, friction_mu,
        out_dir, formats=fmt_specs, dpi=int(args.dpi),
    )

    elapsed = time.perf_counter() - started
    print(f"Figures written to: {out_dir}")
    print(f"Elapsed time: {elapsed:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
