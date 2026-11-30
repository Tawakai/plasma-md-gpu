"""Athena CPU vs GPU Performance & Telemetry Benchmark (Deutsch potential, Eq. 14-15).

Statistically fair comparison:
- Identical step count (--n-steps, default 300) across all N and both backends.
- 20-step warmup before timing to stabilize Numba thread pool, CPU boost, and GPU clocks.
- Multiple repeats (--repeats, default 3) to compute mean +- std for every point.

Outputs are saved to:
  figures/athena/gpu_vs_cpu_benchmark/
  results/athena/gpu_vs_cpu_benchmark/
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numba import cuda

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from plasmamd.gpu.kelbg_forces import POTENTIAL_DEUTSCH  # noqa: E402
from plasmamd.gpu.md_engine_gpu import (  # noqa: E402
    MDConfig,
    _build_system,
    _CpuBackend,
    _GpuBackend,
    _step,
)
from plasmamd.telemetry import SystemMonitor  # noqa: E402
from scripts.run_hephaestus_tables import deutsch_wavelengths  # noqa: E402
from scripts.run_real_fss_gpu import FIG_WIDTH_IN, _apply_style, _save  # noqa: E402

CPU_PARTICLES: tuple[int, ...] = (250, 1000, 2500)
GPU_PARTICLES: tuple[int, ...] = (250, 1000, 2500, 5000, 10000, 12500)


def benchmark_single_run(
    n_total: int,
    backend_name: str,
    n_steps: int,
    n_warmup: int = 20,
    n_repeats: int = 3,
    gamma: float = 0.5,
    r_s: float = 1.0,
    dt: float = 0.03,
) -> dict[str, Any]:
    """Warm up JIT/CUDA, then time ``n_repeats`` independent runs of ``n_steps`` full MD steps."""
    n_pairs = max(2, n_total // 2)
    cfg = MDConfig(
        n_pairs=n_pairs,
        gamma=gamma,
        r_s=r_s,
        potential_type=POTENTIAL_DEUTSCH,
        dt=dt,
        n_equil=0,
        n_prod=max(40, n_steps),
        n_blocks=1,
        sample_stride=10,
        seed=1981,
        backend=backend_name,
    )
    system = _build_system(cfg)
    lam_ii, lam_ie, lam_ee = deutsch_wavelengths(gamma, r_s, cfg.mass_ratio)
    system.lam[:, :] = np.array([[lam_ii, lam_ie], [lam_ie, lam_ee]], dtype=np.float64)

    backend = _GpuBackend(system) if backend_name == "gpu" else _CpuBackend(system)

    # Full warmup (JIT + thread pool + GPU clock ramp-up)
    backend.compute_forces()
    for _ in range(n_warmup):
        _step(backend)
    backend.synchronize()

    ms_samples: list[float] = []
    elapsed_samples: list[float] = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        for _ in range(n_steps):
            _step(backend)
        backend.synchronize()
        dt_run = time.perf_counter() - t0
        elapsed_samples.append(dt_run)
        ms_samples.append(1000.0 * dt_run / n_steps)

    ms_mean = float(np.mean(ms_samples))
    ms_std = float(np.std(ms_samples, ddof=1)) if n_repeats > 1 else 0.0
    elapsed_mean = float(np.mean(elapsed_samples))
    steps_per_sec = 1000.0 / max(ms_mean, 1e-12)

    return {
        "backend": backend_name.upper(),
        "N_total": n_total,
        "n_steps": n_steps,
        "n_repeats": n_repeats,
        "elapsed_mean_s": elapsed_mean,
        "ms_per_step": ms_mean,
        "ms_per_step_std": ms_std,
        "steps_per_second": steps_per_sec,
        "particle_steps_per_sec": n_total * steps_per_sec,
    }


def plot_benchmark(rows: list[dict[str, Any]], stem: Path) -> None:
    """Plot ms/step (log-log) with error bars for CPU vs GPU and GPU/CPU speedup factor."""
    _apply_style()
    cpu_rows = [r for r in rows if r["backend"] == "CPU"]
    gpu_rows = [r for r in rows if r["backend"] == "GPU"]

    n_cpu = np.array([r["N_total"] for r in cpu_rows], dtype=np.float64)
    ms_cpu = np.array([r["ms_per_step"] for r in cpu_rows], dtype=np.float64)
    err_cpu = np.array([r["ms_per_step_std"] for r in cpu_rows], dtype=np.float64)

    n_gpu = np.array([r["N_total"] for r in gpu_rows], dtype=np.float64)
    ms_gpu = np.array([r["ms_per_step"] for r in gpu_rows], dtype=np.float64)
    err_gpu = np.array([r["ms_per_step_std"] for r in gpu_rows], dtype=np.float64)

    cpu_map = {r["N_total"]: r for r in cpu_rows}
    gpu_map = {r["N_total"]: r for r in gpu_rows}
    common_n = sorted(set(cpu_map) & set(gpu_map))
    speedups = [cpu_map[n]["ms_per_step"] / gpu_map[n]["ms_per_step"] for n in common_n]
    speedup_errs = [
        sp
        * np.hypot(
            cpu_map[n]["ms_per_step_std"] / max(cpu_map[n]["ms_per_step"], 1e-12),
            gpu_map[n]["ms_per_step_std"] / max(gpu_map[n]["ms_per_step"], 1e-12),
        )
        for n, sp in zip(common_n, speedups, strict=True)
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIG_WIDTH_IN, 0.56 * FIG_WIDTH_IN))

    if n_cpu.size > 0:
        ax1.errorbar(
            n_cpu,
            ms_cpu,
            yerr=err_cpu,
            fmt="s--",
            color="0.35",
            capsize=3,
            label="CPU (Numba, Дойч)",
        )
    if n_gpu.size > 0:
        ax1.errorbar(
            n_gpu,
            ms_gpu,
            yerr=err_gpu,
            fmt="o-",
            color="black",
            capsize=3,
            label="GPU (CUDA, Дойч)",
        )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Число частиц $N_{\mathrm{total}}$")
    ax1.set_ylabel("Время одного шага МД (мс)")
    ax1.legend(frameon=False)

    if common_n:
        x_pos = np.arange(len(common_n))
        bars = ax2.bar(
            x_pos,
            speedups,
            yerr=speedup_errs,
            capsize=3,
            width=0.55,
            color="0.25",
            edgecolor="black",
        )
        ax2.set_xticks(x_pos, [str(n) for n in common_n])
        ax2.set_xlabel(r"Число частиц $N_{\mathrm{total}}$")
        ax2.set_ylabel("Ускорение GPU / CPU (раз)")
        for bar, sp, se in zip(bars, speedups, speedup_errs, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + se + 0.05 * max(speedups),
                f"{sp:.2f}x",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax2.set_ylim(0.0, max(s + e for s, e in zip(speedups, speedup_errs, strict=True)) * 1.25)

    fig.tight_layout()
    _save(fig, stem)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cpu-particles", type=int, nargs="+", default=list(CPU_PARTICLES))
    parser.add_argument("--gpu-particles", type=int, nargs="+", default=list(GPU_PARTICLES))
    parser.add_argument(
        "--n-steps", type=int, default=300, help="Identical step count for every run."
    )
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed repeats per point.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup steps before timing.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    fig_dir = Path("figures/athena/gpu_vs_cpu_benchmark")
    res_dir = Path("results/athena/gpu_vs_cpu_benchmark")
    fig_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    has_gpu = cuda.is_available()
    print(
        f"🦉 [ATHENA BENCHMARK] n_steps={args.n_steps}, repeats={args.repeats}, warmup={args.warmup} | "
        f"CPU={args.cpu_particles} vs GPU={args.gpu_particles} (CUDA={has_gpu})"
    )

    rows: list[dict[str, Any]] = []
    with SystemMonitor(interval=0.2) as mon:
        for n_total in args.cpu_particles:
            mon.set_stage(f"CPU_N{n_total}")
            res = benchmark_single_run(
                n_total, "cpu", args.n_steps, n_warmup=args.warmup, n_repeats=args.repeats
            )
            rows.append(res)
            print(
                f"  [CPU] N={n_total:5d} | {res['ms_per_step']:7.3f} +- {res['ms_per_step_std']:.3f} мс/шаг | "
                f"{res['steps_per_second']:7.1f} шагов/с"
            )

        if has_gpu:
            for n_total in args.gpu_particles:
                mon.set_stage(f"GPU_N{n_total}")
                res = benchmark_single_run(
                    n_total, "gpu", args.n_steps, n_warmup=args.warmup, n_repeats=args.repeats
                )
                rows.append(res)
                print(
                    f"  [GPU] N={n_total:5d} | {res['ms_per_step']:7.3f} +- {res['ms_per_step_std']:.3f} мс/шаг | "
                    f"{res['steps_per_second']:7.1f} шагов/с"
                )

    mon.print_summary()
    mon.save_csv(res_dir / "telemetry_cpu_vs_gpu.csv")
    mon.plot(fig_dir / "telemetry_cpu_vs_gpu")

    csv_path = res_dir / "benchmark_cpu_vs_gpu.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_benchmark(rows, fig_dir / "cpu_vs_gpu_performance")

    cpu_map = {r["N_total"]: r for r in rows if r["backend"] == "CPU"}
    gpu_map = {r["N_total"]: r for r in rows if r["backend"] == "GPU"}
    all_n = sorted(set(cpu_map) | set(gpu_map))

    md_lines = [
        f"# Athena: Сравнение CPU vs GPU ({args.n_steps} шагов × {args.repeats} повтора, прогрев {args.warmup} шагов)\n",
        "| N_total | CPU (мс/шаг) | GPU (мс/шаг) | Ускорение (GPU/CPU) |",
        "| --- | --- | --- | --- |",
    ]
    for n in all_n:
        c = cpu_map.get(n)
        g = gpu_map.get(n)
        c_str = f"{c['ms_per_step']:.3f} ± {c['ms_per_step_std']:.3f}" if c else "-"
        g_str = f"{g['ms_per_step']:.3f} ± {g['ms_per_step_std']:.3f}" if g else "-"
        sp = f"{c['ms_per_step'] / g['ms_per_step']:.2f}x" if (c and g) else "-"
        md_lines.append(f"| {n} | {c_str} | {g_str} | **{sp}** |")

    md_path = res_dir / "BENCHMARK_SUMMARY.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nОтчёт сохранён в: {md_path}")


if __name__ == "__main__":
    main()
