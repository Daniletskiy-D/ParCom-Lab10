"""Стенд верификации, сохранения срезов для анимации и бенчмарков ЛР10."""

import argparse
import csv
import json
from pathlib import Path

from mpi4py import MPI
import numpy as np

from src.heat2d_1d import solve_heat2d_1d
from src.heat2d_2d import solve_heat2d_2d
from src.heat2d_sequential import (
    solve_heat2d_sequential,
    solve_heat2d_sequential_python_loop,
)


def append_rows(csv_path, fieldnames, rows):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def measure_mpi(comm, fn, warmup_fn, repeats=3):
    comm.Barrier()
    warmup_fn()
    comm.Barrier()

    times = []
    last_res = None
    for _ in range(repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        last_res = fn()
        comm.Barrier()
        dt = MPI.Wtime() - t0
        max_dt = comm.reduce(dt, op=MPI.MAX, root=0)
        if comm.Get_rank() == 0:
            times.append(float(max_dt))
    return times, last_res


def run_verify(cfg, results_dir, comm):
    """Часть 1.3 (срезы для анимации и сравнение с циклом Python) + проверка точности 1D и 2D."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    a, b, c, d = float(cfg["a"]), float(cfg["b"]), float(cfg["c"]), float(cfg["d"])
    t_0 = float(cfg["t_0"])
    eps = 10.0 ** float(cfg["eps_power"])
    bc_val = float(cfg["bc_value"])

    if size == 1:
        vc = cfg["visual_case"]
        x, y, u_end, hist_t, hist_u = solve_heat2d_sequential(
            int(vc["N_x"]), int(vc["N_y"]), int(vc["M"]),
            a=a, b=b, c=c, d=d, t_0=t_0, T=float(vc["T"]), eps=eps, bc_val=bc_val,
            snapshots=int(vc["snapshots"]),
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            results_dir / "heat2d_snapshots.npz",
            x=x, y=y, t=hist_t, u=hist_u,
        )

        # Замер ускорения векторизации NumPy против тройного цикла Python на 50x50, M=200
        t0 = MPI.Wtime()
        _, _, u_py = solve_heat2d_sequential_python_loop(
            50, 50, 200, a=a, b=b, c=c, d=d, t_0=t_0, T=1.6, eps=eps, bc_val=bc_val
        )
        t_py = MPI.Wtime() - t0

        t0 = MPI.Wtime()
        _, _, u_np = solve_heat2d_sequential(
            50, 50, 200, a=a, b=b, c=c, d=d, t_0=t_0, T=1.6, eps=eps, bc_val=bc_val
        )
        t_np = MPI.Wtime() - t0

        err_vec = float(np.max(np.abs(u_py - u_np)))
        append_rows(
            results_dir / "lab10_vectorization.csv",
            ["N_x", "N_y", "M", "python_loop_ms", "numpy_vec_ms", "speedup", "max_diff"],
            [
                {
                    "N_x": 50, "N_y": 50, "M": 200,
                    "python_loop_ms": f"{t_py*1000:.2f}",
                    "numpy_vec_ms": f"{t_np*1000:.2f}",
                    "speedup": f"{t_py / t_np:.2f}",
                    "max_diff": f"{err_vec:.3e}",
                }
            ],
        )
        print(
            f"[VERIFY p= 1] Saved {len(hist_t)} 2D frames (u in [{u_end.min():.4f}, {u_end.max():.4f}]). "
            f"Vectorization (50x50, M=200): py={t_py*1000:.1f} ms vs np={t_np*1000:.2f} ms ({t_py/t_np:.1f}x)",
            flush=True,
        )
    else:
        # Проверка точности 1D и 2D версий на 61x63, M=200 (включая некратные размеры!)
        Nx_v, Ny_v, M_v, T_v = 61, 63, 200, 0.2
        u_1d, rc_1d = solve_heat2d_1d(Nx_v, Ny_v, M_v, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=T_v, eps=eps, bc_val=bc_val)
        u_2d, rc_2d, grid_2d = solve_heat2d_2d(Nx_v, Ny_v, M_v, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=T_v, eps=eps, bc_val=bc_val)

        u1_list = comm.gather(u_1d if rc_1d == 0 else None, root=0)
        u2_list = comm.gather(u_2d if rc_2d == 0 else None, root=0)

        if rank == 0:
            _, _, u_ref = solve_heat2d_sequential(Nx_v, Ny_v, M_v, a=a, b=b, c=c, d=d, t_0=t_0, T=T_v, eps=eps, bc_val=bc_val)
            u1_arr = next(x for x in u1_list if x is not None)
            u2_arr = next(x for x in u2_list if x is not None)
            err_1d = float(np.max(np.abs(u1_arr - u_ref)))
            err_2d = float(np.max(np.abs(u2_arr - u_ref)))

            append_rows(
                results_dir / "lab10_verification.csv",
                ["N_x", "N_y", "M", "processes", "grid_2d", "max_diff_1d", "max_diff_2d"],
                [
                    {
                        "N_x": Nx_v, "N_y": Ny_v, "M": M_v,
                        "processes": size, "grid_2d": f"{grid_2d[0]}x{grid_2d[1]}",
                        "max_diff_1d": f"{err_1d:.3e}",
                        "max_diff_2d": f"{err_2d:.3e}",
                    }
                ],
            )
            print(
                f"[VERIFY p={size:2d}] grid={grid_2d[0]}x{grid_2d[1]} (61x63, M=200): "
                f"err_1d={err_1d:.2e}, err_2d={err_2d:.2e}",
                flush=True,
            )


def run_benchmarks(cfg, results_dir, comm):
    """Замеры производительности последовательной, 1D и 2D версий на p = 1, 2, 4, 8, 9, 16."""
    rank = comm.Get_rank()
    size = comm.Get_size()
    a, b, c, d = float(cfg["a"]), float(cfg["b"]), float(cfg["c"]), float(cfg["d"])
    t_0 = float(cfg["t_0"])
    eps = 10.0 ** float(cfg["eps_power"])
    bc_val = float(cfg["bc_value"])

    agg_rows = []
    raw_rows = []

    for case_name, bc in cfg["benchmarks"].items():
        Nx = int(bc["N_x"])
        Ny = int(bc["N_y"])
        M = int(bc["M"])
        T = float(bc["T"])
        repeats = int(bc["repeats"])
        w_steps = int(bc["warmup_steps"])
        T_warm = T * (w_steps / M)

        if size == 1:
            variants = [
                (
                    "sequential",
                    "1x1",
                    lambda Nx=Nx, Ny=Ny, M=M, T=T: solve_heat2d_sequential(
                        Nx, Ny, M, a=a, b=b, c=c, d=d, t_0=t_0, T=T, eps=eps, bc_val=bc_val
                    ),
                    lambda Nx=Nx, Ny=Ny, w=w_steps, Tw=T_warm: solve_heat2d_sequential(
                        Nx, Ny, w, a=a, b=b, c=c, d=d, t_0=t_0, T=Tw, eps=eps, bc_val=bc_val
                    ),
                ),
            ]
        else:
            dims_2d = MPI.Compute_dims(size, 2)
            grid_2d_str = f"{dims_2d[0]}x{dims_2d[1]}"
            variants = [
                (
                    "decomp_1d",
                    f"{size}x1",
                    lambda Nx=Nx, Ny=Ny, M=M, T=T: solve_heat2d_1d(
                        Nx, Ny, M, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=T, eps=eps, bc_val=bc_val
                    ),
                    lambda Nx=Nx, Ny=Ny, w=w_steps, Tw=T_warm: solve_heat2d_1d(
                        Nx, Ny, w, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=Tw, eps=eps, bc_val=bc_val
                    ),
                ),
                (
                    "decomp_2d",
                    grid_2d_str,
                    lambda Nx=Nx, Ny=Ny, M=M, T=T: solve_heat2d_2d(
                        Nx, Ny, M, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=T, eps=eps, bc_val=bc_val
                    ),
                    lambda Nx=Nx, Ny=Ny, w=w_steps, Tw=T_warm: solve_heat2d_2d(
                        Nx, Ny, w, comm, a=a, b=b, c=c, d=d, t_0=t_0, T=Tw, eps=eps, bc_val=bc_val
                    ),
                ),
            ]

        for var_name, grid_str, fn, w_fn in variants:
            times, _ = measure_mpi(comm, fn, w_fn, repeats=repeats)
            if rank == 0:
                for idx, tv in enumerate(times, start=1):
                    raw_rows.append(
                        {
                            "case": case_name, "N_x": Nx, "N_y": Ny, "M": M,
                            "processes": size, "grid": grid_str, "variant": var_name,
                            "run": idx, "time_sec": f"{tv:.6f}",
                        }
                    )
                agg_rows.append(
                    {
                        "case": case_name, "N_x": Nx, "N_y": Ny, "M": M,
                        "processes": size, "grid": grid_str, "variant": var_name,
                        "median_sec": f"{np.median(times):.6f}",
                        "mean_sec": f"{np.mean(times):.6f}",
                        "std_sec": f"{np.std(times):.6f}",
                        "min_sec": f"{np.min(times):.6f}",
                    }
                )
                print(
                    f"[BENCH] case={case_name:7s} ({Nx}x{Ny}, M={M:4d}) p={size:2d} ({grid_str:4s}) {var_name:10s}: "
                    f"median={np.median(times):7.4f} s (std={np.std(times):.4f} s)",
                    flush=True,
                )

    if rank == 0:
        append_rows(
            results_dir / "lab10_raw.csv",
            ["case", "N_x", "N_y", "M", "processes", "grid", "variant", "run", "time_sec"],
            raw_rows,
        )
        append_rows(
            results_dir / "lab10_performance.csv",
            ["case", "N_x", "N_y", "M", "processes", "grid", "variant", "median_sec", "mean_sec", "std_sec", "min_sec"],
            agg_rows,
        )


def main():
    parser = argparse.ArgumentParser(description="Стенд ЛР10: 2D уравнение теплопроводности.")
    parser.add_argument("--config", default="configs/lab10.json")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--mode", choices=["verify", "benchmark"], required=True)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    results_dir = Path(args.results_dir)

    if args.mode == "verify":
        run_verify(cfg, results_dir, comm)
    else:
        run_benchmarks(cfg, results_dir, comm)


if __name__ == "__main__":
    main()
