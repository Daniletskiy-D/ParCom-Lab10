"""Построение визуализации (кадры + GIF анимация) и графиков производительности для ЛР10."""

import csv
from pathlib import Path

from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    }
)


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_2d_evolution_and_gif(npz_path, png_path, gif_path):
    if not npz_path.exists():
        return
    data = np.load(npz_path)
    x = data["x"]
    y = data["y"]
    t = data["t"]
    u = data["u"]

    vmin, vmax = float(u.min()), float(u.max())
    extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]

    # 1. Статичный рисунок 2x3 для отчёта в Markdown
    idxs = np.linspace(0, len(t) - 1, 6, dtype=int)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    im = None
    for ax, idx in zip(axes.flat, idxs):
        im = ax.imshow(
            u[idx].T,
            origin="lower",
            extent=extent,
            vmin=vmin,
            vmax=vmax,
            cmap="RdYlBu_r",
        )
        ax.set_title(f"t = {t[idx]:.2f}", fontweight="bold")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.subplots_adjust(right=0.90, top=0.91, hspace=0.32, wspace=0.25)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("u(x, y, t)")
    fig.suptitle(
        "Эволюция двумерного поля температуры u(x, y, t) (явная схема)",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(png_path)
    plt.close(fig)

    # 2. GIF-анимация (требование Части 1.3)
    try:
        fig_anim, ax_anim = plt.subplots(figsize=(5.5, 4.8))
        im_anim = ax_anim.imshow(
            u[0].T, origin="lower", extent=extent, vmin=vmin, vmax=vmax, cmap="RdYlBu_r"
        )
        fig_anim.colorbar(im_anim, ax=ax_anim, label="u(x, y, t)")
        ax_anim.set_xlabel("x")
        ax_anim.set_ylabel("y")
        title_obj = ax_anim.set_title(f"t = {t[0]:.2f}", fontweight="bold")

        def update(frame):
            im_anim.set_data(u[frame].T)
            title_obj.set_text(f"t = {t[frame]:.2f}")
            return [im_anim, title_obj]

        anim = FuncAnimation(fig_anim, update, frames=len(t), interval=90, blit=False)
        anim.save(gif_path, writer=PillowWriter(fps=12))
        plt.close(fig_anim)
    except Exception as exc:
        print(f"Предупреждение: не удалось сохранить GIF ({exc}), статичный PNG сохранён.")


def plot_performance(rows, out_path):
    if not rows:
        return

    cases = [
        ("lecture", "Набор из лекции: N_x = N_y = 200, M = 4000"),
        ("large", "Расширенная сетка: N_x = N_y = 800, M = 600"),
    ]
    variants = [
        ("decomp_1d", "Часть 2: 1D-декомпозиция (по x)", "o--", "#d95f02"),
        ("decomp_2d", "Часть 3: 2D-декомпозиция (по x и y)", "s-", "#1b9e77"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))

    for row_idx, (c_key, c_title) in enumerate(cases):
        c_rows = [r for r in rows if r["case"] == c_key]
        seq_row = next((r for r in c_rows if r["variant"] == "sequential"), None)
        if seq_row is None:
            continue
        t_seq = float(seq_row["median_sec"])

        procs_par = sorted({int(r["processes"]) for r in c_rows if int(r["processes"]) > 1})
        all_p = [1] + procs_par

        for var_key, label, style, color in variants:
            v_rows = sorted(
                [r for r in c_rows if r["variant"] == var_key],
                key=lambda x: int(x["processes"]),
            )
            if not v_rows:
                continue
            ps = [1] + [int(r["processes"]) for r in v_rows]
            ts = [t_seq] + [float(r["median_sec"]) for r in v_rows]
            ss = [t_seq / tv for tv in ts]
            es = [(s / p) * 100.0 for s, p in zip(ss, ps)]

            axes[row_idx, 0].plot(ps, ts, style, color=color, linewidth=1.9, label=label)
            axes[row_idx, 1].plot(ps, ss, style, color=color, linewidth=1.9, label=label)
            axes[row_idx, 2].plot(ps, es, style, color=color, linewidth=1.9, label=label)

        p_arr = np.array(all_p, dtype=float)
        axes[row_idx, 0].axhline(t_seq, color="k", linestyle=":", alpha=0.45, label=f"Послед. ({t_seq:.3f} с)")
        axes[row_idx, 1].plot(p_arr, p_arr, "k:", alpha=0.45, label="Идеал S = p")
        axes[row_idx, 2].axhline(100.0, color="k", linestyle=":", alpha=0.45, label="100%")

        axes[row_idx, 0].set_ylabel("Время выполнения, с")
        axes[row_idx, 1].set_ylabel("Ускорение S(p) = T_seq / T_par(p)")
        axes[row_idx, 2].set_ylabel("Эффективность E(p) = S(p) / p, %")

        col_titles = [
            f"{c_title}\nВремя выполнения",
            f"{c_title}\nУскорение S(p)",
            f"{c_title}\nЭффективность E(p)",
        ]
        for col_idx, ttl in enumerate(col_titles):
            ax = axes[row_idx, col_idx]
            ax.set_xticks(all_p)
            ax.set_xticklabels([str(p) for p in all_p])
            if row_idx == 1:
                ax.set_xlabel("Число процессов MPI (p)")
            ax.set_title(ttl, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    results_dir = Path("results")
    images_dir = Path("images")
    images_dir.mkdir(parents=True, exist_ok=True)

    plot_2d_evolution_and_gif(
        results_dir / "heat2d_snapshots.npz",
        images_dir / "solution_2d_evolution.png",
        images_dir / "solution_2d_animation.gif",
    )
    plot_performance(
        read_csv(results_dir / "lab10_performance.csv"),
        images_dir / "performance_1d_vs_2d.png",
    )
    print("Визуализация и графики сохранены в images/: solution_2d_evolution.png, solution_2d_animation.gif, performance_1d_vs_2d.png")


if __name__ == "__main__":
    main()
