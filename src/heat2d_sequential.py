"""Часть 1 ЛР10: последовательная реализация явной схемы для 2D уравнения теплопроводности."""

import numpy as np

from src.heat2d_problem import u_init


def solve_heat2d_sequential_python_loop(
    N_x, N_y, M, a=-2.0, b=2.0, c=-2.0, d=2.0, t_0=0.0, T=4.0, eps=10.0**(-1.5), bc_val=0.33
):
    """Эталонный тройной цикл на чистом Python (из примера лекции с корректными границами)."""
    x, h_x = np.linspace(a, b, N_x + 1, retstep=True)
    y, h_y = np.linspace(c, d, N_y + 1, retstep=True)
    _, tau = np.linspace(t_0, T, M + 1, retstep=True)

    X, Y = np.meshgrid(x, y, indexing="ij")
    u_curr = u_init(X, Y, eps).astype(np.float64)
    u_curr[0, :] = bc_val
    u_curr[-1, :] = bc_val
    u_curr[:, 0] = bc_val
    u_curr[:, -1] = bc_val
    u_next = u_curr.copy()

    inv_hx2 = 1.0 / (h_x * h_x)
    inv_hy2 = 1.0 / (h_y * h_y)
    inv_2hx = 1.0 / (2.0 * h_x)
    inv_2hy = 1.0 / (2.0 * h_y)

    for _ in range(M):
        for i in range(1, N_x):
            for j in range(1, N_y):
                uc = u_curr[i, j]
                d2x = (u_curr[i + 1, j] - 2.0 * uc + u_curr[i - 1, j]) * inv_hx2
                d2y = (u_curr[i, j + 1] - 2.0 * uc + u_curr[i, j - 1]) * inv_hy2
                d1x = (u_curr[i + 1, j] - u_curr[i - 1, j]) * inv_2hx
                d1y = (u_curr[i, j + 1] - u_curr[i, j - 1]) * inv_2hy
                u_next[i, j] = uc + tau * (eps * (d2x + d2y) + uc * (d1x + d1y) + uc * uc * uc)
        u_next[0, :] = bc_val
        u_next[-1, :] = bc_val
        u_next[:, 0] = bc_val
        u_next[:, -1] = bc_val
        u_curr, u_next = u_next, u_curr

    return x, y, u_curr


def solve_heat2d_sequential(
    N_x, N_y, M, a=-2.0, b=2.0, c=-2.0, d=2.0, t_0=0.0, T=4.0, eps=10.0**(-1.5), bc_val=0.33, snapshots=0
):
    """
    Векторизованная последовательная реализация явной 2D схемы (2 слоя памяти O(N_x * N_y)).
    При snapshots > 1 сохраняет равномерные по времени 2D срезы u(x, y, t) для графиков и анимации.
    """
    x, h_x = np.linspace(a, b, N_x + 1, retstep=True)
    y, h_y = np.linspace(c, d, N_y + 1, retstep=True)
    _, tau = np.linspace(t_0, T, M + 1, retstep=True)

    X, Y = np.meshgrid(x, y, indexing="ij")
    u_curr = u_init(X, Y, eps).astype(np.float64)
    u_curr[0, :] = bc_val
    u_curr[-1, :] = bc_val
    u_curr[:, 0] = bc_val
    u_curr[:, -1] = bc_val
    u_next = u_curr.copy()

    cx = eps * tau / (h_x * h_x)
    cy = eps * tau / (h_y * h_y)
    ax = tau / (2.0 * h_x)
    ay = tau / (2.0 * h_y)

    hist_u = hist_t = save_steps = None
    save_idx = 0
    if snapshots and snapshots > 1:
        save_steps = set(np.linspace(0, M, snapshots, dtype=int).tolist())
        hist_u = np.empty((len(save_steps), N_x + 1, N_y + 1), dtype=np.float64)
        hist_t = np.empty(len(save_steps), dtype=np.float64)
        if 0 in save_steps:
            hist_u[save_idx] = u_curr
            hist_t[save_idx] = t_0
            save_idx += 1

    # Предвыделенные временные буферы для минимизации аллокаций в цикле по времени
    tmp1 = np.empty((N_x - 1, N_y - 1), dtype=np.float64)
    tmp2 = np.empty((N_x - 1, N_y - 1), dtype=np.float64)

    for m in range(1, M + 1):
        uc = u_curr[1:-1, 1:-1]

        # Диффузия по x: cx * (u[i+1,j] - 2*u[i,j] + u[i-1,j])
        np.add(u_curr[2:, 1:-1], u_curr[:-2, 1:-1], out=tmp1)
        tmp1 -= 2.0 * uc
        tmp1 *= cx

        # Диффузия по y: cy * (u[i,j+1] - 2*u[i,j] + u[i,j-1])
        np.add(u_curr[1:-1, 2:], u_curr[1:-1, :-2], out=tmp2)
        tmp2 -= 2.0 * uc
        tmp2 *= cy
        tmp1 += tmp2

        # Конвекция: uc * (ax * (u[i+1,j] - u[i-1,j]) + ay * (u[i,j+1] - u[i,j-1]))
        np.subtract(u_curr[2:, 1:-1], u_curr[:-2, 1:-1], out=tmp2)
        tmp2 *= ax
        tmp1 += uc * tmp2

        np.subtract(u_curr[1:-1, 2:], u_curr[1:-1, :-2], out=tmp2)
        tmp2 *= ay
        tmp1 += uc * tmp2

        # Источник: tau * uc^3
        np.multiply(uc, uc, out=tmp2)
        tmp2 *= uc
        tmp2 *= tau
        tmp1 += tmp2

        np.add(uc, tmp1, out=u_next[1:-1, 1:-1])
        u_next[0, :] = bc_val
        u_next[-1, :] = bc_val
        u_next[:, 0] = bc_val
        u_next[:, -1] = bc_val

        u_curr, u_next = u_next, u_curr

        if save_steps is not None and m in save_steps:
            hist_u[save_idx] = u_curr
            hist_t[save_idx] = t_0 + m * tau
            save_idx += 1

    if snapshots and snapshots > 1:
        return x, y, u_curr, hist_t, hist_u
    return x, y, u_curr
