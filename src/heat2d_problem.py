"""Постановка 2D краевой задачи теплопроводности и разбиение сетки с ghost-ячейками."""

import numpy as np


def u_init(X, Y, eps):
    """Начальное условие из лекции: 0.5 * tanh(1/eps * ((x - 0.5)^2 + (y - 0.5)^2 - 0.35^2)) - 0.17."""
    return 0.5 * np.tanh((1.0 / eps) * ((X - 0.5) ** 2 + (Y - 0.5) ** 2 - 0.35 ** 2)) - 0.17


def auxiliary_arrays_determination(total_points, num_parts):
    """
    Разбивает total_points узлов (например, N_x + 1) между num_parts блоками:
      - rcounts, displs: собственные непересекающиеся узлы;
      - rcounts_aux, displs_aux: расширенные блоки с добавлением 1 ghost-узла от каждого соседа.
    """
    total_points = int(total_points)
    num_parts = int(num_parts)
    ave, res = divmod(total_points, num_parts)

    rcounts = np.empty(num_parts, dtype=np.int32)
    displs = np.empty(num_parts, dtype=np.int32)
    for k in range(num_parts):
        rcounts[k] = ave + 1 if k < res else ave
        displs[k] = 0 if k == 0 else displs[k - 1] + rcounts[k - 1]

    rcounts_aux = np.empty(num_parts, dtype=np.int32)
    displs_aux = np.empty(num_parts, dtype=np.int32)
    for k in range(num_parts):
        if num_parts == 1:
            rcounts_aux[k] = rcounts[k]
            displs_aux[k] = 0
        elif k == 0:
            rcounts_aux[k] = rcounts[k] + 1
            displs_aux[k] = 0
        elif k == num_parts - 1:
            rcounts_aux[k] = rcounts[k] + 1
            displs_aux[k] = displs[k] - 1
        else:
            rcounts_aux[k] = rcounts[k] + 2
            displs_aux[k] = displs[k] - 1

    return rcounts, displs, rcounts_aux, displs_aux


def own_bounds(coord_idx, num_parts, aux_len):
    """Возвращает (start, end) собственных узлов внутри расширенного буфера длины aux_len."""
    if num_parts == 1:
        return 0, int(aux_len)
    if coord_idx == 0:
        return 0, int(aux_len) - 1
    if coord_idx == num_parts - 1:
        return 1, int(aux_len)
    return 1, int(aux_len) - 1
