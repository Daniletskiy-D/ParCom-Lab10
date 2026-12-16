"""Часть 3 ЛР10: параллельная версия 2D уравнения теплопроводности с двумерной декомпозицией."""

from mpi4py import MPI
import numpy as np

from src.heat2d_problem import auxiliary_arrays_determination, own_bounds, u_init


def solve_heat2d_2d(
    N_x, N_y, M, comm, a=-2.0, b=2.0, c=-2.0, d=2.0, t_0=0.0, T=4.0, eps=10.0**(-1.5), bc_val=0.33
):
    """
    Двумерная декомпозиция (по осям x и y) на декартовой топологии «сетка»:
      - dims = MPI.Compute_dims(numprocs, 2) (для p=4, 9, 16 даёт квадратные сетки 2x2, 3x3, 4x4);
      - обмен строками по оси 0 (x) напрямую без копирования через Sendrecv;
      - обмен столбцами по оси 1 (y) через предвыделенные буферы и Sendrecv;
      - сбор 2D блоков на rank_cart == 0.
    """
    numprocs = comm.Get_size()
    dims = MPI.Compute_dims(numprocs, 2)
    num_row, num_col = int(dims[0]), int(dims[1])

    comm_cart = comm.Create_cart(dims=(num_row, num_col), periods=(False, False), reorder=True)
    rank_cart = comm_cart.Get_rank()
    my_row, my_col = comm_cart.Get_coords(rank_cart)

    up_nbr, down_nbr = comm_cart.Shift(0, 1)
    left_nbr, right_nbr = comm_cart.Shift(1, 1)

    x, h_x = np.linspace(a, b, N_x + 1, retstep=True)
    y, h_y = np.linspace(c, d, N_y + 1, retstep=True)
    _, tau = np.linspace(t_0, T, M + 1, retstep=True)

    rcounts_x, displs_x, rcounts_x_aux, displs_x_aux = auxiliary_arrays_determination(N_x + 1, num_row)
    rcounts_y, displs_y, rcounts_y_aux, displs_y_aux = auxiliary_arrays_determination(N_y + 1, num_col)

    nx_aux = int(rcounts_x_aux[my_row])
    ny_aux = int(rcounts_y_aux[my_col])
    dx_aux = int(displs_x_aux[my_row])
    dy_aux = int(displs_y_aux[my_col])

    own_xs, own_xe = own_bounds(my_row, num_row, nx_aux)
    own_ys, own_ye = own_bounds(my_col, num_col, ny_aux)

    X_loc, Y_loc = np.meshgrid(x[dx_aux : dx_aux + nx_aux], y[dy_aux : dy_aux + ny_aux], indexing="ij")
    u_curr = u_init(X_loc, Y_loc, eps).astype(np.float64)
    if my_row == 0:
        u_curr[0, :] = bc_val
    if my_row == num_row - 1:
        u_curr[-1, :] = bc_val
    if my_col == 0:
        u_curr[:, 0] = bc_val
    if my_col == num_col - 1:
        u_curr[:, -1] = bc_val
    u_next = u_curr.copy()

    cx = eps * tau / (h_x * h_x)
    cy = eps * tau / (h_y * h_y)
    ax = tau / (2.0 * h_x)
    ay = tau / (2.0 * h_y)

    tmp1 = np.empty((nx_aux - 2, ny_aux - 2), dtype=np.float64)
    tmp2 = np.empty((nx_aux - 2, ny_aux - 2), dtype=np.float64)

    # Предвыделенные 1D буферы для упаковки несмежных столбцов при обмене вдоль оси y
    col_send_up_y = np.empty(nx_aux, dtype=np.float64)
    col_recv_dn_y = np.empty(nx_aux, dtype=np.float64)
    col_send_dn_y = np.empty(nx_aux, dtype=np.float64)
    col_recv_up_y = np.empty(nx_aux, dtype=np.float64)

    for _ in range(M):
        uc = u_curr[1:-1, 1:-1]

        np.add(u_curr[2:, 1:-1], u_curr[:-2, 1:-1], out=tmp1)
        tmp1 -= 2.0 * uc
        tmp1 *= cx

        np.add(u_curr[1:-1, 2:], u_curr[1:-1, :-2], out=tmp2)
        tmp2 -= 2.0 * uc
        tmp2 *= cy
        tmp1 += tmp2

        np.subtract(u_curr[2:, 1:-1], u_curr[:-2, 1:-1], out=tmp2)
        tmp2 *= ax
        tmp1 += uc * tmp2

        np.subtract(u_curr[1:-1, 2:], u_curr[1:-1, :-2], out=tmp2)
        tmp2 *= ay
        tmp1 += uc * tmp2

        np.multiply(uc, uc, out=tmp2)
        tmp2 *= uc
        tmp2 *= tau
        tmp1 += tmp2

        np.add(uc, tmp1, out=u_next[1:-1, 1:-1])
        if my_row == 0:
            u_next[0, :] = bc_val
        if my_row == num_row - 1:
            u_next[-1, :] = bc_val
        if my_col == 0:
            u_next[:, 0] = bc_val
        if my_col == num_col - 1:
            u_next[:, -1] = bc_val

        # 1. Обмен граничными строками вдоль оси 0 (x): смежные участки памяти
        if num_row > 1:
            comm_cart.Sendrecv(
                sendbuf=u_next[nx_aux - 2, :],
                dest=down_nbr,
                sendtag=0,
                recvbuf=u_next[0, :],
                source=up_nbr,
                recvtag=0,
            )
            comm_cart.Sendrecv(
                sendbuf=u_next[1, :],
                dest=up_nbr,
                sendtag=1,
                recvbuf=u_next[nx_aux - 1, :],
                source=down_nbr,
                recvtag=1,
            )

        # 2. Обмен граничными столбцами вдоль оси 1 (y): через упакованные буферы
        if num_col > 1:
            np.copyto(col_send_dn_y, u_next[:, ny_aux - 2])
            comm_cart.Sendrecv(
                sendbuf=col_send_dn_y,
                dest=right_nbr,
                sendtag=2,
                recvbuf=col_recv_up_y,
                source=left_nbr,
                recvtag=2,
            )
            if left_nbr != MPI.PROC_NULL:
                u_next[:, 0] = col_recv_up_y

            np.copyto(col_send_up_y, u_next[:, 1])
            comm_cart.Sendrecv(
                sendbuf=col_send_up_y,
                dest=left_nbr,
                sendtag=3,
                recvbuf=col_recv_dn_y,
                source=right_nbr,
                recvtag=3,
            )
            if right_nbr != MPI.PROC_NULL:
                u_next[:, ny_aux - 1] = col_recv_dn_y

        u_curr, u_next = u_next, u_curr

    # Однократный сбор 2D блоков на процессе rank_cart == 0
    own_tile = np.ascontiguousarray(u_curr[own_xs:own_xe, own_ys:own_ye])
    gathered = comm_cart.gather((my_row, my_col, own_tile), root=0)

    u_result = None
    if rank_cart == 0:
        u_result = np.empty((N_x + 1, N_y + 1), dtype=np.float64)
        for r_i, c_j, tile in gathered:
            x0, x1 = int(displs_x[r_i]), int(displs_x[r_i]) + int(rcounts_x[r_i])
            y0, y1 = int(displs_y[c_j]), int(displs_y[c_j]) + int(rcounts_y[c_j])
            u_result[x0:x1, y0:y1] = tile

    comm_cart.Free()
    return u_result, rank_cart, (num_row, num_col)
