"""Часть 2 ЛР10: параллельная версия 2D уравнения теплопроводности с 1D декомпозицией по оси x."""

from mpi4py import MPI
import numpy as np

from src.heat2d_problem import auxiliary_arrays_determination, own_bounds, u_init


def solve_heat2d_1d(
    N_x, N_y, M, comm, a=-2.0, b=2.0, c=-2.0, d=2.0, t_0=0.0, T=4.0, eps=10.0**(-1.5), bc_val=0.33
):
    """
    Одномерная декомпозиция (по оси x) на виртуальной топологии «линейка»:
      - каждый процесс получает горизонтальную полосу (N_x_part_aux, N_y + 1);
      - обмен граничными строками (N_y + 1 элементов) с верхним и нижним соседями через Sendrecv;
      - сбор итоговой 2D сетки на rank_cart == 0 через Gatherv.
    """
    numprocs = comm.Get_size()
    comm_cart = comm.Create_cart(dims=[numprocs], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()
    up_nbr, down_nbr = comm_cart.Shift(0, 1)

    x, h_x = np.linspace(a, b, N_x + 1, retstep=True)
    y, h_y = np.linspace(c, d, N_y + 1, retstep=True)
    _, tau = np.linspace(t_0, T, M + 1, retstep=True)

    rcounts_x, displs_x, rcounts_x_aux, displs_x_aux = auxiliary_arrays_determination(N_x + 1, numprocs)
    nx_aux = int(rcounts_x_aux[rank_cart])
    dx_aux = int(displs_x_aux[rank_cart])
    own_xs, own_xe = own_bounds(rank_cart, numprocs, nx_aux)

    X_loc, Y_loc = np.meshgrid(x[dx_aux : dx_aux + nx_aux], y, indexing="ij")
    u_curr = u_init(X_loc, Y_loc, eps).astype(np.float64)
    u_curr[:, 0] = bc_val
    u_curr[:, -1] = bc_val
    if rank_cart == 0:
        u_curr[0, :] = bc_val
    if rank_cart == numprocs - 1:
        u_curr[-1, :] = bc_val
    u_next = u_curr.copy()

    cx = eps * tau / (h_x * h_x)
    cy = eps * tau / (h_y * h_y)
    ax = tau / (2.0 * h_x)
    ay = tau / (2.0 * h_y)

    tmp1 = np.empty((nx_aux - 2, N_y - 1), dtype=np.float64)
    tmp2 = np.empty((nx_aux - 2, N_y - 1), dtype=np.float64)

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
        u_next[:, 0] = bc_val
        u_next[:, -1] = bc_val
        if rank_cart == 0:
            u_next[0, :] = bc_val
        if rank_cart == numprocs - 1:
            u_next[-1, :] = bc_val

        # Обмен граничными строками (N_y + 1 элементов) с соседями через Sendrecv
        if numprocs > 1:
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

        u_curr, u_next = u_next, u_curr

    # Сбор полос решения на rank_cart == 0 через Gatherv
    u_result = np.empty((N_x + 1, N_y + 1), dtype=np.float64) if rank_cart == 0 else None
    send_own = np.ascontiguousarray(u_curr[own_xs:own_xe, :])
    recv_counts = rcounts_x * (N_y + 1) if rank_cart == 0 else None
    recv_displs = displs_x * (N_y + 1) if rank_cart == 0 else None

    comm_cart.Gatherv(
        send_own,
        [u_result, recv_counts, recv_displs, MPI.DOUBLE] if rank_cart == 0 else None,
        root=0,
    )

    comm_cart.Free()
    return u_result, rank_cart
