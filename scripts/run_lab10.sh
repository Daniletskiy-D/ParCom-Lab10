#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PRTE_MCA_rmaps_default_mapping_policy=":OVERSUBSCRIBE"
export OMPI_MCA_rmaps_base_oversubscribe=1

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export PYTHONPATH="$ROOT_DIR"

rm -f results/*.csv results/*.npz
mkdir -p results images

echo "=== 1. Сохранение кадров эволюции и верификация 1D / 2D версий ==="
for P in 1 2 4 8 9 16; do
    mpiexec -n "$P" python -m src.benchmark_lab10 --config configs/lab10.json --mode verify
done

echo "=== 2. Замеры производительности (N_x=N_y=200, M=4000 и N_x=N_y=800, M=600) ==="
for P in 1 2 4 8 9 16; do
    echo "--- Запуск на p=$P ---"
    mpiexec -n "$P" python -m src.benchmark_lab10 --config configs/lab10.json --mode benchmark
done

echo "=== 3. Построение графиков и GIF-анимации ==="
python scripts/plot_lab10.py

echo "=== Готово! Таблицы в results/, графики и анимация в images/ ==="
