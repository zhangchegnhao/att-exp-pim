set -euo pipefail
X=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$X/../../moe-pim-research"
export X D=$(realpath -m "${1:?batch dir}") T=${2:?scratch}
export A="$PWD/third_party/attacc_simulator" L="$PWD/third_party/LLMSimulator" V="$HOME/gpu_hbm_cxl/third_party/ramulator2" W="$HOME/sim/src/ramulator2"
export R="$A/ramulator2" U="$X/../experiments/SYS-EXP-00/audit-01"
export PATH="$PWD/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C.UTF-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR="$T/mpl" MPLBACKEND=Agg SYS00_OUT="$D/legacy" PYTHONPATH="$PWD:$X/../simulator:$X"
