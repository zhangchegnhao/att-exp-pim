source "$(dirname "$0")/env.sh"
mkdir -p "$D/legacy/logs"
bash ../sys-exp/test_backends.sh initial
python ../sys-exp/simulator/regression.py
python ../sys-exp/tests/diagnostics.py
bash ../sys-exp/test_backends.sh final
