set -euo pipefail
export PYTHONPATH="$PWD:$S/simulator:$C" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$V3/mpl"
mkdir -p "$H/source"
cp -r "$C/"* "$H/source/"
cp -r "$C/gpu_benchmark_scripts" "$H/"
cp "$C"/{gpu_adapter,communication_adapter}.py "$H/"
cp "$C/run.sh" "$H/reproduce.sh"
(cd "$H/source";find . -type f -print0|LC_ALL=C sort -z|xargs -0 sha256sum >"$H/source.sha256")
(cd "$C";sha256sum --quiet -c "$H/source.sha256")
python "$C/interface_checks.py"
python "$C/status.py"
python "$C/plots3.py"
python "$C/report3.py"
python "$C/finish.py"
(cd "$H";find . -type f ! -path ./artifact_checksums.sha256 -print0|LC_ALL=C sort -z|xargs -0 sha256sum >artifact_checksums.sha256;sha256sum --quiet -c artifact_checksums.sha256)
