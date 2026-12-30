source "$(dirname "$0")/env.sh"
cd "$T/llm/build"
mkdir -p ../data
./run ../config.yaml > "$D/logs/llm_csv.log" 2>&1
cp -a ../data "$D/orig/"
cp -a "$T/att/ramulator2/log/attacc_bank" "$D/orig/"
