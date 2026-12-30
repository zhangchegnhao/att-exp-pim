source "$(dirname "$0")/env.sh"
mkdir "$T/stock" "$D/orig"
git -C "$R" archive b7c70275f04126c647edb989270cc429776955d1|tar -x -C "$T/stock"
cp -a "$R/ext" "$T/stock/"
diff -ruN "$T/stock/src" "$R/src" >"$D/orig/ramulator.patch" || test $? = 1
( cmake -S "$T/stock" -B "$T/stock/build" -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCMAKE_CXX_FLAGS_RELEASE="-O1 -DNDEBUG"
cmake --build "$T/stock/build" -j4 ) > "$D/logs/build_stock.log" 2>&1 &
bp=$!
cp -a "$A" "$T/att"
cp -a "$L" "$T/llm"
cd "$T/att"
rm -f ramulator.out output.csv
python ramulator2/trace_gen/gen_trace_attacc_bank.py --dhead 128 --nhead 1 --seqlen 128 --dbyte 2 --output ramulator2/trace_gen/attacc_bank.trace > "$D/logs/trace.log" 2>&1
cp ramulator2/{trace_gen/attacc_bank.trace,attacc_bank.yaml} "$D/orig/"
(cd ramulator2 && ./ramulator2 -f attacc_bank.yaml) > "$D/logs/bank.log" 2>&1
python main.py --system dgx-attacc --gpu A100a --ngpu 8 --model GPT-175B --lin 128 --lout 2 --batch 1 --pim bank > "$D/logs/system.log" 2>&1
cp output.csv ramulator.out "$D/orig/"
cd "$T/llm/build"
cp ../config.yaml "$D/orig/"
cp "$X/../../moe-pim-research/logs/build_llmsimulator.log" "$D/logs/historical_build_llmsimulator.log"
./run ../config.yaml > "$D/logs/llm.log" 2>&1
if test -d ../data; then cp -a ../data "$D/orig/"; fi
wait $bp
