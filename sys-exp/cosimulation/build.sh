source "$(dirname "$0")/env.sh"
p=$T/stock
if [ "$3" = hbm ];then p=$T/att/ramulator2; fi
g++ -std=c++20 -O1 -DSPDLOG_COMPILED_LIB -I"$p/src" -I"$p/ext/yaml-cpp/include" -I"$p/ext/spdlog/include" -I"$p/ext/argparse/include" "$X/driver.cpp" -L"$p" -Wl,-rpath,"$p" -lramulator -o "$T/$3"
