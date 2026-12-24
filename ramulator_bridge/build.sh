#!/bin/bash
set -eux
R="$PWD/third_party/attacc_simulator/ramulator2"
g++ -std=c++20 -O3 -g0 -DSPDLOG_COMPILED_LIB -I"$R/src" -I"$R/ext/yaml-cpp/include" -I"$R/ext/spdlog/include" -I"$R/ext/argparse/include" -fPIC -shared ramulator_bridge/bridge.cpp -o ramulator_bridge/libexpert.so -L"$R" -Wl,-rpath,"$R" -lramulator
