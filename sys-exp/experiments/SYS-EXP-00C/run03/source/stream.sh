set -eu
g++ -O3 -std=c++17 -Wall -Wextra -Werror -fPIC -shared "$X3/stream.cpp" -o "$TMP/stream.so"
