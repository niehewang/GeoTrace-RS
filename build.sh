set -eu
g++ -O3 -std=c++17 -fPIC -shared src/boxmax.cpp -o src/boxmax_native.so
g++ -O3 -std=c++17 -fPIC -shared src/softbox.cpp -o src/softbox_native.so
g++ -O3 -std=c++17 -fPIC -shared src/external_fast.cpp -o src/libexternal_fast.so
g++ -O3 -std=c++17 -fPIC -shared tools/fuzzy_map.cpp -o tools/libfuzzy_map.so
