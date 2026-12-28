#!/usr/bin/env bash
# Build glimmer_worker on Linux with the CUDA 13 toolkit: src/glimmer/build_glimmer.sh
#   NVCC_CCBIN=<g++>   host compiler, when nvcc does not support the default one
#   EMBER_ARCHS="..."  default: 89 120a (RTX 40 and 50 series)
# From the Linux port by Doomertapes (vrgamesandarchive/ember-engine).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command -v nvcc >/dev/null || PATH=/usr/local/cuda/bin:$PATH
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA 13 toolkit" >&2; exit 1; }
gen=()
for a in ${EMBER_ARCHS:-89 120a}; do gen+=(-gencode "arch=compute_$a,code=sm_$a"); done
mkdir -p "$here/build"
nvcc -std=c++20 -O3 --use_fast_math --threads 4 ${NVCC_CCBIN:+-ccbin "$NVCC_CCBIN"} "${gen[@]}" \
  "$here/glimmer_worker.cu" -o "$here/build/glimmer_worker"
echo "Built $here/build/glimmer_worker"
