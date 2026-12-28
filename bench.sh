#!/bin/bash
set -euo pipefail

IMAGE_PATH="data/nebula_01"

python gen_data.py ${IMAGE_PATH}.jpg --kernel-size 15 --sigma 1
./rl_deconv ${IMAGE_PATH}_obs.pgm ${IMAGE_PATH}_psf.npy --benchmark
