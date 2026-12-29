#!/bin/bash
set -euo pipefail

IMAGE_PATH="data/nebula_01"

python scripts/gen_data.py ${IMAGE_PATH}.jpg --solve
./rl_deconv ${IMAGE_PATH}_obs.pgm ${IMAGE_PATH}_psf.npy --benchmark --unit ${IMAGE_PATH}_ref.npy
