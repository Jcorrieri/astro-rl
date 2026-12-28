#!/bin/bash
set -euo pipefail

IMAGE_NAME="data/nebula_01"

./rl_deconv data/${IMAGE_NAME}_obs.pgm data/${IMAGE_NAME}_psf.npy --benchmark
