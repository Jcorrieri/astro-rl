#!/bin/bash
set -euo pipefail

IMAGE_PATH="data/nebula_01"

./rl_deconv ${IMAGE_PATH}_obs.pgm ${IMAGE_PATH}_psf.npy --benchmark
