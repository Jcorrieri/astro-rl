#!/bin/bash
set -euo pipefail

IMAGE_NAME="$1"
ITERS=$2

./rl_deconv data/${IMAGE_NAME}.pgm data/${IMAGE_NAME}.txt --iters ${ITERS}
