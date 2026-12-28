#!/bin/bash
set -euo pipefail

IMAGE_NAME="data/nebula_01"

./rl_deconv data/${IMAGE_NAME}.pgm data/${IMAGE_NAME}.txt --benchmark
