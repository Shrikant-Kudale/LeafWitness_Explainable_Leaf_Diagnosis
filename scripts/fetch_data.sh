#!/usr/bin/env sh
# Downloads the training data and ImageNet weights (about 7 GB).
set -eu
mkdir -p "${1:-../data}" && cd "${1:-../data}"
[ -d pv ] || git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset pv
[ -d pd ] || git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset pd
[ -f mnv3.pth ] || curl -L -o mnv3.pth https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-weights/mobilenetv3_large_100_ra-f55367f5.pth
sha256sum mnv3.pth
