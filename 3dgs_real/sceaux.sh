#!/bin/bash
set -euo pipefail
# Run in the official gaussian-splatting root with its Python environment active.
export QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=12
d=data/sceaux
m=output/sceaux
[[ -f train.py && -f data/SceauxCastle.zip ]] || {
    echo "Expected train.py and data/SceauxCastle.zip in the current directory" >&2
    exit 1
}
[[ ! -e "$d" && ! -e "$m" ]] || {
    echo "Choose unused scene and output directories before rerunning" >&2
    exit 1
}
mkdir -p "$d"/{raw,sfm}
python -m zipfile -e data/SceauxCastle.zip "$d"
cp "$d"/ImageDataset*/images/*.JPG "$d/raw/"
colmap feature_extractor --database_path "$d/db" --image_path "$d/raw" --ImageReader.single_camera 1 --ImageReader.camera_model SIMPLE_RADIAL --SiftExtraction.use_gpu 0 --SiftExtraction.num_threads 12 --SiftExtraction.max_image_size 1800
colmap exhaustive_matcher --database_path "$d/db" --SiftMatching.use_gpu 0 --SiftMatching.num_threads 12
colmap mapper --database_path "$d/db" --image_path "$d/raw" --output_path "$d/sfm" --Mapper.num_threads 12
colmap model_analyzer --path "$d/sfm/0"
colmap image_undistorter --image_path "$d/raw" --input_path "$d/sfm/0" --output_path "$d" --output_type COLMAP --max_image_size 960
mkdir "$d/sparse/0"
mv "$d"/sparse/*.bin "$d/sparse/0/"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
python -u train.py -s "$d" -m "$m" --eval --disable_viewer --iterations 7000
python render.py -m "$m" --skip_train
python metrics.py -m "$m"
cat "$m/results.json"
