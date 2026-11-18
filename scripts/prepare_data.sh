#!/usr/bin/env bash
# Prepares the data of the experiments. Every natural scene is scaled once to each measured
# resolution and encoded as an MP4 video, which the whole-pipeline runs read; its PGM frames come
# from that video through `pipeline --dump-frames`, so both inputs hold the same picture. Small
# synthetic frames of odd sizes serve the correctness stage. Every data set gets a manifest.json.
# Run it from any directory after building; BUILD and DATA are relative to the repository root, e.g.
#   OWN_VIDEO=recording.mp4 scripts/prepare_data.sh
set -euo pipefail
# The own recording may be given relative to the current directory, so it is resolved first.
if [ -n "${OWN_VIDEO:-}" ]; then OWN_VIDEO=$(realpath "$OWN_VIDEO"); fi
cd "$(dirname "$0")/.."

BUILD=${BUILD:-build}                      # build directory with the pipeline program
DATA=${DATA:-data/experiments}             # output; data sets that already exist are kept
FRAMES=${FRAMES:-250}                      # frames taken from the start of every scene
OWN_VIDEO=${OWN_VIDEO:-}                   # own short 16:9 recording; without it that scene is skipped
XIPH=https://media.xiph.org/video/derf/y4m

# Two public scenes from the Xiph collection: many fine edges in motion, and a calmer picture.
xiph_scenes=(crowd_run old_town_cross)
# name, width, height and the filter that turns the 16:9 source into it; 480p is cropped to 4:3.
resolutions=("480p 640 480 crop=ih*4/3:ih,scale=640:480:flags=bicubic"
             "720p 1280 720 scale=1280:720:flags=bicubic"
             "1080p 1920 1080 scale=1920:1080:flags=bicubic"
             "2160p 3840 2160 scale=3840:2160:flags=bicubic")
synthetic_sizes=(7x5 33x17 97x61 641x359)

mkdir -p "$DATA/sources"

# Writes the manifest of a PGM data set; the checksum covers all frames in the order of their names.
write_manifest() {
    local dir=$1 source=$2 decoder=$3 width=$4 height=$5 fps=$6
    local frames sha
    frames=$(find "$dir" -name 'frame_*.pgm' | wc -l | xargs)
    sha=$(cat "$dir"/frame_*.pgm | { sha256sum 2>/dev/null || shasum -a 256; } | cut -d' ' -f1)
    cat > "$dir/manifest.json" <<EOF
{
  "source": "$source",
  "decoder": "$decoder",
  "format": "gray8",
  "width": $width,
  "height": $height,
  "stride": $width,
  "frames": $frames,
  "fps": "$fps",
  "sha256": "$sha"
}
EOF
}

# The Xiph files are 4:2:0 Y4M of 3840x2160 at 50 Hz, about 6 GB each, so only the bytes of the
# first FRAMES + 1 frames are downloaded; ffmpeg drops the cut last frame.
for scene in "${xiph_scenes[@]}"; do
    file="$DATA/sources/$scene.y4m"
    [ -f "$file" ] && continue
    bytes=$((1000 + (FRAMES + 1) * (6 + 3840 * 2160 * 3 / 2)))
    echo "downloading the first $FRAMES frames of $scene"
    curl -fsS -r "0-$bytes" -o "$file.part" "$XIPH/${scene}_2160p50.y4m"
    mv "$file.part" "$file"
done

sources=()
for scene in "${xiph_scenes[@]}"; do sources+=("$scene $DATA/sources/$scene.y4m"); done
if [ -n "$OWN_VIDEO" ]; then
    sources+=("own $OWN_VIDEO")
else
    echo "no OWN_VIDEO: the own scene is skipped"
fi

for entry in "${sources[@]}"; do
    read -r scene source <<< "$entry"
    fps=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of csv=p=0 "$source")
    for res in "${resolutions[@]}"; do
        read -r name width height filter <<< "$res"
        dir="$DATA/$scene/$name"
        [ -f "$dir/gray/manifest.json" ] && continue
        echo "preparing $scene $name"
        rm -rf "$dir" && mkdir -p "$dir"
        # A lightly compressed video, as a real recording would be, with the colors for the overlay.
        ffmpeg -v error -i "$source" -frames:v "$FRAMES" -vf "$filter" -c:v libx264 -preset medium \
            -crf 16 -pix_fmt yuv420p -an "$dir/video.mp4"
        "$BUILD/pipeline" --input "$dir/video.mp4" --dump-frames "$dir/gray" > /dev/null
        write_manifest "$dir/gray" "$scene ($(basename "$source")), $filter, libx264 crf 16" \
            "libavcodec $(pkg-config --modversion libavcodec) in pipeline --dump-frames, sws_scale to gray8" \
            "$width" "$height" "$fps"
    done
done

# Strong noise over a test picture, so that even the highest threshold of the correctness stage
# finds edges; the sizes divide neither into GPU tiles nor into equal blocks of rows. testsrc2
# rounds odd sizes down to even ones, so the picture is made one pixel larger and cropped after
# the conversion to gray.
for size in "${synthetic_sizes[@]}"; do
    dir="$DATA/synthetic/$size"
    [ -f "$dir/manifest.json" ] && continue
    rm -rf "$dir" && mkdir -p "$dir"
    w=${size%x*} h=${size#*x}
    ffmpeg -v error -f lavfi \
        -i "testsrc2=size=$((w + 1))x$((h + 1)):rate=10,format=gray,crop=$w:$h:0:0,noise=alls=90:allf=t+u" \
        -frames:v 10 -start_number 0 "$dir/frame_%06d.pgm"
    write_manifest "$dir" "ffmpeg testsrc2 with noise" "none, generated as gray8 by ffmpeg" \
        "${size%x*}" "${size#*x}" 10
done
echo "data ready in $DATA"
