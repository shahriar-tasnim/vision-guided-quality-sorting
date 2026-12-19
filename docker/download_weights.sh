#!/bin/bash
# Downloads the model weights into /weights (mounted from ./weights on the host).
# Safe to run again: anything already present is skipped.
#
#   FoundationPose refiner + scorer   Google Drive folders published by NVlabs (~250 MB)
#   SAM2.1-B                          Ultralytics release on GitHub (~160 MB)
#   DINOv2 ViT-S/14 (optional)        Hugging Face, only for learned inspection (--with-dinov2)
set -euo pipefail

W=${WEIGHTS_DIR:-/weights}
mkdir -p "$W/foundationpose"

fetch_drive_folder() {  # <name> <google drive folder id>
    local dst="$W/foundationpose/$1"
    if [ -n "$(ls -A "$dst" 2>/dev/null)" ]; then
        echo "✓ FoundationPose $1 already present"
        return
    fi
    echo "↓ FoundationPose $1"
    if ! gdown --folder "https://drive.google.com/drive/folders/$2" -O "$dst"; then
        echo
        echo "Google Drive refused the download (it rate-limits popular files)."
        echo "Download the folder by hand from https://drive.google.com/drive/folders/$2"
        echo "and put its files in ./weights/foundationpose/$1/ on the host, then run this again."
        exit 1
    fi
}

# Same folders as FoundationPoseROS2/build_all_conda.sh (official FoundationPose release).
fetch_drive_folder 2023-10-28-18-33-37 1BEQLZH69UO5EOfah-K9bfI3JyP9Hf7wC   # refiner
fetch_drive_folder 2024-01-11-20-02-45 12Te_3TELLes5cim1d7F7EBTwUSe7iRBj   # scorer

if [ -s "$W/sam2.1_b.pt" ]; then
    echo "✓ SAM2.1-B already present"
else
    echo "↓ SAM2.1-B"
    curl -fL --retry 3 -o "$W/sam2.1_b.pt.part" \
        https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_b.pt
    mv "$W/sam2.1_b.pt.part" "$W/sam2.1_b.pt"
fi

if [[ " $* " == *" --with-dinov2 "* ]]; then
    echo "↓ DINOv2 ViT-S/14 (learned inspection)"
    python3 -c "import timm; timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True)"
fi

echo
echo "Weights are in ./weights (host). Next: docker compose --profile perception run --rm perception check"
