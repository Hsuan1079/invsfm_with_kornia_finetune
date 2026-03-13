#!/bin/bash
# Download and extract MegaDepth v1 dataset
# Images + depth maps, ~199 GB

set -e

DEST=/work/u313553047
URL="https://www.cs.cornell.edu/projects/megadepth/dataset/Megadepth_v1/MegaDepth_v1.tar.gz"
TARFILE="$DEST/MegaDepth_v1.tar.gz"

echo "=== Downloading MegaDepth v1 ==="
echo "Destination: $TARFILE"
echo "Size: ~199 GB"

# Download with resume support (-C -)
wget -c -O "$TARFILE" "$URL" 2>&1

echo "=== Download complete, extracting ==="
tar -xzf "$TARFILE" -C "$DEST" 2>&1

echo "=== Extraction complete ==="
echo "Dataset location: $DEST/MegaDepth_v1"

# Optional: remove tar after extraction
# rm "$TARFILE"
