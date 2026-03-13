#!/bin/bash
# download_nyu_raw.sh
# Downloads only the NYU Depth V2 Raw dataset categories needed for invsfm training.
# Categories are determined by the scene types present in data/nyu_sfm/.
#
# Usage:
#   bash download_nyu_raw.sh [output_dir]
#   Default output_dir: /work/u313553047/NYU_Raw

BASE_URL="http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2"
OUT_DIR="${1:-/work/u313553047/NYU_Raw}"
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

URLS=(
    # basement
    "$BASE_URL/basements.zip"

    # bathroom (4 parts)
    "$BASE_URL/bathrooms_part1.zip"
    "$BASE_URL/bathrooms_part2.zip"
    "$BASE_URL/bathrooms_part3.zip"
    "$BASE_URL/bathrooms_part4.zip"

    # bedroom (7 parts)
    "$BASE_URL/bedrooms_part1.zip"
    "$BASE_URL/bedrooms_part2.zip"
    "$BASE_URL/bedrooms_part3.zip"
    "$BASE_URL/bedrooms_part4.zip"
    "$BASE_URL/bedrooms_part5.zip"
    "$BASE_URL/bedrooms_part6.zip"
    "$BASE_URL/bedrooms_part7.zip"

    # bookstore (3 parts)
    "$BASE_URL/bookstore_part1.zip"
    "$BASE_URL/bookstore_part2.zip"
    "$BASE_URL/bookstore_part3.zip"

    # cafe
    "$BASE_URL/cafe.zip"

    # dining_room (2 parts)
    "$BASE_URL/dining_rooms_part1.zip"
    "$BASE_URL/dining_rooms_part2.zip"

    # furniture_store
    "$BASE_URL/furniture_stores.zip"

    # home_office
    "$BASE_URL/home_offices.zip"

    # kitchen (3 parts)
    "$BASE_URL/kitchens_part1.zip"
    "$BASE_URL/kitchens_part2.zip"
    "$BASE_URL/kitchens_part3.zip"

    # library
    "$BASE_URL/libraries.zip"

    # living_room (4 parts)
    "$BASE_URL/living_rooms_part1.zip"
    "$BASE_URL/living_rooms_part2.zip"
    "$BASE_URL/living_rooms_part3.zip"
    "$BASE_URL/living_rooms_part4.zip"

    # office (2 parts)
    "$BASE_URL/offices_part1.zip"
    "$BASE_URL/offices_part2.zip"

    # office_kitchen
    "$BASE_URL/office_kitchens.zip"

    # playroom
    "$BASE_URL/playrooms.zip"

    # reception_room
    "$BASE_URL/reception_rooms.zip"

    # study
    "$BASE_URL/studies.zip"

    # study_room
    "$BASE_URL/study_rooms.zip"

    # misc (contains: classroom, computer_lab, conference_room, dentist_office,
    #        dinette, excercise_room, foyer, home_storage, indoor_balcony,
    #        laundry_room, nyu_office, patio, printer_room, student_lounge)
    "$BASE_URL/misc_part1.zip"
    "$BASE_URL/misc_part2.zip"
)

TOTAL=${#URLS[@]}
echo "Downloading $TOTAL zip files to $OUT_DIR"
echo ""

for i in "${!URLS[@]}"; do
    URL="${URLS[$i]}"
    FNAME=$(basename "$URL")
    echo "[$(($i+1))/$TOTAL] $FNAME"

    if [ -f "$FNAME" ]; then
        echo "  Already exists, skipping."
        continue
    fi

    wget -c --progress=bar:force "$URL" -O "$FNAME"
    if [ $? -ne 0 ]; then
        echo "  [ERROR] Failed to download $FNAME"
    fi
done

echo ""
echo "All downloads complete. Unzipping..."
for ZIP in *.zip; do
    echo "Unzipping $ZIP ..."
    unzip -q "$ZIP" && rm "$ZIP"
done

echo "Done. NYU Raw data at: $OUT_DIR"
