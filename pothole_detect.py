"""
Pothole Detection for MANY images using a ready-made YOLOv8 model.

Folder layout:
    pothole_project/
        pothole_detect_multi.py
        yolov8s41ep.pt
        images/            <- put all your photos here (test1.jpg, test2.jpg ...)
        results/           <- created automatically (result_1.jpg, result_2.jpg ...)

Run:  python pothole_detect_multi.py
"""

from pathlib import Path
import cv2
from ultralytics import YOLO
from geopy.geocoders import Nominatim

# ---------------------------------------------------------
# 1. SETTINGS
# ---------------------------------------------------------
MODEL_PATH = "yolov8s41ep.pt"
IMAGES_FOLDER = "images"
RESULTS_FOLDER = "results"
CONF = 0.25                      # minimum confidence (25%)

# Location of the photos (the app's GPS will give this later)
LATITUDE = 18.649277
LONGITUDE = 73.753949

# ---------------------------------------------------------
# 2. LOAD THE MODEL ONLY ONCE (no training, even for 100 images)
# ---------------------------------------------------------
model = YOLO(MODEL_PATH)
geolocator = Nominatim(user_agent="pothole-reporter")


# ---------------------------------------------------------
# 3. DETECT POTHOLES IN ONE IMAGE
# ---------------------------------------------------------
def detect_potholes(image_path):
    """Returns (number_of_potholes, confidence_list, annotated_image)."""
    results = model.predict(source=image_path, conf=CONF, verbose=False)
    result = results[0]
    count = len(result.boxes)
    confidences = [round(float(c), 2) for c in result.boxes.conf]
    annotated_image = result.plot()
    return count, confidences, annotated_image


# ---------------------------------------------------------
# 4. COORDINATES -> ADDRESS
# ---------------------------------------------------------
def get_address(lat, lon):
    try:
        location = geolocator.reverse((lat, lon), language="en", timeout=10)
        if location is None:
            return "Address not found", {}
        return location.address, location.raw.get("address", {})
    except Exception as error:
        return f"Location lookup failed: {error}", {}


# ---------------------------------------------------------
# 5. MAIN PROGRAM: LOOP OVER ALL IMAGES
# ---------------------------------------------------------
if __name__ == "__main__":
    images_dir = Path(IMAGES_FOLDER)
    results_dir = Path(RESULTS_FOLDER)
    images_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # collect all image files (jpg, jpeg, png) in alphabetical order
    image_files = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

    if not image_files:
        print(f"No images found. Put your photos inside the '{IMAGES_FOLDER}' folder.")
        raise SystemExit

    # same location for all photos in this simple version, so look it up once
    address, details = get_address(LATITUDE, LONGITUDE)
    print(f"Location: {address}\n")

    summary = []
    for number, image_path in enumerate(image_files, start=1):
        count, confidences, annotated = detect_potholes(str(image_path))

        save_path = results_dir / f"result_{number}.jpg"
        cv2.imwrite(str(save_path), annotated)

        print(f"[{number}] {image_path.name}  ->  {save_path.name}")
        if count > 0:
            print(f"    Potholes detected: {count}   Confidences: {confidences}")
        else:
            print("    No pothole detected.")

        summary.append((number, image_path.name, count))

    # final summary table
    print("\n------ SUMMARY ------")
    print(f"{'No.':<5}{'Image':<25}{'Potholes':<10}")
    for number, name, count in summary:
        print(f"{number:<5}{name:<25}{count:<10}")
    print(f"\nAll results saved in the '{RESULTS_FOLDER}' folder.")