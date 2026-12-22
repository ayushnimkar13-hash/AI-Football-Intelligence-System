import cv2
import numpy as np
import json

with open("pitch_calibration.json", "r") as f:
    calibration = json.load(f)

pixel_vertices = np.array(
    calibration["pixel_vertices"],
    dtype=np.float32
)

target_vertices = np.array(
    calibration["target_vertices"],
    dtype=np.float32
)

# Calculate homography matrix
homography, _ = cv2.findHomography(
    pixel_vertices,
    target_vertices,
    method=0
)

if homography is None:
    raise ValueError("Homography calculation failed")

print("\nHomography Matrix:")
print(homography)

# Transform reference points into metres
transformed_points = cv2.perspectiveTransform(
    pixel_vertices.reshape(-1, 1, 2),
    homography
).reshape(-1, 2)

# Calculate calibration errors
errors = np.linalg.norm(
    transformed_points - target_vertices,
    axis=1
)

print("\nCalibration Results:")

for i, error in enumerate(errors):
    print(f"Point {i + 1}: Error = {error:.3f} m")

print(f"\nMean Error: {np.mean(errors):.3f} m")
print(f"Maximum Error: {np.max(errors):.3f} m")