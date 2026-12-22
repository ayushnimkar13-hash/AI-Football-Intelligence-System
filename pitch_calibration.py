import cv2
import json

video_path = r"D:\Football Analysis Project\Input_videos\vid_1.mp4"

cap = cv2.VideoCapture(video_path)
success, frame = cap.read()
cap.release()

if not success:
    raise ValueError("Could not read video")

points = []

point_names = [
    "Halfway line - near touchline",
    "Halfway line - far touchline",
    "Centre circle - far intersection",
    "Centre circle - near intersection",
    "Penalty area - far front corner",
    "Penalty arc - far intersection"
]

required_points = len(point_names)
print("Required points:", required_points)

required_points = len(point_names)

window_name = "Pitch Calibration"


def select_point(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < required_points:

            points.append([x, y])

            print(
                f"Point {len(points)}: "
                f"{point_names[len(points)-1]} "
                f"({x}, {y})"
            )

            if len(points) < required_points:
                print(f"Next: {point_names[len(points)]}")
            else:
                print("All points selected. Press S to save.")


cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 1280, 720)
cv2.setMouseCallback(window_name, select_point)

while True:
    display = frame.copy()

    for i, point in enumerate(points):
        cv2.circle(
            display, tuple(point), 7,
            (0, 255, 255), -1
        )

        cv2.putText(
            display, str(i + 1),
            (point[0] + 10, point[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 255, 255), 2
        )

    

    

    cv2.imshow(window_name, display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        points.clear()

    elif key == ord('s') and len(points) == required_points:

        calibration = {
            "pixel_vertices": points
        }

        with open("pitch_calibration.json", "w") as f:
            json.dump(calibration, f, indent=4)

        print("Calibration saved successfully!")
        break

    elif key == 27:
        break

cv2.destroyAllWindows()