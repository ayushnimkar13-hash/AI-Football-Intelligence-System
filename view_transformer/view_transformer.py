import numpy as np
import cv2
import json
from pathlib import Path


class ViewTransformer:

    def __init__(self):

        calibration_path = (
            Path(__file__).resolve().parent.parent
            / "pitch_calibration.json"
        )

        with open(calibration_path, "r") as f:
            calibration = json.load(f)

        self.pitch_length = calibration["pitch_length"]
        self.pitch_width = calibration["pitch_width"]

        self.pixel_vertices = np.array(
            calibration["pixel_vertices"],
            dtype=np.float32
        )

        self.target_vertices = np.array(
            calibration["target_vertices"],
            dtype=np.float32
        )

        self.perspective_transformer, _ = cv2.findHomography(
            self.pixel_vertices,
            self.target_vertices,
            method=0
        )

        if self.perspective_transformer is None:
            raise ValueError("Pitch calibration failed")

        print("Pitch calibration loaded successfully")


    def transform_point(self, point):

        if point is None:
            return None

        point = np.array(point, dtype=np.float32)

        if not np.all(np.isfinite(point)):
            return None

        reshaped_point = point.reshape(-1, 1, 2)

        transformed_point = cv2.perspectiveTransform(
            reshaped_point,
            self.perspective_transformer
        ).reshape(-1, 2)

        x, y = transformed_point[0]

        if not np.all(np.isfinite([x, y])):
            return None

        # Reject positions outside the pitch
        if not (
            0 <= x <= self.pitch_length
            and 0 <= y <= self.pitch_width
        ):
            return None

        return transformed_point


    def add_transformed_position_to_tracks(self, tracks):

        for object, object_tracks in tracks.items():

            for frame_num, track in enumerate(object_tracks):

                for track_id, track_info in track.items():

                    position = track_info.get(
                        "position_adjusted"
                    )

                    position_transformed = self.transform_point(
                        position
                    )

                    if position_transformed is not None:

                        position_transformed = (
                            position_transformed
                            .squeeze()
                            .tolist()
                        )

                    track_info["position_transformed"] = (
                        position_transformed
                    )