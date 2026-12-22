import cv2
import sys
sys.path.append('../')

from utils import measure_distance, get_foot_position


class SpeedAndDistance_Estimator:
    def __init__(self, frame_rate=24):
        self.frame_rate = frame_rate
        self.frame_window = max(1, round(frame_rate * 0.25))
        self.max_speed = 40
        self.smoothing_factor = 0.4

    def add_speed_and_distance_to_tracks(self, tracks):
        total_distance = {}
        previous_speed = {}

        for object, object_tracks in tracks.items():

            if object == "ball" or object == "referees":
                continue

            total_distance[object] = {}
            previous_speed[object] = {}

            number_of_frames = len(object_tracks)

            for frame_num in range(
                0, number_of_frames - 1, self.frame_window
            ):
                last_frame = min(
                    frame_num + self.frame_window,
                    number_of_frames - 1
                )

                for track_id, track_info in object_tracks[frame_num].items():

                    if track_id not in object_tracks[last_frame]:
                        previous_speed[object].pop(track_id, None)
                        continue

                    start_position = track_info.get(
                        'position_transformed'
                    )

                    end_position = object_tracks[last_frame][track_id].get(
                        'position_transformed'
                    )

                    if start_position is None or end_position is None:
                        previous_speed[object].pop(track_id, None)
                        continue

                    distance_covered = measure_distance(
                        start_position, end_position
                    )

                    time_elapsed = (
                        last_frame - frame_num
                    ) / self.frame_rate

                    if time_elapsed <= 0:
                        continue

                    raw_speed = (
                        distance_covered / time_elapsed
                    ) * 3.6

                    # Reject unrealistic measurements
                    if not 0 <= raw_speed <= self.max_speed:
                        previous_speed[object].pop(track_id, None)
                        continue

                    # Smooth speed measurements
                    old_speed = previous_speed[object].get(
                        track_id, raw_speed
                    )

                    speed_km_per_hour = (
                        self.smoothing_factor * raw_speed
                        + (1 - self.smoothing_factor) * old_speed
                    )

                    previous_speed[object][track_id] = speed_km_per_hour

                    if track_id not in total_distance[object]:
                        total_distance[object][track_id] = 0

                    total_distance[object][track_id] += distance_covered

                    for frame_num_batch in range(frame_num, last_frame):

                        if track_id not in object_tracks[frame_num_batch]:
                            continue

                        object_tracks[frame_num_batch][track_id]['speed'] = speed_km_per_hour

                        object_tracks[frame_num_batch][track_id]['distance'] = total_distance[object][track_id]

    def draw_speed_and_distance(self, frames, tracks):
        output_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            for object, object_tracks in tracks.items():
                if object == "ball" or object == "referees":
                    continue

                for _, track_info in object_tracks[frame_num].items():
                    if "speed" in track_info:
                        speed = track_info.get('speed', None)
                        distance = track_info.get('distance', None)

                        if speed is None or distance is None:
                            continue

                        bbox = track_info['bbox']
                        position = get_foot_position(bbox)
                        position = list(position)
                        position[1] += 40

                        position = tuple(map(int, position))

                        cv2.putText(
                            frame,
                            f"{speed:.2f} km/h",
                            position,
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"{distance:.2f} m",
                            (position[0], position[1] + 20),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 0, 0),
                            2
                        )

            output_frames.append(frame)

        return output_frames