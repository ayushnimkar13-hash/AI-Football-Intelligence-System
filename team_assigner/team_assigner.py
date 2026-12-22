from sklearn.cluster import KMeans
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
class TeamAssigner:
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}


    def get_clustering_model(self,image):
        image_2d = image.reshape(-1, 3)
        kmeans = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=42)
        kmeans.fit(image_2d)
        return kmeans


    def get_torso_crop(self, frame, bbox):

        height, width = frame.shape[:2]

        bbox = np.asarray(
            bbox, dtype=float
        ).reshape(-1)

        if bbox.size != 4:
            return None

        if not np.all(np.isfinite(bbox)):
            return None

        x1, y1, x2, y2 = bbox.astype(int)

        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))

        box_width = x2 - x1
        box_height = y2 - y1

        if box_width < 8 or box_height < 16:
            return None

        torso_x1 = x1 + int(box_width * 0.30)
        torso_x2 = x1 + int(box_width * 0.70)

        torso_y1 = y1 + int(box_height * 0.23)
        torso_y2 = y1 + int(box_height * 0.52)

        crop = frame[
            torso_y1:torso_y2,
            torso_x1:torso_x2
        ]

        if crop.size == 0:
            return None

        return crop



    def extract_jersey_pixels(self, crop):

        hsv = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2HSV
        )

        hue = hsv[:, :, 0].astype(float)
        saturation = hsv[:, :, 1].astype(float)
        brightness = hsv[:, :, 2].astype(float)

        # Bright, relatively neutral white jerseys
        white_mask = (
            (saturation <= 75)
            & (brightness >= 160)
        )

        # Bright green jerseys
        green_mask = (
            (hue >= 35)
            & (hue <= 90)
            & (saturation >= 60)
            & (brightness >= 155)
        )

        white_pixels = crop[white_mask]
        green_pixels = crop[green_mask]

        return white_pixels, green_pixels


    def analyze_jersey_crop(self, frame, bbox):

        crop = self.get_torso_crop(
            frame,
            bbox
        )

        if crop is None:
            return None

        white_pixels, green_pixels = (
            self.extract_jersey_pixels(crop)
        )

        total_pixels = crop.shape[0] * crop.shape[1]

        white_fraction = (
            len(white_pixels) / total_pixels
        )

        green_fraction = (
            len(green_pixels) / total_pixels
        )

        if white_fraction >= green_fraction:

            jersey_type = "white"
            selected_pixels = white_pixels
            dominant_fraction = white_fraction
            competing_fraction = green_fraction

        else:

            jersey_type = "green"
            selected_pixels = green_pixels
            dominant_fraction = green_fraction
            competing_fraction = white_fraction

        margin = (
            dominant_fraction - competing_fraction
        )

        if (
            len(selected_pixels) < 8
            or dominant_fraction < 0.25
            or margin < 0.10
        ):

            return {
                "jersey_type": "unknown",
                "color": None,
                "white_fraction": white_fraction,
                "green_fraction": green_fraction
            }

        color = np.median(
            selected_pixels,
            axis=0
        )

        return {
            "jersey_type": jersey_type,
            "color": color,
            "white_fraction": white_fraction,
            "green_fraction": green_fraction
        }


    def get_player_color(self, frame, bbox):

        result = self.analyze_jersey_crop(
            frame,
            bbox
        )

        if result is None:
            return None

        return result["color"]




    def calibrate_team_colors(
        self,
        video_frames,
        tracks,
        calibration_frames=20
    ):

        available_frames = min(
            len(video_frames),
            len(tracks["players"])
        )

        if available_frames == 0:
            raise ValueError(
                "No calibration frames available"
            )

        frame_indices = np.linspace(
            0,
            available_frames - 1,
            min(calibration_frames, available_frames),
            dtype=int
        )

        white_samples = []
        green_samples = []

        for frame_num in frame_indices:

            frame = video_frames[frame_num]

            players = tracks["players"][frame_num]

            for player_id, player in players.items():

                if player.get("is_goalkeeper", False):
                    continue

                bbox = player.get("bbox")

                if bbox is None:
                    continue

                result = self.analyze_jersey_crop(
                    frame,
                    bbox
                )

                if result is None:
                    continue

                color = result["color"]

                if color is None:
                    continue

                if result["jersey_type"] == "white":

                    if result["white_fraction"] >= 0.45:

                        white_samples.append(color)

                elif result["jersey_type"] == "green":

                    if result["green_fraction"] >= 0.45:

                        green_samples.append(color)

        if (
            len(white_samples) < 5
            or len(green_samples) < 5
        ):

            raise ValueError(
                "Insufficient white or green jersey "
                "reference samples. Inspect jersey crops."
            )

        white_reference = np.median(
            white_samples,
            axis=0
        )

        green_reference = np.median(
            green_samples,
            axis=0
        )

        # Consistent team labels
        # Team 1 = White
        # Team 2 = Green

        self.team_colors = {
            0: (160, 160, 160),
            1: white_reference,
            2: green_reference
        }

        self.player_team_dict = {}

        print("\nCALIBRATED TEAM COLORS\n")

        print(
            "Team 1 (White) BGR:",
            white_reference
        )

        print(
            "Team 2 (Green) BGR:",
            green_reference
        )

        print(
            "White reference samples:",
            len(white_samples)
        )

        print(
            "Green reference samples:",
            len(green_samples)
        )

        return self.team_colors



    def save_jersey_diagnostics(
        self,
        video_frames,
        tracks,
        classification_report
    ):

        output_dir = (
            Path(__file__).resolve().parent.parent
            / "analytics_output"
            / "tracking_quality"
            / "jersey_diagnostics"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        observations = {}

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            for player_id, player in players.items():

                observations.setdefault(
                    player_id, []
                ).append(
                    (frame_num, player["bbox"])
                )

        for _, row in classification_report.iterrows():

            player_id = int(
                row["player_id"]
            )

            team = int(
                row["final_team"]
            )

            confidence = float(
                row["confidence_pct"]
            )

            samples = observations.get(
                player_id, []
            )

            if not samples:
                continue

            indices = np.linspace(
                0,
                len(samples) - 1,
                min(8, len(samples)),
                dtype=int
            )

            canvas = np.full(
                (220, 800, 3),
                (39, 24, 16),
                dtype=np.uint8
            )

            title = (
                f"Player {player_id} | "
                f"Team {team} | "
                f"Vote confidence: {confidence:.1f}%"
            )

            cv2.putText(
                canvas,
                title,
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            for i, index in enumerate(indices):

                frame_num, bbox = samples[index]

                frame = video_frames[frame_num]

                crop = self.get_torso_crop(
                    frame,
                    bbox
                )

                if crop is None:
                    continue

                x = 10 + i * 98

                resized = cv2.resize(
                    crop,
                    (88, 100),
                    interpolation=cv2.INTER_NEAREST
                )

                canvas[
                    45:145,
                    x:x + 88
                ] = resized

                color = self.get_player_color(
                    frame,
                    bbox
                )

                if color is not None:

                    color = tuple(
                        int(c) for c in color
                    )

                    cv2.rectangle(
                        canvas,
                        (x, 155),
                        (x + 88, 180),
                        color,
                        -1
                    )

                cv2.putText(
                    canvas,
                    f"F{frame_num}",
                    (x, 205),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA
                )

            output_path = (
                output_dir /
                f"player_{player_id}_jersey.png"
            )

            if not cv2.imwrite(
                str(output_path),
                canvas
            ):
                raise IOError(
                    f"Could not save {output_path}"
                )

        print(
            "Jersey diagnostic images "
            "exported successfully."
        )





    def assign_team_color(self,frame,player_detections):

        player_colors = []
        for _,player_detection in player_detections.items():
            bbox = player_detection["bbox"]
            player_color = self.get_player_color(frame,bbox)
            player_colors.append(player_color)

        kmeans = KMeans(n_clusters=2, init='k-means++', n_init=1, random_state=42)
        kmeans.fit(player_colors)

        self.kmeans = kmeans

        self.team_colors[1] = kmeans.cluster_centers_[0]
        self.team_colors[2] = kmeans.cluster_centers_[1]


    def get_player_team(self,frame,player_bbox,player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        player_color = self.get_player_color(frame,player_bbox)

        team_id = self.kmeans.predict(player_color.reshape(1, -1))[0]
        team_id += 1

        

        self.player_team_dict[player_id] = team_id

        return team_id


    def convert_color_to_lab(self, color):

        color = np.asarray(
            color, dtype=float
        ).reshape(-1)

        if color.size != 3:
            return None

        if not np.all(np.isfinite(color)):
            return None

        color = np.clip(
            color, 0, 255
        ).astype(np.uint8)

        bgr = color.reshape(1, 1, 3)

        lab = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2LAB
        )

        return lab[0, 0].astype(float)


    def collect_player_color_samples(
        self,
        video_frames,
        tracks,
        max_samples=24
    ):

        player_observations = {}
        color_samples = {}

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            if frame_num >= len(video_frames):
                break

            for player_id, player in players.items():

                bbox = player.get("bbox")

                if bbox is None:
                    continue

                player_observations.setdefault(
                    player_id, []
                ).append((frame_num, bbox))

        for player_id, observations in (
            player_observations.items()
        ):

            sample_indices = np.linspace(
                0,
                len(observations) - 1,
                min(max_samples, len(observations)),
                dtype=int
            )

            color_samples[player_id] = []

            for index in sample_indices:

                frame_num, bbox = observations[index]

                frame = video_frames[frame_num]

                height, width = frame.shape[:2]

                bbox = np.asarray(
                    bbox, dtype=float
                ).reshape(-1)

                if bbox.size != 4:
                    continue

                if not np.all(np.isfinite(bbox)):
                    continue

                x1, y1, x2, y2 = bbox.astype(int)

                x1 = max(0, min(width, x1))
                x2 = max(0, min(width, x2))
                y1 = max(0, min(height, y1))
                y2 = max(0, min(height, y2))

                if x2 - x1 < 8 or y2 - y1 < 16:
                    continue

                try:

                    color = self.get_player_color(
                        frame,
                        [x1, y1, x2, y2]
                    )

                except (ValueError, cv2.error):

                    continue

                if color is None:

                    color_samples[player_id].append(None)

                    continue

                lab_color = (
                    self.convert_color_to_lab(color)
                )

                if lab_color is None:
                    continue

                color_samples[player_id].append(
                    lab_color
                )

        return color_samples



    def classify_color_sample(
        self,
        sample,
        reference_colors
    ):

        sample = np.asarray(
            sample, dtype=float
        ).reshape(-1)

        if sample.size != 3:
            return 0, 0.0

        if not np.all(np.isfinite(sample)):
            return 0, 0.0

        distance_1 = float(
            np.linalg.norm(
                sample - reference_colors[1]
            )
        )

        distance_2 = float(
            np.linalg.norm(
                sample - reference_colors[2]
            )
        )

        nearest_team = (
            1 if distance_1 < distance_2 else 2
        )

        nearest_distance = min(
            distance_1,
            distance_2
        )

        margin = abs(
            distance_1 - distance_2
        ) / max(
            distance_1 + distance_2,
            1e-6
        )

        if margin < 0.15:
            return 0, margin

        if nearest_distance > 60:
            return 0, margin

        return nearest_team, margin



    def classify_players_temporally(
        self,
        color_samples
    ):

        reference_colors = {
            team_id: self.convert_color_to_lab(
                self.team_colors[team_id]
            )
            for team_id in [1, 2]
        }

        if any(
            color is None
            for color in reference_colors.values()
        ):
            raise ValueError(
                "Invalid reference team colors"
            )

        reference_distance = float(
            np.linalg.norm(
                reference_colors[1]
                - reference_colors[2]
            )
        )

        print(
            f"Team reference color separation: "
            f"{reference_distance:.2f}"
        )

        assignments = {}
        records = []

        for player_id, samples in color_samples.items():

            votes = {
                0: 0,
                1: 0,
                2: 0
            }

            margins = {
                1: [],
                2: []
            }

            for sample in samples:
                if sample is None:

                    votes[0] += 1

                    continue                

                team, margin = (
                    self.classify_color_sample(
                        sample,
                        reference_colors
                    )
                )

                votes[team] += 1

                if team in [1, 2]:
                    margins[team].append(margin)

            total_samples = len(samples)

            winning_team = (
                1 if votes[1] >= votes[2] else 2
            )

            confidence = (
                votes[winning_team] / total_samples
                if total_samples > 0
                else 0.0
            )

            average_margin = (
                float(np.mean(margins[winning_team]))
                if margins[winning_team]
                else 0.0
            )

            final_team = winning_team

            # Insufficient or ambiguous observations
            if (
                total_samples < 3
                or confidence < 0.70
                or reference_distance < 15
            ):
                final_team = 0

            assignments[player_id] = {
                "team": final_team,
                "confidence": confidence,
                "average_color_margin": average_margin,
                "sample_count": total_samples
            }

            records.append({
                "player_id": player_id,
                "total_samples": total_samples,
                "team_1_votes": votes[1],
                "team_2_votes": votes[2],
                "unknown_votes": votes[0],
                "final_team": final_team,
                "confidence_pct": round(
                    confidence * 100, 2
                ),
                "average_color_margin": round(
                    average_margin, 4
                )
            })

        columns = [
            "player_id",
            "total_samples",
            "team_1_votes",
            "team_2_votes",
            "unknown_votes",
            "final_team",
            "confidence_pct",
            "average_color_margin"
        ]

        report = pd.DataFrame(
            records,
            columns=columns
        )

        return assignments, report


    def assign_teams_temporally(
        self,
        video_frames,
        tracks
    ):

        self.team_colors[0] = (160, 160, 160)

        color_samples = (
            self.collect_player_color_samples(
                video_frames,
                tracks
            )
        )

        assignments, report = (
            self.classify_players_temporally(
                color_samples
            )
        )

        self.player_team_dict = {}

        for players in tracks["players"]:

            for player_id, player in players.items():

                result = assignments.get(
                    player_id,
                    {
                        "team": 0,
                        "confidence": 0.0,
                        "average_color_margin": 0.0,
                        "sample_count": 0
                    }
                )

                team = result["team"]

                player["team"] = team

                player["team_color"] = (
                    self.team_colors[team]
                )

                player["team_confidence"] = (
                    result["confidence"]
                )

                player["team_sample_count"] = (
                    result["sample_count"]
                )

                self.player_team_dict[player_id] = team

        output_dir = (
            Path(__file__).resolve().parent.parent
            / "analytics_output"
            / "tracking_quality"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report.to_csv(
            output_dir /
            "team_classification_confidence.csv",
            index=False
        )

        print("\nTEAM CLASSIFICATION SUMMARY\n")

        print("Total tracking IDs:", len(report))

        for team_id in [1, 2, 0]:

            count = int(
                (report["final_team"] == team_id).sum()
            )

            label = (
                f"Team {team_id}"
                if team_id != 0
                else "Unknown team"
            )

            print(f"{label}: {count} tracking IDs")

        print("\nTEAM CLASSIFICATION CONFIDENCE\n")

        print(report.to_string(index=False))

        return report



