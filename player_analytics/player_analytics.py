import cv2
import numpy as np
import pandas as pd

from pathlib import Path
from tactical_minimap import TacticalMinimap


class PlayerAnalytics:

    def __init__(self, fps):
                # Minimum data quality requirements
        self.min_observed_time = 5.0

        self.min_position_coverage = 80.0

        self.min_speed_coverage = 80.0

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        self.fps = float(fps)

        self.minimap = TacticalMinimap()

        self.player_history = {}

        # Configurable speed thresholds
        self.high_speed_threshold = 19.8
        self.sprint_threshold = 25.2

        # Minimum sprint duration in seconds
        self.min_sprint_duration = 1.0

        # Analytics output directory
        self.output_dir = (
            Path(__file__).resolve().parent.parent
            / "analytics_output"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def extract_player_history(self, tracks):

        self.player_history = {}

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            for player_id, player in players.items():

                position = player.get(
                    "position_transformed"
                )

                if position is not None:

                    if not np.all(np.isfinite(position)):
                        position = None

                # Initialise player history
                if player_id not in self.player_history:

                    self.player_history[player_id] = []

                # Store player information
                record = {
                    "frame": frame_num,

                    "timestamp": frame_num / self.fps,

                    "position": position,

                    "team": player.get("team", 0),

                    "speed": player.get("speed"),

                    "distance": player.get("distance"),

                    "has_ball": player.get(
                        "has_ball", False
                    )
                }

                self.player_history[player_id].append(
                    record
                )

        return self.player_history

    def generate_player_heatmap(self, player_id):

        history = self.player_history.get(
            player_id, []
        )

        pitch = self.minimap.draw_pitch()

        height, width = pitch.shape[:2]

        # Empty density matrix
        heatmap = np.zeros(
            (height, width),
            dtype=np.float32
        )

        valid_frames = 0

        for record in history:

            position = record["position"]

            map_position = (
                self.minimap.world_to_map(position)
            )

            if map_position is None:
                continue

            x, y = map_position

            # Accumulate observed time in seconds
            heatmap[y, x] += 1.0 / self.fps

            valid_frames += 1

        if valid_frames == 0:
            return None

        # Smooth the density distribution
        heatmap = cv2.GaussianBlur(
            heatmap,
            (0, 0),
            sigmaX=8,
            sigmaY=8
        )

        # Normalise density between 0 and 1
        max_density = heatmap.max()

        if max_density > 0:
            heatmap = heatmap / max_density

        # Convert to 8-bit image
        heatmap_uint8 = (
            heatmap * 255
        ).astype(np.uint8)

        # Apply heatmap colours
        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        # Density-dependent transparency
        alpha = np.expand_dims(
            heatmap * 0.85,
            axis=-1
        )

        # Blend heatmap with football pitch
        result = (
            pitch * (1 - alpha)
            + colored_heatmap * alpha
        ).astype(np.uint8)

        return result

    def save_player_heatmaps(self):

        heatmap_dir = (
            self.output_dir / "player_heatmaps"
        )

        heatmap_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        saved_count = 0

        for player_id in self.player_history:

            heatmap = self.generate_player_heatmap(
                player_id
            )

            if heatmap is None:
                continue

            output_path = (
                heatmap_dir
                / f"player_{player_id}_heatmap.png"
            )

            success = cv2.imwrite(
                str(output_path),
                heatmap
            )

            if success:
                saved_count += 1
            else:
                print(f"Failed to save: {output_path}")

        print(
            f"Saved {saved_count} player heatmaps"
        )

    def generate_team_density(self, team_id):

        height = self.minimap.map_height
        width = self.minimap.map_width

        density = np.zeros(
            (height, width),
            dtype=np.float32
        )

        valid_samples = 0

        for player_id, history in self.player_history.items():

            for record in history:

                # Only include the requested team
                if record["team"] != team_id:
                    continue

                map_position = self.minimap.world_to_map(
                    record["position"]
                )

                if map_position is None:
                    continue

                x, y = map_position

                density[y, x] += 1.0 / self.fps

                valid_samples += 1

        # Smooth the density distribution
        density = cv2.GaussianBlur(
            density,
            (0, 0),
            sigmaX=8,
            sigmaY=8
        )

        return density, valid_samples

    def render_team_heatmap(self, density, max_density):

        pitch = self.minimap.draw_pitch()

        if max_density <= 0:
            return pitch

        # Shared normalisation
        normalized = np.clip(
            density / max_density,
            0,
            1
        )

        heatmap_uint8 = (
            normalized * 255
        ).astype(np.uint8)

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        alpha = np.expand_dims(
            normalized * 0.85,
            axis=-1
        )

        result = (
            pitch * (1 - alpha)
            + colored_heatmap * alpha
        ).astype(np.uint8)

        return result

    def save_team_heatmaps(self):

        heatmap_dir = (
            self.output_dir / "team_heatmaps"
        )

        heatmap_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        team_1_density, team_1_samples = (
            self.generate_team_density(1)
        )

        team_2_density, team_2_samples = (
            self.generate_team_density(2)
        )

        # Common maximum for both teams
        max_density = max(
            team_1_density.max(),
            team_2_density.max()
        )

        team_data = [
            (1, team_1_density, team_1_samples),
            (2, team_2_density, team_2_samples)
        ]

        for team_id, density, samples in team_data:

            if samples == 0:

                print(f"No valid data for Team {team_id}")

                continue

            heatmap = self.render_team_heatmap(
                density,
                max_density
            )

            output_path = (
                heatmap_dir
                / f"team_{team_id}_heatmap.png"
            )

            success = cv2.imwrite(
                str(output_path),
                heatmap
            )

            if success:

                print(f"Team {team_id} heatmap saved")

                print(
                    f"Valid position samples: {samples}"
                )

                print(
                    f"Observed player-seconds: "
                    f"{samples / self.fps:.2f}"
                )

            else:

                print(f"Failed to save: {output_path}")

    def detect_sprints(self, history):

        sprints = []

        current_sprint = []

        previous_frame = None

        def finish_sprint():

            duration = len(current_sprint) / self.fps

            if duration >= self.min_sprint_duration:

                sprints.append({
                    "start_time": current_sprint[0]["timestamp"],

                    "end_time": (
                        current_sprint[-1]["timestamp"]
                        + 1.0 / self.fps
                    ),

                    "duration": duration,

                    "max_speed": max(
                        record["speed"]
                        for record in current_sprint
                    )
                })

            current_sprint.clear()

        for record in history:

            speed = record["speed"]

            frame = record["frame"]

            # Break sprint across missing frames
            if previous_frame is not None:

                if frame != previous_frame + 1:

                    finish_sprint()

            previous_frame = frame

            # Reject unavailable or invalid speeds
            if (
                speed is None
                or not np.isfinite(speed)
                or not 0 <= speed <= 40
            ):

                finish_sprint()

                continue

            if speed >= self.sprint_threshold:

                current_sprint.append(record)

            else:

                finish_sprint()

        # Handle sprint continuing until video ends
        finish_sprint()

        return sprints

    def calculate_player_statistics(self, player_id):

        history = self.player_history.get(
            player_id, []
        )

        if not history:
            return None

        valid_speeds = []

        valid_distances = []

        high_speed_distance = 0.0

        valid_position_frames = 0

        for record in history:

            speed = record["speed"]

            distance = record["distance"]

            position = record["position"]

            if self.minimap.world_to_map(position) is not None:

                valid_position_frames += 1

            if (
                distance is not None
                and np.isfinite(distance)
                and distance >= 0
            ):

                valid_distances.append(distance)

            if (
                speed is None
                or not np.isfinite(speed)
                or not 0 <= speed <= 40
            ):

                continue

            valid_speeds.append(speed)

            # Estimate high-speed running distance
            if speed >= self.high_speed_threshold:

                high_speed_distance += (
                    speed / 3.6
                ) / self.fps

        sprints = self.detect_sprints(history)

        total_sprint_duration = sum(
            sprint["duration"]
            for sprint in sprints
        )

        statistics = {

            "player_id": player_id,

            "team": history[0]["team"],

            "observed_time_s": round(
                len(history) / self.fps, 2
            ),

            "position_coverage_pct": round(
                valid_position_frames
                / len(history) * 100, 2
            ),

            "speed_coverage_pct": round(
                len(valid_speeds)
                / len(history) * 100, 2
            ),

            "max_speed_kmh": round(
                max(valid_speeds), 2
            ) if valid_speeds else None,

            "average_speed_kmh": round(
                float(np.mean(valid_speeds)), 2
            ) if valid_speeds else None,

            "total_distance_m": round(
                max(valid_distances), 2
            ) if valid_distances else None,

            "high_speed_distance_m": round(
                high_speed_distance, 2
            ) if valid_speeds else None,

            "sprint_count": (
                len(sprints) if valid_speeds else None
            ),

            "sprint_duration_s": round(
                total_sprint_duration, 2
            ) if valid_speeds else None
        }

        return statistics

    def calculate_all_player_statistics(self):

        all_statistics = []

        for player_id in self.player_history:

            statistics = self.calculate_player_statistics(
                player_id
            )

            if statistics is not None:

                all_statistics.append(statistics)

        return pd.DataFrame(all_statistics)

    def filter_player_statistics(self, statistics):

        statistics = statistics.copy()

        if statistics.empty:
            return statistics, statistics.copy()

        quality_mask = (

            (
                statistics["observed_time_s"]
                >= self.min_observed_time
            )

            &

            (
                statistics["position_coverage_pct"]
                >= self.min_position_coverage
            )

            &

            (
                statistics["speed_coverage_pct"]
                >= self.min_speed_coverage
            )
        )

        statistics["quality_status"] = np.where(
            quality_mask,
            "Qualified",
            "Insufficient Data"
        )

        qualified = statistics[
            quality_mask
        ].copy()

        excluded = statistics[
            ~quality_mask
        ].copy()

        return qualified, excluded

    def calculate_average_positions(self, qualified_players):

        average_positions = []

        for _, player in qualified_players.iterrows():

            player_id = int(player["player_id"])

            history = self.player_history.get(
                player_id, []
            )

            valid_positions = []

            for record in history:

                position = record["position"]

                if self.minimap.world_to_map(position) is not None:

                    valid_positions.append(position)

            if not valid_positions:
                continue

            positions = np.array(
                valid_positions, dtype=float
            )

            average_x = np.mean(positions[:, 0])

            average_y = np.mean(positions[:, 1])

            average_positions.append({

                "player_id": player_id,

                "team": int(player["team"]),

                "average_x": round(float(average_x), 2),

                "average_y": round(float(average_y), 2),

                "valid_samples": len(valid_positions)

            })

        return pd.DataFrame(
            average_positions,
            columns=[
                "player_id",
                "team",
                "average_x",
                "average_y",
                "valid_samples"
            ]
        )

    def generate_average_position_map(
        self, average_positions, team_id=None
    ):

        pitch = self.minimap.draw_pitch()

        for _, player in average_positions.iterrows():

            player_team = int(player["team"])

            if team_id is not None:

                if player_team != team_id:
                    continue

            position = (
                player["average_x"],
                player["average_y"]
            )

            map_position = self.minimap.world_to_map(
                position
            )

            if map_position is None:
                continue

            color = self.minimap.get_team_color(
                player_team
            )

            # Black outline
            cv2.circle(
                pitch,
                map_position,
                11,
                (20, 20, 20),
                -1,
                cv2.LINE_AA
            )

            # Player marker
            cv2.circle(
                pitch,
                map_position,
                9,
                color,
                -1,
                cv2.LINE_AA
            )

            player_id = str(int(player["player_id"]))

            text_size = cv2.getTextSize(
                player_id,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                1
            )[0]

            text_x = map_position[0] - text_size[0] // 2

            text_y = map_position[1] + text_size[1] // 2

            cv2.putText(
                pitch,
                player_id,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (20, 20, 20),
                1,
                cv2.LINE_AA
            )

        return pitch

    def save_average_position_maps(
        self, average_positions
    ):

        output_dir = (
            self.output_dir / "average_positions"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        configurations = [

            (None, "combined_average_positions.png"),

            (1, "team_1_average_positions.png"),

            (2, "team_2_average_positions.png")

        ]

        for team_id, filename in configurations:

            pitch = self.generate_average_position_map(
                average_positions,
                team_id
            )

            output_path = output_dir / filename

            success = cv2.imwrite(
                str(output_path), pitch
            )

            if success:
                print(f"Saved: {filename}")

            else:
                print(f"Failed to save: {filename}")

    def export_statistics(
        self,
        player_statistics,
        qualified_players,
        excluded_players,
        average_positions
    ):

        csv_dir = self.output_dir / "csv_reports"

        csv_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        reports = {

            "all_player_statistics.csv":
                player_statistics,

            "qualified_player_statistics.csv":
                qualified_players,

            "excluded_player_statistics.csv":
                excluded_players,

            "average_player_positions.csv":
                average_positions

        }

        for filename, dataframe in reports.items():

            output_path = csv_dir / filename

            dataframe.to_csv(
                output_path,
                index=False
            )

            print(f"CSV exported: {filename}")

    def export_movement_history(self):

        csv_dir = self.output_dir / "csv_reports"

        csv_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        movement_records = []

        for player_id, history in self.player_history.items():

            for record in history:

                position = record["position"]

                x = None
                y = None

                if self.minimap.world_to_map(position) is not None:

                    x = float(position[0])
                    y = float(position[1])

                movement_records.append({

                    "player_id": player_id,

                    "frame": record["frame"],

                    "timestamp_s": record["timestamp"],

                    "team": record["team"],

                    "x_m": x,

                    "y_m": y,

                    "speed_kmh": record["speed"],

                    "distance_m": record["distance"],

                    "has_ball": record["has_ball"]

                })

        movement_df = pd.DataFrame(movement_records)

        output_path = csv_dir / "player_movement_history.csv"

        movement_df.to_csv(
            output_path,
            index=False
        )

        print(f"Movement records exported: {len(movement_df)}")

        print(f"CSV exported: {output_path.name}")