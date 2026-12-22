import cv2
import numpy as np
import pandas as pd


from pathlib import Path
from tactical_minimap import TacticalMinimap
import matplotlib.pyplot as plt


class TacticalIntelligence:

    def __init__(self, fps):
                # Minimum ball displacement in metres
        self.min_pass_distance = 2.0

        # Maximum plausible ball displacement speed
        self.max_ball_speed = 150.0

        self.turnover_events = []
                # Minimum possession duration in seconds
        self.min_possession_duration = 0.20

        # Maximum gap allowed when detecting passes
        self.max_pass_gap = 2.0

        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        self.fps = float(fps)

        self.minimap = TacticalMinimap()

        self.pitch_length = self.minimap.pitch_length

        self.pitch_width = self.minimap.pitch_width

        # Tactical event storage
        self.possession_events = []

        self.pass_events = []

        self.team_shape_history = []

        # Output directory
        self.output_dir = (
            Path(__file__).resolve().parent.parent
            / "analytics_output"
            / "tactical_reports"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("Tactical Intelligence initialized successfully")

    def get_frame_ball_owner(self, players):

        owners = []

        for player_id, player in players.items():

            if player.get("has_ball", False):

                owners.append((
                    player_id,
                    player.get("team", 0)
                ))

        if len(owners) != 1:

            return None, 0

        return owners[0]

    def extract_possession_events(self, tracks):

        self.possession_events = []

        player_frames = tracks["players"]

        if not player_frames:
            return self.possession_events

        current_owner = self.get_frame_ball_owner(
            player_frames[0]
        )

        start_frame = 0

        def save_event(owner, start, end):

            player_id, team_id = owner

            duration = (
                end - start + 1
            ) / self.fps

            self.possession_events.append({

                "player_id": player_id,

                "team": team_id,

                "start_frame": start,

                "end_frame": end,

                "start_time_s": start / self.fps,

                "end_time_s": (end + 1) / self.fps,

                "duration_s": duration,

                "valid_possession": (
                    player_id is not None
                    and team_id in (1, 2)
                    and duration >= self.min_possession_duration
                )

            })

        for frame_num in range(1, len(player_frames)):

            owner = self.get_frame_ball_owner(
                player_frames[frame_num]
            )

            if owner != current_owner:

                save_event(
                    current_owner,
                    start_frame,
                    frame_num - 1
                )

                current_owner = owner

                start_frame = frame_num

        # Save the final possession event
        save_event(
            current_owner,
            start_frame,
            len(player_frames) - 1
        )

        return self.possession_events

    def summarize_possession(self):

        team_1_time = 0.0

        team_2_time = 0.0

        unknown_time = 0.0

        valid_events = 0

        for event in self.possession_events:

            duration = event["duration_s"]

            if not event["valid_possession"]:

                unknown_time += duration

                continue

            valid_events += 1

            if event["team"] == 1:

                team_1_time += duration

            elif event["team"] == 2:

                team_2_time += duration

        total_time = (
            team_1_time
            + team_2_time
            + unknown_time
        )

        if total_time == 0:
            return None

        summary = {

            "total_events": len(self.possession_events),

            "valid_possession_events": valid_events,

            "total_time_s": round(total_time, 2),

            "team_1_time_s": round(team_1_time, 2),

            "team_2_time_s": round(team_2_time, 2),

            "unknown_time_s": round(unknown_time, 2),

            "team_1_possession_pct": round(
                team_1_time / total_time * 100, 2
            ),

            "team_2_possession_pct": round(
                team_2_time / total_time * 100, 2
            ),

            "unknown_possession_pct": round(
                unknown_time / total_time * 100, 2
            )

        }

        return summary

    def export_possession_events(self):

        possession_df = pd.DataFrame(
            self.possession_events
        )

        output_path = (
            self.output_dir / "possession_events.csv"
        )

        possession_df.to_csv(
            output_path,
            index=False
        )

        print(f"Possession events exported: {len(possession_df)}")

    def get_ball_position(self, tracks, frame_num):

        ball_frames = tracks["ball"]

        if not 0 <= frame_num < len(ball_frames):
            return None

        ball = ball_frames[frame_num].get(1)

        if ball is None:
            return None

        position = ball.get("position_transformed")

        if position is None:
            return None

        if self.minimap.world_to_map(position) is None:
            return None

        return np.array(position, dtype=float)

    def detect_passes(self, tracks):

        self.pass_events = []

        self.turnover_events = []

        events = self.possession_events

        previous_event = None

        for event_index, current_event in enumerate(events):

            if not current_event["valid_possession"]:
                continue

            if previous_event is None:

                previous_event = (
                    event_index, current_event
                )

                continue

            previous_index, source = previous_event

            receiver = current_event

            # Update reference for the next iteration
            previous_event = (
                event_index, current_event
            )

            # Ignore possession regained by same player
            if source["player_id"] == receiver["player_id"]:
                continue

            release_frame = source["end_frame"]

            receive_frame = receiver["start_frame"]

            gap_frames = (
                receive_frame - release_frame - 1
            )

            gap_time = gap_frames / self.fps

            if not 0 <= gap_time <= self.max_pass_gap:
                continue

            # Check intervening ownership events
            intermediate_events = events[
                previous_index + 1:event_index
            ]

            conflicting_owner = any(

                event["player_id"] is not None

                and event["player_id"] not in (
                    source["player_id"],
                    receiver["player_id"]
                )

                for event in intermediate_events
            )

            if conflicting_owner:
                continue

            start_position = self.get_ball_position(
                tracks, release_frame
            )

            end_position = self.get_ball_position(
                tracks, receive_frame
            )

            if start_position is None:
                continue

            if end_position is None:
                continue

            distance = float(
                np.linalg.norm(
                    end_position - start_position
                )
            )

            if distance < self.min_pass_distance:
                continue

            travel_time = (
                receive_frame - release_frame
            ) / self.fps

            if travel_time <= 0:
                continue

            ball_speed = (
                distance / travel_time
            ) * 3.6

            if ball_speed > self.max_ball_speed:
                continue

            same_team = (
                source["team"] == receiver["team"]
            )

            event_type = (
                "completed_pass_candidate"
                if same_team
                else "turnover_candidate"
            )

            detected_event = {

                "event_type": event_type,

                "from_player": source["player_id"],

                "to_player": receiver["player_id"],

                "from_team": source["team"],

                "to_team": receiver["team"],

                "start_frame": release_frame,

                "end_frame": receive_frame,

                "start_time_s": round(
                    release_frame / self.fps, 3
                ),

                "end_time_s": round(
                    receive_frame / self.fps, 3
                ),

                "duration_s": round(travel_time, 3),

                "distance_m": round(distance, 2),

                "ball_speed_kmh": round(ball_speed, 2),

                "start_x": round(
                    float(start_position[0]), 2
                ),

                "start_y": round(
                    float(start_position[1]), 2
                ),

                "end_x": round(
                    float(end_position[0]), 2
                ),

                "end_y": round(
                    float(end_position[1]), 2
                )

            }

            if same_team:

                self.pass_events.append(
                    detected_event
                )

            else:

                self.turnover_events.append(
                    detected_event
                )

        return self.pass_events

    def export_pass_events(self):

        columns = [

            "event_type",
            "from_player",
            "to_player",
            "from_team",
            "to_team",
            "start_frame",
            "end_frame",
            "start_time_s",
            "end_time_s",
            "duration_s",
            "distance_m",
            "ball_speed_kmh",
            "start_x",
            "start_y",
            "end_x",
            "end_y"

        ]

        passes_df = pd.DataFrame(
            self.pass_events,
            columns=columns
        )

        turnovers_df = pd.DataFrame(
            self.turnover_events,
            columns=columns
        )

        passes_df.to_csv(
            self.output_dir / "pass_events.csv",
            index=False
        )

        turnovers_df.to_csv(
            self.output_dir / "turnover_events.csv",
            index=False
        )

        print(f"Pass candidates exported: {len(passes_df)}")

        print(f"Turnover candidates exported: {len(turnovers_df)}")

    def calculate_player_passing_statistics(self, tracks):

        player_stats = {}

        # Initialize statistics for all observed players
        for players in tracks["players"]:
            for player_id, player in players.items():

                if player_id not in player_stats:
                    player_stats[player_id] = {
                        "player_id": player_id,
                        "team": player.get("team", 0),
                        "passes_made": 0,
                        "passes_received": 0,
                        "total_pass_distance_m": 0.0,
                        "average_pass_distance_m": None,
                        "possession_lost": 0,
                        "possession_gained": 0
                    }

        # Process completed pass candidates
        for event in self.pass_events:

            sender = event["from_player"]
            receiver = event["to_player"]
            distance = event["distance_m"]

            player_stats[sender]["passes_made"] += 1
            player_stats[receiver]["passes_received"] += 1

            player_stats[sender]["total_pass_distance_m"] += distance

        # Process turnover candidates
        for event in self.turnover_events:

            sender = event["from_player"]
            receiver = event["to_player"]

            player_stats[sender]["possession_lost"] += 1
            player_stats[receiver]["possession_gained"] += 1

        # Calculate average passing distance
        for stats in player_stats.values():

            if stats["passes_made"] > 0:

                stats["average_pass_distance_m"] = round(
                    stats["total_pass_distance_m"]
                    / stats["passes_made"], 2
                )

            stats["total_pass_distance_m"] = round(
                stats["total_pass_distance_m"], 2
            )

        return pd.DataFrame(list(player_stats.values()))

    def calculate_team_passing_statistics(self):

        team_stats = {}

        for team_id in [1, 2]:

            team_stats[team_id] = {
                "team": team_id,
                "total_passes": 0,
                "total_pass_distance_m": 0.0,
                "average_pass_distance_m": None,
                "possession_lost": 0,
                "possession_gained": 0
            }

        # Process pass candidates
        for event in self.pass_events:

            team = event["from_team"]

            team_stats[team]["total_passes"] += 1

            team_stats[team]["total_pass_distance_m"] += (
                event["distance_m"]
            )

        # Process turnover candidates
        for event in self.turnover_events:

            from_team = event["from_team"]
            to_team = event["to_team"]

            team_stats[from_team]["possession_lost"] += 1
            team_stats[to_team]["possession_gained"] += 1

        # Calculate average passing distance
        for stats in team_stats.values():

            if stats["total_passes"] > 0:

                stats["average_pass_distance_m"] = round(
                    stats["total_pass_distance_m"]
                    / stats["total_passes"], 2
                )

            stats["total_pass_distance_m"] = round(
                stats["total_pass_distance_m"], 2
            )

        return pd.DataFrame(list(team_stats.values()))

    def calculate_passing_combinations(self):

        combinations = {}

        for event in self.pass_events:

            team = event["from_team"]
            sender = event["from_player"]
            receiver = event["to_player"]
            distance = event["distance_m"]

            key = (team, sender, receiver)

            if key not in combinations:

                combinations[key] = {
                    "team": team,
                    "from_player": sender,
                    "to_player": receiver,
                    "pass_count": 0,
                    "total_distance_m": 0.0,
                    "average_distance_m": 0.0
                }

            combinations[key]["pass_count"] += 1
            combinations[key]["total_distance_m"] += distance

        for stats in combinations.values():

            stats["average_distance_m"] = round(
                stats["total_distance_m"]
                / stats["pass_count"], 2
            )

            stats["total_distance_m"] = round(
                stats["total_distance_m"], 2
            )

        columns = [
            "team",
            "from_player",
            "to_player",
            "pass_count",
            "total_distance_m",
            "average_distance_m"
        ]

        df = pd.DataFrame(
            list(combinations.values()),
            columns=columns
        )

        return df.sort_values(
            by="pass_count",
            ascending=False
        ).reset_index(drop=True)

    def export_passing_statistics(
        self,
        player_stats,
        team_stats,
        passing_combinations
    ):

        player_stats.to_csv(
            self.output_dir / "player_passing_statistics.csv",
            index=False
        )

        team_stats.to_csv(
            self.output_dir / "team_passing_statistics.csv",
            index=False
        )

        passing_combinations.to_csv(
            self.output_dir / "passing_combinations.csv",
            index=False
        )

        print("Passing statistics exported successfully.")


    def calculate_network_positions(self, tracks, passing_combinations):

        participating_players = set()

        for _, row in passing_combinations.iterrows():

            team = int(row["team"])

            participating_players.add(
                (team, int(row["from_player"]))
            )

            participating_players.add(
                (team, int(row["to_player"]))
            )

        positions = {
            key: [] for key in participating_players
        }

        for players in tracks["players"]:

            for player_id, player in players.items():

                team = player.get("team", 0)
                key = (team, player_id)

                if key not in participating_players:
                    continue

                position = player.get("position_transformed")

                if position is None:
                    continue

                position = np.asarray(
                    position, dtype=float
                ).reshape(-1)

                if position.size != 2:
                    continue

                if not np.all(np.isfinite(position)):
                    continue

                x, y = position

                if not (
                    0 <= x <= self.pitch_length
                    and 0 <= y <= self.pitch_width
                ):
                    continue

                positions[key].append([x, y])

        average_positions = {}

        for key, samples in positions.items():

            if len(samples) == 0:
                continue

            average_positions[key] = np.mean(
                samples, axis=0
            ).tolist()

        return average_positions


    def generate_network_nodes(
        self,
        player_stats,
        network_positions,
        team_id
    ):

        nodes = {}

        for _, row in player_stats.iterrows():

            if int(row["team"]) != team_id:
                continue

            player_id = int(row["player_id"])
            key = (team_id, player_id)

            if key not in network_positions:
                continue

            involvement = int(
                row["passes_made"]
                + row["passes_received"]
            )

            if involvement == 0:
                continue

            nodes[player_id] = {
                "position": network_positions[key],
                "passes_made": int(row["passes_made"]),
                "passes_received": int(row["passes_received"]),
                "involvement": involvement
            }

        return nodes


    def draw_network_connections(
        self,
        pitch,
        nodes,
        passing_combinations,
        team_id,
        team_color
    ):

        height, width = pitch.shape[:2]

        team_passes = passing_combinations[
            passing_combinations["team"] == team_id
        ]

        if team_passes.empty:
            return pitch

        max_pass_count = max(
            1, int(team_passes["pass_count"].max())
        )

        for _, row in team_passes.iterrows():

            sender = int(row["from_player"])
            receiver = int(row["to_player"])
            pass_count = int(row["pass_count"])

            if sender not in nodes or receiver not in nodes:
                continue

            start = nodes[sender]["position"]
            end = nodes[receiver]["position"]

            start_pixel = np.array([
                start[0] / self.pitch_length * (width - 1),
                start[1] / self.pitch_width * (height - 1)
            ])

            end_pixel = np.array([
                end[0] / self.pitch_length * (width - 1),
                end[1] / self.pitch_width * (height - 1)
            ])

            direction = end_pixel - start_pixel
            length = np.linalg.norm(direction)

            if length < 1:
                continue

            unit_direction = direction / length

            sender_radius = int(
                12 + min(
                    16,
                    nodes[sender]["involvement"] * 2
                )
            )

            receiver_radius = int(
                12 + min(
                    16,
                    nodes[receiver]["involvement"] * 2
                )
            )

            if length <= sender_radius + receiver_radius + 6:
                continue

            start_pixel += unit_direction * (sender_radius + 3)
            end_pixel -= unit_direction * (receiver_radius + 3)

            start_point = tuple(
                np.round(start_pixel).astype(int)
            )

            end_point = tuple(
                np.round(end_pixel).astype(int)
            )

            thickness = max(
                2,
                int(2 + 5 * pass_count / max_pass_count)
            )

            cv2.arrowedLine(
                pitch,
                start_point,
                end_point,
                team_color,
                thickness,
                cv2.LINE_AA,
                tipLength=0.15
            )

            midpoint = (start_pixel + end_pixel) / 2

            label = str(pass_count)

            label_position = (
                int(midpoint[0]) + 6,
                int(midpoint[1]) - 8
            )

            cv2.putText(
                pitch,
                label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                4,
                cv2.LINE_AA
            )

            cv2.putText(
                pitch,
                label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        return pitch


    def generate_passing_network(
        self,
        nodes,
        passing_combinations,
        team_id
    ):

        pitch = self.minimap.draw_pitch()

        pitch = cv2.resize(
            pitch,
            (1050, 680),
            interpolation=cv2.INTER_LINEAR
        )

        height, width = pitch.shape[:2]

        team_colors = {
            1: (128, 222, 74),
            2: (250, 165, 96)
        }

        team_color = team_colors.get(
            team_id, (255, 255, 255)
        )

        pitch = self.draw_network_connections(
            pitch,
            nodes,
            passing_combinations,
            team_id,
            team_color
        )

        for player_id, node in nodes.items():

            x, y = node["position"]

            px = int(
                x / self.pitch_length * (width - 1)
            )

            py = int(
                y / self.pitch_width * (height - 1)
            )

            radius = int(
                12 + min(
                    16,
                    node["involvement"] * 2
                )
            )

            cv2.circle(
                pitch,
                (px, py),
                radius + 3,
                (20, 20, 20),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                pitch,
                (px, py),
                radius,
                team_color,
                -1,
                cv2.LINE_AA
            )

            label = str(player_id)

            text_size = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                2
            )[0]

            text_x = px - text_size[0] // 2
            text_y = py + text_size[1] // 2

            cv2.putText(
                pitch,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (20, 20, 20),
                2,
                cv2.LINE_AA
            )

        team_passes = passing_combinations[
            passing_combinations["team"] == team_id
        ]

        total_passes = int(
            team_passes["pass_count"].sum()
        )

        canvas = np.full(
            (height + 155, width + 100, 3),
            (39, 24, 16),
            dtype=np.uint8
        )

        canvas[
            85:85 + height,
            50:50 + width
        ] = pitch

        cv2.putText(
            canvas,
            f"TEAM {team_id} | PASSING NETWORK",
            (50, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            f"Pass candidates: {total_passes}  |  "
            f"Plotted players: {len(nodes)}",
            (50, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            team_color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Node size: Passing involvement  |  "
            "Arrow thickness: Pass frequency",
            (50, height + 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (210, 210, 210),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Positions averaged over observed tracking frames",
            (50, height + 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 170, 170),
            1,
            cv2.LINE_AA
        )

        if not nodes:

            cv2.putText(
                canvas,
                "No plottable passing activity",
                (width // 2 - 175, height // 2 + 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

        return canvas


    def save_passing_networks(
        self,
        tracks,
        player_stats,
        passing_combinations
    ):

        network_dir = self.output_dir / "passing_networks"

        network_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        network_positions = (
            self.calculate_network_positions(
                tracks,
                passing_combinations
            )
        )

        for team_id in [1, 2]:

            nodes = self.generate_network_nodes(
                player_stats,
                network_positions,
                team_id
            )

            network_image = self.generate_passing_network(
                nodes,
                passing_combinations,
                team_id
            )

            output_path = (
                network_dir /
                f"team_{team_id}_passing_network.png"
            )

            success = cv2.imwrite(
                str(output_path),
                network_image
            )

            if not success:
                raise IOError(
                    f"Could not save {output_path}"
                )

            print(
                f"Team {team_id} passing network saved: "
                f"{output_path}"
            )


    def get_valid_team_positions(self, players, team_id):

        positions = []

        for player_id, player in players.items():

            if player.get("team", 0) != team_id:
                continue

            position = player.get("position_transformed")

            if position is None:
                continue

            position = np.asarray(
                position, dtype=float
            ).reshape(-1)

            if position.size != 2:
                continue

            if not np.all(np.isfinite(position)):
                continue

            x, y = position

            if not (
                0 <= x <= self.pitch_length
                and 0 <= y <= self.pitch_width
            ):
                continue

            positions.append([x, y])

        return np.asarray(
            positions, dtype=float
        ).reshape(-1, 2)


    def calculate_team_centroids(self, tracks):

        centroid_history = []

        min_players = 5

        for frame_num, players in enumerate(tracks["players"]):

            for team_id in [1, 2]:

                positions = self.get_valid_team_positions(
                    players, team_id
                )

                observed_players = sum(
                    player.get("team", 0) == team_id
                    for player in players.values()
                )

                valid_players = len(positions)

                coverage = (
                    valid_players / observed_players * 100
                    if observed_players > 0
                    else 0.0
                )

                valid_centroid = (
                    valid_players >= min_players
                    and coverage >= 80
                )

                centroid_x = None
                centroid_y = None

                if valid_centroid:

                    centroid = np.mean(
                        positions, axis=0
                    )

                    centroid_x = float(centroid[0])
                    centroid_y = float(centroid[1])

                centroid_history.append({
                    "frame": frame_num,
                    "timestamp_s": frame_num / self.fps,
                    "team": team_id,
                    "observed_players": observed_players,
                    "valid_players": valid_players,
                    "position_coverage_pct": round(coverage, 2),
                    "centroid_x": centroid_x,
                    "centroid_y": centroid_y,
                    "valid_centroid": valid_centroid
                })

        columns = [
            "frame",
            "timestamp_s",
            "team",
            "observed_players",
            "valid_players",
            "position_coverage_pct",
            "centroid_x",
            "centroid_y",
            "valid_centroid"
        ]

        return pd.DataFrame(
            centroid_history,
            columns=columns
        )


    def calculate_centroid_separation(self, centroid_history):

        team_1 = centroid_history[
            centroid_history["team"] == 1
        ].copy()

        team_2 = centroid_history[
            centroid_history["team"] == 2
        ].copy()

        merged = pd.merge(
            team_1,
            team_2,
            on="frame",
            suffixes=("_team_1", "_team_2")
        )

        separation_history = []

        for _, row in merged.iterrows():

            valid = bool(
                row["valid_centroid_team_1"]
                and row["valid_centroid_team_2"]
            )

            separation = None
            longitudinal_gap = None
            lateral_gap = None

            if valid:

                dx = (
                    row["centroid_x_team_1"]
                    - row["centroid_x_team_2"]
                )

                dy = (
                    row["centroid_y_team_1"]
                    - row["centroid_y_team_2"]
                )

                separation = float(
                    np.hypot(dx, dy)
                )

                longitudinal_gap = abs(dx)
                lateral_gap = abs(dy)

            separation_history.append({
                "frame": int(row["frame"]),
                "timestamp_s": row["timestamp_s_team_1"],
                "centroid_distance_m": separation,
                "longitudinal_gap_m": longitudinal_gap,
                "lateral_gap_m": lateral_gap,
                "valid_separation": valid
            })

        return pd.DataFrame(
            separation_history,
            columns=[
                "frame",
                "timestamp_s",
                "centroid_distance_m",
                "longitudinal_gap_m",
                "lateral_gap_m",
                "valid_separation"
            ]
        )


    def summarize_team_centroids(self, centroid_history):

        summary = []

        for team_id in [1, 2]:

            team_data = centroid_history[
                centroid_history["team"] == team_id
            ]

            valid_data = team_data[
                team_data["valid_centroid"]
            ].sort_values("frame")

            total_frames = len(team_data)
            valid_frames = len(valid_data)

            coverage = (
                valid_frames / total_frames * 100
                if total_frames > 0
                else 0.0
            )

            average_x = None
            average_y = None
            longitudinal_range = None
            lateral_range = None

            if not valid_data.empty:

                average_x = valid_data[
                    "centroid_x"
                ].mean()

                average_y = valid_data[
                    "centroid_y"
                ].mean()

                longitudinal_range = (
                    valid_data["centroid_x"].max()
                    - valid_data["centroid_x"].min()
                )

                lateral_range = (
                    valid_data["centroid_y"].max()
                    - valid_data["centroid_y"].min()
                )

            summary.append({
                "team": team_id,
                "total_frames": total_frames,
                "valid_frames": valid_frames,
                "centroid_coverage_pct": round(coverage, 2),
                "average_visible_players": (
                    team_data["observed_players"].mean()
                ),
                "average_valid_players": (
                    team_data["valid_players"].mean()
                ),
                "average_centroid_x": average_x,
                "average_centroid_y": average_y,
                "longitudinal_range_m": longitudinal_range,
                "lateral_range_m": lateral_range
            })

        return pd.DataFrame(summary).round(2)


    def generate_centroid_movement_map(
        self,
        centroid_history,
        team_ids
    ):

        pitch = self.minimap.draw_pitch()

        pitch = cv2.resize(
            pitch,
            (1050, 680),
            interpolation=cv2.INTER_LINEAR
        )

        height, width = pitch.shape[:2]

        team_colors = {
            1: (128, 222, 74),
            2: (250, 165, 96)
        }

        def to_pixel(x, y):

            return (
                int(round(
                    x / self.pitch_length * (width - 1)
                )),
                int(round(
                    y / self.pitch_width * (height - 1)
                ))
            )

        for team_id in team_ids:

            team_data = centroid_history[
                (centroid_history["team"] == team_id)
                & centroid_history["valid_centroid"]
            ].sort_values("frame")

            if team_data.empty:
                continue

            color = team_colors[team_id]

            previous_point = None
            previous_frame = None
            previous_count = None

            for _, row in team_data.iterrows():

                frame = int(row["frame"])
                player_count = int(row["valid_players"])

                point = to_pixel(
                    row["centroid_x"],
                    row["centroid_y"]
                )

                if (
                    previous_point is not None
                    and frame == previous_frame + 1
                    and player_count == previous_count
                ):

                    cv2.line(
                        pitch,
                        previous_point,
                        point,
                        color,
                        2,
                        cv2.LINE_AA
                    )

                previous_point = point
                previous_frame = frame
                previous_count = player_count

            first = team_data.iloc[0]
            last = team_data.iloc[-1]

            start_point = to_pixel(
                first["centroid_x"],
                first["centroid_y"]
            )

            end_point = to_pixel(
                last["centroid_x"],
                last["centroid_y"]
            )

            average_point = to_pixel(
                team_data["centroid_x"].mean(),
                team_data["centroid_y"].mean()
            )

            # Start position
            cv2.circle(
                pitch, start_point, 8,
                color, 2, cv2.LINE_AA
            )

            # End position
            cv2.circle(
                pitch, end_point, 8,
                color, -1, cv2.LINE_AA
            )

            # Average centroid position
            cv2.circle(
                pitch, average_point, 17,
                (20, 20, 20), -1, cv2.LINE_AA
            )

            cv2.circle(
                pitch, average_point, 14,
                color, -1, cv2.LINE_AA
            )

            cv2.putText(
                pitch,
                f"T{team_id}",
                (
                    average_point[0] - 11,
                    average_point[1] + 5
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (20, 20, 20),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                pitch,
                "START",
                (
                    start_point[0] + 12,
                    start_point[1] - 10
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                pitch,
                "END",
                (
                    end_point[0] + 12,
                    end_point[1] + 18
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

        canvas = np.full(
            (height + 155, width + 100, 3),
            (39, 24, 16),
            dtype=np.uint8
        )

        canvas[
            85:85 + height,
            50:50 + width
        ] = pitch

        title = (
            "COMBINED | TEAM CENTROID MOVEMENT"
            if len(team_ids) > 1
            else f"TEAM {team_ids[0]} | CENTROID MOVEMENT"
        )

        cv2.putText(
            canvas,
            title,
            (50, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        for index, team_id in enumerate(team_ids):

            team_data = centroid_history[
                (centroid_history["team"] == team_id)
                & centroid_history["valid_centroid"]
            ]

            text = (
                f"Team {team_id} | "
                f"Valid frames: {len(team_data)}"
            )

            cv2.putText(
                canvas,
                text,
                (50 + index * 360, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                team_colors[team_id],
                2,
                cv2.LINE_AA
            )

        cv2.putText(
            canvas,
            "Lines: Centroid movement | T1/T2: Average centroid",
            (50, height + 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (210, 210, 210),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Calculated from valid visible player positions only",
            (50, height + 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 170, 170),
            1,
            cv2.LINE_AA
        )

        return canvas


    def save_centroid_movement_maps(self, centroid_history):

        centroid_dir = self.output_dir / "centroid_maps"

        centroid_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        configurations = [
            ([1], "team_1_centroid_movement.png"),
            ([2], "team_2_centroid_movement.png"),
            ([1, 2], "combined_centroid_movement.png")
        ]

        for team_ids, filename in configurations:

            image = self.generate_centroid_movement_map(
                centroid_history,
                team_ids
            )

            output_path = centroid_dir / filename

            success = cv2.imwrite(
                str(output_path),
                image
            )

            if not success:
                raise IOError(
                    f"Could not save {output_path}"
                )

            print(f"Centroid map saved: {output_path}")


    def export_centroid_statistics(
        self,
        centroid_history,
        centroid_separation,
        centroid_summary
    ):

        centroid_history.to_csv(
            self.output_dir / "team_centroid_history.csv",
            index=False
        )

        centroid_separation.to_csv(
            self.output_dir / "centroid_separation.csv",
            index=False
        )

        centroid_summary.to_csv(
            self.output_dir / "team_centroid_summary.csv",
            index=False
        )

        print("Centroid statistics exported successfully.")


    def calculate_team_shape(self, tracks):

        shape_history = []

        min_players = 5
        min_coverage = 80

        for frame_num, players in enumerate(tracks["players"]):

            for team_id in [1, 2]:

                positions = self.get_valid_team_positions(
                    players, team_id
                )

                observed_players = sum(
                    player.get("team", 0) == team_id
                    for player in players.values()
                )

                valid_players = len(positions)

                coverage = (
                    valid_players / observed_players * 100
                    if observed_players > 0
                    else 0.0
                )

                valid_shape = (
                    valid_players >= min_players
                    and coverage >= min_coverage
                )

                metrics = {
                    "team_length_m": None,
                    "team_width_m": None,
                    "bounding_area_m2": None,
                    "convex_hull_area_m2": None,
                    "mean_centroid_distance_m": None,
                    "compactness_radius_m": None
                }

                if valid_shape:

                    min_x = np.min(positions[:, 0])
                    max_x = np.max(positions[:, 0])

                    min_y = np.min(positions[:, 1])
                    max_y = np.max(positions[:, 1])

                    team_length = max_x - min_x
                    team_width = max_y - min_y

                    bounding_area = (
                        team_length * team_width
                    )

                    centroid = np.mean(
                        positions, axis=0
                    )

                    distances = np.linalg.norm(
                        positions - centroid,
                        axis=1
                    )

                    mean_distance = np.mean(distances)

                    compactness_radius = np.sqrt(
                        np.mean(distances ** 2)
                    )

                    hull = cv2.convexHull(
                        positions.astype(np.float32)
                    )

                    hull_area = cv2.contourArea(hull)

                    metrics = {
                        "team_length_m": float(team_length),
                        "team_width_m": float(team_width),
                        "bounding_area_m2": float(bounding_area),
                        "convex_hull_area_m2": float(hull_area),
                        "mean_centroid_distance_m": float(
                            mean_distance
                        ),
                        "compactness_radius_m": float(
                            compactness_radius
                        )
                    }

                shape_history.append({
                    "frame": frame_num,
                    "timestamp_s": frame_num / self.fps,
                    "team": team_id,
                    "observed_players": observed_players,
                    "valid_players": valid_players,
                    "position_coverage_pct": round(coverage, 2),
                    "valid_shape": valid_shape,
                    **metrics
                })

        columns = [
            "frame",
            "timestamp_s",
            "team",
            "observed_players",
            "valid_players",
            "position_coverage_pct",
            "valid_shape",
            "team_length_m",
            "team_width_m",
            "bounding_area_m2",
            "convex_hull_area_m2",
            "mean_centroid_distance_m",
            "compactness_radius_m"
        ]

        return pd.DataFrame(
            shape_history,
            columns=columns
        )


    def summarize_team_shape(self, shape_history):

        summary = []

        for team_id in [1, 2]:

            team_data = shape_history[
                shape_history["team"] == team_id
            ]

            valid_data = team_data[
                team_data["valid_shape"]
            ]

            total_frames = len(team_data)
            valid_frames = len(valid_data)

            coverage = (
                valid_frames / total_frames * 100
                if total_frames > 0
                else 0.0
            )

            stats = {
                "team": team_id,
                "total_frames": total_frames,
                "valid_frames": valid_frames,
                "shape_coverage_pct": coverage,
                "average_valid_players": (
                    valid_data["valid_players"].mean()
                )
            }

            metrics = [
                "team_length_m",
                "team_width_m",
                "bounding_area_m2",
                "convex_hull_area_m2",
                "mean_centroid_distance_m",
                "compactness_radius_m"
            ]

            for metric in metrics:

                stats[f"average_{metric}"] = (
                    valid_data[metric].mean()
                )

                stats[f"minimum_{metric}"] = (
                    valid_data[metric].min()
                    if not valid_data.empty
                    else None
                )

                stats[f"maximum_{metric}"] = (
                    valid_data[metric].max()
                    if not valid_data.empty
                    else None
                )

            summary.append(stats)

        return pd.DataFrame(summary).round(2)


    def generate_team_shape_map(
        self,
        tracks,
        shape_history,
        team_id,
        frame_num
    ):

        pitch = self.minimap.draw_pitch()

        pitch = cv2.resize(
            pitch,
            (1050, 680),
            interpolation=cv2.INTER_LINEAR
        )

        height, width = pitch.shape[:2]

        team_colors = {
            1: (128, 222, 74),
            2: (250, 165, 96)
        }

        color = team_colors[team_id]

        canvas = np.full(
            (height + 180, width + 100, 3),
            (39, 24, 16),
            dtype=np.uint8
        )

        selected = shape_history[
            (shape_history["team"] == team_id)
            & (shape_history["frame"] == frame_num)
        ]

        valid_shape = (
            not selected.empty
            and bool(selected.iloc[0]["valid_shape"])
            and 0 <= frame_num < len(tracks["players"])
        )

        subtitle = "Insufficient valid player positions"

        if valid_shape:

            row = selected.iloc[0]

            positions = self.get_valid_team_positions(
                tracks["players"][frame_num],
                team_id
            )

            pixels = positions.copy()

            pixels[:, 0] *= (
                (width - 1) / self.pitch_length
            )

            pixels[:, 1] *= (
                (height - 1) / self.pitch_width
            )

            pixels = np.round(pixels).astype(np.int32)

            hull = cv2.convexHull(pixels)

            # Transparent convex hull
            overlay = pitch.copy()

            if len(hull) >= 3:

                cv2.fillConvexPoly(
                    overlay,
                    hull,
                    color
                )

                pitch = cv2.addWeighted(
                    overlay, 0.25,
                    pitch, 0.75,
                    0
                )

                cv2.polylines(
                    pitch,
                    [hull],
                    True,
                    color,
                    3,
                    cv2.LINE_AA
                )

            # Bounding rectangle
            min_x = int(pixels[:, 0].min())
            max_x = int(pixels[:, 0].max())

            min_y = int(pixels[:, 1].min())
            max_y = int(pixels[:, 1].max())

            cv2.rectangle(
                pitch,
                (min_x, min_y),
                (max_x, max_y),
                (0, 215, 255),
                2,
                cv2.LINE_AA
            )

            # Plot valid player positions
            for px, py in pixels:

                point = (int(px), int(py))

                cv2.circle(
                    pitch, point, 10,
                    (20, 20, 20),
                    -1, cv2.LINE_AA
                )

                cv2.circle(
                    pitch, point, 7,
                    color,
                    -1, cv2.LINE_AA
                )

            # Plot centroid
            centroid = np.mean(
                pixels, axis=0
            )

            cx, cy = np.round(
                centroid
            ).astype(int)

            cv2.circle(
                pitch,
                (int(cx), int(cy)),
                13,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.circle(
                pitch,
                (int(cx), int(cy)),
                4,
                (255, 255, 255),
                -1,
                cv2.LINE_AA
            )

            subtitle = (
                f"Time: {frame_num / self.fps:.2f}s"
                f" | Valid players: "
                f"{int(row['valid_players'])}"
            )

            metrics_line_1 = (
                f"Length: {row['team_length_m']:.2f} m"
                f"   Width: {row['team_width_m']:.2f} m"
                f"   Hull area: "
                f"{row['convex_hull_area_m2']:.2f} m2"
            )

            metrics_line_2 = (
                f"Bounding area: "
                f"{row['bounding_area_m2']:.2f} m2"
                f"   Compactness radius: "
                f"{row['compactness_radius_m']:.2f} m"
            )

            cv2.putText(
                canvas,
                metrics_line_1,
                (50, height + 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                canvas,
                metrics_line_2,
                (50, height + 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (210, 210, 210),
                1,
                cv2.LINE_AA
            )

        canvas[
            85:85 + height,
            50:50 + width
        ] = pitch

        cv2.putText(
            canvas,
            f"TEAM {team_id} | TEAM SHAPE",
            (50, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            subtitle,
            (50, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Yellow: Bounding rectangle | "
            "Shaded region: Convex hull",
            (50, height + 165),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 170, 170),
            1,
            cv2.LINE_AA
        )

        return canvas


    def save_team_shape_maps(
        self,
        tracks,
        shape_history
    ):

        shape_dir = self.output_dir / "team_shape_maps"

        shape_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for team_id in [1, 2]:

            team_data = shape_history[
                (shape_history["team"] == team_id)
                & shape_history["valid_shape"]
            ]

            if team_data.empty:

                print(
                    f"Team {team_id}: "
                    "No valid shape frames."
                )

                continue

            # Compare frames with the same maximum
            # number of valid players
            max_players = team_data[
                "valid_players"
            ].max()

            comparable = team_data[
                team_data["valid_players"] == max_players
            ]

            compact_index = comparable[
                "compactness_radius_m"
            ].idxmin()

            spread_index = comparable[
                "compactness_radius_m"
            ].idxmax()

            median_radius = comparable[
                "compactness_radius_m"
            ].median()

            typical_index = (
                comparable["compactness_radius_m"]
                - median_radius
            ).abs().idxmin()

            configurations = [
                ("compact", compact_index),
                ("typical", typical_index),
                ("spread", spread_index)
            ]

            for label, index in configurations:

                frame_num = int(
                    shape_history.loc[index, "frame"]
                )

                image = self.generate_team_shape_map(
                    tracks,
                    shape_history,
                    team_id,
                    frame_num
                )

                output_path = (
                    shape_dir /
                    f"team_{team_id}_{label}_shape.png"
                )

                success = cv2.imwrite(
                    str(output_path),
                    image
                )

                if not success:

                    raise IOError(
                        f"Could not save {output_path}"
                    )

                print(
                    f"Team {team_id} {label} shape: "
                    f"Frame {frame_num}"
                )


    def save_team_shape_charts(self, shape_history):

        chart_dir = self.output_dir / "team_shape_charts"

        chart_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        team_colors = {
            1: "#4ade80",
            2: "#60a5fa"
        }

        metrics = [
            (
                "team_length_m",
                "Team Length",
                "Distance (m)"
            ),
            (
                "team_width_m",
                "Team Width",
                "Distance (m)"
            ),
            (
                "bounding_area_m2",
                "Bounding Area",
                "Area (m²)"
            ),
            (
                "convex_hull_area_m2",
                "Convex Hull Area",
                "Area (m²)"
            ),
            (
                "mean_centroid_distance_m",
                "Mean Distance From Centroid",
                "Distance (m)"
            ),
            (
                "compactness_radius_m",
                "Compactness Radius",
                "Distance (m)"
            )
        ]

        for metric, title, ylabel in metrics:

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            fig.patch.set_facecolor("#101827")
            ax.set_facecolor("#101827")

            for team_id in [1, 2]:

                team_data = shape_history[
                    shape_history["team"] == team_id
                ].sort_values("frame")

                values = pd.to_numeric(
                    team_data[metric],
                    errors="coerce"
                ).where(team_data["valid_shape"])

                ax.plot(
                    team_data["timestamp_s"],
                    values,
                    color=team_colors[team_id],
                    linewidth=1.5,
                    label=f"Team {team_id}"
                )

            ax.set_title(
                title,
                color="white",
                fontsize=16,
                fontweight="bold"
            )

            ax.set_xlabel(
                "Time (seconds)",
                color="white"
            )

            ax.set_ylabel(
                ylabel,
                color="white"
            )

            ax.tick_params(colors="white")

            ax.grid(
                alpha=0.15,
                color="white"
            )

            ax.legend(
                facecolor="#1f2937",
                labelcolor="white"
            )

            for spine in ax.spines.values():

                spine.set_color("#475569")

            fig.tight_layout()

            output_path = (
                chart_dir / f"{metric}.png"
            )

            fig.savefig(
                output_path,
                dpi=150,
                facecolor=fig.get_facecolor()
            )

            plt.close(fig)

        print("Team shape charts saved successfully.")


    def export_team_shape_statistics(
        self,
        shape_history,
        shape_summary
    ):

        shape_history.round(4).to_csv(
            self.output_dir / "team_shape_history.csv",
            index=False
        )

        shape_summary.to_csv(
            self.output_dir / "team_shape_summary.csv",
            index=False
        )

        print("Team shape statistics exported successfully.")


    def get_pitch_zone(self, position):

        if position is None:
            return None

        position = np.asarray(
            position, dtype=float
        ).reshape(-1)

        if position.size != 2:
            return None

        if not np.all(np.isfinite(position)):
            return None

        x, y = position

        if not (
            0 <= x <= self.pitch_length
            and 0 <= y <= self.pitch_width
        ):
            return None

        columns = 6
        rows = 3

        column = min(
            columns - 1,
            int(x / self.pitch_length * columns)
        )

        row = min(
            rows - 1,
            int(y / self.pitch_width * rows)
        )

        zone_id = row * columns + column + 1

        return zone_id


    def calculate_player_zone_occupancy(self, tracks):

        occupancy = {}

        for players in tracks["players"]:

            for player_id, player in players.items():

                team_id = player.get("team", 0)

                if team_id not in [1, 2]:
                    continue

                position = player.get(
                    "position_transformed"
                )

                zone_id = self.get_pitch_zone(
                    position
                )

                if zone_id is None:
                    continue

                key = (team_id, player_id)

                if key not in occupancy:

                    occupancy[key] = {
                        zone: 0
                        for zone in range(1, 19)
                    }

                occupancy[key][zone_id] += 1

        records = []

        for (team_id, player_id), zones in occupancy.items():

            total_samples = sum(zones.values())

            for zone_id, count in zones.items():

                records.append({
                    "player_id": player_id,
                    "team": team_id,
                    "zone_id": zone_id,
                    "samples": count,
                    "time_in_zone_s": round(
                        count / self.fps, 4
                    ),
                    "occupancy_pct": round(
                        count / total_samples * 100,
                        4
                    )
                })

        columns = [
            "player_id",
            "team",
            "zone_id",
            "samples",
            "time_in_zone_s",
            "occupancy_pct"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        )


    def calculate_team_zone_occupancy(
        self,
        player_zone_occupancy
    ):

        records = []

        for team_id in [1, 2]:

            team_data = player_zone_occupancy[
                player_zone_occupancy["team"] == team_id
            ]

            total_samples = team_data["samples"].sum()

            for zone_id in range(1, 19):

                zone_data = team_data[
                    team_data["zone_id"] == zone_id
                ]

                samples = int(
                    zone_data["samples"].sum()
                )

                occupancy_pct = (
                    samples / total_samples * 100
                    if total_samples > 0
                    else None
                )

                records.append({
                    "team": team_id,
                    "zone_id": zone_id,
                    "samples": samples,
                    "player_seconds": round(
                        samples / self.fps, 4
                    ),
                    "occupancy_pct": occupancy_pct
                })

        return pd.DataFrame(records).round(4)


    def calculate_zone_possession(self, tracks):

        possession_counts = {
            team: {
                zone: 0
                for zone in range(1, 19)
            }
            for team in [0, 1, 2]
        }

        valid_owners = {}

        for event in self.possession_events:

            if not event.get(
                "valid_possession", False
            ):
                continue

            team_id = event.get("team", 0)

            if team_id not in [1, 2]:
                continue

            for frame_num in range(
                event["start_frame"],
                event["end_frame"] + 1
            ):

                valid_owners[frame_num] = team_id

        missing_ball_frames = 0

        for frame_num in range(
            len(tracks["players"])
        ):

            ball_position = self.get_ball_position(
                tracks,
                frame_num
            )

            zone_id = self.get_pitch_zone(
                ball_position
            )

            if zone_id is None:

                missing_ball_frames += 1
                continue

            team_id = valid_owners.get(
                frame_num, 0
            )

            possession_counts[team_id][zone_id] += 1

        records = []

        for zone_id in range(1, 19):

            team_1_samples = possession_counts[1][zone_id]
            team_2_samples = possession_counts[2][zone_id]
            unknown_samples = possession_counts[0][zone_id]

            total_samples = (
                team_1_samples
                + team_2_samples
                + unknown_samples
            )

            team_1_pct = (
                team_1_samples / total_samples * 100
                if total_samples > 0
                else None
            )

            team_2_pct = (
                team_2_samples / total_samples * 100
                if total_samples > 0
                else None
            )

            unknown_pct = (
                unknown_samples / total_samples * 100
                if total_samples > 0
                else None
            )

            records.append({
                "zone_id": zone_id,
                "team_1_possession_s": (
                    team_1_samples / self.fps
                ),
                "team_2_possession_s": (
                    team_2_samples / self.fps
                ),
                "unknown_possession_s": (
                    unknown_samples / self.fps
                ),
                "total_ball_time_s": (
                    total_samples / self.fps
                ),
                "team_1_possession_pct": team_1_pct,
                "team_2_possession_pct": team_2_pct,
                "unknown_possession_pct": unknown_pct
            })

        print(
            "Missing ball position frames:",
            missing_ball_frames
        )

        return pd.DataFrame(records).round(4)


    def calculate_zone_passing(self):

        zone_passes = {}

        for event in self.pass_events:

            team_id = event["from_team"]

            if team_id not in [1, 2]:
                continue

            start_position = [
                event["start_x"],
                event["start_y"]
            ]

            end_position = [
                event["end_x"],
                event["end_y"]
            ]

            start_zone = self.get_pitch_zone(
                start_position
            )

            end_zone = self.get_pitch_zone(
                end_position
            )

            if start_zone is None or end_zone is None:
                continue

            key = (
                team_id,
                start_zone,
                end_zone
            )

            if key not in zone_passes:

                zone_passes[key] = {
                    "team": team_id,
                    "from_zone": start_zone,
                    "to_zone": end_zone,
                    "pass_count": 0,
                    "total_distance_m": 0.0
                }

            zone_passes[key]["pass_count"] += 1

            zone_passes[key]["total_distance_m"] += (
                event["distance_m"]
            )

        records = []

        for stats in zone_passes.values():

            stats["average_distance_m"] = (
                stats["total_distance_m"]
                / stats["pass_count"]
            )

            records.append(stats)

        columns = [
            "team",
            "from_zone",
            "to_zone",
            "pass_count",
            "total_distance_m",
            "average_distance_m"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        ).round(4)


    def calculate_zone_dominance(
        self,
        team_zone_occupancy
    ):

        records = []

        for zone_id in range(1, 19):

            zone_data = team_zone_occupancy[
                team_zone_occupancy["zone_id"] == zone_id
            ]

            team_1_samples = int(
                zone_data.loc[
                    zone_data["team"] == 1,
                    "samples"
                ].sum()
            )

            team_2_samples = int(
                zone_data.loc[
                    zone_data["team"] == 2,
                    "samples"
                ].sum()
            )

            total = (
                team_1_samples
                + team_2_samples
            )

            team_1_share = (
                team_1_samples / total * 100
                if total > 0
                else None
            )

            team_2_share = (
                team_2_samples / total * 100
                if total > 0
                else None
            )

            if total == 0:

                dominant_team = "No Data"

            elif team_1_share >= 55:

                dominant_team = "Team 1"

            elif team_2_share >= 55:

                dominant_team = "Team 2"

            else:

                dominant_team = "Balanced"

            records.append({
                "zone_id": zone_id,
                "team_1_samples": team_1_samples,
                "team_2_samples": team_2_samples,
                "total_samples": total,
                "team_1_share_pct": team_1_share,
                "team_2_share_pct": team_2_share,
                "dominant_team": dominant_team
            })

        return pd.DataFrame(records).round(4)


    def generate_zone_map(
        self,
        zone_data,
        map_type,
        team_id=None
    ):

        pitch = self.minimap.draw_pitch()

        pitch = cv2.resize(
            pitch,
            (1050, 680),
            interpolation=cv2.INTER_LINEAR
        )

        height, width = pitch.shape[:2]

        team_colors = {
            1: (128, 222, 74),
            2: (250, 165, 96)
        }

        if map_type == "occupancy":

            selected = zone_data[
                zone_data["team"] == team_id
            ]

            values = selected.set_index(
                "zone_id"
            )["occupancy_pct"].to_dict()

            maximum = max(
                [
                    float(value)
                    for value in values.values()
                    if pd.notna(value)
                ],
                default=0.0
            )

            title = (
                f"TEAM {team_id} | ZONE OCCUPANCY"
            )

            footer = (
                "Percentage of team valid player samples "
                "within each zone"
            )

        elif map_type == "possession":

            selected = zone_data.set_index(
                "zone_id"
            )

            values = selected[
                f"team_{team_id}_possession_s"
            ].to_dict()

            maximum = max(
                [
                    float(value)
                    for value in values.values()
                    if pd.notna(value)
                ],
                default=0.0
            )

            title = (
                f"TEAM {team_id} | ZONE POSSESSION"
            )

            footer = (
                "Estimated possession duration "
                "based on ball location"
            )

        elif map_type == "dominance":

            selected = zone_data.set_index(
                "zone_id"
            )

            title = "COMBINED | ZONE DOMINANCE"

            footer = (
                "Green: Team 1 | Blue: Team 2 | "
                "Relative observed player presence"
            )

        else:

            raise ValueError(
                f"Unknown map type: {map_type}"
            )

        for zone_id in range(1, 19):

            row = (zone_id - 1) // 6
            column = (zone_id - 1) % 6

            x1 = int(column * width / 6)
            x2 = int((column + 1) * width / 6) - 1

            y1 = int(row * height / 3)
            y2 = int((row + 1) * height / 3) - 1

            label = "N/A"
            color = (100, 100, 100)
            alpha = 0.0

            if map_type in [
                "occupancy", "possession"
            ]:

                value = values.get(zone_id)

                if value is not None and pd.notna(value):

                    value = float(value)

                    intensity = (
                        value / maximum
                        if maximum > 0
                        else 0.0
                    )

                    color = team_colors[team_id]

                    alpha = min(
                        0.75,
                        intensity * 0.75
                    )

                    unit = (
                        "%"
                        if map_type == "occupancy"
                        else "s"
                    )

                    label = f"{value:.1f}{unit}"

            elif map_type == "dominance":

                zone = selected.loc[zone_id]

                team_1_share = zone[
                    "team_1_share_pct"
                ]

                team_2_share = zone[
                    "team_2_share_pct"
                ]

                if pd.notna(team_1_share):

                    difference = abs(
                        team_1_share - team_2_share
                    )

                    if team_1_share >= 55:

                        color = team_colors[1]

                        label = (
                            f"T1 {team_1_share:.0f}%"
                        )

                    elif team_2_share >= 55:

                        color = team_colors[2]

                        label = (
                            f"T2 {team_2_share:.0f}%"
                        )

                    else:

                        color = (170, 170, 170)

                        label = "Balanced"

                    alpha = min(
                        0.75,
                        0.15 + difference / 100 * 0.6
                    )

            region = pitch[
                y1:y2 + 1,
                x1:x2 + 1
            ]

            overlay = np.full_like(
                region, color
            )

            pitch[
                y1:y2 + 1,
                x1:x2 + 1
            ] = cv2.addWeighted(
                overlay, alpha,
                region, 1 - alpha,
                0
            )

            cv2.rectangle(
                pitch,
                (x1, y1),
                (x2, y2),
                (180, 180, 180),
                1,
                cv2.LINE_AA
            )

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            text_lines = [
                f"Z{zone_id}",
                label
            ]

            for index, line in enumerate(text_lines):

                text_size = cv2.getTextSize(
                    line,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    2
                )[0]

                origin = (
                    center_x - text_size[0] // 2,
                    center_y + index * 30 - 10
                )

                cv2.putText(
                    pitch,
                    line,
                    origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (15, 15, 15),
                    4,
                    cv2.LINE_AA
                )

                cv2.putText(
                    pitch,
                    line,
                    origin,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA
                )

        canvas = np.full(
            (height + 155, width + 100, 3),
            (39, 24, 16),
            dtype=np.uint8
        )

        canvas[
            85:85 + height,
            50:50 + width
        ] = pitch

        cv2.putText(
            canvas,
            title,
            (50, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "18 Tactical Zones | 6 x 3 Grid",
            (50, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (190, 190, 190),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            footer,
            (50, height + 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (210, 210, 210),
            1,
            cv2.LINE_AA
        )

        cv2.putText(
            canvas,
            "Based on estimated visible player "
            "and ball positions",
            (50, height + 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (170, 170, 170),
            1,
            cv2.LINE_AA
        )

        return canvas


    def export_zone_analysis(
        self,
        player_zone_occupancy,
        team_zone_occupancy,
        zone_possession,
        zone_passing,
        zone_dominance
    ):

        zone_dir = self.output_dir / "zone_analysis"

        zone_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        reports = {
            "player_zone_occupancy.csv":
                player_zone_occupancy,

            "team_zone_occupancy.csv":
                team_zone_occupancy,

            "zone_possession.csv":
                zone_possession,

            "zone_passing.csv":
                zone_passing,

            "zone_dominance.csv":
                zone_dominance
        }

        for filename, dataframe in reports.items():

            dataframe.to_csv(
                zone_dir / filename,
                index=False
            )

        images = []

        for team_id in [1, 2]:

            images.append((
                f"team_{team_id}_zone_occupancy.png",
                self.generate_zone_map(
                    team_zone_occupancy,
                    "occupancy",
                    team_id
                )
            ))

            images.append((
                f"team_{team_id}_zone_possession.png",
                self.generate_zone_map(
                    zone_possession,
                    "possession",
                    team_id
                )
            ))

        images.append((
            "combined_zone_dominance.png",
            self.generate_zone_map(
                zone_dominance,
                "dominance"
            )
        ))

        for filename, image in images:

            success = cv2.imwrite(
                str(zone_dir / filename),
                image
            )

            if not success:

                raise IOError(
                    f"Could not save {filename}"
                )

        print(
            "Zone analysis reports and maps "
            "exported successfully."
        )

