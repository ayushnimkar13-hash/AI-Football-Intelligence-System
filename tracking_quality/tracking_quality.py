
import numpy as np
import pandas as pd
from pathlib import Path


class TrackingQuality:

    def __init__(self, fps):

        self.fps = float(fps)

        if not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Invalid video FPS")

        self.max_team_players = 11
        self.duplicate_iou_threshold = 0.65
        self.max_speed_kmh = 45.0

        self.output_dir = (
            Path(__file__).resolve().parent.parent
            / "analytics_output"
            / "tracking_quality"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )


    def calculate_iou(self, bbox1, bbox2):

        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])

        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        intersection = (
            max(0, x2 - x1)
            * max(0, y2 - y1)
        )

        area1 = (
            max(0, bbox1[2] - bbox1[0])
            * max(0, bbox1[3] - bbox1[1])
        )

        area2 = (
            max(0, bbox2[2] - bbox2[0])
            * max(0, bbox2[3] - bbox2[1])
        )

        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0


    def get_valid_bbox(self, player):

        bbox = player.get("bbox")

        if bbox is None:
            return None

        bbox = np.asarray(
            bbox, dtype=float
        ).reshape(-1)

        if bbox.size != 4:
            return None

        if not np.all(np.isfinite(bbox)):
            return None

        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            return None

        return bbox


    def get_valid_position(self, player):

        position = player.get(
            "position_transformed"
        )

        if position is None:
            return None

        position = np.asarray(
            position, dtype=float
        ).reshape(-1)

        if position.size != 2:
            return None

        if not np.all(np.isfinite(position)):
            return None

        return position


    def analyze_player_counts(self, tracks):

        records = []

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            team_1_count = sum(
                player.get("team", 0) == 1
                for player in players.values()
            )

            team_2_count = sum(
                player.get("team", 0) == 2
                for player in players.values()
            )

            unknown_count = sum(
                player.get("team", 0) not in [1, 2]
                for player in players.values()
            )

            records.append({
                "frame": frame_num,
                "timestamp_s": frame_num / self.fps,
                "team_1_count": team_1_count,
                "team_2_count": team_2_count,
                "unknown_team_count": unknown_count,
                "total_players": len(players),

                "team_1_excess": max(
                    0, team_1_count - self.max_team_players
                ),

                "team_2_excess": max(
                    0, team_2_count - self.max_team_players
                ),

                "valid_player_count": (
                    team_1_count <= self.max_team_players
                    and team_2_count <= self.max_team_players
                    and len(players) <= 22
                )
            })

        return pd.DataFrame(records)


    def detect_duplicate_candidates(self, tracks):

        records = []

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            player_items = list(players.items())

            for i in range(len(player_items)):

                id1, player1 = player_items[i]

                bbox1 = self.get_valid_bbox(player1)

                if bbox1 is None:
                    continue

                for j in range(
                    i + 1, len(player_items)
                ):

                    id2, player2 = player_items[j]

                    bbox2 = self.get_valid_bbox(
                        player2
                    )

                    if bbox2 is None:
                        continue

                    iou = self.calculate_iou(
                        bbox1,
                        bbox2
                    )

                    if iou < self.duplicate_iou_threshold:
                        continue

                    records.append({
                        "frame": frame_num,
                        "timestamp_s": (
                            frame_num / self.fps
                        ),
                        "player_id_1": id1,
                        "player_id_2": id2,
                        "team_1": player1.get(
                            "team", 0
                        ),
                        "team_2": player2.get(
                            "team", 0
                        ),
                        "bbox_iou": round(iou, 4)
                    })

        columns = [
            "frame",
            "timestamp_s",
            "player_id_1",
            "player_id_2",
            "team_1",
            "team_2",
            "bbox_iou"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        )


    def detect_position_jumps(self, tracks):

        previous_positions = {}
        records = []

        for frame_num, players in enumerate(
            tracks["players"]
        ):

            current_positions = {}

            for player_id, player in players.items():

                position = self.get_valid_position(
                    player
                )

                if position is None:
                    continue

                current_positions[player_id] = position

                if player_id not in previous_positions:
                    continue

                previous_position = (
                    previous_positions[player_id]
                )

                distance = float(
                    np.linalg.norm(
                        position - previous_position
                    )
                )

                speed = distance * self.fps * 3.6

                if speed > self.max_speed_kmh:

                    records.append({
                        "frame": frame_num,
                        "timestamp_s": (
                            frame_num / self.fps
                        ),
                        "player_id": player_id,
                        "team": player.get("team", 0),
                        "jump_distance_m": round(
                            distance, 4
                        ),
                        "estimated_speed_kmh": round(
                            speed, 2
                        )
                    })

            previous_positions = current_positions

        columns = [
            "frame",
            "timestamp_s",
            "player_id",
            "team",
            "jump_distance_m",
            "estimated_speed_kmh"
        ]

        return pd.DataFrame(
            records,
            columns=columns
        )


    def analyze_team_consistency(self, tracks):

        histories = {}

        for players in tracks["players"]:

            for player_id, player in players.items():

                if player_id not in histories:

                    histories[player_id] = {
                        0: 0,
                        1: 0,
                        2: 0
                    }

                team = player.get("team", 0)

                if team not in [1, 2]:
                    team = 0

                histories[player_id][team] += 1

        records = []

        for player_id, counts in histories.items():

            total = sum(counts.values())

            dominant_team = max(
                [1, 2],
                key=lambda team: counts[team]
            )

            if counts[dominant_team] == 0:
                dominant_team = 0

            consistency = (
                counts[dominant_team] / total * 100
                if total > 0
                else 0.0
            )

            records.append({
                "player_id": player_id,
                "observed_frames": total,
                "team_1_frames": counts[1],
                "team_2_frames": counts[2],
                "unknown_team_frames": counts[0],
                "dominant_team": dominant_team,
                "consistency_pct": round(
                    consistency, 2
                ),
                "team_conflict": (
                    counts[1] > 0
                    and counts[2] > 0
                )
            })

        return pd.DataFrame(
            records,
            columns=[
                "player_id",
                "observed_frames",
                "team_1_frames",
                "team_2_frames",
                "unknown_team_frames",
                "dominant_team",
                "consistency_pct",
                "team_conflict"
            ]
        )


    def summarize_quality(
        self,
        player_counts,
        duplicates,
        position_jumps,
        team_consistency
    ):

        total_frames = len(player_counts)

        invalid_frames = int(
            (~player_counts["valid_player_count"]).sum()
        )

        duplicate_frames = int(
            duplicates["frame"].nunique()
        )

        jump_frames = int(
            position_jumps["frame"].nunique()
        )

        summary = {
            "total_frames": total_frames,

            "maximum_team_1_players": int(
                player_counts["team_1_count"].max()
            ),

            "maximum_team_2_players": int(
                player_counts["team_2_count"].max()
            ),

            "maximum_total_players": int(
                player_counts["total_players"].max()
            ),

            "team_1_excess_frames": int(
                (player_counts["team_1_excess"] > 0).sum()
            ),

            "team_2_excess_frames": int(
                (player_counts["team_2_excess"] > 0).sum()
            ),

            "invalid_player_count_frames": invalid_frames,

            "invalid_player_count_pct": round(
                invalid_frames / total_frames * 100,
                2
            ) if total_frames else 0.0,

            "duplicate_candidates": len(duplicates),

            "frames_with_duplicate_candidates": (
                duplicate_frames
            ),

            "position_jump_candidates": len(
                position_jumps
            ),

            "frames_with_position_jumps": jump_frames,

            "total_unique_tracking_ids": len(
                team_consistency
            ),

            "team_conflict_ids": int(
                team_consistency[
                    "team_conflict"
                ].sum()
            )
        }

        return pd.DataFrame([summary])


    def run_quality_analysis(self, tracks):

        if not tracks.get("players"):
            raise ValueError("No player tracking frames")

        player_counts = self.analyze_player_counts(
            tracks
        )

        duplicates = self.detect_duplicate_candidates(
            tracks
        )

        position_jumps = self.detect_position_jumps(
            tracks
        )

        team_consistency = self.analyze_team_consistency(
            tracks
        )

        summary = self.summarize_quality(
            player_counts,
            duplicates,
            position_jumps,
            team_consistency
        )

        reports = {
            "player_count_history.csv":
                player_counts,

            "duplicate_candidates.csv":
                duplicates,

            "position_jump_candidates.csv":
                position_jumps,

            "team_consistency.csv":
                team_consistency,

            "tracking_quality_summary.csv":
                summary
        }

        for filename, dataframe in reports.items():

            dataframe.to_csv(
                self.output_dir / filename,
                index=False
            )

        print("\nTRACKING QUALITY SUMMARY\n")

        print(
            summary.T.to_string(
                header=False
            )
        )

        print(
            "\nTracking quality reports "
            "exported successfully."
        )

        return summary
