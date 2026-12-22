import cv2
import numpy as np
import json
from pathlib import Path
from collections import deque

class TacticalMinimap:

    def __init__(self):

        self.movement_trails = {}

        self.trail_duration = 3.0

        self.selected_players = [12, 18]

        calibration_path = (
            Path(__file__).resolve().parent.parent
            / "pitch_calibration.json"
        )

        with open(calibration_path, "r") as f:
            calibration = json.load(f)

        # Pitch dimensions in metres
        self.pitch_length = calibration["pitch_length"]
        self.pitch_width = calibration["pitch_width"]

        # Minimap dimensions in pixels
        self.map_width = 420

        self.map_height = round(
            self.map_width
            * self.pitch_width
            / self.pitch_length
        )

        # Pitch markings in metres
        self.centre_circle_radius = 9.15
        self.penalty_area_depth = 16.5
        self.penalty_area_width = 40.32
        self.goal_area_depth = 5.5
        self.goal_area_width = 18.32
        self.penalty_spot_distance = 11

        # Colours in BGR format
        self.pitch_color = (55, 76, 33)
        self.line_color = (189, 203, 182)

        self.team_1_color = (128, 222, 74)
        self.team_2_color = (250, 165, 96)

        self.referee_color = (0, 215, 255)
        self.ball_color = (255, 255, 255)

        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_pitch(self):

        pitch = np.full(
            (self.map_height, self.map_width, 3),
            self.pitch_color,
            dtype=np.uint8
        )

        scale_x = (
            (self.map_width - 1) / self.pitch_length
        )

        scale_y = (
            (self.map_height - 1) / self.pitch_width
        )

        # Alternating grass stripes
        stripe_width = self.map_width // 10

        for i in range(0, 10, 2):

            x1 = i * stripe_width
            x2 = x1 + stripe_width - 1

            cv2.rectangle(
                pitch,
                (x1, 0),
                (x2, self.map_height - 1),
                (60, 83, 38),
                -1
            )

        # Outer pitch boundary
        cv2.rectangle(
            pitch,
            (0, 0),
            (self.map_width - 1, self.map_height - 1),
            self.line_color,
            1
        )

        # Centre coordinates
        centre_x = round(
            self.pitch_length / 2 * scale_x
        )

        centre_y = round(
            self.pitch_width / 2 * scale_y
        )

        # Halfway line
        cv2.line(
            pitch,
            (centre_x, 0),
            (centre_x, self.map_height - 1),
            self.line_color,
            1,
            cv2.LINE_AA
        )

        # Centre circle
        radius = round(
            self.centre_circle_radius * scale_x
        )

        cv2.circle(
            pitch,
            (centre_x, centre_y),
            radius,
            self.line_color,
            1,
            cv2.LINE_AA
        )

        # Centre spot
        cv2.circle(
            pitch,
            (centre_x, centre_y),
            2,
            self.line_color,
            -1
        )

        # Penalty area dimensions
        penalty_depth = round(
            self.penalty_area_depth * scale_x
        )

        penalty_half_width = round(
            self.penalty_area_width / 2 * scale_y
        )

        # Goal area dimensions
        goal_depth = round(
            self.goal_area_depth * scale_x
        )

        goal_half_width = round(
            self.goal_area_width / 2 * scale_y
        )

        # Left penalty area
        cv2.rectangle(
            pitch,
            (0, centre_y - penalty_half_width),
            (penalty_depth,
             centre_y + penalty_half_width),
            self.line_color,
            1
        )

        # Right penalty area
        cv2.rectangle(
            pitch,
            (self.map_width - 1 - penalty_depth,
             centre_y - penalty_half_width),
            (self.map_width - 1,
             centre_y + penalty_half_width),
            self.line_color,
            1
        )

        # Left goal area
        cv2.rectangle(
            pitch,
            (0, centre_y - goal_half_width),
            (goal_depth, centre_y + goal_half_width),
            self.line_color,
            1
        )

        # Right goal area
        cv2.rectangle(
            pitch,
            (self.map_width - 1 - goal_depth,
             centre_y - goal_half_width),
            (self.map_width - 1,
             centre_y + goal_half_width),
            self.line_color,
            1
        )

        # Penalty spots
        penalty_spot = round(
            self.penalty_spot_distance * scale_x
        )

        for x in [
            penalty_spot,
            self.map_width - 1 - penalty_spot
        ]:

            cv2.circle(
                pitch,
                (x, centre_y),
                2,
                self.line_color,
                -1
            )

        # Penalty arcs
        arc_angle = np.degrees(
            np.arccos(
                (self.penalty_area_depth
                 - self.penalty_spot_distance)
                / self.centre_circle_radius
            )
        )

        cv2.ellipse(
            pitch,
            (penalty_spot, centre_y),
            (radius, radius),
            0,
            -arc_angle,
            arc_angle,
            self.line_color,
            1,
            cv2.LINE_AA
        )

        cv2.ellipse(
            pitch,
            (self.map_width - 1 - penalty_spot,
             centre_y),
            (radius, radius),
            0,
            180 - arc_angle,
            180 + arc_angle,
            self.line_color,
            1,
            cv2.LINE_AA
        )

        return pitch

    def world_to_map(self, position):

        if position is None:
            return None

        x, y = position

        # Reject invalid coordinates
        if not np.all(np.isfinite([x, y])):
            return None

        # Reject positions outside the pitch
        if not (
            0 <= x <= self.pitch_length
            and 0 <= y <= self.pitch_width
        ):
            return None

        # Convert metres into pixels
        map_x = round(
            x / self.pitch_length
            * (self.map_width - 1)
        )

        map_y = round(
            y / self.pitch_width
            * (self.map_height - 1)
        )

        return map_x, map_y

    def get_team_color(self, team_id):

        if team_id == 1:
            return self.team_1_color

        elif team_id == 2:
            return self.team_2_color

        return (180, 180, 180)

    def draw_players(self, pitch, players):

        for player_id, player in players.items():

            position = player.get(
                "position_transformed"
            )

            map_position = self.world_to_map(position)

            if map_position is None:
                continue

            team_id = player.get("team", 0)

            color = self.get_team_color(team_id)

            x, y = map_position

            # Black outline
            cv2.circle(
                pitch,
                (x, y),
                8,
                (20, 20, 20),
                -1,
                cv2.LINE_AA
            )

            # Player marker
            cv2.circle(
                pitch,
                (x, y),
                6,
                color,
                -1,
                cv2.LINE_AA
            )

            # Player tracking ID
            label = str(player_id)

            (text_width, text_height), _ = cv2.getTextSize(
                label,
                self.font,
                0.35,
                1
            )

            cv2.putText(
                pitch,
                label,
                (x - text_width // 2, y - 11),
                self.font,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return pitch

    def draw_referees(self, pitch, referees):

        for referee_id, referee in referees.items():

            position = referee.get(
                "position_transformed"
            )

            map_position = self.world_to_map(position)

            if map_position is None:
                continue

            cv2.circle(
                pitch,
                map_position,
                6,
                (20, 20, 20),
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                pitch,
                map_position,
                4,
                self.referee_color,
                -1,
                cv2.LINE_AA
            )

        return pitch

    def draw_ball(self, pitch, balls):

        for ball_id, ball in balls.items():

            position = ball.get(
                "position_transformed"
            )

            map_position = self.world_to_map(position)

            if map_position is None:
                continue

            # Black outline
            cv2.circle(
                pitch,
                map_position,
                5,
                (20, 20, 20),
                -1,
                cv2.LINE_AA
            )

            # White football marker
            cv2.circle(
                pitch,
                map_position,
                3,
                self.ball_color,
                -1,
                cv2.LINE_AA
            )

        return pitch

    def update_movement_trails(
        self, players, frame_num, fps
    ):

        max_age = max(
            1, round(self.trail_duration * fps)
        )

        for player_id in self.selected_players:

            if player_id not in self.movement_trails:

                self.movement_trails[player_id] = deque()

            trail = self.movement_trails[player_id]

            # Remove expired positions
            while trail and (
                frame_num - trail[0][0] >= max_age
            ):
                trail.popleft()

            player = players.get(player_id)

            if player is None:
                trail.clear()
                continue

            position = player.get(
                "position_transformed"
            )

            map_position = self.world_to_map(position)

            if map_position is None:
                trail.clear()
                continue

            # Prevent connections across missing frames
            if trail and frame_num - trail[-1][0] != 1:
                trail.clear()

            trail.append(
                (frame_num, map_position)
            )

    def draw_movement_trails(self, pitch, players):

        for player_id, trail in self.movement_trails.items():

            if len(trail) < 2:
                continue

            player = players.get(player_id)

            if player is None:
                continue

            team_id = player.get("team", 0)

            color = self.get_team_color(team_id)

            points = list(trail)

            for i in range(1, len(points)):

                start = points[i - 1][1]

                end = points[i][1]

                # Older positions appear darker
                intensity = (
                    0.2 + 0.8 * i / (len(points) - 1)
                )

                trail_color = tuple(
                    int(
                        background * (1 - intensity)
                        + channel * intensity
                    )
                    for background, channel in zip(
                        self.pitch_color, color
                    )
                )

                cv2.line(
                    pitch,
                    start,
                    end,
                    trail_color,
                    2,
                    cv2.LINE_AA
                )

        return pitch

    def render_minimap(
        self, players, referees, balls,
        frame_num, fps
    ):

        if frame_num == 0:
            self.movement_trails.clear()

        pitch = self.draw_pitch()

        self.update_movement_trails(
            players, frame_num, fps
        )

        self.draw_movement_trails(
            pitch, players
        )

        self.draw_players(pitch, players)

        self.draw_referees(pitch, referees)

        self.draw_ball(pitch, balls)

        return pitch