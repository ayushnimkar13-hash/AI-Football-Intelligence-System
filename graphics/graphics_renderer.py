import cv2
import numpy as np
from tactical_minimap import TacticalMinimap


class GraphicsRenderer:

    def __init__(self):

        self.tactical_minimap = TacticalMinimap()

        self.reference_width = 1920
        self.reference_height = 1080
        self.scale = 1.0

        # Colours in OpenCV BGR format
        self.background_color = (39, 24, 16)
        self.text_color = (255, 255, 255)
        self.secondary_text = (180, 170, 160)

        self.team_1_color = (128, 222, 74)
        self.team_2_color = (250, 165, 96)

        self.ball_color = (255, 255, 255)
        self.referee_color = (0, 215, 255)

        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def update_scale(self, frame):

        height, width = frame.shape[:2]

        self.scale = min(
            width / self.reference_width,
            height / self.reference_height
        )


    def s(self, value):

        return int(round(value * self.scale))


    def font_scale(self, value):

        return value * self.scale

    def draw_panel(self, frame, x, y, width, height, alpha=0.85):

        frame_height, frame_width = frame.shape[:2]

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(frame_width, x + width)
        y2 = min(frame_height, y + height)

        if x2 <= x1 or y2 <= y1:
            return frame

        roi = frame[y1:y2, x1:x2]

        overlay = np.full_like(
            roi, self.background_color
        )

        cv2.addWeighted(
            overlay,
            alpha,
            roi,
            1 - alpha,
            0,
            roi
        )

        return frame
    
    def get_team_color(self, team_id):

        if team_id == 1:
            return self.team_1_color

        elif team_id == 2:
            return self.team_2_color

        return (180, 180, 180)

    def draw_player_marker(self, frame, bbox, player_id, team_id, show_id= True):


        x1, y1, x2, y2 = map(int, bbox)

        x_center = (x1 + x2) // 2
        y_bottom = y2

        color = self.get_team_color(team_id)

        width = max(10, x2 - x1)

        # Draw player ellipse
        cv2.ellipse(
            frame,
            center=(x_center, y_bottom),
            axes=(width // 2, max(4, width // 6)),
            angle=0,
            startAngle=0,
            endAngle=360,
            color=color,
            thickness=max(1, self.s(2)),
            lineType=cv2.LINE_AA
        )

        if not show_id:
            return frame

        # Player ID label
        label = str(player_id)

        font_scale = 0.5
        thickness = 1

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            self.font,
            font_scale,
            thickness
        )

        label_width = max(30, text_width + 16)
        label_height = text_height + baseline + 10

        label_x = x_center - label_width // 2
        label_y = y_bottom + 10

        self.draw_panel(
            frame,
            label_x,
            label_y,
            label_width,
            label_height
        )

        # Team colour accent
        cv2.rectangle(
            frame,
            (label_x, label_y),
            (label_x + 3, label_y + label_height),
            color,
            -1
        )

        # Draw player ID
        cv2.putText(
            frame,
            label,
            (
                x_center - text_width // 2,
                label_y + text_height + 4
            ),
            self.font,
            font_scale,
            self.text_color,
            thickness,
            cv2.LINE_AA
        )

        return frame

    def draw_player_stats(self, frame, bbox, player_id,
                          team_id, speed, distance):

        x1, y1, x2, y2 = map(int, bbox)

        x_center = (x1 + x2) // 2

        color = self.get_team_color(team_id)

        panel_width = self.s(170)
        panel_height = self.s(58)

        panel_x = x_center - panel_width // 2
        panel_y = y2 + self.s(10)

        # Keep panel inside video boundaries
        frame_height, frame_width = frame.shape[:2]

        panel_x = max(
            0, min(panel_x, frame_width - panel_width)
        )

        panel_y = max(
            0, min(panel_y, frame_height - panel_height)
        )

        # Draw background
        self.draw_panel(
            frame,
            panel_x,
            panel_y,
            panel_width,
            panel_height,
            alpha=0.90
        )

        # Team colour accent
        cv2.rectangle(
            frame,
            (panel_x, panel_y),
            (panel_x + 4, panel_y + panel_height),
            color,
            -1
        )

        # Player ID
        cv2.putText(
            frame,
            f"ID {player_id}",
            (panel_x + 12, panel_y + 20),
            self.font,
            0.5,
            self.text_color,
            1,
            cv2.LINE_AA
        )

        # Format available statistics
        speed_text = (
            f"{speed:.1f} km/h"
            if speed is not None and np.isfinite(speed)
            else "N/A"
        )

        distance_text = (
            f"{distance:.1f} m"
            if distance is not None and np.isfinite(distance)
            else "N/A"
        )

        # Speed
        cv2.putText(
            frame,
            speed_text,
            (panel_x + 70, panel_y + 20),
            self.font,
            0.5,
            color,
            1,
            cv2.LINE_AA
        )

        # Distance label
        cv2.putText(
            frame,
            "DISTANCE",
            (panel_x + 12, panel_y + 44),
            self.font,
            0.4,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        # Distance value
        cv2.putText(
            frame,
            distance_text,
            (panel_x + 90, panel_y + 44),
            self.font,
            0.5,
            self.text_color,
            1,
            cv2.LINE_AA
        )

        return frame

    def draw_possession_panel(self, frame, frame_num,
                              team_ball_control):

        frame_height, frame_width = frame.shape[:2]

        # Panel dimensions
        panel_width = self.s(400)
        panel_height = self.s(155)

        panel_x = self.s(25)

        panel_y = (
            frame_height - panel_height - self.s(25)
        )

        # Calculate possession percentages
        possession = np.asarray(
            team_ball_control[:frame_num + 1]
        )

        total_frames = len(possession)

        if total_frames == 0:
            return frame

        team_1 = (
            np.sum(possession == 1) / total_frames
        ) * 100

        team_2 = (
            np.sum(possession == 2) / total_frames
        ) * 100

        unknown = (
            np.sum(possession == 0) / total_frames
        ) * 100

        # Draw background
        self.draw_panel(
            frame,
            panel_x,
            panel_y,
            panel_width,
            panel_height,
            alpha=0.90
        )

        # Panel heading
        cv2.putText(
            frame,
            "BALL POSSESSION",
            (panel_x + 20, panel_y + 25),
            self.font,
            0.55,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        # Team 1 label
        cv2.putText(
            frame,
            "TEAM 1",
            (panel_x + 20, panel_y + 50),
            self.font,
            0.45,
            self.team_1_color,
            1,
            cv2.LINE_AA
        )

        # Team 2 label
        cv2.putText(
            frame,
            "TEAM 2",
            (panel_x + 310, panel_y + 50),
            self.font,
            0.45,
            self.team_2_color,
            1,
            cv2.LINE_AA
        )

        # Team 1 percentage
        cv2.putText(
            frame,
            f"{team_1:.1f}%",
            (panel_x + 20, panel_y + 82),
            self.font,
            0.85,
            self.team_1_color,
            2,
            cv2.LINE_AA
        )

        # Team 2 percentage
        team_2_text = f"{team_2:.1f}%"

        (text_width, _), _ = cv2.getTextSize(
            team_2_text, self.font, 0.85, 2
        )

        cv2.putText(
            frame,
            team_2_text,
            (
                panel_x + panel_width - 20 - text_width,
                panel_y + 82
            ),
            self.font,
            0.85,
            self.team_2_color,
            2,
            cv2.LINE_AA
        )

        # Possession bar
        bar_x = panel_x + self.s(20)
        bar_y = panel_y + self.s(100)

        bar_width = panel_width - self.s(40)
        bar_height = max(1, self.s(10))

        team_1_width = int(bar_width * team_1 / 100)
        unknown_width = int(bar_width * unknown / 100)

        team_2_width = (
            bar_width - team_1_width - unknown_width
        )

        segments = [
            (team_1_width, self.team_1_color),
            (unknown_width, (139, 116, 100)),
            (team_2_width, self.team_2_color)
        ]

        current_x = bar_x

        for width, color in segments:

            if width > 0:

                cv2.rectangle(
                    frame,
                    (current_x, bar_y),
                    (
                        current_x + width - 1,
                        bar_y + bar_height - 1
                    ),
                    color,
                    -1
                )

            current_x += width

        # Unassigned percentage
        unknown_text = f"UNASSIGNED: {unknown:.1f}%"

        (text_width, _), _ = cv2.getTextSize(
            unknown_text, self.font, 0.45, 1
        )

        cv2.putText(
            frame,
            unknown_text,
            (
                panel_x + (panel_width - text_width) // 2,
                panel_y + 137
            ),
            self.font,
            0.45,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        return frame

    def draw_match_header(self, frame, frame_num, fps):

        panel_x = self.s(25)
        panel_y = self.s(25)

        panel_width = self.s(400)
        panel_height = self.s(140)

        self.draw_panel(
            frame,
            panel_x,
            panel_y,
            panel_width,
            panel_height,
            alpha=0.90
        )

        # Header title
        cv2.putText(
            frame,
            "FOOTBALL ANALYTICS",
            (panel_x + self.s(20), panel_y + self.s(25)),
            self.font,
            self.font_scale(0.55),
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        # Version
        cv2.putText(
            frame,
            "V2.0",
            (panel_x + 330, panel_y + 25),
            self.font,
            0.45,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        # Divider
        cv2.line(
            frame,
            (panel_x + 20, panel_y + 38),
            (panel_x + 380, panel_y + 38),
            (85, 65, 52),
            1
        )

        # Team 1 indicator
        cv2.circle(
            frame,
            (panel_x + 28, panel_y + 60),
            6,
            self.team_1_color,
            -1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "TEAM 1",
            (panel_x + 42, panel_y + 66),
            self.font,
            0.6,
            self.text_color,
            1,
            cv2.LINE_AA
        )

        # VS text
        cv2.putText(
            frame,
            "VS",
            (panel_x + 185, panel_y + 66),
            self.font,
            0.5,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        # Team 2 indicator
        cv2.circle(
            frame,
            (panel_x + 278, panel_y + 60),
            6,
            self.team_2_color,
            -1,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "TEAM 2",
            (panel_x + 292, panel_y + 66),
            self.font,
            0.6,
            self.text_color,
            1,
            cv2.LINE_AA
        )

        # Calculate elapsed video time
        if fps > 0 and np.isfinite(fps):
            elapsed_seconds = int(frame_num / fps)
            minutes, seconds = divmod(elapsed_seconds, 60)
            timer_text = f"{minutes:02d}:{seconds:02d}"
        else:
            timer_text = "--:--"

        # Timer background
        cv2.rectangle(
            frame,
            (panel_x + 120, panel_y + 80),
            (panel_x + 280, panel_y + 130),
            (61, 44, 32),
            -1
        )

        # Centre the timer text
        (text_width, _), _ = cv2.getTextSize(
            timer_text, self.font, 0.85, 2
        )

        cv2.putText(
            frame,
            timer_text,
            (
                panel_x + (panel_width - text_width) // 2,
                panel_y + 105
            ),
            self.font,
            0.85,
            self.text_color,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "VIDEO TIME",
            (panel_x + 155, panel_y + 123),
            self.font,
            0.4,
            self.secondary_text,
            1,
            cv2.LINE_AA
        )

        return frame

    def draw_ball_marker(self, frame, bbox):

        if not np.all(np.isfinite(bbox)):
            return frame

        x1, y1, x2, y2 = map(int, bbox)

        x = (x1 + x2) // 2
        y = y1

        points = np.array([
            [x, y - 5],
            [x - 8, y - 18],
            [x + 8, y - 18]
        ], dtype=np.int32)

        cv2.fillPoly(frame, [points], self.ball_color)

        cv2.polylines(
            frame, [points], True,
            (0, 0, 0), 2, cv2.LINE_AA
        )

        return frame


    def draw_referee_marker(self, frame, bbox):

        x1, y1, x2, y2 = map(int, bbox)

        x = (x1 + x2) // 2
        width = max(10, x2 - x1)

        cv2.ellipse(
            frame,
            (x, y2),
            (width // 2, max(4, width // 6)),
            0, 0, 360,
            self.referee_color,
            2,
            cv2.LINE_AA
        )

        return frame

    def draw_tactical_minimap(
        self, frame, players, referees, balls,
        frame_num, fps
    ):

        frame_height, frame_width = frame.shape[:2]

        # Generate the tactical minimap
        minimap = self.tactical_minimap.render_minimap(
            players,
            referees,
            balls,
            frame_num,
            fps
        )

        # Resolution-independent dimensions
        map_width = max(1, self.s(420))

        map_height = max(
            1,
            round(
                map_width
                * minimap.shape[0]
                / minimap.shape[1]
            )
        )

        minimap = cv2.resize(
            minimap,
            (map_width, map_height),
            interpolation=cv2.INTER_LINEAR
        )

        # Panel dimensions
        padding = max(1, self.s(12))
        header_height = max(1, self.s(30))

        panel_width = map_width + 2 * padding

        panel_height = (
            map_height
            + header_height
            + 2 * padding
        )

        # Top-right positioning
        panel_x = (
            frame_width
            - panel_width
            - self.s(25)
        )

        panel_y = self.s(25)

        # Check available space
        if (
            panel_x < 0
            or panel_y < 0
            or panel_y + panel_height > frame_height
        ):
            return frame

        # Background panel
        self.draw_panel(
            frame,
            panel_x,
            panel_y,
            panel_width,
            panel_height,
            alpha=0.95
        )

        # Panel title
        cv2.putText(
            frame,
            "TACTICAL VIEW",
            (
                panel_x + padding,
                panel_y + self.s(25)
            ),
            self.font,
            self.font_scale(0.55),
            self.text_color,
            max(1, self.s(1)),
            cv2.LINE_AA
        )

        # Minimap placement
        map_x = panel_x + padding

        map_y = (
            panel_y
            + header_height
            + padding
        )

        # Insert minimap into video frame
        frame[
            map_y:map_y + map_height,
            map_x:map_x + map_width
        ] = minimap

        return frame

    def render_video(self, video_frames, tracks,
                     team_ball_control, fps,
                     show_stats=True,
                     selected_players=None):

        if selected_players is None:
            selected_players = []

        output_frames = []

        for frame_num, frame in enumerate(video_frames):

            frame = frame.copy()

            self.update_scale(frame)

            players = tracks["players"][frame_num]
            referees = tracks["referees"][frame_num]
            balls = tracks["ball"][frame_num]

            # Draw players
            for player_id, player in players.items():

                bbox = player["bbox"]
                team_id = player.get("team", 0)

                display_stats = (
                    show_stats
                    and (
                        player_id in selected_players
                        or player.get("has_ball", False)
                    )
                )

                self.draw_player_marker(
                    frame,
                    bbox,
                    player_id,
                    team_id,
                    show_id=not display_stats
                )

                if display_stats:

                    self.draw_player_stats(
                        frame,
                        bbox,
                        player_id,
                        team_id,
                        player.get("speed"),
                        player.get("distance")
                    )

                # Highlight player controlling the ball
                if player.get("has_ball", False):

                    x1, y1, x2, y2 = map(int, bbox)

                    x = (x1 + x2) // 2

                    cv2.circle(
                        frame,
                        (x, y1 - 15),
                        6,
                        self.get_team_color(team_id),
                        -1,
                        cv2.LINE_AA
                    )

            # Draw referees
            for referee in referees.values():

                self.draw_referee_marker(
                    frame, referee["bbox"]
                )

            # Draw ball
            for ball in balls.values():

                self.draw_ball_marker(
                    frame, ball["bbox"]
                )

            # Draw possession panel
            self.draw_possession_panel(
                frame,
                frame_num,
                team_ball_control
            )

            # Draw match header
            self.draw_match_header(
                frame,
                frame_num,
                fps
            )

            output_frames.append(frame)

            self.draw_tactical_minimap(
                frame,
                players,
                referees,
                balls,
                frame_num,
                fps
            )

            if (frame_num + 1) % 100 == 0:

                print(
                    f"Rendering: {frame_num + 1}"
                    f"/{len(video_frames)} frames"
                )

        return output_frames