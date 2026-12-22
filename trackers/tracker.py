from ultralytics import YOLO
import supervision as sv
import pickle
import os
import numpy as np
import pandas as pd
import cv2
import sys

sys.path.append('.../')

from utils import get_centre_of_bbox, get_bbox_width,get_foot_position


class Tracker:
    def __init__(self,model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()  # Initialize the tracker


    def add_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']

                    if object == 'ball':
                        position = get_centre_of_bbox(bbox)
                    else:
                        position = get_foot_position(bbox)

                    tracks[object][frame_num][track_id]['position'] = position



    def interpolate_ball_positions(self, ball_positions):
        ball_positions = [x.get(1,{}).get("bbox",[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions


    def detect_frames(self, frames):
        batch_size=20
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i + batch_size], conf=0.1)
            detections += detections_batch 
            
        return detections

    def get_object_tracks(self, frames,read_from_stub=False,stub_path=None):



        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            return tracks

        detections = self.detect_frames(frames)

        tracks = {
            "players" :[],
            "referees" : [],
            "ball" : [],
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names 
            cls_names_inv = {v: k for k, v in cls_names.items()}  # Invert the class names dictionary
        

            detection_supervision = sv.Detections.from_ultralytics(detection)

            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_names[class_id]=="Goalkeeper":
                    detection_supervision.class_id[object_ind] = cls_names_inv["player"]

            #Track objects

            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]

                if cls_id == cls_names_inv["player"]:
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}

                if cls_id == cls_names_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            best_ball_confidence = -1
            best_ball_bbox = None

            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                confidence = frame_detection[2]
                cls_id = frame_detection[3]

                if cls_id == cls_names_inv["ball"]:
                    if confidence > best_ball_confidence:
                        best_ball_confidence = confidence
                        best_ball_bbox = bbox

            if best_ball_bbox is not None:
                tracks["ball"][frame_num][1] = {
                    "bbox": best_ball_bbox,
                    "confidence": float(best_ball_confidence)
                }

        if stub_path is not None:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)

        return tracks
    
    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])
        x_center, _ = get_centre_of_bbox(bbox)

        color = tuple(map(int, color))

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(40, 15),
            angle=0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_AA
        )

        if track_id is not None:
            rectangle_width = 40
            rectangle_height = 20

            x1_rect = x_center - rectangle_width // 2
            x2_rect = x_center + rectangle_width // 2
            y1_rect = y2 + 5
            y2_rect = y1_rect + rectangle_height

            cv2.rectangle(
                frame,
                (x1_rect, y1_rect),
                (x2_rect, y2_rect),
                color,
                cv2.FILLED
            )

            text = str(track_id)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1

            text_size, _ = cv2.getTextSize(
                text, font, font_scale, thickness
            )

            text_x = x_center - text_size[0] // 2
            text_y = y1_rect + (
                rectangle_height + text_size[1]
            ) // 2

            brightness = (
                0.114 * color[0]
                + 0.587 * color[1]
                + 0.299 * color[2]
            )

            text_color = (0, 0, 0) if brightness > 128 else (255, 255, 255)

            cv2.putText(
                frame,
                text,
                (text_x, text_y),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA
            )

        return frame

    def draw_triangle(self, frame, bbox, color):


        y=int(bbox[1])
        x,_ = get_centre_of_bbox(bbox)

        triangle_points = np.array([[x, y], [x - 10, y - 20], [x + 10, y - 20],])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0,0,0), 2)

        return frame

    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        overlay = frame.copy()

        cv2.rectangle(
            overlay, (1350, 820), (1900, 990),
            (255, 255, 255), -1
        )

        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

        possession = team_ball_control[:frame_num + 1]

        team_1_frames = np.sum(possession == 1)
        team_2_frames = np.sum(possession == 2)
        unknown_frames = np.sum(possession == 0)

        total_frames = len(possession)

        team_1 = team_1_frames / total_frames * 100
        team_2 = team_2_frames / total_frames * 100
        unknown = unknown_frames / total_frames * 100

        cv2.putText(
            frame, f"Team 1 Control: {team_1:.2f}%",
            (1400, 860), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 0), 2
        )

        cv2.putText(
            frame, f"Team 2 Control: {team_2:.2f}%",
            (1400, 910), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 0), 2
        )

        cv2.putText(
            frame, f"Unassigned: {unknown:.2f}%",
            (1400, 960), cv2.FONT_HERSHEY_SIMPLEX,
            1, (0, 0, 0), 2
        )

        return frame
    
    def draw_annotations(self, video_frames, tracks,team_ball_control):
        output_video_frames = []

        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()

            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]

            for track_id, player in player_dict.items():
                color = player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

                if player.get('has_ball',False):
                    frame = self.draw_triangle(frame,player['bbox'],(0,225,0))

            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))


            for track_id, ball in ball_dict.items():
                
                frame = self.draw_triangle(frame, ball["bbox"], (0, 0, 255))

            frame = self.draw_team_ball_control(frame,frame_num,team_ball_control)
        # Add the processed frame to the output list
            output_video_frames.append(frame)

        return output_video_frames
 