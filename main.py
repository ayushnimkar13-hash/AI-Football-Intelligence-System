from utils import read_video, save_video
from trackers import Tracker
import cv2
import numpy as np
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
from camera_movement_estimater import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_and_distance_estimator import SpeedAndDistance_Estimator
from graphics import GraphicsRenderer
from player_analytics import PlayerAnalytics
from tactical_intelligence import TacticalIntelligence
from tracking_quality import TrackingQuality
import zipfile
from pathlib import Path




def main():
    video_path = r"D:\Football Analysis Project\Input_videos\vid_1.mp4"

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Could not determine video FPS")

    video_frames = read_video(video_path)

    print("Video FPS:", fps)
    print("Input video frames:", len(video_frames))


    
    tracker = Tracker("D:\\Football Analysis Project\\training\\runs\\detect\\train-2\\weights\\best.pt")

    tracks = tracker.get_object_tracks(
    video_frames,
    read_from_stub=True,
    stub_path="D:\\Football Analysis Project\\stubs\\tracks.pkl"
)
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])
    tracker.add_position_to_tracks(tracks)

    camera_movement_estimator = CameraMovementEstimator(video_frames [0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames,
        read_from_stub=False,
        stub_path='stubs/camera_movement_v2.pkl'
    )

    camera_movement_estimator.add_adjust_positions_to_tracks(tracks,camera_movement_per_frame)


    view_transformer = ViewTransformer()
    view_transformer.add_transformed_position_to_tracks(tracks)


    

    speed_and_distance_estimator = SpeedAndDistance_Estimator(frame_rate=fps)
    # Motion metrics calculated after track refinement.

    # Improved temporal team classification


    # Improved jersey color calibration
    # and temporal team classification

    team_assigner = TeamAssigner()

    team_assigner.calibrate_team_colors(
        video_frames,
        tracks
    )

    team_classification_report = (
        team_assigner.assign_teams_temporally(
            video_frames,
            tracks
        )
    )

    team_assigner.save_jersey_diagnostics(
        video_frames,
        tracks,
        team_classification_report
    )

    print("\nCLASSIFICATION DISTRIBUTION")

    print(
        team_classification_report["final_team"]
        .value_counts()
        .sort_index()
    )

    print("\nUNKNOWN PLAYERS")

    print(
        team_classification_report[
            team_classification_report["final_team"] == 0
        ].to_string(index=False)
    )








    # BACKEND_UPGRADE_HOOK_V1
    from backend_upgrade import refine_tracks
    team_classification_report = refine_tracks(video_frames, tracks, team_assigner, tracker, fps)
    player_assigner = PlayerBallAssigner()
    team_ball_control = []

    for frame_num, player_tracks in enumerate(tracks['players']):

        ball_info = tracks['ball'][frame_num].get(1)

        if ball_info is None:
            team_ball_control.append(0)
            continue

        ball_bbox = ball_info['bbox']

        if not np.all(np.isfinite(ball_bbox)):
            team_ball_control.append(0)
            continue

        assigned_player = player_assigner.assign_ball_to_player(
            player_tracks, ball_bbox
        )

        if assigned_player != -1:
            player_tracks[assigned_player]['has_ball'] = True

            team = player_tracks[assigned_player]['team']
            team_ball_control.append(team)

        else:
            team_ball_control.append(0)

    team_ball_control = np.array(team_ball_control)

        # Extract individual player analytics
    player_analytics = PlayerAnalytics(fps)

    player_history = (
        player_analytics.extract_player_history(tracks)
    )

    player_analytics.save_player_heatmaps()
    player_analytics.save_team_heatmaps()
    player_statistics = (
        player_analytics.calculate_all_player_statistics()
    )


    qualified_players, excluded_players = (
        player_analytics.filter_player_statistics(
            player_statistics
        )
    )

    print("\nPLAYER DATA QUALITY REPORT\n")

    print(f"Total tracking IDs: {len(player_statistics)}")

    print(f"Qualified IDs: {len(qualified_players)}")

    print(f"Excluded IDs: {len(excluded_players)}")

    print("\nQUALIFIED PLAYER STATISTICS\n")

    print(
        qualified_players.to_string(index=False)
    )

    average_positions = (
        player_analytics.calculate_average_positions(
            qualified_players
        )
    )

    print("\nAVERAGE PLAYER POSITIONS\n")

    print(average_positions.to_string(index=False))

    player_analytics.save_average_position_maps(
        average_positions
    )

    player_analytics.export_statistics(
        player_statistics,
        qualified_players,
        excluded_players,
        average_positions
    )

    player_analytics.export_movement_history()
    tactical_intelligence = TacticalIntelligence(fps)

    possession_events = (
        tactical_intelligence.extract_possession_events(
            tracks
        )
    )

    possession_summary = (
        tactical_intelligence.summarize_possession()
    )

    print("\nPOSSESSION EVENTS SUMMARY\n")

    if possession_summary is not None:

        for key, value in possession_summary.items():

            print(f"{key}: {value}")

    tactical_intelligence.export_possession_events()
    pass_events = tactical_intelligence.detect_passes(
        tracks
    )

    print("\nPASS DETECTION RESULTS\n")

    print(f"Potential completed passes: {len(pass_events)}")

    print(
        f"Potential turnovers: "
        f"{len(tactical_intelligence.turnover_events)}"
    )

    if pass_events:

        for event in pass_events:

            print(
                f"Player {event['from_player']} "
                f"-> Player {event['to_player']} | "
                f"Team {event['from_team']} | "
                f"Distance: {event['distance_m']} m | "
                f"Time: {event['start_time_s']} s"
            )

    tactical_intelligence.export_pass_events()

    player_passing_stats = (
        tactical_intelligence.calculate_player_passing_statistics(tracks)
    )

    print("\nPLAYER PASSING STATISTICS\n")

    active_players = player_passing_stats[
        (
            player_passing_stats["passes_made"]
            + player_passing_stats["passes_received"]
            + player_passing_stats["possession_lost"]
            + player_passing_stats["possession_gained"]
        ) > 0
    ]

    print(active_players.to_string(index=False))

    passing_combinations = (
        tactical_intelligence.calculate_passing_combinations()
    )

    print("\nPASSING COMBINATIONS\n")

    print(passing_combinations.to_string(index=False))



    

    team_passing_stats = (
        tactical_intelligence.calculate_team_passing_statistics()
    )

    print("\nTEAM PASSING STATISTICS\n")

    print(team_passing_stats.to_string(index=False))

    tactical_intelligence.export_passing_statistics(
        player_passing_stats,
        team_passing_stats,
        passing_combinations
    )

    tactical_intelligence.save_passing_networks(
        tracks,
        player_passing_stats,
        passing_combinations
    )


    # Team centroid analysis

    centroid_history = (
        tactical_intelligence.calculate_team_centroids(
            tracks
        )
    )

    centroid_separation = (
        tactical_intelligence.calculate_centroid_separation(
            centroid_history
        )
    )

    centroid_summary = (
        tactical_intelligence.summarize_team_centroids(
            centroid_history
        )
    )

    print("\nTEAM CENTROID SUMMARY\n")

    print(centroid_summary.to_string(index=False))

    valid_separation = centroid_separation[
        centroid_separation["valid_separation"]
    ]

    print("\nCENTROID SEPARATION STATISTICS\n")

    print("Total frames:", len(centroid_separation))
    print("Valid frames:", len(valid_separation))

    if not valid_separation.empty:

        print(
            f"Average separation: "
            f"{valid_separation['centroid_distance_m'].mean():.2f} m"
        )

        print(
            f"Minimum separation: "
            f"{valid_separation['centroid_distance_m'].min():.2f} m"
        )

        print(
            f"Maximum separation: "
            f"{valid_separation['centroid_distance_m'].max():.2f} m"
        )

    else:

        print("Insufficient valid centroid data.")

    tactical_intelligence.save_centroid_movement_maps(
        centroid_history
    )

    tactical_intelligence.export_centroid_statistics(
        centroid_history,
        centroid_separation,
        centroid_summary
    )


    # Team shape and compactness analysis

    shape_history = (
        tactical_intelligence.calculate_team_shape(
            tracks
        )
    )

    shape_summary = (
        tactical_intelligence.summarize_team_shape(
            shape_history
        )
    )

    print("\nTEAM SHAPE SUMMARY\n")

    display_columns = [
        "team",
        "valid_frames",
        "shape_coverage_pct",
        "average_team_length_m",
        "average_team_width_m",
        "average_bounding_area_m2",
        "average_convex_hull_area_m2",
        "average_compactness_radius_m"
    ]

    print(
        shape_summary[display_columns].to_string(
            index=False
        )
    )

    tactical_intelligence.save_team_shape_maps(
        tracks,
        shape_history
    )

    tactical_intelligence.save_team_shape_charts(
        shape_history
    )

    tactical_intelligence.export_team_shape_statistics(
        shape_history,
        shape_summary
    )


    # Pitch zone analysis

    player_zone_occupancy = (
        tactical_intelligence.calculate_player_zone_occupancy(
            tracks
        )
    )

    team_zone_occupancy = (
        tactical_intelligence.calculate_team_zone_occupancy(
            player_zone_occupancy
        )
    )

    zone_possession = (
        tactical_intelligence.calculate_zone_possession(
            tracks
        )
    )

    zone_passing = (
        tactical_intelligence.calculate_zone_passing()
    )

    zone_dominance = (
        tactical_intelligence.calculate_zone_dominance(
            team_zone_occupancy
        )
    )

    print("\nTOP TEAM OCCUPANCY ZONES\n")

    for team_id in [1, 2]:

        team_zones = team_zone_occupancy[
            team_zone_occupancy["team"] == team_id
        ]

        top_zones = team_zones[
            team_zones["samples"] > 0
        ].nlargest(
            3,
            "occupancy_pct"
        )

        print(f"\nTeam {team_id}")

        print(
            top_zones.to_string(
                index=False
            )
        )

    print("\nZONE PASSING STATISTICS\n")

    print(
        zone_passing.to_string(
            index=False
        )
    )

    print("\nZONE DOMINANCE\n")

    print(
        zone_dominance.to_string(
            index=False
        )
    )

    tactical_intelligence.export_zone_analysis(
        player_zone_occupancy,
        team_zone_occupancy,
        zone_possession,
        zone_passing,
        zone_dominance
    )

    # Tracking quality analysis

    tracking_quality = TrackingQuality(fps)

    tracking_quality_summary = (
        tracking_quality.run_quality_analysis(
            tracks
        )
    )


    print("Total player IDs:", len(player_history))

    for player_id, history in player_history.items():

        print(
            f"Player {player_id}: "
            f"{len(history)} recorded frames"
        )




    
    # Professional graphics rendering
    graphics_renderer = GraphicsRenderer()

    output_video_frames = graphics_renderer.render_video(
        video_frames,
        tracks,
        team_ball_control,
        fps,
        show_stats=True,
        selected_players=[12, 18]
    )

    print("Rendered frames:", len(output_video_frames))

    save_video(
        output_video_frames,
        r"D:\Football Analysis Project\Output_videos\output_video_v2.avi",
        fps
    )

    print("V2 video saved successfully!")
    

if __name__ == "__main__":
    main()

    # Tracking quality analysis

