
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

from data_loader import (
    ANALYTICS_DIR,
    PLAYER_DIR,
    TACTICAL_DIR,
    QUALITY_DIR,
    ZONE_DIR,
    load_csv,
    display_image
)


TEAM_COLORS = {
    0: "#64748B",
    1: "#4ADE80",
    2: "#60A5FA"
}


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def format_value(value, unit="", decimals=2):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.{decimals}f} {unit}".strip()


def configure_chart(fig, height=350):

    fig.update_layout(
        height=height,

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#CBD5E1"
        ),

        margin=dict(
            l=20,
            r=20,
            t=20,
            b=20
        ),

        xaxis=dict(
            gridcolor="#334155"
        ),

        yaxis=dict(
            gridcolor="#334155"
        ),

        hovermode="closest"
    )

    return fig


# --------------------------------------------------
# Player selection
# --------------------------------------------------

def select_player(players):

    col1, col2 = st.columns(2)

    with col1:

        team_filter = st.selectbox(
            "Select Team",
            [
                "All Teams",
                "Team 1",
                "Team 2",
                "Unknown"
            ],
            key="player_team_filter"
        )

    filtered = players.copy()

    if team_filter != "All Teams":

        team_id = {
            "Team 1": 1,
            "Team 2": 2,
            "Unknown": 0
        }[team_filter]

        filtered = filtered[
            filtered["team"] == team_id
        ]

    if filtered.empty:

        st.info("No players available for this team.")

        return None

    player_ids = sorted(
        filtered["player_id"].unique().tolist()
    )

    with col2:

        player_id = st.selectbox(
            "Select Player",
            player_ids,

            format_func=lambda value: (
                f"Player {value}"
            ),

            key="selected_player"
        )

    return filtered[
        filtered["player_id"] == player_id
    ].iloc[0]


# --------------------------------------------------
# Player profile
# --------------------------------------------------

def render_player_profile(player):

    player_id = int(player["player_id"])
    team_id = int(player["team"])

    color = TEAM_COLORS.get(
        team_id,
        "#64748B"
    )

    team_name = (
        f"Team {team_id}"
        if team_id != 0
        else "Unknown Team"
    )

    st.markdown(
        f"""
<div style="background:#162233; padding:24px; border-radius:12px; border-left:5px solid {color}; margin-bottom:20px;">
<div style="color:{color}; font-size:12px; font-weight:700; letter-spacing:2px;">PLAYER PROFILE</div>
<div style="font-size:32px; font-weight:750; color:#F8FAFC; margin-top:5px;">Player {player_id}</div>
<div style="color:#94A3B8; margin-top:8px;">{team_name} | Tracking ID {player_id}</div>
</div>
        """,
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Maximum Speed",
        format_value(
            player.get("max_speed_kmh"),
            "km/h"
        )
    )

    c2.metric(
        "Average Speed",
        format_value(
            player.get("average_speed_kmh"),
            "km/h"
        )
    )

    c3.metric(
        "Distance Covered",
        format_value(
            player.get("total_distance_m"),
            "m"
        )
    )

    c4.metric(
        "Sprint Count",
        format_value(
            player.get("sprint_count"),
            decimals=0
        )
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observed Time",
        format_value(
            player.get("observed_time_s"),
            "s"
        )
    )

    c2.metric(
        "High-Speed Distance",
        format_value(
            player.get("high_speed_distance_m"),
            "m"
        )
    )

    c3.metric(
        "Sprint Duration",
        format_value(
            player.get("sprint_duration_s"),
            "s"
        )
    )

    c4.metric(
        "Position Coverage",
        format_value(
            player.get("position_coverage_pct"),
            "%"
        )
    )


# --------------------------------------------------
# Player heatmap
# --------------------------------------------------

def render_player_heatmap(player_id):

    st.subheader("Player Heatmap")

    filename = f"player_{player_id}_heatmap.png"

    matches = sorted(
        ANALYTICS_DIR.rglob(filename)
    )

    if matches:

        display_image(matches[0])

        st.caption(
            "Spatial distribution of estimated "
            "player positions throughout the footage."
        )

    else:

        st.info(
            "No heatmap available for this tracking ID."
        )


# --------------------------------------------------
# Movement history loader
# --------------------------------------------------

def load_player_movement(player_id):

    movement = load_csv(
        PLAYER_DIR / "player_movement_history.csv"
    )

    if movement.empty:
        return pd.DataFrame()

    if "player_id" not in movement.columns:
        return pd.DataFrame()

    selected = movement[
        movement["player_id"] == player_id
    ].copy()

    if "frame" in selected.columns:

        selected = selected.sort_values(
            "frame"
        )

    return selected


# --------------------------------------------------
# Speed chart
# --------------------------------------------------

def render_speed_chart(movement, team_id):

    st.subheader("Speed Over Time")

    required = {
        "timestamp_s",
        "speed_kmh"
    }

    if (
        movement.empty
        or not required.issubset(movement.columns)
    ):

        st.info("Speed history unavailable.")
        return

    color = TEAM_COLORS.get(
        team_id,
        "#64748B"
    )

    speed = pd.to_numeric(
        movement["speed_kmh"],
        errors="coerce"
    )

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(
            x=movement["timestamp_s"],
            y=speed,

            mode="lines",
            name="Estimated Speed",

            line=dict(
                color=color,
                width=2
            ),

            connectgaps=False,

            hovertemplate=(
                "Time: %{x:.2f}s"
                "<br>Speed: %{y:.2f} km/h"
                "<extra></extra>"
            )
        )
    )

    fig.add_hline(
        y=19.8,

        line_dash="dash",
        line_color="#FBBF24",

        annotation_text="High-speed threshold"
    )

    fig.add_hline(
        y=25.2,

        line_dash="dash",
        line_color="#F87171",

        annotation_text="Sprint threshold"
    )

    configure_chart(fig)

    fig.update_xaxes(
        title="Time (seconds)"
    )

    fig.update_yaxes(
        title="Speed (km/h)",
        rangemode="tozero"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# --------------------------------------------------
# Distance chart
# --------------------------------------------------

def render_distance_chart(movement, team_id):

    st.subheader("Cumulative Distance")

    required = {
        "timestamp_s",
        "distance_m"
    }

    if (
        movement.empty
        or not required.issubset(movement.columns)
    ):

        st.info("Distance history unavailable.")
        return

    fig = go.Figure()

    fig.add_trace(

        go.Scatter(

            x=movement["timestamp_s"],

            y=pd.to_numeric(
                movement["distance_m"],
                errors="coerce"
            ),

            mode="lines",

            fill="tozeroy",

            line=dict(
                color=TEAM_COLORS.get(
                    team_id,
                    "#64748B"
                ),
                width=2
            ),

            connectgaps=False,

            hovertemplate=(
                "Time: %{x:.2f}s"
                "<br>Distance: %{y:.2f} m"
                "<extra></extra>"
            )
        )
    )

    configure_chart(fig)

    fig.update_xaxes(
        title="Time (seconds)"
    )

    fig.update_yaxes(
        title="Distance (m)",
        rangemode="tozero"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )


# --------------------------------------------------
# Interactive pitch movement map
# --------------------------------------------------

def render_movement_map(movement, team_id):

    st.subheader("Player Movement Map")

    required = {
        "timestamp_s",
        "x_m",
        "y_m"
    }

    if (
        movement.empty
        or not required.issubset(movement.columns)
    ):

        st.info("Spatial movement data unavailable.")
        return

    movement = movement.copy()

    movement["x_m"] = pd.to_numeric(
        movement["x_m"],
        errors="coerce"
    )

    movement["y_m"] = pd.to_numeric(
        movement["y_m"],
        errors="coerce"
    )

    valid = movement.dropna(
        subset=["x_m", "y_m"]
    )

    if valid.empty:

        st.info("No valid player coordinates.")
        return

    pitch_length = 105
    pitch_width = 68

    fig = go.Figure()

    # Pitch boundary

    fig.add_shape(
        type="rect",
        x0=0,
        y0=0,
        x1=pitch_length,
        y1=pitch_width,

        line=dict(
            color="white",
            width=2
        ),

        fillcolor="#24583C",
        layer="below"
    )

    # Halfway line

    fig.add_shape(
        type="line",
        x0=52.5,
        x1=52.5,
        y0=0,
        y1=68,
        line=dict(color="white")
    )

    # Centre circle

    fig.add_shape(
        type="circle",
        x0=52.5 - 9.15,
        x1=52.5 + 9.15,
        y0=34 - 9.15,
        y1=34 + 9.15,
        line=dict(color="white")
    )

    # Penalty areas

    for x0, x1 in [
        (0, 16.5),
        (88.5, 105)
    ]:

        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=13.84,
            y1=54.16,
            line=dict(color="white")
        )

    # Goal areas

    for x0, x1 in [
        (0, 5.5),
        (99.5, 105)
    ]:

        fig.add_shape(
            type="rect",
            x0=x0,
            x1=x1,
            y0=24.84,
            y1=43.16,
            line=dict(color="white")
        )

    # Movement coordinates

    fig.add_trace(

        go.Scatter(

            x=movement["x_m"],
            y=movement["y_m"],

            mode="markers",

            name="Player Position",

            marker=dict(

                size=5,

                color=movement["timestamp_s"],

                colorscale="Turbo",

                showscale=True,

                colorbar=dict(
                    title="Time (s)"
                )
            ),

            customdata=movement["timestamp_s"],

            hovertemplate=(
                "X: %{x:.2f} m"
                "<br>Y: %{y:.2f} m"
                "<br>Time: %{customdata:.2f}s"
                "<extra></extra>"
            )
        )
    )

    first = valid.iloc[0]
    last = valid.iloc[-1]

    fig.add_trace(

        go.Scatter(
            x=[first["x_m"]],
            y=[first["y_m"]],

            mode="markers+text",

            text=["START"],
            textposition="top center",

            marker=dict(
                size=13,
                color="#FFFFFF",
                symbol="circle-open"
            ),

            name="Start"
        )
    )

    fig.add_trace(

        go.Scatter(
            x=[last["x_m"]],
            y=[last["y_m"]],

            mode="markers+text",

            text=["END"],
            textposition="bottom center",

            marker=dict(
                size=13,
                color="#FACC15"
            ),

            name="End"
        )
    )

    configure_chart(
        fig,
        height=480
    )

    fig.update_xaxes(
        range=[-2, 107],
        visible=False
    )

    fig.update_yaxes(
        range=[70, -2],
        visible=False,
        scaleanchor="x",
        scaleratio=1
    )

    fig.update_layout(
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.caption(
        "Each point represents an estimated "
        "player position. Colour represents time."
    )


# --------------------------------------------------
# Passing statistics
# --------------------------------------------------

def render_player_passing(player_id):

    st.subheader("Passing Performance")

    passing = load_csv(
        TACTICAL_DIR /
        "player_passing_statistics.csv"
    )

    if passing.empty or "player_id" not in passing.columns:

        st.info("Passing statistics unavailable.")
        return

    selected = passing[
        passing["player_id"] == player_id
    ]

    if selected.empty:

        st.info(
            "No passing report for this tracking ID."
        )
        return

    row = selected.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Pass Candidates Made",
        format_value(
            row.get("passes_made"),
            decimals=0
        )
    )

    c2.metric(
        "Pass Candidates Received",
        format_value(
            row.get("passes_received"),
            decimals=0
        )
    )

    c3.metric(
        "Average Pass Distance",
        format_value(
            row.get("average_pass_distance_m"),
            "m"
        )
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Passing Distance",
        format_value(
            row.get("total_pass_distance_m"),
            "m"
        )
    )

    c2.metric(
        "Possession Lost Candidates",
        format_value(
            row.get("possession_lost"),
            decimals=0
        )
    )

    c3.metric(
        "Possession Gained Candidates",
        format_value(
            row.get("possession_gained"),
            decimals=0
        )
    )

    st.caption(
        "Passing events are algorithmically detected "
        "candidates, not manually verified events."
    )


# --------------------------------------------------
# Player zone occupancy
# --------------------------------------------------

def render_player_zones(player_id):

    st.subheader("Pitch Zone Occupancy")

    zones = load_csv(
        ZONE_DIR / "player_zone_occupancy.csv"
    )

    required = {
        "player_id",
        "zone_id",
        "occupancy_pct",
        "time_in_zone_s"
    }

    if (
        zones.empty
        or not required.issubset(zones.columns)
    ):

        st.info("Zone occupancy unavailable.")
        return

    selected = zones[
        zones["player_id"] == player_id
    ].copy()

    if selected.empty:

        st.info(
            "No zone data for this tracking ID."
        )
        return

    selected = selected.sort_values(
        "zone_id"
    )

    fig = go.Figure(

        go.Bar(

            x=[
                f"Z{zone}"
                for zone in selected["zone_id"]
            ],

            y=selected["occupancy_pct"],

            marker=dict(
                color=selected["occupancy_pct"],
                colorscale="Greens"
            ),

            customdata=selected["time_in_zone_s"],

            hovertemplate=(
                "%{x}"
                "<br>Occupancy: %{y:.2f}%"
                "<br>Observed time: %{customdata:.2f}s"
                "<extra></extra>"
            )
        )
    )

    configure_chart(fig)

    fig.update_xaxes(
        title="Pitch Zone"
    )

    fig.update_yaxes(
        title="Occupancy (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.dataframe(

        selected.nlargest(
            5,
            "occupancy_pct"
        )[
            [
                "zone_id",
                "occupancy_pct",
                "time_in_zone_s"
            ]
        ],

        hide_index=True,
        use_container_width=True
    )


# --------------------------------------------------
# Individual tracking quality
# --------------------------------------------------

def render_player_quality(player):

    st.subheader("Player Data Quality")

    player_id = int(player["player_id"])

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Position Coverage",
        format_value(
            player.get("position_coverage_pct"),
            "%"
        )
    )

    c2.metric(
        "Speed Coverage",
        format_value(
            player.get("speed_coverage_pct"),
            "%"
        )
    )

    c3.metric(
        "Quality Status",
        str(
            player.get("quality_status", "N/A")
        )
    )

    classification = load_csv(
        QUALITY_DIR /
        "team_classification_confidence.csv"
    )

    if (
        not classification.empty
        and "player_id" in classification.columns
    ):

        selected = classification[
            classification["player_id"] == player_id
        ]

        if not selected.empty:

            row = selected.iloc[0]

            st.metric(
                "Team Voting Confidence",
                format_value(
                    row.get("confidence_pct"),
                    "%"
                )
            )

    jumps = load_csv(
        QUALITY_DIR /
        "position_jump_candidates.csv"
    )

    if "player_id" in jumps.columns:

        selected_jumps = jumps[
            jumps["player_id"] == player_id
        ]

        st.metric(
            "Position Jump Candidates",
            len(selected_jumps)
        )

        if not selected_jumps.empty:

            st.warning(
                "Suspicious position jumps detected. "
                "Speed and distance estimates may be inaccurate."
            )

    diagnostic_path = (
        QUALITY_DIR
        / "jersey_diagnostics"
        / f"player_{player_id}_jersey.png"
    )

    if diagnostic_path.exists():

        st.markdown("**Jersey Classification Diagnostics**")

        display_image(diagnostic_path)

    st.caption(
        "Coverage qualification does not establish "
        "measurement accuracy or identity consistency."
    )


# --------------------------------------------------
# Main player analytics page
# --------------------------------------------------

def render_player_analytics(data):

    st.markdown(
        '<div class="section-label">'
        'INDIVIDUAL PERFORMANCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Player Analytics")

    st.caption(
        "Explore individual performance, "
        "movement and tactical contributions."
    )

    players = load_csv(
        PLAYER_DIR / "all_player_statistics.csv"
    )

    if players.empty:

        players = data["player_stats"].copy()

    if players.empty:

        st.warning("Player statistics unavailable.")
        return

    required = {
        "player_id",
        "team"
    }

    if not required.issubset(players.columns):

        st.warning("Invalid player report format.")
        return

    player = select_player(players)

    if player is None:
        return

    player_id = int(player["player_id"])
    team_id = int(player["team"])

    render_player_profile(player)

    movement = load_player_movement(
        player_id
    )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Physical Performance",
            "Spatial Analysis",
            "Passing & Zones",
            "Data Quality"
        ]
    )

    with tab1:

        with st.container(border=True):

            render_speed_chart(
                movement,
                team_id
            )

        with st.container(border=True):

            render_distance_chart(
                movement,
                team_id
            )

    with tab2:

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                render_player_heatmap(
                    player_id
                )

        with col2:

            with st.container(border=True):

                render_movement_map(
                    movement,
                    team_id
                )

    with tab3:

        with st.container(border=True):

            render_player_passing(
                player_id
            )

        with st.container(border=True):

            render_player_zones(
                player_id
            )

    with tab4:

        with st.container(border=True):

            render_player_quality(
                player
            )

    st.divider()

    if not movement.empty:

        st.download_button(

            label="Download Player Movement Data",

            data=movement.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                f"player_{player_id}_movement.csv"
            ),

            mime="text/csv"
        )

    st.caption(
        "Performance values are estimates associated "
        "with tracking IDs, not verified player identities."
    )
