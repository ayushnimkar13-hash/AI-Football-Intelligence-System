
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from data_loader import (
    TACTICAL_DIR,
    get_value,
    display_image,
    calculate_possession
)


TEAM_1_COLOR = "#4ADE80"
TEAM_2_COLOR = "#60A5FA"
UNKNOWN_COLOR = "#64748B"


# --------------------------------------------------
# Duration formatting
# --------------------------------------------------

def format_duration(seconds):

    if seconds is None or pd.isna(seconds):
        return "N/A"

    seconds = int(round(seconds))

    minutes = seconds // 60
    remaining = seconds % 60

    return f"{minutes:02d}:{remaining:02d}"


# --------------------------------------------------
# KPI cards
# --------------------------------------------------

def render_kpi_cards(data, possession_stats):

    quality = data["quality"]

    total_ids = get_value(
        quality,
        "total_unique_tracking_ids"
    )

    duration = (
        possession_stats["total_time"]
        if possession_stats is not None
        else None
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Video Duration",
        format_duration(duration)
    )

    col2.metric(
        "Tracking IDs",
        int(total_ids)
        if total_ids is not None
        else "N/A"
    )

    col3.metric(
        "Pass Candidates",
        len(data["passes"])
        if "event_type" in data["passes"].columns
        else "N/A"
    )

    col4.metric(
        "Turnover Candidates",
        len(data["turnovers"])
        if "event_type" in data["turnovers"].columns
        else "N/A"
    )


# --------------------------------------------------
# Ball possession chart
# --------------------------------------------------

def render_possession_chart(possession_stats):

    st.subheader("Ball Possession")

    if possession_stats is None:

        st.info("Possession data unavailable.")
        return

    labels = [
        "Team 1",
        "Team 2",
        "Unknown"
    ]

    values = [
        possession_stats["team_1_time"],
        possession_stats["team_2_time"],
        possession_stats["unknown_time"]
    ]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.72,
                sort=False,

                marker=dict(
                    colors=[
                        TEAM_1_COLOR,
                        TEAM_2_COLOR,
                        UNKNOWN_COLOR
                    ],

                    line=dict(
                        color="#0B1220",
                        width=3
                    )
                ),

                textinfo="percent",

                hovertemplate=(
                    "%{label}<br>"
                    "%{value:.2f} seconds"
                    "<br>%{percent}"
                    "<extra></extra>"
                )
            )
        ]
    )

    fig.add_annotation(
        text=(
            f"<b>{possession_stats['total_time']:.0f}s</b>"
            "<br>Analysed time"
        ),
        x=0.5,
        y=0.5,
        showarrow=False,

        font=dict(
            size=19,
            color="white"
        )
    )

    fig.update_layout(
        height=340,

        margin=dict(
            l=10,
            r=10,
            t=10,
            b=10
        ),

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#CBD5E1"
        ),

        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.05
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Team 1",
        f"{possession_stats['team_1_pct']:.1f}%"
    )

    c2.metric(
        "Team 2",
        f"{possession_stats['team_2_pct']:.1f}%"
    )

    c3.metric(
        "Unknown",
        f"{possession_stats['unknown_pct']:.1f}%"
    )

    st.caption(
        "Unknown possession is retained "
        "rather than assigned to either team."
    )


# --------------------------------------------------
# Team comparison
# --------------------------------------------------

def render_team_comparison(data):

    st.subheader("Team Comparison")

    shape = data["team_shape"]

    passing = data["team_passing"]

    metric_options = {

        "Team Width": (
            "average_team_width_m",
            "m",
            shape
        ),

        "Team Length": (
            "average_team_length_m",
            "m",
            shape
        ),

        "Convex Hull Area": (
            "average_convex_hull_area_m2",
            "m²",
            shape
        ),

        "Compactness Radius": (
            "average_compactness_radius_m",
            "m",
            shape
        ),

        "Pass Candidates": (
            "total_passes",
            "",
            passing
        )
    }

    metric = st.selectbox(
        "Select comparison metric",
        list(metric_options.keys()),
        key="overview_comparison_metric"
    )

    column, unit, source = metric_options[metric]

    if (
        source.empty
        or column not in source.columns
        or "team" not in source.columns
    ):

        st.info("Comparison data unavailable.")
        return

    labels = []
    values = []
    colors = []

    for team_id, color in [
        (1, TEAM_1_COLOR),
        (2, TEAM_2_COLOR)
    ]:

        selected = source[
            source["team"] == team_id
        ]

        value = get_value(
            selected,
            column
        )

        if value is None:
            continue

        labels.append(
            f"Team {team_id}"
        )

        values.append(
            float(value)
        )

        colors.append(color)

    if not values:

        st.info("No valid team values.")
        return

    fig = go.Figure(

        go.Bar(
            x=values,
            y=labels,
            orientation="h",

            marker=dict(
                color=colors
            ),

            text=[
                f"{value:.2f} {unit}"
                for value in values
            ],

            textposition="outside",

            hovertemplate=(
                "%{y}<br>%{x:.2f} "
                + unit
                + "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        height=290,

        margin=dict(
            l=10,
            r=80,
            t=20,
            b=15
        ),

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#CBD5E1"
        ),

        xaxis=dict(
            showgrid=False,
            zeroline=False,
            range=[
                0,
                max(max(values) * 1.3, 1)
            ]
        ),

        yaxis=dict(
            showgrid=False,
            autorange="reversed"
        ),

        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )

    if len(values) == 2:

        difference = abs(
            values[0] - values[1]
        )

        st.metric(
            "Difference Between Teams",
            f"{difference:.2f} {unit}"
        )

    st.caption(
        "Calculated from estimated visible "
        "player positions and event candidates."
    )


# --------------------------------------------------
# Tactical overview maps
# --------------------------------------------------

def render_tactical_maps():

    st.subheader("Tactical Overview")

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown(
                "**Centroid Movement**"
            )

            display_image(
                TACTICAL_DIR
                / "centroid_maps"
                / "combined_centroid_movement.png"
            )

            st.caption(
                "Collective movement of visible players."
            )

    with col2:

        with st.container(border=True):

            st.markdown(
                "**Zone Presence**"
            )

            display_image(
                TACTICAL_DIR
                / "zone_analysis"
                / "combined_zone_dominance.png"
            )

            st.caption(
                "Relative observed player presence "
                "across 18 tactical zones."
            )


# --------------------------------------------------
# Top player performance
# --------------------------------------------------

def render_top_players(data):

    st.subheader("Player Performance")

    players = data["player_stats"].copy()

    if players.empty:

        st.info("Player statistics unavailable.")
        return

    required_columns = {
        "player_id",
        "team"
    }

    if not required_columns.issubset(
        players.columns
    ):

        st.info("Required player columns unavailable.")
        return

    metrics = {

        "Maximum Speed": (
            "max_speed_kmh",
            "km/h"
        ),

        "Distance Covered": (
            "total_distance_m",
            "m"
        ),

        "Average Speed": (
            "average_speed_kmh",
            "km/h"
        ),

        "Sprint Count": (
            "sprint_count",
            "sprints"
        )
    }

    c1, c2 = st.columns(2)

    with c1:

        team_filter = st.selectbox(
            "Filter team",
            [
                "All Teams",
                "Team 1",
                "Team 2",
                "Unknown"
            ],
            key="overview_player_team"
        )

    with c2:

        selected_metric = st.selectbox(
            "Rank players by",
            list(metrics.keys()),
            key="overview_player_metric"
        )

    if team_filter != "All Teams":

        team_id = {
            "Team 1": 1,
            "Team 2": 2,
            "Unknown": 0
        }[team_filter]

        players = players[
            players["team"] == team_id
        ].copy()

    metric, unit = metrics[
        selected_metric
    ]

    if metric not in players.columns:

        st.info("Selected metric unavailable.")
        return

    players[metric] = pd.to_numeric(
        players[metric],
        errors="coerce"
    )

    players = players.dropna(
        subset=[metric]
    ).nlargest(
        5,
        metric
    )

    if players.empty:

        st.info("No qualifying player data.")
        return

    colors = [
        {
            1: TEAM_1_COLOR,
            2: TEAM_2_COLOR,
            0: UNKNOWN_COLOR
        }.get(
            team,
            UNKNOWN_COLOR
        )

        for team in players["team"]
    ]

    fig = go.Figure(

        go.Bar(
            x=players[metric],

            y=[
                f"Player {player_id}"
                for player_id in players["player_id"]
            ],

            orientation="h",

            marker=dict(
                color=colors
            ),

            text=[
                f"{value:.2f} {unit}"
                for value in players[metric]
            ],

            textposition="outside",

            hovertemplate=(
                "%{y}<br>%{x:.2f} "
                + unit
                + "<extra></extra>"
            )
        )
    )

    maximum = float(
        players[metric].max()
    )

    fig.update_layout(
        height=320,

        margin=dict(
            l=10,
            r=100,
            t=10,
            b=10
        ),

        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(
            color="#CBD5E1"
        ),

        yaxis=dict(
            autorange="reversed"
        ),

        xaxis=dict(
            showgrid=False,
            range=[
                0,
                max(maximum * 1.3, 1)
            ]
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False
        }
    )

    st.caption(
        "Top five coverage-qualified tracking IDs. "
        "These performance estimates require validation."
    )


# --------------------------------------------------
# Tracking quality
# --------------------------------------------------

def render_tracking_quality(data):

    st.subheader("Tracking Quality")

    quality = data["quality"]

    classification = data["classification"]

    total_frames = get_value(
        quality,
        "total_frames"
    )

    jump_frames = get_value(
        quality,
        "frames_with_position_jumps"
    )

    jump_candidates = get_value(
        quality,
        "position_jump_candidates"
    )

    invalid_pct = get_value(
        quality,
        "invalid_player_count_pct"
    )

    jump_pct = None

    if (
        total_frames is not None
        and total_frames > 0
        and jump_frames is not None
    ):

        jump_pct = (
            jump_frames / total_frames * 100
        )

    unknown_ids = None

    if (
        not classification.empty
        and "final_team" in classification.columns
    ):

        unknown_ids = int(
            (
                classification["final_team"] == 0
            ).sum()
        )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Frames With Jumps",
        f"{jump_pct:.1f}%"
        if jump_pct is not None
        else "N/A"
    )

    c2.metric(
        "Jump Candidates",
        int(jump_candidates)
        if jump_candidates is not None
        else "N/A"
    )

    c3.metric(
        "Invalid Player Counts",
        f"{invalid_pct:.1f}%"
        if invalid_pct is not None
        else "N/A"
    )

    c4.metric(
        "Unknown Team IDs",
        unknown_ids
        if unknown_ids is not None
        else "N/A"
    )

    if jump_pct is not None and jump_pct > 10:

        st.warning(
            "High positional error indicators detected. "
            "Movement and tactical metrics require validation."
        )

    if invalid_pct is not None and invalid_pct > 0:

        st.warning(
            "Excessive player counts detected in "
            "some frames."
        )

    if unknown_ids is not None and unknown_ids > 0:

        st.info(
            f"{unknown_ids} tracking IDs have "
            "unresolved team assignments."
        )


# --------------------------------------------------
# Main Match Overview page
# --------------------------------------------------

def render_overview(data):

    st.markdown(
        '<div class="section-label">'
        'MATCH INTELLIGENCE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Match Overview")

    st.markdown(
        '<div class="dashboard-subtitle">'
        'Performance insights, spatial intelligence '
        'and tactical analysis'
        '</div>',
        unsafe_allow_html=True
    )

    possession_stats = calculate_possession(
        data["possession"]
    )

    # KPI cards

    render_kpi_cards(
        data,
        possession_stats
    )

    st.divider()

    # Possession and team comparison

    col1, col2 = st.columns([1, 1])

    with col1:

        with st.container(border=True):

            render_possession_chart(
                possession_stats
            )

    with col2:

        with st.container(border=True):

            render_team_comparison(
                data
            )

    st.divider()

    # Tactical visualisations

    render_tactical_maps()

    st.divider()

    # Player performance

    with st.container(border=True):

        render_top_players(data)

    st.divider()

    # Tracking quality indicators

    render_tracking_quality(data)

    st.divider()

    st.caption(
        "Football Intelligence System | "
        "Development Prototype v0.2"
    )
