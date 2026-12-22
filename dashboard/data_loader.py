
from pathlib import Path
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent.parent

ANALYTICS_DIR = PROJECT_DIR / "analytics_output"

TACTICAL_DIR = ANALYTICS_DIR / "tactical_reports"

PLAYER_DIR = ANALYTICS_DIR / "csv_reports"

QUALITY_DIR = ANALYTICS_DIR / "tracking_quality"

ZONE_DIR = TACTICAL_DIR / "zone_analysis"


def load_csv(path):

    path = Path(path)

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        OSError
    ):
        return pd.DataFrame()


def load_match_data():

    return {

        "quality": load_csv(
            QUALITY_DIR / "tracking_quality_summary.csv"
        ),

        "classification": load_csv(
            QUALITY_DIR / "team_classification_confidence.csv"
        ),

        "possession": load_csv(
            TACTICAL_DIR / "possession_events.csv"
        ),

        "passes": load_csv(
            TACTICAL_DIR / "pass_events.csv"
        ),

        "turnovers": load_csv(
            TACTICAL_DIR / "turnover_events.csv"
        ),

        "team_shape": load_csv(
            TACTICAL_DIR / "team_shape_summary.csv"
        ),

        "team_passing": load_csv(
            TACTICAL_DIR / "team_passing_statistics.csv"
        ),

        "player_stats": load_csv(
            PLAYER_DIR / "qualified_player_statistics.csv"
        ),

        "centroid_summary": load_csv(
            TACTICAL_DIR / "team_centroid_summary.csv"
        ),

        "centroid_separation": load_csv(
            TACTICAL_DIR / "centroid_separation.csv"
        )
    }


def get_value(dataframe, column, default=None):

    if dataframe.empty:
        return default

    if column not in dataframe.columns:
        return default

    value = dataframe.iloc[0][column]

    if pd.isna(value):
        return default

    return value


def display_image(path):

    path = Path(path)

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )

    else:

        st.info(
            f"Report unavailable: {path.name}"
        )


def calculate_possession(possession):

    if possession.empty:
        return None

    required = {
        "team",
        "duration_s",
        "valid_possession"
    }

    if not required.issubset(possession.columns):
        return None

    durations = pd.to_numeric(
        possession["duration_s"],
        errors="coerce"
    ).fillna(0).clip(lower=0)

    total_time = durations.sum()

    if total_time <= 0:
        return None

    valid = (
        possession["valid_possession"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "1.0"])
    )

    team_1_time = durations[
        valid & (possession["team"] == 1)
    ].sum()

    team_2_time = durations[
        valid & (possession["team"] == 2)
    ].sum()

    unknown_time = max(
        0,
        total_time - team_1_time - team_2_time
    )

    return {
        "total_time": float(total_time),
        "team_1_time": float(team_1_time),
        "team_2_time": float(team_2_time),
        "unknown_time": float(unknown_time),
        "team_1_pct": team_1_time / total_time * 100,
        "team_2_pct": team_2_time / total_time * 100,
        "unknown_pct": unknown_time / total_time * 100
    }
