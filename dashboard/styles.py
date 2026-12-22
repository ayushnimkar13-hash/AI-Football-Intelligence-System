
import streamlit as st


def apply_styles():

    st.markdown(
        """
        <style>

        .stApp {
            background-color: #0B1220;
        }

        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2rem;
            max-width: 1600px;
        }

        [data-testid="stSidebar"] {
            background-color: #111B2C;
            border-right: 1px solid #243247;
        }

        [data-testid="stSidebar"]
        [role="radiogroup"] {
            gap: 8px;
        }

        [data-testid="stSidebar"]
        [data-testid="stMarkdownContainer"] p {
            font-size: 14px;
        }

        h1 {
            font-size: 2.2rem !important;
            font-weight: 750 !important;
            letter-spacing: -1px;
        }

        h2 {
            font-size: 1.5rem !important;
            font-weight: 650 !important;
        }

        h3 {
            font-size: 1.15rem !important;
        }

        [data-testid="stMetric"] {
            background-color: #162233;
            border: 1px solid #27354A;
            padding: 20px;
            border-radius: 12px;
        }

        [data-testid="stMetricLabel"] {
            color: #94A3B8;
        }

        [data-testid="stMetricValue"] {
            font-size: 30px;
            font-weight: 700;
        }

        [data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }

        .dashboard-subtitle {
            color: #94A3B8;
            font-size: 15px;
            margin-bottom: 20px;
        }

        .section-label {
            color: #4ADE80;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 2px;
            margin-bottom: 8px;
        }

        .brand-title {
            color: #F8FAFC;
            font-size: 22px;
            font-weight: 750;
        }

        .brand-subtitle {
            color: #94A3B8;
            font-size: 12px;
            margin-top: 5px;
        }

        hr {
            border-color: #253247;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }

        </style>
        """,
        unsafe_allow_html=True
    )
