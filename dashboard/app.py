import streamlit as st
from styles import apply_styles
from data_loader import load_match_data
from views.overview import render_overview
from views.player_analytics import render_player_analytics
from views.team_tactics import render_team_tactics
from views.passing import render_passing
from views.zones import render_zones
from views.footage import render_footage
from views.quality import render_quality
from views.reports import render_reports
from views.backend import render_backend

st.set_page_config(page_title='Football Intelligence',page_icon='⚽',layout='wide',initial_sidebar_state='expanded')
apply_styles()
PAGES={
    'Match Overview':('📊',render_overview),
    'Player Analytics':('👤',render_player_analytics),
    'Team Tactics':('🎯',render_team_tactics),
    'Passing Analysis':('🔀',render_passing),
    'Zone Analysis':('🗺️',render_zones),
    'Match Footage':('🎥',render_footage),
    'Data Quality':('🛡️',render_quality),
    'Reports':('📁',render_reports),
    'Backend Integration':('⚙️',render_backend),
}
with st.sidebar:
    st.markdown('<div class="brand-title">⚽ Football Intelligence</div><div class="brand-subtitle">AI-Powered Tactical Analytics</div>',unsafe_allow_html=True)
    st.divider()
    page=st.radio('WORKSPACE',list(PAGES),format_func=lambda p:f'{PAGES[p][0]}  {p}')
    st.divider()
    if st.button('Refresh Analytics',use_container_width=True): st.rerun()
    st.caption('Version 0.3 | Local development prototype')
    st.caption('Unvalidated tracking and spatial estimates')
PAGES[page][1](load_match_data())
