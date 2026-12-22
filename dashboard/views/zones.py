import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from common import *

def zone_map(values,unit,scale='Greens',limit=None):
    fig=pitch()
    for z in range(1,19):
        row,col=divmod(z-1,6); x0=col*17.5; y0=row*68/3
        val=values.get(z,np.nan)
        label=fmt(val,unit) if pd.notna(val) else 'N/A'
        fig.add_annotation(x=x0+8.75,y=y0+68/6,text=f'Z{z}<br>{label}',showarrow=False,font=dict(color='white',size=11))
    z=np.array([values.get(i,np.nan) for i in range(1,19)],dtype=float).reshape(3,6)
    fig.add_trace(go.Heatmap(x=np.arange(6)*17.5+8.75,y=np.arange(3)*68/3+68/6,z=z,colorscale=scale,zmin=0,zmax=limit,opacity=.72,xgap=2,ygap=2,hoverongaps=False,colorbar=dict(title=unit or 'Value')))
    chart(fig,500,True)

def render_zones(data):
    heading('SPATIAL INTELLIGENCE','Pitch Zone Analysis','Inspect the existing 6 × 3 pitch grid and observed player presence.')
    occ=report('team_zone_occupancy.csv','tactical_reports'); poss=report('zone_possession.csv','tactical_reports'); dom=report('zone_dominance.csv','tactical_reports'); passes=report('zone_passing.csv','tactical_reports'); players=report('player_zone_occupancy.csv','tactical_reports')
    tabs=st.tabs(['Team occupancy','Ball possession','Relative presence','Zone passing','Player zones'])
    with tabs[0]:
        t=st.radio('Team',[1,2],horizontal=True,format_func=lambda x:f'Team {x}',key='zone_team')
        d=numeric(team_rows(occ,t),'zone_id','occupancy_pct')
        if has(d,'zone_id','occupancy_pct'): zone_map(d.set_index('zone_id').occupancy_pct.to_dict(),'%',limit=100)
        else: st.info('Occupancy report unavailable.')
        table(d); download(d,'team_zone_selection.csv')
    with tabs[1]:
        options={'Team 1':'team_1_possession_s','Team 2':'team_2_possession_s','Unknown':'unknown_possession_s'}
        col=options[st.selectbox('Possession category',list(options))]
        d=numeric(poss,'zone_id',col)
        if has(d,'zone_id',col): zone_map(d.set_index('zone_id')[col].to_dict(),' s','Blues')
        else: st.info('Zone possession unavailable.')
        table(d)
    with tabs[2]:
        d=numeric(dom,'zone_id','team_1_share_pct')
        if has(d,'zone_id','team_1_share_pct'): zone_map(d.set_index('zone_id').team_1_share_pct.to_dict(),'%','RdBu',100)
        table(d); st.caption('Team 1 share of classified player samples; not territorial control. Missing zones remain N/A.')
        gallery(images('combined_zone_dominance.png'),'zone_dominance_image')
    with tabs[3]:
        d=numeric(passes,'from_zone','to_zone','pass_count')
        if has(d,'from_zone','to_zone','pass_count'):
            t=st.radio('Passing team',[1,2],horizontal=True,key='zone_pass_team'); d=team_rows(d,t)
            if not d.empty:
                matrix=d.pivot_table(index='from_zone',columns='to_zone',values='pass_count',aggfunc='sum',fill_value=0)
                fig=go.Figure(go.Heatmap(z=matrix.values,x=matrix.columns,y=matrix.index,colorscale='Blues')); fig.update_xaxes(title='Destination zone'); fig.update_yaxes(title='Origin zone'); chart(fig)
        table(d)
    with tabs[4]:
        if has(players,'player_id','zone_id','occupancy_pct'):
            p=st.selectbox('Tracking ID',sorted(players.player_id.dropna().unique()))
            d=numeric(players[players.player_id==p],'zone_id','occupancy_pct')
            zone_map(d.set_index('zone_id').occupancy_pct.to_dict(),'%',limit=100); table(d); download(d,'player_zone_selection.csv')
        else: st.info('Player zone report unavailable.')
    st.caption('Grid numbering follows the current row-major 6-column × 3-row backend. Pitch dimensions are assumed 105 × 68 m.')
