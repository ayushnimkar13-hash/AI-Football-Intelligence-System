import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from common import *

def render_team_tactics(data):
    heading('COLLECTIVE INTELLIGENCE','Team Tactical Analytics','Inspect observed shape, centroid movement and coverage.')
    team=st.radio('Team',[1,2],format_func=lambda t:f'Team {t}',horizontal=True,key='team_tactics_team')
    m=team_rows(movement(),team); summary=team_rows(report('team_shape_summary.csv','tactical_reports'),team)
    row=summary.iloc[0] if not summary.empty else pd.Series(dtype=float)
    for col,(label,key,unit) in zip(st.columns(4),[('Mean width','average_team_width_m',' m'),('Mean length','average_team_length_m',' m'),('Hull area','average_convex_hull_area_m2',' m²'),('Compactness','average_compactness_radius_m',' m')]): col.metric(label,fmt(row.get(key),unit))
    tabs=st.tabs(['Interactive shape','Shape history','Centroids','Heatmaps & coverage'])
    with tabs[0]:
        if not m.empty:
            counts=m.groupby('frame').player_id.nunique(); frames=counts[counts>=5].index.tolist()
            if frames:
                frame=st.select_slider('Video frame',options=frames,key='shape_frame') if len(frames)>1 else frames[0]
                d=m[m.frame==frame].drop_duplicates('player_id'); pts=d[['x_m','y_m']].to_numpy(); center=pts.mean(axis=0); fig=pitch()
                import cv2
                hull=cv2.convexHull(pts.astype('float32')).reshape(-1,2)
                if len(hull)>=3:
                    hull=np.vstack([hull,hull[0]]); fig.add_trace(go.Scatter(x=hull[:,0],y=hull[:,1],mode='lines',fill='toself',line=dict(color=COLORS[team]),name='Observed hull'))
                fig.add_trace(go.Scatter(x=d.x_m,y=d.y_m,mode='markers+text',text=d.player_id.astype(int).astype(str),textposition='middle center',textfont=dict(color='#111827'),marker=dict(size=23,color=COLORS[team]),name='Track IDs'))
                fig.add_trace(go.Scatter(x=[center[0]],y=[center[1]],mode='markers',marker=dict(color='#FACC15',size=14,symbol='diamond'),name='Centroid')); chart(fig,500,True)
                st.caption(f'Frame {int(frame)} · {len(d)} visible IDs · width {np.ptp(pts[:,1]):.1f} m · length {np.ptp(pts[:,0]):.1f} m')
            else: st.info('No frame with at least five valid classified tracking IDs.')
        else: st.info('Movement history unavailable.')
        st.warning('Observed shape is not a verified team formation.')
    with tabs[1]:
        history=report('team_shape_history.csv','tactical_reports')
        if history.empty: history=report('team_shape_statistics.csv','tactical_reports')
        d=team_rows(history,team); opts=[c for c in ['team_width_m','team_length_m','width_m','length_m','convex_hull_area_m2','compactness_radius_m','bounding_area_m2'] if c in d]
        if opts and has(d,'timestamp_s'):
            metric=st.selectbox('Metric',opts); d=numeric(d,'timestamp_s',metric).sort_values('timestamp_s'); vals=d[metric]
            if 'valid_shape' in d: vals=vals.where(d.valid_shape.astype(str).str.lower().isin(['true','1','1.0']))
            fig=go.Figure(go.Scatter(x=d.timestamp_s,y=vals,mode='lines',connectgaps=False,line=dict(color=COLORS[team]))); fig.update_xaxes(title='Time (s)'); fig.update_yaxes(title=metric); chart(fig); download(d,'team_shape_selection.csv')
        else: st.info('Shape history unavailable; showing exported images if present.')
        gallery([p for p in images('*.png') if 'shape' in str(p).lower() and f'team_{team}' in p.stem],'shape_gallery')
    with tabs[2]:
        d=report('team_centroid_history.csv','tactical_reports')
        if d.empty: d=report('team_centroids.csv','tactical_reports')
        d=team_rows(d,team)
        if has(d,'centroid_x','centroid_y','timestamp_s'):
            if 'valid_centroid' in d: d=d[d.valid_centroid.astype(str).str.lower().isin(['true','1','1.0'])]
            fig=pitch(); fig.add_trace(go.Scatter(x=d.centroid_x,y=d.centroid_y,mode='markers',marker=dict(color=d.timestamp_s,colorscale='Turbo',showscale=True,colorbar=dict(title='Time (s)')))); chart(fig,500,True)
        gallery(images('combined_centroid_movement.png'),'centroid_gallery')
        sep=report('centroid_separation.csv','tactical_reports'); col=next((c for c in ['centroid_distance_m','centroid_separation_m','separation_m','distance_m'] if c in sep),None)
        if col and has(sep,'timestamp_s'):
            fig=go.Figure(go.Scatter(x=sep.timestamp_s,y=sep[col],mode='lines',connectgaps=False)); fig.update_yaxes(title='Separation (m)'); chart(fig)
    with tabs[3]:
        gallery(images(f'team_{team}_heatmap.png'),'team_heatmap_gallery'); table(report('team_shape_summary.csv','tactical_reports'))
        if not m.empty:
            count=m.groupby('frame').player_id.nunique(); fig=go.Figure(go.Scatter(x=count.index,y=count.values,mode='lines',line=dict(color=COLORS[team]))); fig.update_xaxes(title='Frame'); fig.update_yaxes(title='Visible IDs with valid coordinates'); chart(fig)
        st.caption('Coverage and spatial measurements are not independently validated.')
