import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from common import *

def render_quality(data):
    heading('VALIDATION WORKSPACE','Data Quality','Investigate tracking warnings instead of hiding unreliable measurements.')
    q=report('tracking_quality_summary.csv','tracking_quality'); c=report('team_classification_confidence.csv','tracking_quality'); counts=report('player_count_history.csv','tracking_quality'); jumps=report('position_jump_candidates.csv','tracking_quality'); duplicates=report('duplicate_candidates.csv','tracking_quality'); consistency=report('team_consistency.csv','tracking_quality')
    row=q.iloc[0] if not q.empty else pd.Series(dtype=float)
    cols=st.columns(4)
    for col,label,key,suffix in zip(cols,['Tracking IDs','Jump candidates','Invalid count frames','Duplicate candidates'],['total_unique_tracking_ids','position_jump_candidates','invalid_player_count_pct','duplicate_candidates'],['','','%','']): col.metric(label,fmt(row.get(key),suffix,1 if suffix else 0))
    st.warning('These are heuristic quality indicators, not ground-truth accuracy metrics. Zero invalid counts does not prove correct tracking.')
    t1,t2,t3,t4=st.tabs(['Player counts','Jersey confidence','Position jumps','Identity & duplicates'])
    with t1:
        if has(counts,'timestamp_s'):
            fig=go.Figure()
            for col,label,color in [('team_1_count','Team 1',COLORS[1]),('team_2_count','Team 2',COLORS[2]),('unknown_team_count','Unknown',COLORS[0]),('total_players','Total','#FBBF24')]:
                if col in counts: fig.add_trace(go.Scatter(x=counts.timestamp_s,y=counts[col],name=label,mode='lines',line=dict(color=color),connectgaps=False))
            fig.update_xaxes(title='Time (s)'); fig.update_yaxes(title='Visible tracking IDs'); chart(fig)
        table(counts); download(counts,'player_count_history.csv')
    with t2:
        if has(c,'player_id','confidence_pct','final_team'):
            c=numeric(c,'confidence_pct','final_team','player_id').sort_values('confidence_pct')
            fig=go.Figure(go.Bar(x=c.player_id.astype(str),y=c.confidence_pct,marker_color=[COLORS.get(t,COLORS[0]) for t in c.final_team])); fig.update_xaxes(title='Tracking ID',type='category'); fig.update_yaxes(title='Vote confidence (%)',range=[0,100]); chart(fig)
            st.metric('Unresolved team IDs',int((c.final_team==0).sum()))
            table(c); download(c,'team_classification_confidence.csv')
        gallery([p for p in images('*jersey.*') if p.suffix.lower() in {'.png','.jpg','.webp'}],'quality_jersey_gallery')
    with t3:
        if has(jumps,'timestamp_s','estimated_speed_kmh','player_id'):
            ids=['All']+sorted(jumps.player_id.dropna().unique().tolist()); selected=st.selectbox('Tracking ID',ids,key='quality_jump_id'); d=jumps if selected=='All' else jumps[jumps.player_id==selected]
            fig=go.Figure(go.Scatter(x=d.timestamp_s,y=d.estimated_speed_kmh,mode='markers',text=d.player_id,hovertemplate='Track %{text}<br>%{x:.2f}s<br>%{y:.1f} km/h<extra></extra>')); fig.update_xaxes(title='Time (s)'); fig.update_yaxes(title='Raw implied speed (km/h)'); chart(fig); table(d); download(d,'filtered_position_jumps.csv')
        else: table(jumps)
    with t4:
        st.subheader('Team consistency'); table(consistency)
        st.subheader('Duplicate candidates'); table(duplicates)
        st.caption('Cached team labels can conceal ID switches; inspect jersey diagnostics and original footage.')
    st.subheader('Full summary'); table(q)
