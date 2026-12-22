import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from common import *

def render_passing(data):
    heading('EVENT INTELLIGENCE','Passing Analytics','Explore candidate passes, player connections and turnovers.')
    raw=report('pass_events.csv','tactical_reports')
    turns=report('turnover_events.csv','tactical_reports')
    if not has(raw,'from_player','to_player','from_team','to_team'):
        st.info('No pass candidate rows or required columns available.'); table(turns); return
    raw=numeric(raw,'from_player','to_player','from_team','to_team','distance_m','start_time_s','end_time_s','start_x','start_y','end_x','end_y')
    options={'Both teams':0,'Team 1':1,'Team 2':2}
    team=options[st.radio('Team',list(options),horizontal=True,key='passing_team')]
    df=team_rows(raw,team,'from_team') if team else raw.copy()
    c=st.columns(3)
    c[0].metric('Pass candidates',len(df))
    c[1].metric('Mean distance',fmt(df.distance_m.mean(),' m') if 'distance_m' in df else 'N/A')
    c[2].metric('Turnover candidates',len(team_rows(turns,team,'from_team')) if team and 'from_team' in turns else len(turns) if not team else 'N/A')
    t1,t2,t3,t4=st.tabs(['Passing network','Pass map','Player contributions','Events'])
    with t1:
        st.subheader('Observed passing connections')
        m=movement(); fig=pitch(); count=0
        if not m.empty:
            pos=m.groupby(['team','player_id'])[['x_m','y_m']].mean()
            edges=df.groupby(['from_team','to_team','from_player','to_player']).size().reset_index(name='count')
            nodes=set()
            for r in edges.itertuples():
                a=(r.from_team,r.from_player); b=(r.to_team,r.to_player)
                if a not in pos.index or b not in pos.index: continue
                x,y=pos.loc[a]; u,v=pos.loc[b]; color=COLORS.get(r.from_team,COLORS[0]); count+=1; nodes.update([a,b])
                fig.add_annotation(x=u,y=v,ax=x,ay=y,xref='x',yref='y',axref='x',ayref='y',showarrow=True,arrowhead=3,arrowsize=1.2,arrowwidth=min(8,1+r.count),arrowcolor=color,text='')
                fig.add_trace(go.Scatter(x=[(x+u)/2],y=[(y+v)/2],mode='markers',marker=dict(size=9,color=color),text=[f'{int(r.from_player)} → {int(r.to_player)}: {r.count}'],hoverinfo='text',showlegend=False))
            for t,p in sorted(nodes):
                x,y=pos.loc[(t,p)]; fig.add_trace(go.Scatter(x=[x],y=[y],mode='markers+text',text=[str(int(p))],textposition='middle center',textfont=dict(color='#111827'),marker=dict(size=23,color=COLORS.get(t,COLORS[0])),showlegend=False))
        if count: chart(fig,500,True)
        else: st.info('No connections with matching position history.')
        st.caption('Nodes use mean observed positions, not verified formations. Arrows show detected candidates.')
        gallery([p for p in images('*.png') if 'passing' in str(p).lower() and 'network' in str(p).lower()],'pass_network_gallery')
    with t2:
        fig=pitch(); valid=0
        if has(df,'start_x','start_y','end_x','end_y'):
            for r in df.dropna(subset=['start_x','start_y','end_x','end_y']).itertuples():
                if not (0<=r.start_x<=105 and 0<=r.end_x<=105 and 0<=r.start_y<=68 and 0<=r.end_y<=68): continue
                color=COLORS.get(r.from_team,COLORS[0]); valid+=1
                fig.add_annotation(x=r.end_x,y=r.end_y,ax=r.start_x,ay=r.start_y,xref='x',yref='y',axref='x',ayref='y',showarrow=True,arrowhead=3,arrowcolor=color,text='')
                fig.add_trace(go.Scatter(x=[r.start_x],y=[r.start_y],mode='markers',marker=dict(color=color,size=9),text=[f'{r.from_player} → {r.to_player}'],hoverinfo='text',showlegend=False))
        if valid: chart(fig,500,True)
        else: st.info('No valid on-pitch pass coordinates.')
    with t3:
        made=df.groupby(['from_team','from_player']).size().rename('made').reset_index().rename(columns={'from_team':'team','from_player':'player_id'})
        received=df.groupby(['to_team','to_player']).size().rename('received').reset_index().rename(columns={'to_team':'team','to_player':'player_id'})
        stats=made.merge(received,on=['team','player_id'],how='outer').fillna({'made':0,'received':0})
        table(stats.sort_values('made',ascending=False)); download(stats,'filtered_passing_contributions.csv')
        table(report('passing_combinations.csv','tactical_reports'))
    with t4:
        table(df); download(df,'filtered_pass_events.csv')
        st.subheader('Event timeline')
        if has(df,'start_time_s','end_time_s'):
            fig=go.Figure()
            for i,r in enumerate(df.dropna(subset=['start_time_s','end_time_s']).itertuples()):
                fig.add_trace(go.Scatter(x=[r.start_time_s,r.end_time_s],y=[str(i+1)]*2,mode='lines+markers',line=dict(width=5,color=COLORS.get(r.from_team,COLORS[0])),name=f'{r.from_player} → {r.to_player}'))
            fig.update_xaxes(title='Time (s)'); fig.update_yaxes(title='Candidate'); chart(fig)
        st.subheader('Turnovers'); table(team_rows(turns,team,'from_team') if team else turns)
    st.warning('Candidates are not verified passes. Completion rates cannot be inferred from these events alone.')
