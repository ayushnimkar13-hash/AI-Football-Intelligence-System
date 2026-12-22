from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'analytics_output'
COLORS = {0:'#64748B',1:'#4ADE80',2:'#60A5FA'}

def report(name, folder=None):
    base = OUT / folder if folder else OUT
    direct = base / name
    matches = [direct] if direct.is_file() else sorted(base.rglob(name))
    if not matches:
        return pd.DataFrame()
    if len(matches)>1:
        st.warning(f'Multiple copies of {name}; using {matches[0].relative_to(ROOT)}. Check report freshness.')
    try:
        return pd.read_csv(matches[0])
    except (OSError, ValueError, UnicodeError, pd.errors.ParserError) as exc:
        st.warning(f'Cannot read {name}: {exc}')
        return pd.DataFrame()

def has(df, *cols):
    return not df.empty and set(cols).issubset(df.columns)

def numeric(df, *cols):
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors='coerce').replace([np.inf,-np.inf],np.nan)
    return df

def team_rows(df, team, column='team'):
    return df[pd.to_numeric(df[column],errors='coerce')==team].copy() if column in df else df.iloc[:0].copy()

def fmt(value, suffix='', digits=1):
    try:
        value=float(value)
        return f'{value:.{digits}f}{suffix}' if np.isfinite(value) else 'N/A'
    except (TypeError,ValueError):
        return 'N/A'

def heading(label,title,description):
    st.markdown(f'<div class="section-label">{label}</div>',unsafe_allow_html=True)
    st.title(title)
    st.caption(description)

def chart(fig, height=360, pitch=False):
    fig.update_layout(height=height, paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#CBD5E1',margin=dict(l=30,r=30,t=30,b=30))
    if pitch:
        fig.update_xaxes(range=[-3,108],visible=False)
        fig.update_yaxes(range=[71,-3],visible=False,scaleanchor='x',scaleratio=1)
    else:
        fig.update_xaxes(gridcolor='#334155')
        fig.update_yaxes(gridcolor='#334155')
    st.plotly_chart(fig,use_container_width=True,config={'displaylogo':False})

def pitch():
    fig=go.Figure()
    line=dict(color='#D1FAE5',width=1.5)
    fig.add_shape(type='rect',x0=0,y0=0,x1=105,y1=68,line=line,fillcolor='#24583C',layer='below')
    fig.add_shape(type='line',x0=52.5,x1=52.5,y0=0,y1=68,line=line)
    fig.add_shape(type='circle',x0=43.35,x1=61.65,y0=24.85,y1=43.15,line=line)
    for x0,x1,y0,y1 in [(0,16.5,13.84,54.16),(88.5,105,13.84,54.16),(0,5.5,24.84,43.16),(99.5,105,24.84,43.16)]:
        fig.add_shape(type='rect',x0=x0,x1=x1,y0=y0,y1=y1,line=line)
    return fig

def table(df):
    if df.empty: st.info('No rows available for this selection.')
    else: st.dataframe(df,hide_index=True,use_container_width=True)

def download(df,name):
    if not df.empty:
        st.download_button('Download '+name,data=df.to_csv(index=False).encode('utf-8'),file_name=name,mime='text/csv',key='download_'+name)

def images(pattern):
    return sorted(OUT.rglob(pattern))

def gallery(paths,key):
    if not paths:
        st.info('No matching exported images found.'); return
    p=st.selectbox('Choose visualisation',paths,format_func=lambda p:str(p.relative_to(OUT)),key=key)
    st.image(str(p),use_container_width=True)

def movement():
    df=report('player_movement_history.csv','csv_reports')
    if not has(df,'frame','team','player_id','x_m','y_m'): return pd.DataFrame()
    df=numeric(df,'frame','team','player_id','x_m','y_m','timestamp_s')
    return df.dropna(subset=['frame','team','player_id','x_m','y_m']).loc[lambda d:d.x_m.between(0,105)&d.y_m.between(0,68)]
