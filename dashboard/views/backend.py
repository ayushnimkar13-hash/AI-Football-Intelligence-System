import sys, json
from pathlib import Path
import streamlit as st
from common import ROOT,OUT,heading,report,table

def render_backend(data):
    heading('LOCAL PIPELINE','Backend Integration','Isolated runs, backend diagnostics and manual validation.')
    st.warning('Use the local terminal to process footage. Existing analytics remain untouched by isolated runs. New clips require compatible manual pitch calibration and white/green kits.')
    st.code(f'& "{sys.executable}" run_match.py',language='powershell')
    st.caption('Run from the main project directory. Each run has its own reports, cache, footage and dashboard. Check pipeline.log before trusting results.')
    runs=ROOT/'match_runs'
    options=sorted(runs.glob('*/run_manifest.json'),reverse=True) if runs.exists() else []
    if options:
        selected=st.selectbox('Inspect isolated run',options,format_func=lambda p:p.parent.name)
        st.json(json.loads(selected.read_text()))
        log=selected.parent/'pipeline.log'
        if log.exists():
            with log.open('rb') as f:
                f.seek(max(0,log.stat().st_size-20000)); st.code(f.read().decode('utf-8',errors='replace'))
        st.code(f'Set-Location "{selected.parent}"\n& "{sys.executable}" -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8502',language='powershell')
    st.subheader('Refinement reports in this workspace')
    for name in ('track_segments.csv','role_candidates.csv','motion_rejections.csv','formation_candidates.csv','frame_jersey_votes.csv'):
        with st.expander(name):
            df=report(name,'tracking_quality'); table(df)
            if not df.empty: st.download_button('Download '+name,df.to_csv(index=False),name,'text/csv',key='backend_'+name)
    st.info('Formation candidates are withheld unless complete classified lineups and attack direction are available. Automatic pitch calibration, true identity recovery and validated accuracy remain research tasks.')
