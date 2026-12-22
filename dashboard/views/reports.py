import streamlit as st
import pandas as pd
import io
import zipfile
from common import OUT, ROOT, heading

def render_reports(data):
    heading('EXPORT WORKSPACE','Reports','Browse and download the existing analytical outputs.')
    files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.suffix.lower() in {'.csv','.png','.jpg','.webp','.json','.txt'} and p.resolve().is_relative_to(OUT.resolve()))
    if not files: st.info('No exported reports found.'); return
    folders=sorted({p.relative_to(OUT).parts[0] if len(p.relative_to(OUT).parts)>1 else 'Root' for p in files})
    folder=st.selectbox('Report category',['All']+folders); search=st.text_input('Search reports')
    shown=[p for p in files if (folder=='All' or (p.relative_to(OUT).parts[0] if len(p.relative_to(OUT).parts)>1 else 'Root')==folder) and search.lower() in str(p.relative_to(OUT)).lower()]
    st.metric('Matching reports',len(shown))
    if not shown: return
    p=st.selectbox('Preview report',shown,format_func=lambda p:str(p.relative_to(OUT)))
    if p.suffix.lower()=='.csv':
        try: st.dataframe(pd.read_csv(p),hide_index=True,use_container_width=True)
        except (OSError,ValueError) as exc: st.warning(str(exc))
    elif p.suffix.lower() in {'.png','.jpg','.webp'}: st.image(str(p),use_container_width=True)
    else: st.code(p.read_text(encoding='utf-8',errors='replace')[:20000])
    st.download_button('Download selected report',p.read_bytes(),file_name=p.name,mime='text/csv' if p.suffix=='.csv' else 'application/octet-stream')
    if sum(p.stat().st_size for p in shown)<=100*1024**2:
        if st.button('Prepare ZIP of matching reports'):
            buf=io.BytesIO()
            with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
                for p in shown: z.write(p,str(p.relative_to(OUT)))
            st.session_state['report_zip']=buf.getvalue(); st.session_state['report_zip_selection']=tuple(str(p) for p in shown)
        if st.session_state.get('report_zip_selection')==tuple(str(p) for p in shown): st.download_button('Download report ZIP',st.session_state['report_zip'],file_name='football_analytics_reports.zip',mime='application/zip')
    else: st.info('Selection exceeds 100 MB. Narrow the category or search.')
    st.caption('Exports contain existing reports, not newly validated statistics. Check that all files came from the same backend run.')
