import streamlit as st
from pathlib import Path
import hashlib
import shutil
import subprocess
from common import ROOT, heading

VIDEO_EXT={'.mp4','.avi','.mov','.webm','.mkv'}
UPLOADS=ROOT/'dashboard_uploads'

def render_footage(data):
    heading('VIDEO WORKSPACE','Match Footage','Inspect original clips, processed output and locally staged uploads.')
    files=[]
    for folder in ['Input_videos','Output_videos','dashboard_uploads']:
        base=ROOT/folder
        if base.exists(): files.extend(p for p in sorted(base.rglob('*')) if p.is_file() and p.suffix.lower() in VIDEO_EXT)
    if files:
        p=st.selectbox('Select footage',files,format_func=lambda p:str(p.relative_to(ROOT)),key='footage_file')
        st.caption(f'{p.stat().st_size/1024**2:.1f} MB')
        if p.suffix.lower() in {'.mp4','.webm'}: st.video(str(p))
        else:
            st.info('AVI/MOV/MKV may not play in browsers. Convert to a browser-compatible MP4 first.')
            ffmpeg=shutil.which('ffmpeg')
            if ffmpeg and st.button('Convert selected video to MP4',key='footage_convert'):
                UPLOADS.mkdir(exist_ok=True); tag=hashlib.sha256(str(p).encode()).hexdigest()[:10]; dest=UPLOADS/f'{p.stem}_{tag}_preview.mp4'
                try:
                    result=subprocess.run([ffmpeg,'-y','-i',str(p),'-c:v','libx264','-pix_fmt','yuv420p','-an','-movflags','+faststart',str(dest)],capture_output=True,text=True,timeout=600)
                    if result.returncode==0: st.video(str(dest)); st.success('Preview created. Original file preserved.')
                    else: st.error('Conversion failed.'); st.code(result.stderr[-4000:])
                except (OSError,subprocess.TimeoutExpired) as exc: st.error(str(exc))
            elif not ffmpeg: st.caption('Optional: install FFmpeg and add it to PATH to enable conversion.')
    else: st.info('No video files found in Input_videos, Output_videos or dashboard_uploads.')
    st.divider(); st.subheader('Stage new match footage')
    upload=st.file_uploader('Upload a video',type=['mp4','avi','mov','webm','mkv'],key='footage_upload')
    if upload is not None:
        if upload.type in {'video/mp4','video/webm'} or Path(upload.name).suffix.lower() in {'.mp4','.webm'}: st.video(upload.getvalue())
        if st.button('Save upload locally',key='save_upload'):
            UPLOADS.mkdir(exist_ok=True); content=upload.getvalue(); name=Path(upload.name).name; tag=hashlib.sha256(content).hexdigest()[:12]; dest=UPLOADS/f'{tag}_{name}'; dest.write_bytes(content); st.success(f'Saved: {dest.relative_to(ROOT)}')
    st.warning('Uploads are staged for preview only. The existing main.py still uses configured input, calibration and tracking caches. Uploading a new match does not regenerate analytics.')
