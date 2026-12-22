"""Run the upgraded existing pipeline in an isolated local project snapshot."""
import argparse, ast, json, os, shutil, subprocess, sys, uuid
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parent
MODULES=('utils','trackers','team_assigner','player_ball_assigner','camera_movement_estimater','view_transformer','speed_and_distance_estimator','graphics','tactical_minimap','player_analytics','tactical_intelligence','tracking_quality','backend_upgrade','dashboard','.streamlit')
VIDEO_EXT={'.mp4','.avi','.mov','.mkv','.webm'}

def link_or_copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    try: os.link(src,dst)
    except OSError: shutil.copy2(src,dst)

def relocate(source,root,run):
    tree=ast.parse(source)
    for n in ast.walk(tree):
        if isinstance(n,ast.Constant) and isinstance(n.value,str):
            val=n.value; normalized=val.replace('\\','/'); prefix=str(root).replace('\\','/').rstrip('/')+'/'
            if normalized.lower().startswith(prefix.lower()): n.value=str(run/normalized[len(prefix):])
        if isinstance(n,ast.Call):
            name=getattr(n.func,'attr',getattr(n.func,'id',''))
            if name in ('get_object_tracks','get_camera_movement'):
                for k in n.keywords:
                    if k.arg=='read_from_stub': k.value=ast.Constant(False)
    return ast.unparse(tree)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,help='New video; requires compatible manually supplied calibration and matching kits')
    p.add_argument('--calibration',type=Path)
    p.add_argument('--confirm-kit',action='store_true',help='Confirm white and bright green kits, fixed compatible calibration and 105 x 68 m pitch')
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.video and (not args.calibration or not args.confirm_kit): p.error('New clips require --calibration and --confirm-kit; automatic calibration is not implemented.')
    source=(ROOT/'main.py').read_text(encoding='utf-8-sig')
    if 'BACKEND_UPGRADE_HOOK_V1' not in source: p.error('Install backend update first.')
    # Source paths must be discoverable, not guessed. Support path literals in main.py.
    tree=ast.parse(source)
    strings=[n.value.replace('\\','/') for n in ast.walk(tree) if isinstance(n,ast.Constant) and isinstance(n.value,str)]
    inputs={s for s in strings if 'input_videos/' in s.lower() and Path(s).suffix.lower() in VIDEO_EXT}
    weights={s for s in strings if Path(s).suffix.lower()=='.pt'}
    if len(inputs)!=1 or len(weights)!=1: p.error('Cannot identify one input video and model path in main.py; no run started.')
    def local(s):
        prefix=str(ROOT).replace('\\','/').rstrip('/')+'/'
        if s.lower().startswith(prefix.lower()): return Path(s[len(prefix):])
        if Path(s).is_absolute() or ':' in s: raise ValueError(f'External path not supported: {s}')
        return Path(s)
    video_rel=local(next(iter(inputs))); weight_rel=local(next(iter(weights)))
    original=(ROOT/video_rel).resolve(); video=(args.video.resolve() if args.video else original)
    if not video.is_file() or not (ROOT/weight_rel).is_file(): p.error('Video or model weights missing.')
    calibration=ROOT/'pitch_calibration.json'
    if args.calibration:
        if not calibration.is_file(): p.error('Original calibration schema unavailable.')
        old=json.loads(calibration.read_text(encoding='utf-8-sig')); new=json.loads(args.calibration.read_text(encoding='utf-8-sig'))
        if not isinstance(old,dict) or not isinstance(new,dict) or set(old)!=set(new): p.error('Calibration keys must match existing pitch_calibration.json.')
    run=ROOT/'match_runs'/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]); run.mkdir(parents=True)
    for name in MODULES:
        src=ROOT/name
        if src.is_dir(): shutil.copytree(src,run/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pkl','*.pt','*.mp4','*.avi'))
    for name in ('pitch_calibration.json','backend_upgrade_config.json','pitch_calibration.py'):
        if (ROOT/name).is_file(): shutil.copy2(ROOT/name,run/name)
    if args.calibration: shutil.copy2(args.calibration,run/'pitch_calibration.json')
    if args.video:
        cfg=json.loads((run/'backend_upgrade_config.json').read_text()); cfg['manual_roles']={}; cfg['attack_direction']={}; (run/'backend_upgrade_config.json').write_text(json.dumps(cfg,indent=2))
    link_or_copy(video,run/video_rel); link_or_copy(ROOT/weight_rel,run/weight_rel)
    for name in ('stubs','Output_videos','analytics_output'): (run/name).mkdir(exist_ok=True)
    (run/'main.py').write_text(relocate(source,ROOT,run),encoding='utf-8')
    # Rewrite project-root literals in copied backend source, never original source.
    for name in MODULES:
        if name in ('dashboard','.streamlit','backend_upgrade'): continue
        for f in (run/name).rglob('*.py'):
            f.write_text(relocate(f.read_text(encoding='utf-8-sig'),ROOT,run),encoding='utf-8')
    # Reject residual drive-qualified paths in executable string literals (e.g. old hardcoded roots).
    for f in [run/'main.py',*[p for name in MODULES if name not in ('dashboard','.streamlit','backend_upgrade') for p in (run/name).rglob('*.py')]]:
        for n in ast.walk(ast.parse(f.read_text(encoding='utf-8'))):
            if isinstance(n,ast.Constant) and isinstance(n.value,str):
                s=n.value.replace('\\','/')
                if len(s)>2 and s[1:3]==':/' and not s.lower().startswith(str(run).replace('\\','/').lower()+'/'):
                    raise SystemExit(f'Unrelocated absolute path in {f}: {s}; run not started')
    manifest={'video':str(video),'calibration':str(args.calibration or calibration),'status':'prepared','fresh_cache':True}
    m=run/'run_manifest.json'; m.write_text(json.dumps(manifest,indent=2)); print('RUN_DIR:',run,flush=True)
    if args.prepare_only: return
    with (run/'pipeline.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,'-u','main.py'],cwd=run,stdout=log,stderr=subprocess.STDOUT)
    manifest['status']='completed' if result.returncode==0 else 'failed'; manifest['returncode']=result.returncode; m.write_text(json.dumps(manifest,indent=2)); print('Pipeline status:',manifest['status']); print('Log:',run/'pipeline.log'); print('Dashboard: cd to run directory, then python -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8502'); sys.exit(result.returncode)
if __name__=='__main__': main()
