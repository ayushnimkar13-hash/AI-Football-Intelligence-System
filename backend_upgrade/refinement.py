"""Conservative track segmentation and motion diagnostics for the existing pipeline."""
from pathlib import Path
import json, math
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parent.parent

def point(value):
    try:
        p = np.asarray(value, dtype=float).reshape(-1)
        return p if len(p)==2 and np.isfinite(p).all() else None
    except (ValueError, TypeError):
        return None

def iou(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite(a).all() or not np.isfinite(b).all(): return 0.
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter
    return float(inter/union) if union>0 else 0.

def histories(tracks):
    out=defaultdict(list)
    for f,players in enumerate(tracks['players']):
        for pid,p in players.items(): out[pid].append((f,p))
    return out

def jersey_votes(frames, rows, assigner, stride):
    votes=[]
    for j,(f,p) in enumerate(rows):
        if j%stride: continue
        try:
            result=assigner.analyze_jersey_crop(frames[f],p['bbox'])
            color=result.get('color') if result else None
            if color is None: team=0; margin=0.
            else:
                sample=assigner.convert_color_to_lab(color)
                refs={k:assigner.convert_color_to_lab(assigner.team_colors[k]) for k in (1,2)}
                team,margin=assigner.classify_color_sample(sample,refs)
                expected={'white':1,'green':2}.get(result.get('jersey_type'),0)
                if team!=expected: team=0
            votes.append((f,int(team),float(margin)))
        except (ValueError,TypeError,KeyError,cv2.error): votes.append((f,0,0.))
    return votes

def switch_boundaries(votes, fps, stride, block_seconds=.6):
    """Require two adjacent strong blocks for a new team; never merge track IDs."""
    n=max(4,math.ceil(block_seconds*fps/stride)); blocks=[]
    for start in range(0,len(votes)-n+1,n):
        b=votes[start:start+n]; counts=Counter(t for _,t,_ in b)
        team=max((1,2),key=lambda t:counts[t]); strong=counts[team]>=math.ceil(.8*n)
        contiguous=b[-1][0]-b[0][0]<=2*stride*(n-1)
        blocks.append((b[0][0],team if strong and contiguous else 0,b[-1][0]))
    boundaries=[]; active=0; last_end=None
    for i in range(len(blocks)-1):
        start,t,end=blocks[i]; start2,t2,end2=blocks[i+1]
        if t==0 or t!=t2 or start2-end>2*stride: continue
        if active==0: active=t
        elif t!=active:
            boundaries.append((start,active,t)); active=t
        last_end=end2
    return boundaries

def segment_tracks(frames,tracks,assigner,fps):
    stride=max(1,round(fps/8)); mapping=[]; observations=[]; segments=[]
    original=histories(tracks); next_id=max([int(k) for k in original]+[0])+1
    for old,rows in sorted(original.items(),key=lambda kv:int(kv[0])):
        votes=jersey_votes(frames,rows,assigner,stride)
        boundaries=switch_boundaries(votes,fps,stride)
        cuts=[b[0] for b in boundaries]; ids=[old]
        for start,a,b in boundaries:
            ids.append(next_id); mapping.append(dict(original_id=old,new_id=next_id,frame=start,timestamp_s=start/fps,from_team=a,to_team=b,reason='sustained opposing jersey evidence')); next_id+=1
        for f,p in rows:
            idx=int(np.searchsorted(cuts,f,side='right')); new=ids[idx]
            p['original_track_id']=int(old); p['track_segment']=idx
            if new!=old:
                del tracks['players'][f][old]; tracks['players'][f][new]=p
        for f,t,m in votes:
            idx=int(np.searchsorted(cuts,f,side='right'))
            observations.append(dict(original_id=old,player_id=ids[idx],frame=f,team_vote=t,margin=m))
        for idx,new in enumerate(ids):
            subset=[(f,t,m) for f,t,m in votes if int(np.searchsorted(cuts,f,side='right'))==idx]
            counts=Counter(t for _,t,_ in subset); total=len(subset); winner=max((1,2),key=lambda t:counts[t]); confidence=counts[winner]/total if total else 0.
            team=winner if total>=3 and confidence>=.70 else 0
            segments.append(dict(player_id=new,total_samples=total,team_1_votes=counts[1],team_2_votes=counts[2],unknown_votes=counts[0],final_team=team,confidence_pct=100*confidence,average_color_margin=float(np.mean([m for _,t,m in subset if t==winner])) if counts[winner] else 0.))
    by_id={r['player_id']:r for r in segments}
    for pid,rows in histories(tracks).items():
        r=by_id[pid]; team=r['final_team']
        for f,p in rows: p.update(team=team,team_color=assigner.team_colors[team],team_confidence=r['confidence_pct']/100,team_sample_count=r['total_samples'])
    return mapping,observations,segments

def identify_roles(frames,tracks,tracker,fps,enabled=True):
    """Associate independent sparse detector role predictions to track boxes. No dark-shirt assumption."""
    evidence=defaultdict(Counter); step=max(1,round(fps*.5))
    if not enabled: return evidence
    for start in range(0,len(frames),step*8):
        indices=list(range(start,min(start+step*8,len(frames)),step))
        results=tracker.model.predict([frames[i] for i in indices],conf=.25,verbose=False)
        for f,res in zip(indices,results):
            boxes=res.boxes
            if boxes is None: continue
            candidates=[]
            for bbox,cls in zip(boxes.xyxy.cpu().numpy(),boxes.cls.cpu().numpy()):
                role=str(res.names[int(cls)]).lower().replace('_','').replace(' ','')
                if role in ('player','goalkeeper','keeper','goalie'):
                    candidates.append((bbox,'goalkeeper' if role!='player' else 'outfield'))
            pairs=sorted(((iou(p['bbox'],b),pid,j,role) for pid,p in tracks['players'][f].items() for j,(b,role) in enumerate(candidates)),reverse=True)
            used_ids=set(); used_det=set()
            for overlap,pid,j,role in pairs:
                if overlap<.6: break
                if pid in used_ids or j in used_det: continue
                used_ids.add(pid); used_det.add(j); evidence[pid][role]+=1
    return evidence

def apply_roles(tracks,segments,evidence,assigner,manual):
    report=[]; by_id={r['player_id']:r for r in segments}
    for pid,rows in histories(tracks).items():
        c=evidence[pid]; total=sum(c.values()); role='unknown'
        if total>=3:
            if c['goalkeeper']/total>=.8: role='goalkeeper_candidate'
            elif c['outfield']/total>=.8: role='outfield_candidate'
        override=manual.get(str(pid),{})
        if override.get('role') in ('goalkeeper','outfield'): role=override['role']
        r=by_id[pid]; team=r['final_team']
        if role in ('goalkeeper','goalkeeper_candidate'): team=0
        if override.get('team') in (1,2): team=int(override['team'])
        r['final_team']=team; r['role']=role
        for _,p in rows: p.update(role=role,is_goalkeeper=role in ('goalkeeper','goalkeeper_candidate'),team=team,team_color=assigner.team_colors[team])
        report.append(dict(player_id=pid,role=role,goalkeeper_votes=c['goalkeeper'],outfield_votes=c['outfield'],final_team=team,manual_override=bool(override)))
    return report

def correct_motion(tracks,fps,max_speed=45.,pitch=(105.,68.)):
    """Reject isolated spikes; never interpolate an uncertain identity or count a rejected edge."""
    report=[]
    for pid,rows in histories(tracks).items():
        pts=[point(p.get('position_transformed')) for _,p in rows]
        for i,((f,p),q) in enumerate(zip(rows,pts)):
            p.pop('speed',None); p.pop('distance',None)
            p['position_transformed_raw']=q.tolist() if q is not None else None
            p['motion_valid']=False
            if q is not None and not (0<=q[0]<=pitch[0] and 0<=q[1]<=pitch[1]): pts[i]=None; p['position_transformed']=None; report.append(dict(player_id=pid,frame=f,reason='outside_pitch',raw_speed_kmh=None))
        invalid=set()
        for i in range(1,len(rows)-1):
            a,b,c=pts[i-1:i+2]; f0,f1,f2=[rows[j][0] for j in (i-1,i,i+1)]
            if any(x is None for x in (a,b,c)) or f1-f0!=1 or f2-f1!=1: continue
            s1=np.linalg.norm(b-a)*fps*3.6; s2=np.linalg.norm(c-b)*fps*3.6; bridge=np.linalg.norm(c-a)*fps*1.8
            if min(s1,s2)>max_speed and bridge<=max_speed:
                invalid.add(i); report.append(dict(player_id=pid,frame=f1,reason='isolated_spike',raw_speed_kmh=float(max(s1,s2))))
        for i in invalid: pts[i]=None; rows[i][1]['position_transformed']=None
        distance=0.; window=[]
        for i,(f,p) in enumerate(rows):
            q=pts[i]; p['distance']=float(distance)
            if i==0 or q is None or pts[i-1] is None or f-rows[i-1][0]!=1:
                window=[]; continue
            step=float(np.linalg.norm(q-pts[i-1])); speed=step*fps*3.6
            if speed>max_speed:
                window=[]; report.append(dict(player_id=pid,frame=f,reason='rejected_motion_edge',raw_speed_kmh=speed)); continue
            distance+=step; window=(window+[speed])[-5:]
            p.update(speed=float(np.median(window)),distance=float(distance),motion_valid=True)
    return report

def formation_candidates(tracks,fps,attack_direction):
    """Very conservative exploratory longitudinal grouping, not validated formation recognition."""
    result=[]
    for f,players in enumerate(tracks['players']):
        if f%max(1,round(fps)): continue
        for team in (1,2):
            reason=''; direction=attack_direction.get(str(team)); members=[p for p in players.values() if p.get('team')==team]
            out=[p for p in members if p.get('role') in ('outfield','outfield_candidate')]; keepers=[p for p in members if p.get('role')=='goalkeeper']
            coords=[point(p.get('position_transformed')) for p in out]
            formation=''
            if direction not in ('positive_x','negative_x'): reason='attack_direction_not_configured'
            elif len(out)!=10 or len(keepers)!=1 or len(members)!=11: reason='requires_10_outfield_and_1_confirmed_keeper'
            elif any(p is None for p in coords) or not all(p.get('motion_valid') for p in out): reason='invalid_spatial_or_motion_data'
            else:
                x=np.sort(np.array(coords)[:,0]*(1 if direction=='positive_x' else -1)); gaps=np.diff(x); cuts=np.flatnonzero(gaps>=5.)+1; groups=np.diff(np.r_[0,cuts,10]);
                if 3<=len(groups)<=4 and 2<=groups[0]<=5 and np.max(groups)<=5: formation='-'.join(map(str,groups)); reason='exploratory_candidate'
                else: reason='no_clear_longitudinal_lines'
            result.append(dict(frame=f,timestamp_s=f/fps,team=team,visible_members=len(members),outfield_count=len(out),confirmed_goalkeepers=len(keepers),formation_candidate=formation,status=reason))
    return result

def write_csv(path,rows,columns):
    pd.DataFrame(rows,columns=columns).to_csv(path,index=False)

def refine_tracks(video_frames,tracks,team_assigner,tracker,fps):
    fps=float(fps)
    if not math.isfinite(fps) or fps<=0: raise ValueError('Invalid FPS')
    if len(video_frames)!=len(tracks['players']): raise ValueError('Frame/track length mismatch')
    config_path=ROOT/'backend_upgrade_config.json'; cfg=json.loads(config_path.read_text()) if config_path.exists() else {}
    out=ROOT/'analytics_output'/'tracking_quality'; out.mkdir(parents=True,exist_ok=True)
    mapping,observations,segments=segment_tracks(video_frames,tracks,team_assigner,fps)
    evidence=identify_roles(video_frames,tracks,tracker,fps,cfg.get('role_detection',True))
    roles=apply_roles(tracks,segments,evidence,team_assigner,cfg.get('manual_roles',{}))
    pitch=tuple(cfg.get('pitch_dimensions',[105,68])); motion=correct_motion(tracks,fps,float(cfg.get('max_motion_kmh',45)),pitch)
    formation=formation_candidates(tracks,fps,cfg.get('attack_direction',{}))
    write_csv(out/'track_segments.csv',mapping,['original_id','new_id','frame','timestamp_s','from_team','to_team','reason'])
    write_csv(out/'frame_jersey_votes.csv',observations,['original_id','player_id','frame','team_vote','margin'])
    write_csv(out/'role_candidates.csv',roles,['player_id','role','goalkeeper_votes','outfield_votes','final_team','manual_override'])
    write_csv(out/'motion_rejections.csv',motion,['player_id','frame','reason','raw_speed_kmh'])
    write_csv(out/'formation_candidates.csv',formation,['frame','timestamp_s','team','visible_members','outfield_count','confirmed_goalkeepers','formation_candidate','status'])
    report=pd.DataFrame(segments); report.to_csv(out/'team_classification_confidence.csv',index=False)
    team_assigner.player_team_dict={r['player_id']:r['final_team'] for r in segments}
    if hasattr(team_assigner,'save_jersey_diagnostics'): team_assigner.save_jersey_diagnostics(video_frames,tracks,report)
    print(f'Backend refinement: {len(mapping)} candidate splits; {len(motion)} motion rejections; {len(roles)} role profiles. Not validated.')
    return report
