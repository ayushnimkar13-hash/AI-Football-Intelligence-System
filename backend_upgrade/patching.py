"""AST-based preflight; deliberately refuses unfamiliar pipeline layouts."""
import ast

def patch_main(source):
    if 'BACKEND_UPGRADE_HOOK_V1' in source: return source
    tree=ast.parse(source)
    main=next((n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main'),None)
    if main is None: raise ValueError('main() not found')
    def call_name(n):
        if isinstance(n,ast.Call):
            return n.func.attr if isinstance(n.func,ast.Attribute) else n.func.id if isinstance(n.func,ast.Name) else ''
        return ''
    def names(stmt): return {call_name(n) for n in ast.walk(stmt) if isinstance(n,ast.Call)}
    team=[s for s in main.body if 'assign_teams_temporally' in names(s)]
    possession=[s for s in main.body if 'PlayerBallAssigner' in names(s)]
    speed=[s for s in main.body if 'add_speed_and_distance_to_tracks' in names(s)]
    if len(team)!=1 or len(possession)!=1 or len(speed)!=1: raise ValueError('Expected exactly one temporal team, speed and possession integration point; no changes made')
    anchor=possession[0]
    if not speed[0].lineno<anchor.lineno or not team[0].lineno<anchor.lineno: raise ValueError('Unexpected pipeline order')
    before=[s for s in main.body if s.lineno<anchor.lineno]
    known={n.id for s in before for n in ast.walk(s) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
    if not {'video_frames','tracks','team_assigner','tracker','fps'}.issubset(known): raise ValueError('Expected variable names not found')
    if any(names(s)&{'extract_possession_events','calculate_team_shape','run_quality_analysis','assign_ball_to_player'} for s in before): raise ValueError('Analytics already started before hook')
    lines=source.splitlines(keepends=True); indent=' '*anchor.col_offset
    hook=indent+'# BACKEND_UPGRADE_HOOK_V1\n'+indent+'from backend_upgrade import refine_tracks\n'+indent+'team_classification_report = refine_tracks(video_frames, tracks, team_assigner, tracker, fps)\n'
    lines.insert(anchor.lineno-1,hook)
    # Replace the existing motion calculation with the new calculation inside refinement.
    s=speed[0]
    if not isinstance(s,ast.Expr) or not isinstance(s.value,ast.Call): raise ValueError('Unexpected speed calculation statement')
    lines[s.lineno-1:s.end_lineno]=[' '*s.col_offset+'# Motion metrics calculated after track refinement.\n']
    result=''.join(lines); compile(result,'main.py','exec'); return result
