"""Validate explicit image-to-pitch correspondences; independent check points are optional."""
import cv2, numpy as np

def validate_calibration(pixel_points,world_points,check_pixels=None,check_world=None):
    a,b=np.asarray(pixel_points,float),np.asarray(world_points,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or len(a)<4 or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Need at least four finite paired 2D points')
    if np.linalg.matrix_rank(a-a.mean(0))<2 or np.linalg.matrix_rank(b-b.mean(0))<2: raise ValueError('Collinear calibration points')
    H,_=cv2.findHomography(a,b,0)
    if H is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H)<3: raise ValueError('Degenerate homography')
    def errors(x,y):
        x,y=np.asarray(x,float),np.asarray(y,float)
        if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=2 or not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all(): raise ValueError('Invalid check points')
        projected=cv2.perspectiveTransform(x.reshape(-1,1,2),H).reshape(-1,2)
        e=np.linalg.norm(projected-y,axis=1)
        return {'mean_error_m':float(e.mean()),'max_error_m':float(e.max()),'n':len(e)}
    return {'matrix':H.tolist(),'fit':errors(a,b),'held_out':errors(check_pixels,check_world) if check_pixels is not None and check_world is not None else None}
