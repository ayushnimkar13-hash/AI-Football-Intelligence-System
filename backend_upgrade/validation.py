"""Evaluate event candidates against manually annotated event timestamps (one-to-one)."""
import pandas as pd

def event_metrics(predicted,truth,tolerance_s=.5):
    if tolerance_s<0: raise ValueError('Negative tolerance')
    def extract(df):
        if not {'event_type','start_time_s'}.issubset(df.columns): raise ValueError('Expected event_type,start_time_s')
        t=pd.to_numeric(df.start_time_s,errors='raise')
        if t.isna().any() or (t<0).any(): raise ValueError('Invalid timestamp')
        return list(zip(df.event_type.astype(str),t))
    a,b=extract(predicted),extract(truth); matched=0
    # Sorted two-pointer matching maximises match count for each event type.
    for event in set(t for t,_ in a+b):
        x=sorted(v for t,v in a if t==event); y=sorted(v for t,v in b if t==event); i=j=0
        while i<len(x) and j<len(y):
            if abs(x[i]-y[j])<=tolerance_s: matched+=1; i+=1; j+=1
            elif x[i]<y[j]: i+=1
            else: j+=1
    p=matched/len(a) if a else None; r=matched/len(b) if b else None
    return {'tp':matched,'fp':len(a)-matched,'fn':len(b)-matched,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p is not None and r is not None and p+r else 0. if p is not None and r is not None else None}
