import argparse,json
import pandas as pd
from backend_upgrade.validation import event_metrics
from backend_upgrade.calibration import validate_calibration
p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='mode',required=True)
e=sub.add_parser('events'); e.add_argument('predicted'); e.add_argument('truth'); e.add_argument('--tolerance',type=float,default=.5)
c=sub.add_parser('calibration'); c.add_argument('points_json')
a=p.parse_args()
if a.mode=='events': result=event_metrics(pd.read_csv(a.predicted),pd.read_csv(a.truth),a.tolerance)
else: result=validate_calibration(**json.load(open(a.points_json,encoding='utf-8')))
print(json.dumps(result,indent=2))
