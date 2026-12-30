"""Mode A. Load measurements from ONE reviewed capture directory, never pool devices."""
import json,math,csv,statistics,argparse
from pathlib import Path
def family(r):
    return tuple(r[k] for k in ('gpu_device','operator_name','phase','dtype','kernel_implementation','cache','mode'))
def key(r):return family(r)+(str(r['batch_size']),str(r['sequence_length']),r['tensor_shapes'])
def features(r):
    if r['kernel_implementation']!='linear':raise ValueError('not a Linear operation')
    (m,k),(n,k2)=json.loads(r['tensor_shapes'])['inputs']
    if k!=k2:raise ValueError('inner dimension')
    return 2*m*k*n,2*(m*k+k*n+m*n)
def interpolate(points,x):
    if x in points:return points[x]
    left=max((t for t in points if t<x),default=None)
    right=min((t for t in points if t>x),default=None)
    if left is None or right is None:raise ValueError('OUT_OF_DOMAIN')
    return points[left]+(points[right]-points[left])*(x-left)/(right-left)
def token(r):
    if r['group']!='expert' or r['operator_name']=='UnevenExperts':raise ValueError('NO_SCALAR_SERIES')
    x=int(r['expert_token_count'])
    if x<1 or json.loads(r['tensor_shapes'])['inputs'][0][0]!=x:raise ValueError('SHAPE')
    return x
def signature(r):
    shape=json.loads(r['tensor_shapes']);op=r['operator_name']
    for x in shape['outputs']:x[0]='m'
    shape['inputs'][0][0]='m'
    if op=='SiLUMul':shape['inputs'][1][0]='m'
    return family(r)+(json.dumps(shape,sort_keys=True),)
class GPUModel:
    def __init__(self,records,reviewed=False):
        self.lut={};self.series={};self.train=[]
        if not reviewed:return
        for r in records:
            if r['measurement_status']!='MEASURED' or r['split']!='train' or r['group']=='local':continue
            val=float(r['median_latency_ns'])
            if not math.isfinite(val) or val<=0 or not r['gpu_device'] or key(r) in self.lut:raise ValueError('bad or duplicate measurement')
            self.lut[key(r)]=val;self.train.append(r)
            if r['group']=='expert' and r['operator_name']!='UnevenExperts':self.series.setdefault(signature(r),{})[token(r)]=val
    def predict(self,r):
        if key(r) in self.lut:return self.lut[key(r)],'A'
        if r['group']!='expert' or r['operator_name']=='UnevenExperts':raise ValueError('GPU_PROFILE')
        if signature(r) not in self.series:raise ValueError('GPU_PROFILE')
        return interpolate(self.series[signature(r)],token(r)),'B'
    def command(self,r):
        from framework import Command
        if r['mode']!='base':raise ValueError('diagnostic operation')
        t,_=self.predict(r)
        return Command('GPU_EXEC','GPU',('GPU',),t,r['operator_name'],scope='MODE_A_REVIEWED')
def roofline(samples):
    # Two effective time coefficients, constrained upper envelope, no assumed peak.
    if len(samples)<3:return None
    pairs=[(features(x),float(x['median_latency_ns'])) for x in samples]
    cs=[t/f for (f,b),t in pairs];bs=[t/b for (f,b),t in pairs]
    def score(param):
        a,b=param
        return sum(abs(max(f*a,n*b)/t-1) for (f,n),t in pairs)
    return min(((a,b) for a in cs for b in bs),key=score)
def summarize(errors):
    if not errors:return dict(MAPE=None,p95_relative=None,max_relative=None,max_absolute_ns=None)
    vals=sorted(r['relative_error'] for r in errors)
    return dict(MAPE=100*statistics.mean(vals),p95_relative=vals[math.ceil(.95*len(vals))-1],max_relative=vals[-1],max_absolute_ns=max(r['absolute_error_ns'] for r in errors))
def build(folder,dest,reviewed=False):
    with (folder/'gpu_operator_measurements.csv').open() as f:records=list(csv.DictReader(f))
    model=GPUModel(records,reviewed)
    def save(name,rows,fields):
        with (dest/name).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fields);w.writeheader();w.writerows(rows)
    save('gpu_latency_lookup_table.csv',model.train,list(records[0]))
    result=[];fits={};features_table=[]
    for r in records:
        linear=r['kernel_implementation']=='linear'
        if linear:
            flops,traffic=features(r)
            features_table.append(dict(point=r['point'],cache=r['cache'],flops=flops,ideal_B=traffic,status='DERIVED',target_ns=r['median_latency_ns'] or None))
        if r['split']!='holdout':continue
        if key(r) in model.lut:raise ValueError('train and validation overlap')
        for kind in (['B','C'] if linear else ['B']):
            item=dict(point=r['point'],cache=r['cache'],model=kind,measured_ns=None,predicted_ns=None,absolute_error_ns=None,relative_error=None,status='BLOCKED')
            if reviewed and r['measurement_status']=='MEASURED':
                y=float(r['median_latency_ns']);item.update(measured_ns=y,status='OUT_OF_DOMAIN')
                if kind=='B':
                    try:pred,_=model.predict(r)
                    except ValueError:result.append(item);continue
                else:
                    samples=[x for x in model.train if signature(x)==signature(r)]
                    if not samples or not min(map(token,samples))<token(r)<max(map(token,samples)):result.append(item);continue
                    coeff=roofline(samples)
                    if not coeff:result.append(item);continue
                    fits[str(signature(r))]=coeff
                    pred=max(x*y for x,y in zip(coeff,features(r)))
                item.update(predicted_ns=pred,absolute_error_ns=abs(y-pred),relative_error=abs(y-pred)/y,status='VALIDATED_POINT')
            result.append(item)
    save('gpu_model_validation.csv',result,list(result[0]))
    save('llmsimulator_calibration_comparison.csv',features_table,list(features_table[0]))
    info=dict(mode='A inclusive operator, host launch and synchronization separate',status='BLOCKED' if not model.train else 'REVIEW_ONLY',training=len(model.train),reviewed=reviewed,holdout_rows=len(result),fits= fits,models={'A':'exact LUT only; no independent repeat','B':'bracketed token interpolation','C':'linear max(flops*a, ideal_B*b), per series','D':'features only, no duration'},errors={k:summarize([x for x in result if x['status']=='VALIDATED_POINT' and x['model']==k]) for k in ('B','C')},forbid_extrapolation=True)
    (dest/'gpu_operator_latency_model.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('capture',type=Path);parser.add_argument('dest',type=Path)
    parser.add_argument('--reviewed',action='store_true',help='only after device, kernels, numerical and clock review')
    a=parser.parse_args();a.dest.mkdir(parents=True,exist_ok=False);build(a.capture,a.dest,a.reviewed)
