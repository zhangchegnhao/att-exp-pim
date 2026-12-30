from contract import *
from workload_adapter import Workload
def main():
 pack=Q/'targeted_gpu_calibration_scripts'
 shutil.copytree(X3/pack.name,pack,dirs_exist_ok=True)
 w=Workload(FINAL,SRCGPU);inputs={};ref={};traces={}
 for i in range(1,7):
  b=f'K{i}-00';ids=read(SRCGPU/(b+'_plain.json'))
  inputs[b]=ids['request_ids'];ref[b]=ids['generated']
  B,L=ids['B'],ids['L']
  for s in (0,1):
   key=f'{B}_{1 if s else L}'
   if key in traces:continue
   ids0=w.get_router_selection(b,s,0)['selected_expert_ids'].combine_chunks().values.to_numpy().reshape(-1,8)
   assert ids0.shape==(B*(1 if s else L),8)
   traces[key]=dict(batch=b,layer=0,step=s,position=L if s else 0)
   np.save(pack/(key+'.npy'),ids0.astype(np.uint8))
 save('targeted_gpu_calibration_scripts/fixtures.json',dict(requests=inputs,generated=ref,traces=traces,cold_layer0=[int(r['expert_id']) for r in csvf('cold_expert_placement') if r['layer_id']=='0'],revision=read(SRCGPU/'model_revision_manifest.json')['revision'],config_sha256=next(x['sha256'] for x in read(SRCGPU/'model_revision_manifest.json')['files'] if x['name']=='config.json'),environment=read(SRCGPU/'gpu_environment_manifest.json')['torch']))
if __name__=='__main__':main()
