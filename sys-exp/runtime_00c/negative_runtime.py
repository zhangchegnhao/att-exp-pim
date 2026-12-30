from system_runtime import *
def tests():
 r=Runtime();r.submit_workload('K3-00');d=r.ctx
 g=r.w.build_layer_task_graph('K3-00',0,0)
 assert r.validate_dependencies(g)
 g['nodes'][0]['op']='Sampling';reject(r.validate_dependencies,g)
 reject(r.step_graph,1);reject(r.advance_global_time,0)
 a='K3.R0.L0';b='K3.R2.L0';assert d.maps[a][:2]==d.maps[b][:2]
 reject(d.select,a,1,513,0);d.select(a,0,512,0);reject(d.select,b,0,512,0)
 reject(d.restore_for_compute,a);d.finish(a,False);reject(d.release,a)
 d.select(b,0,512,0);d.finish(b,False)
 d.select(a,1,513,0);reject(d.select,b,1,513,0);d.save_append(a)
 d.select(b,1,513,0);reject(d.restore_for_compute,a);d.save_append(b)
 for x in [a,b]:
  d.restore_for_compute(x);d.finish(x,True);reject(d.restore_for_compute,x);d.release(x,1)
 reject(d.select,a,16,528,0);d.report()
 save('negative_runtime_tests.json',dict(status='PASS',rejections=['wrong producer','step skip','unknown timing','unallocated append','same slice','premature restore','early release','overwrite before drain','restore while busy','double compute','terminal probe']))
if __name__=='__main__':tests()
