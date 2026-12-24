import unittest
from expert_sim import ExpertSimulator,load_config
from expert_sim.memory import backend
from experiments.v3_common import V
def small():
    c=load_config(V/'balanced.yaml')
    c.model.update(hidden_size=36,intermediate_size=16)
    c.mapping.update(gate_up_tile_size=2,down_output_tile_size=4)
    c.buffer.update(activation_temp_bytes=4,output_buffer_bytes_each=16,z_bytes=32)
    return c
class Fixed(unittest.TestCase):
    def dot(self,size=64,**opts):
        x=backend('fixed',**opts).open()
        self.addCleanup(x.close)
        x.submit(0,size)
        self.assertEqual(x.step(250),1)
        return x,x.stats()
    def test_fixed_latency_backend(self):
        self.assertEqual(self.dot(16,pu_ps=769,latency=3)[0].now,4)
    def test_request_acceptance(self):
        x=backend('fixed',latency=5).open()
        self.addCleanup(x.close)
        x.submit(0,64)
        self.assertEqual(x.step(1),0)
        self.assertEqual([x.stats()[k] for k in ('accepted','issued','returned','macs')],[4,1,0,0])
    def test_queue_backpressure(self):
        self.assertGreater(self.dot(queue=1)[1]['queue_full_cycles'],0)
    def test_request_retry(self):
        self.assertEqual(self.dot(80,queue=1,slots=1)[1]['returned'],5)
    def test_weight_fifo_reservation(self):
        x,k=self.dot(128,slots=2,latency=5)
        self.assertEqual(k['allocated_peak_bytes'],64)
        self.assertGreater(k['fifo_full_cycles'],0)
    def test_weight_fifo_capacity(self):
        with self.assertRaises(ValueError):backend('fixed',slots=0)
    def test_out_of_order_completion(self):
        x,k=self.dot(reorder=True,ports=4,pu_ps=769)
        self.assertEqual((k['out_of_order'],x.now,x.out[1]),(3,9,5))
    def test_clock_conversion(self):
        self.assertEqual(self.dot(16,latency=3,pu_ps=1000)[0].now,4)
    def test_backend_draining(self):
        k=ExpertSimulator(small(),memory=backend('fixed',reorder=True)).run().metrics
        self.assertEqual(k['returned'],k['accepted'])
        self.assertEqual(k['macs'],1728)
    def test_bank_independent_execution(self):
        x=backend('fixed').open(n=2)
        self.addCleanup(x.close)
        x.submit(0,64);x.submit(1,16,1<<24)
        self.assertEqual(x.step(50),2)
        self.assertEqual(x.step(50),1)
    def test_ideal_backend_regression(self):
        self.assertEqual(ExpertSimulator(load_config(V/'balanced.yaml'),memory=backend()).run().metrics['total_cycles'],18517)
    def test_no_duplicate_latency_accounting(self):
        r=ExpertSimulator(load_config(V/'balanced.yaml'),memory=backend('fixed',latency=0,ports=4)).run()
        self.assertEqual(r.metrics['total_cycles'],18517)
