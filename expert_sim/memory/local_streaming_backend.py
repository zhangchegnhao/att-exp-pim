"""One clock, IDRAM, stream and arbitration domain for the full physical placement."""
from pathlib import Path
import ctypes as C
import yaml
from .backend import Backend,KEYS

BASE=Path(__file__).resolve().parents[2]
PARAM=yaml.safe_load((BASE/'configs/expert_internal_bandwidth.yaml').read_text())
TOPO=yaml.safe_load((BASE/'configs/expert_ecg.yaml').read_text())
EXTRA='local_transfer_cycles streaming_wall local_transfer_wait_cycles arbitration_wait concurrent_streaming_bank_count physical_weight_payload_bytes fifo_reserved_peak_bytes input_width_limited peak_channel_bytes open_bank_cycles command_wait'.split()
def settings(**kw):
    if set(kw)-set(PARAM['default']):raise ValueError(set(kw)-set(PARAM['default']))
    p={**PARAM['default'],**kw}
    assert p['model'] in ('M0','M1','M2')
    if p['model']=='M0':p.update(rate=0,gran=32,active=0,aggregate=0)
    elif p['model']=='M1':p.update(active=4,aggregate=4*p['rate'])
    elif not p['aggregate']:p['aggregate']=p['active']*p['rate']
    if p['gran'] not in (16,32,64) or p['fifo']%p['gran'] or p['fifo']<p['gran']:raise ValueError('FIFO alignment')
    if p['model']!='M0' and (min(p['active'],p['rate'],p['aggregate'])<=0 or p['startup']<0):raise ValueError('invalid stream')
    return p
class Channel(Backend):
    def __init__(self,p,ids,expected,trace=None,library="libecg.so"):
        self.p=p;self.ids=ids;self.n=n=len(ids)
        if len(set(ids))!=n or not 1<=n<=16 or min(ids)<0 or max(ids)>15:raise ValueError('overlapping or invalid physical banks')
        if trace:trace.mkdir(parents=True,exist_ok=True)
        lib=self.lib=C.CDLL(str(BASE/'ramulator_bridge'/library))
        lib.device.restype=lib.stream_create.restype=C.c_void_p
        self.dev=C.c_void_p(lib.device(bytes(BASE/'third_party/attacc_simulator/ramulator2/attacc_bank.yaml')))
        assert lib.timing(self.dev,b'tCK_ps')==PARAM['dram_ps']==769
        self.now=0
        slots=p['fifo']//p['gran']
        mode={'I0':0,'I2-Free':2,'I2-Sync':2,'I3':3}[p['input']]
        if mode and p['tasks']>1:raise ValueError('multi-ECG uses isolated private inputs')
        args=[n,PARAM['pu_ps'],769,p['lanes'],slots,slots,slots,0,1,0,mode,p['net'],256,p['z'],p['input']=='I2-Sync',0,p['refresh'],expected,p['rate'],p['gran'],p['startup'],p['active'],p['aggregate'],p['private'],*ids]
        self.ptr=C.c_void_p(lib.stream_create(self.dev,(C.c_int*len(args))(*args),bytes(trace) if trace else b''))
        self.out=(C.c_int*(2*n+1))()
    def stats(self):
        keys=KEYS+EXTRA
        a=(C.c_longlong*len(keys))()
        self.lib.stream_stats(self.ptr,a)
        v=dict(zip(keys,a))
        b=(C.c_longlong*(2*self.n))()
        self.lib.bank_stats(self.ptr,b)
        v.update(bank_bytes=b[:self.n],streaming_by_bank=b[self.n:])
        return v
