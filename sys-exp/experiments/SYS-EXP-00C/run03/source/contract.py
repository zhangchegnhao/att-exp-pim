from common02 import *
import time,struct
A2,X3=[Path(os.environ[k]) for k in ('A2','X3')]
REF=prev('refresh_and_resource_tests')['interval_ps']
LINK=conf('communication_scenarios.yaml')
CLK=dict(EXP=1000,ATT=2000)
SIZE=dict(EXP=(4096,8192),ATT=(16384,16384))
CONTROL=dict(desc=64,header=32,states_and_counters=32,mask_ack_and_addresses=64,wire_stage=512,producer_latches=1024)
CTRL=sum(CONTROL.values())
def fees(kind,n,link):
 # One half-duplex wire transaction per 512 bytes. CTRL 1RW serializes
 # header, payload staging, readback and ACK. RX or TX bank on separate port.
 assert n%512==0
 c=LINK[link];p=n//512
 return (p*(c['setup_ck']+17*c['nBL']*c['service_multiplier']+c['completion_ck']+c['sync_ck'])*c['tCK_ps'],p*(1+16+16+16+1)*CLK[kind])
def local(kind,n):
 # RX to existing input consumers. Q is read twice (two destination banks).
 return (n+(8192 if n==10240 else 0))//32*CLK[kind]
def testplan():
 save('validation_plan.yaml',dict(targets_pct=dict(mean=5,p95=10),unit='per transaction AND native compute, plus cumulative sequence; absolute relative',train=['K1-00','K2-00'],blind=['K3-00','K5-00','K6-00'],validation='continuous within each native sequence, no reset within sequence. EXP warm seeds via physical probes. prompt all pages. No fitting on blind sequences.',modes=['bypass','normal','slow'],slow_extra_cycles_per_output=256,clock_ps=CLK,fragment_B=512,local_bytes_per_cycle=32,refresh_ps=REF,links=LINK))
if __name__=='__main__':testplan()
