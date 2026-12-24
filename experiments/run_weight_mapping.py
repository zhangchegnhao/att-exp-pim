from .v3_common import *
from .run_dram_characterization import native,read
from expert_sim.memory.address_mapping import *
import sys
def validate(m,lib,d):
    origins=[]
    seen=np.zeros((3,2048*768),dtype=np.uint8)
    for (op,r,b),(a,c,n) in m.dots.items():
        idx=['Gate','Up','Down'].index(op)
        k=r*(768 if idx==2 else 2048)+c
        seen[idx,k:k+n]+=1
        assert a%32==0 and decode(a).bank==b
        for off in [0,n-1]:
            x=Logical(0,op,r,c+off,b)
            assert m.inverse(m.address(x))==x
        origins.append(np.arange(a,a+n*2,32,dtype=np.int64))
    assert np.all(seen==1)
    A=np.concatenate(origins)
    assert A.size==np.unique(A).size==294912
    out=np.empty((len(A),7),dtype=np.int32)
    lib.decode_many(d,len(A),C.c_void_p(A.ctypes.data),C.c_void_p(out.ctypes.data))
    assert not out[:,:4].any()
    for j,(shift,mask) in enumerate([(24,3),(10,16383),(5,31)],4):
        assert np.array_equal(out[:,j],(A>>shift)&mask)
    assert m.useful==A.size*32==9437184
    return dict(status='PASS',useful_weight_bytes=m.useful,allocated_weight_bytes=m.allocated,padding_bytes=m.allocated-m.useful,storage_efficiency=m.useful/m.allocated,cpp_decoded=len(A),distinct_transactions=len(A),unique_weights=int(seen.sum()),extra_PB_transactions=len(A),extra_RD_transactions=0)
def run(D):
    lib,d=bridge()
    data={}
    for layout in 'AB':
        for o in range(3):
            data[layout+str(o)]=validate(Mapping(layout,o),lib,d)
    # One FP16 GEMV with four output rows and 2048 columns. Mirror is outside the expert.
    m=Mapping()
    a=[m.address((0,'Gate',r,c,0)) for r in range(4) for c in range(0,2048,16)]
    t,p=native(D,'gemv',[f'PIM_MAC_PB {x:#x}' for x in a])
    cmds=[r for r in read(p) if r[1]=='MACPB']
    assert sorted(tuple(r[2:]) for r in cmds)==sorted(decode(x)[:7] for x in a)
    assert all(scope('PB',decode(x))==[(0,0,0,0,0),(0,1,0,0,0)] for x in a)
    with open(D/'trace_calibration.csv','a') as f:csv.writer(f).writerow(['gemv_4x2048_PB_512_mirrored',t,'','PASS'])
    dump(D/'address_validation.json',data)
    print(data,t)
if __name__=='__main__':run(Path(sys.argv[1]))
