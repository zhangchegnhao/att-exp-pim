"""Persistent DRAM, write-back VTB and page-consistent decode boundaries."""
from dataclasses import replace
from collections import Counter
from copy import deepcopy
from att_dram.microarchitecture.model import ceil
from att_dram.memory.append import Buffer,writes
from .engine import Execution
from .placement import Page,deploy
from .policy import fixed
from .supply import Supply


def migrate(w,p,new,d,hw,origin,partial):
    """Quiescent, copy-on-write, page-sized movement in bounded chunks."""
    page=128*w.dim
    end=origin
    occupied=Counter()
    for *_,b,x in p.extents:occupied[b]=max(occupied[b],x+page)
    copied=0
    ext=[]
    size=hw['migration_B']
    for old,target in zip(p.extents,new.extents,strict=True):
        r,j,k,b,x=old
        assert old[:3]==target[:3] and p.layout==new.layout
        dest=target[3]
        if dest==b or (partial and k%2==0):
            ext.append(old)
            continue
        addr=occupied[dest]
        cap=hw['uneven'][dest] if hw['uneven'] else hw['capacity']
        if addr+page>cap:raise ValueError('shadow page capacity')
        occupied[dest]+=page
        for offset in range(0,page,size):
            for wr,node,base in [(False,b,x),(True,dest,addr)]:
                d.label='migration_write' if wr else 'migration_read'
                d.submit([(node,base+i,wr,None) for i in range(offset,min(page,offset+size),32)],end*d.pu)
                end=ceil(d.link,d.pu)
        ext.append((r,j,k,dest,addr))
        copied+=page
    end+=ceil(copied//page*hw['extent_B'],hw['control_Bpc'])
    return deploy(w,replace(new,extents=tuple(ext)),hw),end,copied


def sequence(s,hw,w,p,steps,action='static',trace=False,validate=None):
    d=Supply(s,hw,[] if trace else None)
    buf=Buffer(d,hw['slots'],16,w.dim)
    now=0
    moved=0
    if action in ('partial','full','new'):
        new=fixed(w,hw,4,p.mode)
        if action=='new':p=deploy(w,new,hw,p,True)
        else:p,now,moved=migrate(w,p,new,d,hw,0,action=='partial')
    migration=now
    if action=='schedule':
        p=replace(p,mode=min(w.g,hw['max_heads']),schedule='interleaved')
    assert d.stats['read_bytes']==d.stats['write_bytes']==moved
    rows=[]
    for i in range(steps):
        begin=now
        start=d.stats.copy()
        w=replace(w,length=w.length+1,step=i+1,residency='append')
        old=p
        p=deploy(w,replace(p,extents=()),hw,old)
        assert set(old.extents)<=set(p.extents)
        now+=ceil((len(p.extents)-len(old.extents))*hw['extent_B']+hw['schedule_B']*w.batch,hw['control_Bpc'])
        buf.now=now
        t=w.length-1
        for r,j,k,b,x in p.extents:
            if k!=t//32:continue
            a=Page(w,r,j,k,b,x)
            buf.command(writes(a,False,[t]),'append_key')
            if a.token:buf.command(writes(a,True,[t]),'append_value')
            else:buf.push(a.stream,a,t)
        now=buf.now
        visible=now
        control=Execution(s,w,p,hw,baseline=True,dram=deepcopy(d),origin=now,vtb=buf).run()
        values=validate(w,p) if validate else None
        sim=Execution(s,w,p,hw,dram=d,origin=now,vtb=buf,values=values)
        z=sim.run()
        now=sim.now
        if validate:validate(w,p,sim)
        rows.append(dict(step=i+1,length=w.length,action=action,batch=w.batch,layout=w.layout,mode=p.mode,
            banks=p.n,slots=hw['slots'],gather=hw['gather'],append=visible-begin,visible=visible,
            attention=z['cycles'],local_only=control,increment=z['cycles']-control,tail=z['tail'],
            step_cycles=now-begin,completion=now,read_B=d.stats['read_bytes']-start['read_bytes'],
            write_B=d.stats['write_bytes']-start['write_bytes'],bypass_B=z['vtb_bypass'],
            migration_cycles=migration,migration_read=moved,migration_write=moved,layout_conversion=0,
            migration_buffer=hw['migration_B'],spills=buf.stats['spills'],reloads=buf.stats['reloads'],
            page_count=len(p.extents)))
    buf.now=now
    buf.drain()
    assert not buf.active
    return dict(total=buf.now,drain=buf.now-now,migration=migration,moved=moved,
             attention=sum(x['attention'] for x in rows),append=sum(x['append'] for x in rows),
             write_bytes=d.stats['write_bytes'],read_bytes=d.stats['read_bytes'],spill_bytes=buf.stats['spill_bytes'],
             reload_bytes=buf.stats['reload_bytes'],bypass=sum(x['bypass_B'] for x in rows)),rows,d
