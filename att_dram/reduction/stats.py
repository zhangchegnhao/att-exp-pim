from collections import Counter
from att_dram.pipeline.acg import overlap


def sweep(intervals):
    out=[]
    for start,end in sorted(intervals):
        if out and start<=out[-1][1]:
            out[-1]=(out[-1][0],max(out[-1][1],end))
        else:
            out.append((start,end))
    return out


def summarize(p):
    c,m=p.c,p.m
    end=p.now
    busy=Counter()
    qk,pv=[],[]
    for b in p.banks:
        busy.update(b.stats)
        assert not overlap(sorted(b.merge_ranges),sorted(p.by_node[b.id]))
        if c.arch=='A':
            assert not overlap(sorted(b.pu_ranges),sorted(p.by_node[b.id]))
        for a,z,k in b.timing:
            (qk if k=='qk' else pv).append((a,z))
    for g in p.groups:
        busy.update(g.stats)
    if c.level==3:
        assert busy['macs']==2*p.hw.dim*c.length*c.streams*p.heads
        assert busy['merges']+len(p.local)==busy['requests']
    red=sweep(p.ranges['bg']+p.ranges['pch'])
    pu=sweep(qk+pv)
    transfer=sweep(p.ranges['transfer'])
    other=0
    for root,spans in p.by_node.items():
        banks=sweep([x for b in p.banks if b.id!=root for x in b.pu_ranges])
        other+=overlap(sweep(spans),banks)
    first,last=min(p.local.values()),max(p.local.values())
    bg=max(p.bg_ready.values(),default=last)
    pch=max(p.pch_ready.values())
    assert last<=bg<=pch<=end
    fields=('bg_merges pch_merges bg_service pch_service norm_service partner_wait remote_wait fifo_wait '
        'pcontext_wait bcontext_wait gateway_wait root_wait state_wait send_wait page_allocation_wait port_wait '
        'gamma_queue_wait exp_wait merge_gamma_wait gamma_latency bg_queue_wait pch_queue_wait norm_wait '
        'state_payload state_physical state_packets state_service state_latency state_port_bytes header_bytes '
        'bank_bank bank_bg inter_bg bg_pch bg_state_beats pch_state_beats dedicated_state_beats peer_state_beats '
        'score_payload weight_payload local_gamma_payload scalar_payload gamma_payload gamma_physical '
        'output_payload output_physical bg_busy dedicated_busy peer_busy pch_busy output_busy bg_wait pch_wait '
        'score_wait weight_wait gamma_wait local_gamma_wait rec_ops mul_ops div_ops bank_ops bg_ops pch_ops cross_exp').split()
    r={k:m[k] for k in fields}
    for k in ('residency max_residency transfers score_physical weight_physical local_gamma_physical '
              'scalar_physical bg_state_physical pch_state_physical dedicated_state_physical peer_state_physical '
              'dedicated_wait peer_wait output_slot_wait output_wait').split():
        r[k]=m[k]
    assert m['state_payload']==sum(m[k] for k in ('bank_bank','bank_bg','inter_bg','bg_pch'))
    r.update(additional_exp_util=m['cross_exp']*c.exp_ii/(end*(4+int(c.design!='R2') if c.gamma_mode=='dedicated' else 1))
             if c.gamma_mode in ('pch','dedicated') else None,
             dedicated_link_util=m['dedicated_busy']/(4*end*(1+c.duplex)),
             peer_link_util=m['peer_busy']/(12*end*(1+c.duplex)),
             output_util=m['output_busy']/end,avg_packet_latency=m['state_latency']/m['state_packets'],
             avg_packet_wait=m['state_wait']/m['state_packets'],transfer_bytes=m['transfers']*p.size,arrival_spread=last-first,
        average_residency=m['residency']/len(p.local),context_wait=busy['context_full'],
        soft_queue_wait=busy['queue_full_wait'],local_port_wait=busy['port_read']+busy['port_write'],
        weight_only=busy['weight_bytes'],soft_scalars=busy['scalar_bytes'],state_not_ready=busy['state_wait'],
        gamma_compute=m['cross_exp']*c.exp_ii,local_fma_ops=busy['fma_ops'],
        RD=p.d.stats['RD'],PRE=p.d.stats['PRE'],dram_peak=p.d.peak)
    for name in ('remote','pcontext','fifo','send','gateway','output_slot','gamma_queue'):
        pools=[x for x in p.pools() if x.name==name]
        r[name+'_peak']=max(x.peak for x in pools)
        r[name+'_occupancy']=sum(x.area for x in pools)/(sum(x.n for x in pools)*end)
    r.update(T_first_local_state=first,T_last_local_state=last,
        T_first_reduction_start=p.first_reduce if red else None,T_BG_state_ready=bg if p.bg_ready else None,
        T_PCH_state_ready=pch,T_final_output=end,T_coupled=end,tail=end-last,
        exposed_bg=bg-last,exposed_pch=pch-bg,exposed_norm=end-pch,
        logical_bytes=p.size*len(p.local),padding=m['state_physical']-m['state_payload']-m['header_bytes'],
        state_count=len(p.local),heads=len(p.final),depth=p.depth,bgs=len({b//4 for _,b in p.local}),
        effective_banks=len(p.participants[0]),red_qk=overlap(red,sweep(qk)),red_pv=overlap(red,sweep(pv)),
        other_bank_overlap=other,transfer_pu=overlap(transfer,pu),gamma_transfer=overlap(sweep(p.ranges['gamma']),transfer),
        useful=busy['macs']/(end*16*p.hw.lanes),bank_util=(m['bank_ops']+busy['fma_ops'])/(end*16*c.fma),
        bg_util=m['bg_ops']/(4*end*c.bg_lanes) if c.design=='R1' else None,
        srnu_util=m['pch_ops']/(end*c.srnu) if c.design!='R2' else None,
        bg_bus_util=m['bg_busy']/(end*4*(1+c.duplex)),pch_bus_util=m['pch_busy']/end,
        bg_exp_util=sum(g.stats['exp_cycles'] for g in p.groups)/(4*end)+
                    (m['cross_exp']*c.exp_ii/(4*end) if c.gamma_mode in ('bg','early') else 0),
        macs=busy['macs'],local_merges=busy['merges'],local_wait=busy['smu_wait'],issue_stall=busy['remote_issue'],
        state_hold=busy['state_hold'],page_wait=busy['page_wait'],soft_wait=busy['soft_wait'],soft_exp_wait=busy['soft_exp_wait'],
        memory_wait=busy['memory']+busy['fill'],local_gamma_wait=busy['gamma_exp_wait'],
        read_bytes=p.d.stats['read_bytes'],refresh=p.d.stats['REFab'],ACT=p.d.stats['ACT'],
        qk=busy['qk'],pv=busy['pv'],throughput=c.streams/end,per_head=end/len(p.final),
        head_burst=max(Counter(t//128 for t in p.local.values()).values()))
    rates=[1/(max(t for k,t in p.final.items() if k[0]==i)-i*c.gap) for i in range(c.streams)]
    r['fairness']=sum(rates)**2/(len(rates)*sum(x*x for x in rates))
    assert r['state_physical']==sum(r[k+'_state_physical'] for k in ('bg','dedicated','peer','pch'))
    assert r['output_payload']==len(p.final)*p.hw.dim*(2 if c.fp16_out else 4)
    assert r['state_payload']==r['state_packets']*p.size
    assert all(x.busy<=end for x in p.net.buses.values())
    assert 0<=r['bank_util']<=1 and 0<=r['pch_bus_util']<=1
    return r
