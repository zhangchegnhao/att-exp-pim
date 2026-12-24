"""Logical capacities and dimensionless sensitivity functions, no PDK constants."""
from math import ceil, log2
from itertools import product


def resources(h, mode):
    r, n = mode.r, mode.parallel
    pages = h.buffers
    query = 2*h.dim*r
    scores = 4*h.block*r*pages
    weights = 2*h.block*r*pages
    output = 4*h.dim*r*pages
    running = (h.dim+2)*4*r
    scalars = 8*pages*r
    # One Q per head in the system ledger. Separate staging for overlap.
    context = query+scores+weights+output+running+scalars
    acc = h.dots*r*h.partials*32
    latch = h.word*8*h.latch
    assembly = h.lanes*16//n if h.lanes*2//n > h.word else 0
    queues = (h.prefetch*h.word+4*h.retire_queue*n)*8
    ctrl = sum(max(1,ceil(log2(x+1))) for x in
               [h.block,h.dim,h.latch,h.prefetch,h.outstanding,h.dots,h.partials,r,n,pages])
    ctrl += (h.outstanding+h.prefetch+h.latch+pages*r+h.dots*h.partials*r)
    read_ports = h.rf_ports+h.result_ports*2+h.acc_banks*(1+(h.partials>1))+1
    write_ports = 1+h.result_ports*2+h.acc_banks+1
    mux = h.lanes*int(log2(n))*16
    taps = (2*n-2)*32
    dedicated = acc+latch+assembly+queues+8*(query*pages+weights)
    shared = 8*(scores+output)
    return dict(multipliers=h.lanes, tree_adders=h.lanes-1, acc_adders=n,
                tree_depth=int(log2(h.lanes//n)), acc_bits=acc, extra_acc_bits=acc-32*r,
                latch_bits=latch, assembly_bits=assembly, queue_bits=queues, query_bits=query*8*pages,
                weight_bits=weights*8, score_bits=scores*8, output_bits=output*8,
                running_reserved=running, scalar_reserved=scalars, context_bytes=context,
                broadcast_mux_bits=mux, tap_mux_bits=taps, controller_bits=ctrl,
                read_ports=read_ports, write_ports=write_ports, dedicated_bits=dedicated,
                shared_bits=shared, pu_bits=dedicated+shared, acc_contexts=h.dots*r*h.partials,
                acc_extra_partial_bits=32*r*h.dots*(h.partials-1))


def scenarios(c):
    return list(product(c['bit'],c['mux_bit']))


def cost(r, c, scenario):
    bit, mux = scenario
    return (r['multipliers']+c['adder']*(r['tree_adders']+r['acc_adders'])
            +bit*r['pu_bits']+mux*(r['broadcast_mux_bits']+r['tap_mux_bits'])
            +c['controller_bit']*r['controller_bits']+c['port']*(r['read_ports']+r['write_ports']))


def activity(r, c, kv):
    local = sum(r[name] for name in ('query_rf_bytes','weight_rf_bytes','ingress_bytes',
                                     'accumulator_bytes','output_bytes','score_bytes','latch_read_bytes'))
    return (r['macs'] + (r['tree_adds']+r['acc_updates']+r['extra_adds'])*c['energy_add']
            +kv*r['transferred_kv_bytes']+c['energy_local_byte']*local
            +c['energy_broadcast']*(r['operand_delivery_bytes']-r['latch_read_bytes']))
