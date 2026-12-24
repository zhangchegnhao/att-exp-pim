"""Componentwise dominance within the fixed four-bank, 64-lane B design pool."""
from fractions import Fraction

def vector(m):
    return (m['total_cycles'],m['total_buffer_bytes'],m['total_storage_bytes'],m['input_network_bw'],
            m['z_physical_ports'],m['z_buffer_read_bandwidth'],m['z_buffer_write_bandwidth'],
            Fraction(1,m['silu_ii']),Fraction(1,m['mul_ii']),m['communication_busy_cycles'])

def frontier(rows):
    options=[(r,vector(r['metrics'])) for r in rows if r["status"]=="PASS" and
             r['metrics']['z_physical_ports'] and r["metrics"]["input_organization"]!="I1"]
    return [r for r,x in options if not any(x!=y and all(v<=u for u,v in zip(x,y)) for _,y in options)]
