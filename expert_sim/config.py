from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ExpertConfig:
    model: dict[str, Any] = field(default_factory=dict)
    architecture: dict[str, Any] = field(default_factory=dict)
    mac: dict[str, Any] = field(default_factory=dict)
    fau: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    mapping: dict[str, Any] = field(default_factory=dict)
    buffer: dict[str, Any] = field(default_factory=dict)
    interconnect: dict[str, Any] = field(default_factory=dict)
    pipeline: dict[str, Any] = field(default_factory=dict)
    simulation: dict[str, Any] = field(default_factory=dict)
    reduction: dict[str, Any] = field(default_factory=dict)
    input: dict[str, Any] = field(default_factory=dict)
    zport: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.zport:
            z=self.zport
            mode=z["port_sharing_mode"]
            if mode not in ("Z0","Z1","Z2","Z3"):
                raise ValueError("Z mode")
            parts=z["partition_count"]
            if any(type(v)!=int or v<=0 for k,v in z.items() if k!="port_sharing_mode"):
                raise ValueError("Z port fields")
            if (mode=="Z3")!=(parts>1) or z["read_ports"]!=1 or z["write_ports"]!=1:
                raise ValueError("one read and one write capability per slice")
            a=self.model["activation_bytes"]
            if self.buffer["z_bytes"]%(parts*a) or any(z["bytes_per_"+k+"_port_per_cycle"]%a for k in ("read","write")):
                raise ValueError("Z word alignment")
            if mode!="Z0" and self.interconnect["bandwidth_bytes_per_cycle"]<a:
                raise ValueError("BG beat smaller than an activation")
        if self.input:
            c=self.input
            if c["organization"] not in ("I0","I1","I2","I3") or c["path"] not in ("independent","shared"):
                raise ValueError("input mode")
            if c["organization"]!="I0":
                if c["shared_capacity_bytes"]<self.model["hidden_size"]*self.model["activation_bytes"]:
                    raise ValueError("shared capacity")
                if not self.simulation["independent_compute_communication"]:
                    raise ValueError("use input.path for BG multiplexing")
                for v in (c["local_chunk_bytes"],c["broadcast_bandwidth_bytes_per_cycle"]):
                    if type(v)!=int or v<=0 or v%self.model["activation_bytes"]:
                        raise ValueError("unaligned input")
                if c["path"]=="shared" and self.interconnect["bandwidth_bytes_per_cycle"]%self.model["activation_bytes"]:
                    raise ValueError("shared path must carry whole elements")
            if type(c["barrier"])!=bool or any(type(c[k])!=int or c[k]<0 for k in ("pause_period_dots","pause_cycles")):
                raise ValueError("input stress")
        for group in self.__dataclass_fields__:
            if group in ("input","zport"):
                continue
            for k, v in getattr(self, group).items():
                if group == "pipeline" or k in ("independent_compute_communication", "input_preloaded"):
                    if type(v) is not bool:
                        raise ValueError(k)
                elif k not in ("model", "layout", "topology", "location", "bank_start_skew_cycles"):
                    minimum = 0 if k in ("setup_cycles", "arbitration_cycles_per_sender") else 1
                    if type(v) is not int or v < minimum:
                        raise ValueError(k)
        if self.architecture["pu_per_bank"] != 1 or self.architecture["token_count"] != 1 or self.pipeline["streaming_down"]:
            raise ValueError("requires one PU per bank, one token, staged Down")
        if self.interconnect["topology"] != "broadcast_bus" or self.reduction["location"] != "bank_group":
            raise ValueError("unsupported topology or reduction location")
        if self.memory["effective_weight_bandwidth_bytes_per_cycle"] < self.model["weight_bytes"]:
            raise ValueError("cannot supply even one weight per cycle")
        skew = self.simulation["bank_start_skew_cycles"]
        if isinstance(skew, (list, tuple)) and len(skew) != self.architecture["banks_per_expert"]:
            raise ValueError("skew vector length")
        if any(type(x) is not int or x < 0 for x in (skew if isinstance(skew,(list,tuple)) else [skew])):
            raise ValueError("negative or non-integer start skew")
        h, i = self.model.get("hidden_size", 0), self.model.get("intermediate_size", 0)
        n = self.architecture.get("banks_per_expert", 0)
        lanes = self.mac.get("lanes", 0)
        bw = self.memory.get("effective_weight_bandwidth_bytes_per_cycle", 0)
        if min(h, i, n, lanes, bw) <= 0:
            raise ValueError("matrix dimensions, banks, MAC lanes and weight bandwidth must be positive")
        layout = self.mapping.get("layout", "B").upper()
        if layout not in {"A", "B"}:
            raise ValueError("mapping.layout must be A or B")
        if h % n or i % n:
            raise ValueError("hidden_size and intermediate_size must divide evenly across banks")
        for key in ("gate_up_tile_size", "down_output_tile_size"):
            if int(self.mapping.get(key, 0)) <= 0:
                raise ValueError(f"mapping.{key} must be positive")
        if int(self.mac.get("macs_per_lane_per_cycle", 0)) <= 0:
            raise ValueError("macs_per_lane_per_cycle must be positive")
        for op in ("silu", "mul"):
            if int(self.fau.get(f"{op}_units", 0)) <= 0:
                raise ValueError(f"fau.{op}_units must be positive")
            if int(self.fau.get(f"{op}_latency_cycles", 0)) <= 0 or int(self.fau.get(f"{op}_initiation_interval", 0)) <= 0:
                raise ValueError(f"{op} latency and initiation interval must be positive")
        if int(self.interconnect.get("bandwidth_bytes_per_cycle", 0)) <= 0:
            raise ValueError("interconnect bandwidth must be positive")
        if min(int(self.interconnect.get("setup_cycles", -1)), int(self.interconnect.get("arbitration_cycles_per_sender", -1))) < 0:
            raise ValueError("communication setup and arbitration cycles cannot be negative")
        if min(int(self.buffer.get(k, -1)) for k in ("input_bytes", "activation_temp_bytes", "z_bytes", "output_buffer_count", "output_buffer_bytes_each")) < 0:
            raise ValueError("buffer capacities cannot be negative")
        if int(self.buffer.get("output_buffer_count", 0)) < 1:
            raise ValueError("at least one output buffer is required")
        if int(self.buffer.get("input_bytes", 0)) < h*int(self.model.get("activation_bytes", 0)):
            raise ValueError("input buffer cannot hold the configured input vector")
        required_z = i*int(self.model.get("activation_bytes", 0)) if layout == "B" else (i//n)*int(self.model.get("activation_bytes", 0))
        if int(self.buffer.get("z_bytes", 0)) < required_z:
            raise ValueError("Z buffer cannot hold the active layout's required Z vector")
        if (n < 2 and not self.architecture.get("static_ecg")) or self.buffer["activation_temp_bytes"] < self.model["activation_bytes"]:
            raise ValueError("requires multiple banks and at least one activation slot")
        output_width = self.model["output_bytes"]
        if layout == "A":
            output_width = max(output_width, self.model["accumulation_bytes"])
        if self.buffer["output_buffer_bytes_each"] < min(self.mapping["down_output_tile_size"], h//n if layout == "B" else h)*output_width:
            raise ValueError("output buffer cannot hold one configured Down output tile")
        if int(self.interconnect.get("all_gather_group_tiles", 0)) < 1:
            raise ValueError("all_gather_group_tiles must be at least one")
        if self.memory.get("model", "ideal_bandwidth") != "ideal_bandwidth":
            raise ValueError("only memory.model=ideal_bandwidth is implemented")


def load_config(path: str | Path) -> ExpertConfig:
    raw = yaml.safe_load(Path(path).read_text())
    cfg = ExpertConfig(**raw)
    cfg.validate()
    return cfg
