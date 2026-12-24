from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT = Path(__file__).resolve().parents[1] / "configs/functional_validation.yaml"


def settings(path=DEFAULT):
    return yaml.safe_load(Path(path).read_text())


@dataclass(frozen=True)
class Config:
    heads: int
    kv_heads: int
    dim: int
    lanes: int
    input: str
    accumulation: str
    score: str
    state: str
    weight: str
    block: int
    tile: int
    banks: int
    bgs: int
    token_pchs: int
    smu_lanes: int
    srnu_lanes: int
    spatial_modes: tuple
    max_active: int
    pu: str
    segments: int
    round_sum: bool
    optimized: bool

    def __post_init__(self):
        object.__setattr__(self, 'spatial_modes', tuple(map(tuple, self.spatial_modes)))
        for key in ('heads', 'kv_heads', 'dim', 'lanes', 'block', 'tile', 'banks',
                    'bgs', 'token_pchs', 'smu_lanes', 'srnu_lanes', 'max_active', 'segments'):
            x = getattr(self, key)
            if type(x) is not int or x < 1:
                raise ValueError(key)
        if self.heads % self.kv_heads or self.block % self.tile:
            raise ValueError("non-integral head group or tile count")
        if (self.input, self.accumulation, self.score, self.state) != ('fp16', 'fp32', 'fp32', 'fp32'):
            raise ValueError("this datapath requires FP16 input and FP32 accumulation/score/state")
        if self.weight not in ('fp16', 'fp32') or self.pu not in ('fixed', 'temporal', 'spatial'):
            raise ValueError("weight or PU")
        if self.lanes & (self.lanes - 1):
            raise ValueError("binary reduction tree requires a power of two")
        for width, heads in self.spatial_modes:
            if min(width, heads) < 1 or width * heads != self.lanes or heads > self.max_active:
                raise ValueError("spatial mode")
        if self.pu == 'spatial':
            if (self.lanes // self.segments, self.segments) not in self.spatial_modes:
                raise ValueError("unsupported segmentation")
        elif self.segments != 1:
            raise ValueError("unsegmented PU")

    @property
    def ratio(self):
        return self.heads // self.kv_heads

    @property
    def attention(self):
        return 'MHA' if self.ratio == 1 else 'MQA' if self.kv_heads == 1 else 'GQA'

    @property
    def active(self):
        return self.max_active if self.pu == 'temporal' else self.segments
