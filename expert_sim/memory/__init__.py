"""Backend factory. None retains the original continuous WeightInterface."""
from .backend import Backend
def backend(kind='ideal',**kwargs):
    if kind=='ideal':return None
    if kind not in ('fixed','ramulator'):raise ValueError(kind)
    return Backend(kind,**kwargs)
