"""All acceptance decisions are over elements. Aggregate metrics are descriptive."""
import torch


def metrics(y, ref, tol, weight, by_head=False):
    a, r = y.double(), ref.double()
    if a.shape != r.shape:
        raise ValueError("comparison requires identical shapes")
    flat = (lambda x: x.flatten(0, -2)) if by_head else (lambda x: x.reshape(1, -1))
    a, r = flat(a), flat(r)
    d = (a - r).abs()
    ma = a.norm(dim=-1)
    mr = r.norm(dim=-1)
    limit = tol[weight]['atol'] + tol[weight]['rtol'] * r.abs()
    finite = a.isfinite() & r.isfinite()
    bad = (~finite | (d > limit)).sum(-1)
    near = r.abs() <= tol['near_zero']
    # Zero reference norm: report absolute L2 instead of dividing by zero.
    data = dict(max_abs=d.amax(-1), mean_abs=d.mean(-1), rmse=d.square().mean(-1).sqrt(),
                relative_l2=d.norm(dim=-1) / torch.where(mr == 0, 1., mr),
                cosine=torch.where(ma*mr == 0, (ma == mr).double(),
                                   ((a*r).sum(-1)/(ma*mr)).clamp(-1, 1)),
                zero_reference=mr == 0, near_count=near.sum(-1),
                near_max_abs=d.masked_fill(~near, 0).amax(-1),
                nan_count=a.isnan().sum(-1), inf_count=a.isinf().sum(-1),
                reference_nonfinite=(~r.isfinite()).sum(-1), failed_elements=bad,
                elements=torch.full_like(bad, d.size(-1)), passed=bad == 0)
    rows = [dict(zip(data, vals)) for vals in zip(*(t.tolist() for t in data.values()))]
    return rows if by_head else rows[0]
