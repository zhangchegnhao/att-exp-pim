# PIPE-EXP-00 与 Hetero-PIM-Base-v1 归档

- [PIPE-EXP-00 审核报告](experiments/PIPE-EXP-00/review01/PIPE-EXP-00_report.md)
- [完整对照、验证与图表](experiments/PIPE-EXP-00/run01/PIPE-EXP-00_report.md)
- [冻结记录](freezes/Hetero-PIM-Base-v1/SYS-EXP-FINAL_report.md)
- [严格阻塞 B0](experiments/SYS-EXP-00C/run03/SYS-EXP-00C_run03_report.md)

冻结范围为功能架构和 B0 探索性时序。B1 只通过同类双片固定汇合范围的条件验证。普通硬件并行不计作流水线收益。

在本分支仓库根目录用 Bash 和 Python 3 核验离线归档。下列命令不需要 GPU。

```bash
set -e
for d in sys-exp/freezes/Hetero-PIM-Base-v1 sys-exp/experiments/{SYS-EXP-00C/run03,PIPE-EXP-00/run01,PIPE-EXP-00/review01}; do
    (cd "$d" && sha256sum --quiet -c artifact_checksums.sha256)
done
(
    cd sys-exp/experiments/PIPE-EXP-00/review01
    tmp=$(mktemp -d)
    python3 -I review.py "$tmp"
    for f in boundary_summary.csv layer_intervals.csv checks.json; do cmp "$tmp/$f" "$f"; done
    echo "Offline results verified in $tmp"
)
```

此分支以冻结时的原仓库提交为父提交，增加 sys-exp 归档。原实验脚本保留原机路径，完整模拟需将 sys-exp 放在原 moe-pim-research 仓库同级，并恢复外部依赖、历史实验与本地标定数据。此处只收录本轮交付、冻结版本、run03 和系统源码。未收录临时工作目录、外部原始数据集或其他历史批次。
