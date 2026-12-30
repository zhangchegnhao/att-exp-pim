# Hetero-PIM-Base-v1 冻结记录

2026 年 12 月 29 日，依据研究者本轮明确授权，功能架构和 B0 严格阻塞探索性时序基线两项已冻结。并发模型与正式性能均未批准。历史候选文件保持原状，批准状态由本目录 frozen_architecture_manifest.json 登记。

复核通过 run01 至 run03 交付校验、99 个确定性结果摘要、1,165,083 个事件、4,480 个生产者 ACK、9 组仲裁、容量与原地址检查。继承六批 276,213 个功能节点、929,523 次信用回收、12,929,280 个槽归位。未重跑压力测试或 GPU 采集。新增 4.875 MiB 为架构预算。面积代理没有芯片签核效力。

[范围](freeze_scope.md) · [证据](baseline_parameter_evidence.csv) · [缺口](remaining_validation_gaps.csv) · [历史报告](run03/SYS-EXP-00C_run03_report.md)。在本目录执行 `sha256sum -c artifact_checksums.sha256` 可核对归档。原仓库及外部依赖按 frozen_source_manifest.json 所列路径核验。SYS-EXP 在此结项。
