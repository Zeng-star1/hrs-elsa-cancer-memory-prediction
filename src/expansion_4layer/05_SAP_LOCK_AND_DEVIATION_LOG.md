# E1 SAP 锁定与偏离记录

后续扩展。正式外层重抽样前锁定。SAP SHA-256: 1a5f16b0b8380b1bff5e317e22171f2f82e21780cf18d53971e1adeca6aa5abb

E0 通过共同样本重建、历史时序、冻结模型 18 个外部点估计和 HRS OLS 样本绑定核对。已知原研究结果。新层试运行仅输出耗时；未查看新层性能。运行保留 2,000×1,000 次。L1/L3 使用与原种子和共同样本绑定的冻结聚合检查点及冻结外部拟合；L0/L2 使用相同抽样索引。每个对比共享同一参与者。该复用是计算等价安排，同一估计量未更改。程序在进入正式抽样前核验合成结局上的 OLS 数值对照。

旧两层约 2055 秒。新两层单次 1,000 次内层实测 5.16 秒，四进程理想预算约 43 分钟，实际由吞吐决定。检查点可续跑。未降抽样次数。正式统计结果须等待完整计算与独立质量核验。

## 2026-12-12 Manuscript Reporting Deviation Entry (Post-SAP Descriptive Summary)

- **Original SAP preserved unmodified**: `04_INCREMENTAL_INFORMATION_SAP.md` (SHA-256 `1a5f16b0b8380b1bff5e317e22171f2f82e21780cf18d53971e1adeca6aa5abb`) remains completely unchanged to preserve strict analytical chronology.
- **Recorded reporting deviation**: Although the locked extension SAP stated that relative contribution percentages would not be reported, during manuscript preparation the authors added descriptive internal relative-share figures (~89%–97%, specifically ~90% OLS, ~89% elastic net, and ~97% XGBoost) expressing HRS internal `L2 − L1` ΔRMSE as a share of `L3 − L1` ΔRMSE.
- **Analytical scope & boundary**: These percentages are reported strictly as **post-SAP descriptive summaries** to aid reader interpretation of the internal decomposition. They are **not** used for formal hypothesis testing, do **not** represent clinical importance, do **not** alter the primary performance metric (paired ΔRMSE with 95% confidence intervals), and are **not** extrapolated to external ELSA evaluation.
