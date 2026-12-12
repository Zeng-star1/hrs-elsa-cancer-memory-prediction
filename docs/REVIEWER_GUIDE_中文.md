# 给老师的代码审阅指南

本包用于检查已完成研究的正确性。建议依次审阅下列问题；无需先运行耗时的全模型分析。

| 问题 | 建议先读的文件或函数 | 需核查的重点 |
|---|---|---|
| 人群与时间起点是否合理 | `src/analysis/common.py:construct`；`src/legacy/26_PHASE0F_AGGREGATE_AUDIT.py:prepare_cohort` | 基线癌症阴性；直接阳性报告；≥65岁；至少两次有效历史；下一波结局；不是精确确诊日 |
| 既往测量次数是否正确 | `common.py:load`的唯一修补；`tests/synthetic_checks.py` | 数值NaN不能算有效，0分必须算有效；保留历史错误原文便于审计，实际加载时严格修补 |
| 变量跨队列是否可比 | `docs/VARIABLE_MAPPING.csv`；legacy46/78/90 | 教育映射、ELSA第3波HEGENH、CES-D、多病共存、缺失码 |
| 历史信息是否泄漏 | `46_PHASE1ARM_AUDIT.py:derive_trajectory_features` | 所有历史在L之前，斜率按实际月份，当前及下一波结局不进入历史 |
| 数据预处理是否只用训练集 | legacy79中的预处理、流水线和内层选择函数 | 中位数/众数填补、标准化、分类编码均在相应训练集估计 |
| 模型与参数如何选择 | `02_continuous_ml.py`、legacy79/80；`03_binary.py`、legacy102 | 连续最终参数采用外层选择的众数及原tie规则；二分类最终参数为单独全HRS五折搜索；两者不能互换 |
| OLS点与区间是否针对同一统计量 | `ols_adapter.py`；`src/legacy/repair_kernel.py`；`05_ols_two_stage.py` | 配对外2000×内1000；每个外样本重复完整乐观校正；失败停止不删除重试；非覆盖认证 |
| ML内部区间如何解释 | legacy79/102；各HRS_INCREMENT输出 | 对三次外层验证预测平均后重抽样；条件于既有OOF预测，不是重复完整模型开发的不确定性 |
| 外部验证是否修改模型 | `continuous_predictions.py`、`07_continuous_external.py`、`03_binary.py` | HRS预处理及参数锁定后应用ELSA；无ELSA结局驱动调参或校准更新 |
| 二分类定义及临床意义 | legacy102；`collect_sources.py` | 固定阈值均等价于整数变化≤−2；操作定义不是临床诊断或已验证最小重要差异 |
| 失访、死亡与缺失处理 | `08_attrition.py`；legacy103/26 | 不给缺失结局填补为非事件；死亡时序未重新裁定；HRS加权表现是表观敏感性，不是内部验证 |
| 结论是否超过结果 | `reference/analysis/results`；`docs/METHODS_AND_LIMITS.md` | ELSA九个连续增量区间跨零；二分类未复制；自动标签不能代替推断 |
| 图表是否忠实 | `src/reporting/displays.py`；`reference/tables` | 曲线来自锁定模型或实际汇总；AP不等于曲线梯形面积；区间、分母、方向一致 |

先运行 `synthetic` 可检查九组不含真实记录的小测试；`figures` 可把20张表逐值对照参考。老师若已有相同版本授权数据，可用 `reconstruct` 检查最终分母，再决定是否运行全部计算。

建议反馈按“文件/函数—疑问—科学或统计后果—建议修改”记录。不要仅因软件检查通过就判定设计、缺失机制或临床收益成立。

已知修正与时序：本包对应发现历史有效测量计数错误并更正后的分析；OLS区间也已修正。此前ELSA结果已被看过，因此不能称为从未查看过的新验证集。打包没有引入新的特征、模型、阈值或科学结论。
