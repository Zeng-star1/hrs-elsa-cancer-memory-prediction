# Incremental Predictive Value of Earlier Memory Assessments for Future Memory in Older Adults Reporting Cancer: Model Development in HRS and External Evaluation in ELSA

论文复现代码仓库：

> 曾诗琪†、陈艺心†、张欣然*、王彬彬*（浙江中医药大学附属第一医院 / 浙江省中医院）  
> †共同第一作者；*共同通讯作者：王彬彬（`wbbwz@163.com`）、张欣然（`202012211504005@zcmu.edu.cn`）。

## 仓库内容

1. **核心分析流程（`src/analysis/`、`run_pipeline.py`）**：HRS 与 ELSA 原始数据重建、变量协调、OLS（2,000×1,000 两阶段乐观偏倚校正）、Elastic Net 与 XGBoost 嵌套交叉验证、ELSA 锁定外部验证、次要二分类下降结局、校准与决策曲线分析，以及合成数据自检。
2. **四层增量信息拆分与 E3 扩大人群分析（`src/expansion_4layer/`）**：将预测变量拆分为 `L0`（仅当次记忆）、`L1`（当次记忆+老年健康特征）、`L2`（+最近 1 次历史记忆）、`L3`（+多年记忆变化斜率），并量化放宽至 ≥1 次历史评估后的覆盖率提升与脆弱人群特征。
3. **2026-12-11 修订升级模块（`src/revision_20261211/`）**：
   - `01_upgraded_ipw_and_e3_ml.py`：含历史记忆变量的升级版 IPW 失访敏感性分析（2,000 次全合格样本 bootstrap 重拟合观察模型）+ E3 扩大人群 Elastic Net 与 XGBoost 嵌套交叉验证。
   - `02_noncancer_comparator.py`：无前瞻偏倚的 2:1 风险集匹配无癌症对照组（HRS n=1,794，ELSA n=762）、参与者聚类 bootstrap 增量差检验（Cancer − Non-Cancer）及 2×2 跨人群模型互评。
   - `06_final_audit_and_reconcile.py`：基于锁定模型的 `<1e-9` 精确一致性核对、双组对称含历史变量 IPW-L3 敏感性分析（2,000 次参与者聚类重抽样并在每次抽样内重拟合双观察模型）、剔除 68 名重叠对照敏感性分析（n=694 vs 445）及 200 次 `n=961` 训练样本量匹配 OLS 敏感性分析。
   - `03_generate_figures.py`：发表级 600 DPI PNG 与矢量 PDF 图件生成脚本。
   - `07_build_tripod_ai_checklist.py`：TRIPOD+AI 报告规范辅助脚本。
4. **全精度主要 OLS 模型参数（`model_parameters/`）**：
   - `LOCKED_HRS_OLS_COEFFICIENTS.csv` 与 `LOCKED_HRS_IMPUTATION_VALUES.csv`：对应补充材料 Supplementary Table S25 的全双精度 HRS 主 OLS 模型（L0–L3）回归系数及训练集插补参数。

## 数据获取说明

本代码包**不包含**任何受许可保护的 HRS/ELSA 个体数据、个体预测值或序列化模型文件。运行全流程需自行向 HRS 官网及 UK Data Service（Study Number 5050）申请合法数据访问权限。未申请数据时，可直接运行 `python -B run_pipeline.py synthetic --output outputs/synthetic` 验证代码逻辑。

## 开源协议

本项目采用 [MIT License](LICENSE) 开源发布。
