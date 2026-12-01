# Phase 1 三路并行调研汇总报告

- **汇总日期**：2026-12-01
- **调研范围**：(1) *Climate Research* 期刊口味与投稿要求；(2) 2024–2026 气候顶刊前沿方法学突破；(3) 权威公开数据集、开源物理模型与顶刊验证黄金标准。

## 一、目标期刊《Climate Research》深度画像

- **基本信息**：Inter-Research Science Center（德国）出版，1990 年创刊，ISSN `0936-577X` / `1616-1572`，SCIE & Scopus 收录。2025–2026 指标：IF ~2.2 / Scopus Impact Score 2.03 / CiteScore 3.3 / SJR 0.535（JCR Q3，中科院 4 区），年发文量精简（2023–2025 年约 11–29 篇/年），传统混合订阅模式（非强制 OA，5 年后自动免费开放）。
  - 来源：[Journal Metrics](https://www.journalmetrics.org/journal/climate-research) | [Resurchify](https://www.resurchify.com/impact/details/12175) | [ScholarsColab](https://scholarscolab.com/journal/climate-research/) | [SciSpace](https://scispace.com/journals/climate-research-1632weqx)
- **主编口味与核心 Scope**：
  - 官方范围聚焦气候与生物体、生态系统及人类社会的相互作用（[Wikipedia](https://en.wikipedia.org/wiki/Climate_Research_(journal))）。
  - 两位主编 Mikhail Semenov（农业气候过程建模，[ResearchGate](https://www.researchgate.net/profile/Mikhail-Semenov-2)）与 Nils Chr. Stenseth（气候变率与生态系统/种群动态，[UiO CV](https://www.mn.uio.no/ibv/english/people/aca/nilsst/nils-chr-stenseth-cv.pdf)）决定了该刊强烈偏爱“**物理气候信号 -> 生态/农业/水文/人类系统响应**”的机理链条，而非纯大气动力学或纯黑箱算法比拼。
- **2023–2026 高频主题与标杆论文**：
  - 气候变率、临界点与极端事件（如 Beaugrand et al. 2025 地球系统临界点升温加速，[Scilit](https://www.scilit.com/scholars/6852550)）；
  - 气候—农业/生态模型集合评估（如 Harrington-Tsunogai et al. 2026 多作物模型集合评估 ENSO 对全球产量影响，[Scilit](https://www.scilit.com/scholars/019f26b764fe733e871b5e75519a7da1)）；
  - 区域降水/水文变率物理分解（如 Oo et al. 2024 用双观测基准 CPC+CHIRPS 与方差/热力学分解分析季风降水变率，[ResearchGate](https://www.researchgate.net/publication/384210337_Future_changes_in_rainfall_variability_for_the_mainland_Indochina_southwest_monsoon)）。
- **审稿要求与拒稿雷区**：
  - 高度重视统计严谨性（自相关、误差指标选择、多源独立观测校验）、数据可用性声明（推荐 Zenodo 归档）及 **GenAI 全面披露政策**（[EAFP Bulletin 2026](https://eafpbulletin.scholasticahq.com/article/166391)）。
  - 核心拒稿雷区：Scope 脱节（纯气象/纯算法不落脚到影响系统）、“换区套指标”的流水账趋势分析、单源数据自证循环、忽视模式偏差与不确定性。

## 二、2024–2026 顶刊前沿方法学突破比选（反“简单整合式创新”）

| 候选方向 | 真正的方法论突破点 | 代表性 2024–2026 文献 | 期刊口味契合度 | 单机可执行性 | 综合评级 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 可微分物理-生态水文混合模型** | 将质量/能量守恒与生态水力控制方程直接写入 PyTorch/JAX 自动微分计算图，神经网络作为可诊断的物理参数化模块端到端反传优化 | [ADELM v1.0 (EGUsphere 2026)](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-3294/)；[JAX-CanVeg (WRR 2025)](https://escholarship.org/uc/item/4p99x21k)；[CLM-JAX (2026)](https://arxiv.org/html/2611.34574v1) | 极高（直击农业/生态/水文核心） | 高（单张 GPU 或多核工作站） | **最优主推** |
| **2. 控制感知 Koopman 算子临界点预警（ResKMD）** | 突破传统 AR(1)/CSD 在快变强迫下失效的局限，用算子谱残差同时探测分岔临界（B-tipping）与速率临界（R-tipping） | [Control-aware ResKMD (arXiv 2026)](https://arxiv.org/html/2608.14716v1)；[组合涌现约束 (Nat. Commun. 2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12179285/) | 高（呼应 2025 临界点热点） | 极高（常规 CPU 即可） | **强力备选** |
| **3. 物理约束因果发现与概率反事实归因** | PCMCI 时滞条件独立因果网 + 因果加权集合 + 分布自编码器（DAE）反事实分布生成 | [Debeire et al. (ESD 2025)](https://esd.copernicus.org/articles/16/607/2025/)；[DAE 归因 (arXiv 2026)](https://arxiv.org/html/2606.02550v1) | 极高（极端事件致灾归因） | 极高（单机/单卡） | **强力备选** |
| **4. 非平稳复合极端事件动态相依建模** | 时变/非平稳因子 Copula，将气候物理协变量直接引入尾部相依演化，打破静态 Copula 假设 | [NHESS 2026](https://nhess.copernicus.org/articles/26/2031/2026/)；[Earth's Future 2026 小麦复合干热](https://pure.iiasa.ac.at/id/eprint/21431/1/Earth%20s%20Future%20-%202026%20-%20Hu%20-%20Multi%E2%80%90Indicator%20Assessment%20to%20Assess%20the%20Increasing%20Impacts%20of%20Compound%20Dry%20and%20Hot%20Events%20on.pdf) | 极高（复合干热与农业水文） | 极高（常规 CPU） | **稳健备选** |
| **5. 尺度分离生成域对齐与神经算子降尺度** | 隐空间无偏域对齐 + 连续球面神经算子，实现无配对零样本跨 GCM 降尺度 | [GMD 2026](https://gmd.copernicus.org/articles/19/1791/2026/)；[IJCAI 2026 MSPNO](https://ijcai.org/proceedings/2026/734) | 中高（偏气象技术，需强绑定下游影响） | 中高（需 1–2 张高端 GPU） | 次选 |

## 三、权威公开数据集与顶刊级验证标准

- **三层免费公开数据架构**：
  1. **历史气象强迫**：[ERA5 / ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land)（0.1°）+ [MSWEP / MSWX](https://www.gloh2o.org/mswx/)（0.1°，克服再分析降水偏差）。
  2. **独立观测验证基准（杜绝自证循环）**：[GLEAM v4](https://www.gleam.eu/)（0.1° 逐日 ET 与根区土壤水）、[GRACE / GRACE-FO Mascon](https://grace.jpl.nasa.gov/data/get-data/jpl_global_mascons/)（陆地水储量异常）、[FLUXCOM-X-BASE](https://www.icos-cp.eu/data-products/fluxcom-x-global-fluxes-collection) 与 FLUXNET 站点通量、[MODIS / VIIRS](https://www.earthdata.nasa.gov/centers/lp-daac)（LAI/NDVI/LST）。
  3. **未来情景集合**：[CMIP6 / ScenarioMIP](https://pcmdi.llnl.gov/CMIP6/) 多模式多情景（SSP1-2.6 / SSP2-4.5 / SSP5-8.5）。
- **中小算力开源物理模型参考**：[ADELM](https://github.com/hydroshub/adelm)、[JAX-CanVeg](https://github.com/pnnl/JAX-CanVeg)、[Noah-MP v5.0](https://github.com/NCAR/noahmp)、[VIC-5](https://github.com/uw-hydro/vic)、[AquaCrop-OSPy](https://github.com/aquacropos/aquacrop)。
- **顶刊验证黄金标准**：多源独立交叉验证（KGE/NSE/偏差分解）、水量与能量守恒闭合检验、反事实敏感性实验（分离变暖/VPD/降水/CO2 贡献）、ANOVA 方差不确定性分解，以及对标 [AGU FAIR 规范](https://www.agu.org/publications/authors/journals/data-software-for-authors) 的 GitHub + Zenodo DOI 持久化开源。
