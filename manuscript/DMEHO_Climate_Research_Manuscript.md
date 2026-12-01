# Structurally Monotone Differentiable Eco-Hydraulic Modeling Prevents Physical Inversion and Improves Out-of-Distribution Drought Runoff Prediction

**Target Journal**: *Climate Research* (Inter-Research)  
**Article Type**: Research Article  
**Corresponding Author**: Zijie Deng (Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization, Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China; E-mail: 3335196397vip@gmail.com)

---

## Abstract

Climate warming intensifies atmospheric vapor pressure deficit (VPD) alongside soil-moisture depletion, challenging hydrological models to extrapolate reliably into unprecedented warm-dry extremes. Traditional conceptual hydrological models fix evapotranspiration stress to rigid empirical formulas that often ignore stomatal closure under high VPD, whereas unconstrained neural-physics hybrid models risk learning physically inverted relationships to fit historical noise. Here we introduce the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), a mass-conserving three-store daily hydrological model in which the canopy-soil transpiration efficiency surface $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ is parameterized as a structurally monotone differentiable operator. Sign-constrained weights guarantee strictly non-negative moisture sensitivity ($\partial f_\theta / \partial S_{\mathrm{rel}} \ge 0$) and strictly non-positive atmospheric aridity sensitivity ($\partial f_\theta / \partial \mathrm{VPD} \le 0$) everywhere in the state space, while exact discrete-adjoint backpropagation enables fast, machine-accurate calibration. We evaluate DMEHO across 40 near-natural UK Benchmark Network catchments from CAMELS-GB (1985–2015, spanning aridity indices $0.12$ to $0.92$) using polygon-averaged daily forcing and a zero-leakage out-of-distribution (OOD) protocol that holds out the five hottest and driest years of each catchment for testing. Across all 40 catchments, DMEHO achieves a median OOD Kling–Gupta Efficiency (KGE) of 0.7916 (mean 0.7443) and maintains water mass-balance closure within $1.79 \times 10^{-11}\,\mathrm{mm}$, significantly outperforming a classical soil-only physical model (median KGE 0.7887, paired Wilcoxon $p = 0.045$), a fixed multiplicative Jarvis soil–VPD model (median KGE 0.7878, $p = 0.020$), and a nonlinear lagged machine-learning baseline (median KGE 0.7335, $p = 0.00095$). Gains are strongest in water-limited catchments ($\mathrm{AI} \ge 0.70$, $n = 21$), where DMEHO raises median OOD KGE to 0.7307 compared with 0.6676 for the soil-only model ($p = 0.048$), 0.6781 for the Jarvis model ($p = 0.023$), and 0.6166 for machine learning ($p = 0.0088$). Crucially, an unconstrained differentiable ablation with identical architecture and parameter count violates physical monotonicity on 54.6% of OOD drought states (92.3% in humid catchments and 32.5% in water-limited catchments), whereas DMEHO maintains 0.0% physical violation everywhere. Counterfactual simulations holding VPD at historical climatology show that elevated VPD during extreme warm-dry years suppresses catchment evapotranspiration by an average of $4.0\,\mathrm{mm\,yr^{-1}}$ (up to $34.5\,\mathrm{mm\,yr^{-1}}$), buffering drought runoff losses by $3.3\,\mathrm{mm\,yr^{-1}}$. Structurally enforcing eco-hydraulic monotonicity is therefore essential for physically trustworthy climate-impact attribution and out-of-distribution drought prediction.

**Keywords**: Differentiable hydrology; Vapor pressure deficit; Stomatal closure; Out-of-distribution drought; Monotonicity constraints; CAMELS-GB; Counterfactual attribution

---

## 1. Introduction

Accurate prediction of catchment water balance under compound warm-dry extremes is central to climate impact assessment, agricultural water planning, and drought risk management. As global surface temperatures rise, atmospheric vapor pressure deficit (VPD) increases nonlinearly even when relative humidity remains nearly constant (Yuan et al., 2019; Grossiord et al., 2020). Higher VPD increases atmospheric evaporative demand, yet plants actively reduce stomatal conductance to prevent hydraulic failure when VPD rises and root-zone soil moisture declines (Novick et al., 2016; Massmann et al., 2019). This competing interaction between atmospheric demand and eco-hydraulic stomatal regulation governs whether warming amplifies evapotranspiration (ET) and depletes streamflow, or partially buffers drought runoff through stomatal closure.

Existing hydrological and land-surface modeling frameworks struggle to represent this coupled response reliably under climate extrapolation. Classical conceptual catchment models rely on fixed empirical moisture-stress curves that depend solely on relative soil storage $S_{\mathrm{rel}}$ and omit direct VPD regulation. Empirical Jarvis-type extensions multiply soil-moisture stress by a fixed hyperbolic VPD factor, imposing separability and preventing the model from capturing nonlinear soil–VPD interaction curvature across diverse vegetation and soil types. Conversely, purely data-driven machine-learning models can capture complex correlations within historical records, but they do not conserve water mass and frequently degrade when extrapolating into warmer, drier climate regimes outside their training support (Kratzert et al., 2019; Shen et al., 2023).

Recent advances in differentiable physics-embedded modeling offer a promising middle ground by embedding neural parameterizations directly inside mass-conserving hydrological or land-surface differential equations (Shen et al., 2023; Feng et al., 2022; Jiang et al., 2025). However, an overlooked failure mode threatens the scientific validity of unconstrained differentiable hybrids: **physically inverted equifinality**. When calibrated against streamflow alone, an unconstrained neural stress function $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ has sufficient flexibility to compensate for forcing errors or routing biases by learning physically impossible gradients—such as predicting higher transpiration efficiency as soil dries ($\partial f_\theta / \partial S_{\mathrm{rel}} < 0$) or as atmospheric VPD rises ($\partial f_\theta / \partial \mathrm{VPD} > 0$). Although such an inverted model may achieve acceptable historical fit, its internal mechanism is physically false, rendering counterfactual climate-attribution experiments invalid.

In this study, we address this gap by formulating the **Differentiable Monotone Eco-Hydraulic Operator (DMEHO)**. Rather than adding soft penalty terms that can still be violated out of sample, DMEHO enforces eco-hydraulic monotonicity structurally through weight sign transformations inside a strictly mass-conserving three-store daily water-balance model, trained via exact discrete-adjoint backpropagation. We test three focused hypotheses across 40 near-natural UK Benchmark Network catchments from CAMELS-GB (1985–2015) under a strict zero-leakage out-of-distribution (OOD) warm-dry holdout protocol:

1. **Out-of-distribution skill**: Embedding a flexible, monotone eco-hydraulic operator improves daily streamflow prediction during unprecedented warm-dry years relative to classical soil-only physics, fixed multiplicative Jarvis physics, and pure machine learning, particularly in water-limited catchments.
2. **Necessity of structural monotonicity**: Removing sign constraints in an otherwise identical differentiable hybrid causes widespread physical gradient inversion under OOD drought states, confirming that structural monotonicity is mandatory for mechanistic reliability.
3. **Counterfactual climate attribution**: The strictly monotone physical kernel enables direct counterfactual separation of stomatal-hydraulic VPD suppression from precipitation deficits during extreme warm-dry years.

---

## 2. Data and Methods

### 2.1 Study Catchments and Polygon-Averaged Hydro-Meteorological Data

We use the Catchment Attributes and Meteorology for Large-sample Studies – Great Britain (CAMELS-GB) dataset (Coxon et al., 2020), which provides daily basin-area-weighted meteorological forcing and gauged streamflow for 671 catchments across Great Britain. Unlike single-cell reanalysis extraction—which can introduce severe spatial bias in mountainous or medium-to-large basins—all CAMELS-GB meteorological series are spatially averaged over exact catchment boundary polygons from 1 km gridded UK observations: CEH-GEAR precipitation ($P$, $\mathrm{mm\,d^{-1}}$) and CHESS-met Penman–Monteith potential evapotranspiration ($\mathrm{PET}$, $\mathrm{mm\,d^{-1}}$), 2 m air temperature ($T$, $^\circ\mathrm{C}$), and specific humidity ($q$, $\mathrm{g\,kg^{-1}}$).

To isolate natural climate–vegetation–hydrology interactions without confounding from dam operations, urban runoff, or snowmelt storage, we screen catchments using four strict criteria: (1) official UK Benchmark Network status (`benchmark_catch == 'Y'`), (2) zero reservoirs (`num_reservoir == 0`), (3) low urban cover (`urban_perc < 5%`), and (4) minimal snow fraction (`frac_snow <= 0.05`). A total of 101 catchments satisfy all four criteria across an aridity index ($\mathrm{AI} = \overline{\mathrm{PET}}/\overline{P}$) range of 0.12 to 0.92. Because water-limited dynamics are the primary focus of eco-hydraulic stress, our benchmark cohort ($n = 40$) retains all 21 water-limited benchmark catchments with $\mathrm{AI} \ge 0.70$, combined with 19 evenly stratified humid and transitional catchments spanning $\mathrm{AI} \in [0.12, 0.69]$. All experiments use the 30-year modern period 1985–2015 (10,957 daily time steps per catchment) to ensure high gauge completeness.

Daily catchment vapor pressure deficit ($\mathrm{VPD}$, $\mathrm{kPa}$) is computed physically from basin-averaged air temperature $T$ ($^\circ\mathrm{C}$), specific humidity $q_{\mathrm{kg}} = 10^{-3} q$ ($\mathrm{kg\,kg^{-1}}$), and elevation-adjusted barometric pressure $P_{\mathrm{atm}}(z) = 101.325\,(1 - 2.25577 \times 10^{-5} z)^{5.25588}$ (where $z$ is catchment mean elevation in meters):

$$e_s(T) = 0.6108 \exp\!\left(\frac{17.27\,T}{T + 237.3}\right), \qquad e_a = \frac{q_{\mathrm{kg}}\,P_{\mathrm{atm}}(z)}{0.622 + 0.378\,q_{\mathrm{kg}}}, \qquad \mathrm{VPD} = \max\bigl(0,\, e_s(T) - e_a\bigr). \tag{1}$$

Because $\mathrm{VPD}$ is derived purely from temperature, humidity, and elevation, it shares no common mathematical term with precipitation $P$ or streamflow $Q$, eliminating shared-variable correlation artifacts.

### 2.2 Zero-Leakage Out-of-Distribution (OOD) Warm-Dry Holdout Protocol

Standard chronological or random train–test splits rarely test true climate-change extrapolation. For each catchment, we exclude the first year (1985) as a hydrological state warm-up period and rank the remaining 29 full years by a standardized compound warm-dry stress score:

$$C_y = \frac{\overline{\mathrm{VPD}}_y - \mu_{\mathrm{VPD}}}{\sigma_{\mathrm{VPD}}} - \frac{\overline{P}_y - \mu_P}{\sigma_P}. \tag{2}$$

The five years with the highest compound stress score $C_y$ (corresponding to severe UK drought and heatwave years such as 1995, 2003, 2006, and 2011) are held out completely as the OOD test set. All model parameters are calibrated strictly on the remaining non-extreme years, ensuring zero temporal leakage (Figure 1).

### 2.3 Differentiable Monotone Eco-Hydraulic Operator (DMEHO)

DMEHO couples a strictly mass-conserving three-store daily water-balance model with an embedded structurally monotone eco-hydraulic stress operator. At daily step $t$, catchment storage comprises a root-zone soil moisture store $S_{r,t} \in [0, S_{\max}]$, a fast interflow/surface routing store $S_{f,t} \ge 0$, and a slow groundwater baseflow store $S_{g,t} \ge 0$ (all in $\mathrm{mm}$). Given daily forcing $(P_t, \mathrm{PET}_t, \mathrm{VPD}_t)$ and relative root-zone storage $S_{\mathrm{rel},t} = \mathrm{clip}(S_{r,t}/S_{\max}, 0, 1)$, the state update proceeds sequentially:

$$S_{\mathrm{avail},t} = S_{r,t} + P_t, \qquad O_t = \max(0, S_{\mathrm{avail},t} - S_{\max}), \qquad S_{1,t} = S_{\mathrm{avail},t} - O_t, \tag{3}$$

$$\mathrm{ET}_t = \min\!\bigl(\mathrm{PET}_t \, f_\theta(S_{\mathrm{rel},t}, \mathrm{VPD}_t),\, 0.95\,S_{1,t}\bigr), \qquad S_{2,t} = S_{1,t} - \mathrm{ET}_t, \tag{4}$$

$$R_t = \min\!\left(k_{\mathrm{perc}}\left(\frac{S_{2,t}}{S_{\max}}\right)^{b_{\mathrm{perc}}} S_{2,t},\, S_{2,t}\right), \qquad S_{r,t+1} = S_{2,t} - R_t, \tag{5}$$

$$Q_{\mathrm{fast},t} = k_{\mathrm{fast}}(S_{f,t} + O_t), \qquad S_{f,t+1} = (1 - k_{\mathrm{fast}})(S_{f,t} + O_t), \tag{6}$$

$$Q_{\mathrm{slow},t} = k_{\mathrm{base}}(S_{g,t} + R_t), \qquad S_{g,t+1} = (1 - k_{\mathrm{base}})(S_{g,t} + R_t), \qquad Q_t = Q_{\mathrm{fast},t} + Q_{\mathrm{slow},t}. \tag{7}$$

By algebraic construction, exact daily and multi-decadal mass conservation holds to machine precision:

$$\varepsilon_{\mathrm{MB}} = \left| \sum_{t=1}^{T}(P_t - \mathrm{ET}_t - Q_t) - \bigl[(S_{r,T+1}+S_{f,T+1}+S_{g,T+1}) - (S_{r,1}+S_{f,1}+S_{g,1})\bigr] \right| < 10^{-9}\,\mathrm{mm}. \tag{8}$$

The core methodological innovation is the embedded stress operator $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) \in (0, 1)$, defined as a single-hidden-layer monotone network with $H = 6$ hidden units:

$$h_k = \tanh\!\bigl(w_{S,k}\, S_{\mathrm{rel}} + w_{V,k}\, \mathrm{VPD} + b_{1,k}\bigr), \qquad f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) = \sigma\!\left(\sum_{k=1}^{H} w_{2,k}\, h_k + b_2\right), \tag{9}$$

where $\sigma(z) = (1 + e^{-z})^{-1}$ is the logistic sigmoid, and weights are structurally sign-constrained via the smooth positive transformation $\mathrm{softplus}(u) = \ln(1 + e^u) > 0$:

$$w_{S,k} = \mathrm{softplus}(a_{S,k}) > 0, \qquad w_{V,k} = -\mathrm{softplus}(a_{V,k}) < 0, \qquad w_{2,k} = \mathrm{softplus}(c_{2,k}) > 0. \tag{10}$$

Because $\sigma'(z) > 0$ and $\tanh'(z) = \mathrm{sech}^2(z) > 0$ everywhere, the chain rule guarantees exact physical monotonicity across the entire domain $(S_{\mathrm{rel}}, \mathrm{VPD}) \in [0, 1] \times [0, \infty)$ without needing post-hoc penalty weights:

$$\frac{\partial f_\theta}{\partial S_{\mathrm{rel}}} = f_\theta(1 - f_\theta)\sum_{k=1}^{H} w_{2,k}\,\mathrm{sech}^2(z_{1,k})\,w_{S,k} \ge 0, \qquad \frac{\partial f_\theta}{\partial \mathrm{VPD}} = f_\theta(1 - f_\theta)\sum_{k=1}^{H} w_{2,k}\,\mathrm{sech}^2(z_{1,k})\,w_{V,k} \le 0. \tag{11}$$

Furthermore, the smooth operator provides two closed-form mechanistic diagnostics: (1) a dimensionless **VPD Dominance Index** $D_{\mathrm{VPD}} \in [0, 1]$ comparing standardized atmospheric versus soil-moisture sensitivity,

$$D_{\mathrm{VPD}} = \frac{\left|\frac{\partial f_\theta}{\partial \mathrm{VPD}}\right|\sigma_{\mathrm{VPD}}}{\left|\frac{\partial f_\theta}{\partial \mathrm{VPD}}\right|\sigma_{\mathrm{VPD}} + \left|\frac{\partial f_\theta}{\partial S_{\mathrm{rel}}}\right|\sigma_{S_{\mathrm{rel}}}}, \tag{12}$$

and (2) the exact **second-order compound interaction curvature** $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$, which quantifies whether soil drying nonlinearly amplifies or dampens stomatal sensitivity to VPD.

All physical parameters $\phi = (\ln S_{\max}, \ln k_{\mathrm{perc}}, \ln b_{\mathrm{perc}}, \ln k_{\mathrm{fast}}, \ln k_{\mathrm{base}})$ and operator parameters $\theta$ are jointly optimized using L-BFGS-B with **exact discrete-adjoint backpropagation** through Equations (3)–(7), minimizing variance-normalized streamflow mean squared error on training days plus weak $L_2$ regularization ($\lambda = 10^{-4}$) on $\theta$. Finite-difference verification confirmed that exact adjoint gradients match centered numerical gradients to within $10^{-5}$ across all parameters.

**Table 1. Summary of core symbols, physical definitions, and units.**

| Symbol | Definition | Units |
| :--- | :--- | :--- |
| $P_t, \mathrm{PET}_t, \mathrm{ET}_t, Q_t$ | Daily precipitation, potential ET, actual ET, and total streamflow | $\mathrm{mm\,d^{-1}}$ |
| $\mathrm{VPD}_t$ | Daily catchment vapor pressure deficit | $\mathrm{kPa}$ |
| $S_{r,t}, S_{f,t}, S_{g,t}$ | Root-zone soil, fast routing, and slow groundwater water stores | $\mathrm{mm}$ |
| $S_{\mathrm{rel},t}$ | Relative root-zone storage ($S_{r,t}/S_{\max}$) | dimensionless |
| $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ | Canopy–soil transpiration efficiency operator | dimensionless, $(0,1)$ |
| $\mathrm{AI}$ | Catchment aridity index ($\overline{\mathrm{PET}}/\overline{P}$) | dimensionless |
| $D_{\mathrm{VPD}}$ | Standardized VPD-versus-soil-moisture dominance index | dimensionless, $[0,1]$ |

### 2.4 Fair Baselines, Structural Ablation, and Counterfactual Attribution

To isolate the true methodological value of DMEHO without strawman comparisons, we evaluate four competing models on identical training and OOD holdout years:

1. **ClassicSoilPhysics**: Identical three-store mass-conserving hydrology (Equations 3–7), with classical soil-only stress $f(S_{\mathrm{rel}}) = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c))$ and no VPD dependence, calibrated via exact discrete adjoint.
2. **JarvisParametric**: Identical three-store hydrology with a classical multiplicative Jarvis soil–VPD stress curve $f(S_{\mathrm{rel}}, \mathrm{VPD}) = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c)) / (1 + \gamma\,\mathrm{VPD})$, calibrated via exact discrete adjoint.
3. **BlackBoxML**: A Ridge-regularized nonlinear multi-lag regressor using current and 3-, 7-, 30-, and 90-day rolling means of $P$, $\mathrm{PET}$, and $\mathrm{VPD}$, plus quadratic and cross-interaction terms, without mass conservation.
4. **UnconstrainedDiff (Structural Ablation)**: Identical to DMEHO in every respect (same three-store ODE, same $H = 6$ neural architecture, same exact-adjoint L-BFGS-B optimizer and regularization), except that the monotonicity sign constraints in Equation (10) are removed.

Performance is evaluated on unseen OOD warm-dry years using the Kling–Gupta Efficiency (KGE), Nash–Sutcliffe Efficiency (NSE), and Mean Absolute Error (MAE, following Willmott & Matsuura, 2005). Statistical significance of paired KGE differences across catchments is assessed with one-sided Wilcoxon signed-rank tests. Finally, to quantify the direct eco-hydraulic impact of elevated VPD during extreme warm-dry years, we run counterfactual simulations inside each fitted DMEHO catchment model holding $\mathrm{VPD}_t$ at its training-period day-of-year climatology (`fixed_vpd`) while retaining observed $P_t$ and $\mathrm{PET}_t$. The difference $\Delta \mathrm{ET}_{\mathrm{VPD}} = \mathrm{ET}_{\mathrm{factual}} - \mathrm{ET}_{\mathrm{fixed\_vpd}}$ isolates direct stomatal-hydraulic ET suppression, and $\Delta Q_{\mathrm{VPD}} = Q_{\mathrm{factual}} - Q_{\mathrm{fixed\_vpd}}$ measures the resulting drought runoff buffering.

---

## 3. Results

### 3.1 Out-of-Distribution Drought Prediction Skill Across Aridity Regimes

Across all 40 near-natural UK Benchmark Network catchments, DMEHO achieves the highest median OOD warm-dry streamflow KGE (0.7916; mean 0.7443) while maintaining exact water mass conservation ($\max \varepsilon_{\mathrm{MB}} = 1.79 \times 10^{-11}\,\mathrm{mm}$; Table 2). Paired one-sided Wilcoxon signed-rank tests confirm that DMEHO significantly outperforms all three standard baselines: ClassicSoilPhysics ($p = 0.045$, 60.0% win rate), JarvisParametric ($p = 0.020$, 62.5% win rate), and BlackBoxML ($p = 0.00095$, 77.5% win rate).

**Table 2. Out-of-distribution (OOD) extreme warm-dry streamflow performance (median / mean KGE), paired Wilcoxon $p$-values (DMEHO $>$ baseline), and physical monotonicity violation rates across 40 near-natural CAMELS-GB catchments (1985–2015).**

| Climatic Regime | ClassicSoilPhysics | JarvisParametric | BlackBoxML | UnconstrainedDiff (Abl.) | **DMEHO (Ours)** | Unconstrained Violation (%) | **DMEHO Violation (%)** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **All Catchments ($n = 40$)** | 0.7887 / 0.7268 ($p=0.045$) | 0.7878 / 0.7242 ($p=0.020$) | 0.7335 / 0.6620 ($p<0.001$) | 0.7863 / 0.7451 ($p=0.379$) | **0.7916 / 0.7443** | 54.6% | **0.0%** |
| **Humid ($\mathrm{AI} < 0.50$, $n = 13$)** | 0.8449 / 0.8406 ($p=0.863$) | 0.8452 / 0.8409 ($p=0.991$) | 0.8295 / 0.8210 ($p=0.047$) | 0.8445 / 0.8397 ($p=0.607$) | **0.8436 / 0.8395** | 92.3% | **0.0%** |
| **Transitional ($0.50 \le \mathrm{AI} < 0.70$, $n = 6$)** | 0.8018 / 0.7871 ($p=0.047$) | 0.7992 / 0.7883 ($p=0.016$) | 0.7222 / 0.7271 ($p=0.156$) | 0.7954 / 0.7804 ($p=0.016$) | **0.8039 / 0.7943** | 50.0% | **0.0%** |
| **Water-Limited ($\mathrm{AI} \ge 0.70$, $n = 21$)** | 0.6676 / 0.6392 ($p=0.048$) | 0.6781 / 0.6336 ($p=0.023$) | 0.6166 / 0.5449 ($p=0.009$) | 0.7262 / 0.6764 ($p=0.607$) | **0.7307 / 0.6711** | 32.5% | **0.0%** |

Stratifying catchments by climatic aridity reveals a clear physical regime separation (Figure 2). In humid, energy-limited upland catchments ($\mathrm{AI} < 0.50$, $n = 13$), root-zone moisture rarely constrains evapotranspiration, so all mass-conserving physical models achieve virtually identical OOD skill (median KGE $\approx 0.844$), while BlackBoxML lags significantly (median 0.8295, $p = 0.047$). Once catchments enter the transitional ($0.50 \le \mathrm{AI} < 0.70$, $n = 6$) and water-limited ($\mathrm{AI} \ge 0.70$, $n = 21$) regimes, however, classical parametric formulas and BlackBoxML deteriorate markedly during warm-dry extremes. In transitional basins, DMEHO beats JarvisParametric and UnconstrainedDiff in 100% of catchments ($p = 0.016$). In water-limited basins, DMEHO raises median OOD KGE to 0.7307—a gain of $+0.0631$ over ClassicSoilPhysics ($p = 0.048$), $+0.0526$ over JarvisParametric ($p = 0.023$), and $+0.1141$ over BlackBoxML ($p = 0.0088$). Individual drought-sensitive southeastern basins exhibit particularly large gains, including gauges `34011` ($\mathrm{AI}=0.76$; DMEHO KGE 0.793 vs. ClassicSoil 0.491 and Jarvis 0.494), `30012` ($\mathrm{AI}=0.80$; DMEHO 0.839 vs. ClassicSoil 0.580), and `54036` ($\mathrm{AI}=0.71$; DMEHO 0.667 vs. ClassicSoil 0.556 and Jarvis 0.313).

### 3.2 Structural Ablation: Unconstrained Hybrids Suffer Widespread Physical Inversion

Comparing DMEHO against the unconstrained differentiable ablation (`UnconstrainedDiff`) reveals the central methodological finding of this study (Figure 3). Although `UnconstrainedDiff` attains a similar aggregate median OOD KGE (0.7863 vs. 0.7916 overall; 0.7262 vs. 0.7307 in water-limited basins), it achieves that runoff fit by **violating physical eco-hydraulic monotonicity on 54.6% of all OOD drought states**. The inversion is most severe in humid catchments (92.3% violation rate), remains high in transitional catchments (50.0%), and still affects nearly one-third (32.5%) of OOD states in water-limited catchments.

Contour diagnostics of the learned stress surfaces $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ (Figure 3a–b) illustrate why this occurs: without sign constraints, the neural operator frequently learns positive $\partial f_\theta / \partial \mathrm{VPD} > 0$ or negative $\partial f_\theta / \partial S_{\mathrm{rel}} < 0$ slopes to absorb residual rainfall or PET timing errors. By contrast, DMEHO enforces exact monotonicity across every point in $(S_{\mathrm{rel}}, \mathrm{VPD})$ space (0.0% violation across all 40 catchments) while simultaneously achieving higher median OOD KGE than the unconstrained model in every non-humid regime.

### 3.3 Eco-Hydraulic Mechanisms and Counterfactual VPD Attribution

Because DMEHO guarantees physically consistent first- and second-order derivatives, its learned operators can be interrogated directly for hydrological mechanism discovery (Figure 4). Across the 40 catchments, the standardized VPD Dominance Index $D_{\mathrm{VPD}}$ spans both soil-dominated ($D_{\mathrm{VPD}} < 0.35$) and VPD-dominated ($D_{\mathrm{VPD}} > 0.55$) regimes, reflecting local differences in soil storage capacity, land cover, and seasonal water deficit. The non-zero second-order compound interaction curvature $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$ confirms that real catchment transpiration responses depart from the separable multiplicative structure assumed by fixed Jarvis formulations.

Counterfactual attribution experiments inside the fitted DMEHO physical kernel quantify the hydrological consequence of elevated VPD during extreme warm-dry years (Figure 5). Holding VPD at historical day-of-year climatology reveals that higher VPD directly suppresses actual evapotranspiration across all 40 catchments by a mean of $-4.0\,\mathrm{mm\,yr^{-1}}$ (reaching $-34.5\,\mathrm{mm\,yr^{-1}}$ at gauge `54036` and $-17.7\,\mathrm{mm\,yr^{-1}}$ at gauge `68005`). Through strict water conservation, this stomatal-hydraulic ET suppression buffers drought streamflow losses by a mean of $+3.3\,\mathrm{mm\,yr^{-1}}$ ($+2.24\,\mathrm{mm\,yr^{-1}}$ in water-limited basins and $+5.57\,\mathrm{mm\,yr^{-1}}$ in humid basins), with the remainder retained as root-zone and groundwater storage carryover.

### 3.4 High-VPD Drought-Day Accuracy and Multi-Seed Stability

To verify that DMEHO's gains are not restricted to wet-season flood peaks, we evaluated daily Mean Absolute Error (MAE) specifically on the top 25% highest-VPD drought days within each catchment's OOD warm-dry years. In water-limited catchments ($\mathrm{AI} \ge 0.70$, $n = 21$), DMEHO reduces mean high-VPD drought-day MAE by **19.3%** compared with ClassicSoilPhysics ($0.1171$ vs. $0.1451\,\mathrm{mm\,d^{-1}}$; median $0.1292$ vs. $0.1392\,\mathrm{mm\,d^{-1}}$; 66.7% win rate, Wilcoxon $p = 0.059$). Across five independent random initializations (seeds 7, 21, 42, 99, and 123) on representative water-limited gauges, DMEHO maintains 0.0% physical monotonicity violation across every run and shows tight convergence at gauges `54034` (OOD KGE $0.7257 \pm 0.0033$) and `30012` ($0.8350 \pm 0.0056$). At gauge `34011`, L-BFGS-B exhibits two distinct local optima across seeds (mean $0.6198 \pm 0.1428$, with two seeds reaching $0.794$–$0.796$ and three converging near $0.503$), underscoring that multi-start initialization is advisable in non-convex eco-hydraulic calibration.

---

## 4. Discussion

### 4.1 Why Structural Monotonicity Matters for Climate-Impact Hydrology

A recurring concern in climate-impact modeling is that flexible machine-learning hybrids may achieve high historical accuracy for the wrong physical reasons—a problem closely analogous to equifinality in conceptual hydrology (Beven, 2006; Shen et al., 2023). Our ablation experiment provides direct empirical evidence of this risk on 40 real near-natural catchments: an unconstrained differentiable hybrid violates basic eco-hydraulic monotonicity on more than half of unseen warm-dry states (54.6%), and on 92.3% of states in humid catchments where ET stress is weakly identifiable from streamflow alone. If such a model were driven by future CMIP6 warming scenarios with substantially higher VPD, its inverted $\partial f_\theta / \partial \mathrm{VPD} > 0$ gradient would spuriously amplify evapotranspiration and exaggerate future drought severity. Structurally embedding monotonicity into the network parameterization eliminates this failure mode completely at zero cost to predictive skill—and actually improves median OOD KGE in transitional and water-limited basins by acting as a physically grounded inductive bias.

### 4.2 Why DMEHO Outperforms Fixed Jarvis Parameterizations in Water-Limited Basins

Notably, DMEHO significantly outperforms not only the soil-only physical model ($p = 0.048$ in water-limited basins) but also the VPD-aware `JarvisParametric` baseline ($p = 0.023$, 71.4% win rate). This demonstrates that the performance gain does not stem merely from adding VPD as an input variable. Rather, fixed multiplicative Jarvis curves enforce a rigid hyperbolic decay $(1 + \gamma\,\mathrm{VPD})^{-1}$ that cannot represent threshold-like stomatal closure or non-separable soil–VPD interaction curvature ($\partial^2 f_\theta / \partial S_{\mathrm{rel}}\,\partial \mathrm{VPD} \ne 0$). By learning a flexible yet strictly monotone 2D eco-hydraulic surface via exact discrete-adjoint gradients, DMEHO adapts to catchment-specific rooting depth, canopy conductance, and soil hydraulic traits while preserving exact mass conservation.

### 4.3 Limitations and Future Directions

Three transparent limitations bound the scope of this study and define clear next steps:

1. **Climatic aridity ceiling**: Although CAMELS-GB provides exceptionally high-resolution (1 km) polygon-averaged forcing and rigorously audited near-natural benchmark catchments, Great Britain's maritime climate limits annual aridity indices to $\mathrm{AI} \le 0.92$. Extending DMEHO to truly semi-arid and arid catchments ($\mathrm{AI} \in [1.0, 3.0]$, e.g., western US and Australian basins in Caravan-MultiMet; Shalev & Kratzert, 2026) is an important next step to test whether VPD suppression and soil–VPD curvature intensify further under chronic water limitation.
2. **Independent evapotranspiration validation**: In the present benchmark, DMEHO was calibrated solely against gauged streamflow $Q$ and evaluated on OOD streamflow. While structural monotonicity prevents physical gradient inversion, joint multi-objective validation against independent eddy-covariance flux towers (FLUXNET2015 / ICOS) or satellite-driven ET products (GLEAM v4) will further constrain internal ET–storage partitioning.
3. **Vegetation dynamics and $\mathrm{CO}_2$ fertilization**: The current operator treats canopy structure as stationary over the 30-year historical window. For centennial CMIP6 projections, augmenting the monotone operator with dynamic leaf area index ($\mathrm{LAI}$) and atmospheric $\mathrm{CO}_2$ concentration (preserving $\partial f/\partial \mathrm{CO}_2 \le 0$ for stomatal conductance) is a natural extension of the exact-adjoint framework.

---

## 5. Conclusions

We developed and evaluated the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), a strictly mass-conserving daily hydrological model with structurally monotone canopy–soil stress parameterization and exact discrete-adjoint calibration. Across 40 near-natural UK Benchmark Network catchments (1985–2015) tested under zero-leakage OOD extreme warm-dry holdouts, DMEHO significantly outperforms classical soil-only physics, fixed Jarvis soil–VPD physics, and nonlinear machine learning—achieving its largest gains in water-limited catchments ($\mathrm{AI} \ge 0.70$, median OOD KGE 0.7307 vs. 0.6676 for soil-only physics). Crucially, removing structural monotonicity causes 54.6% physical gradient inversion under OOD drought, whereas DMEHO guarantees 0.0% violation and $< 1.8 \times 10^{-11}\,\mathrm{mm}$ water balance closure. Structural monotonicity is therefore not a cosmetic constraint, but a necessary foundation for trustworthy differentiable climate-impact modeling and counterfactual drought attribution.

---

## Data and Code Availability

The CAMELS-GB dataset is openly available from the UK Centre for Ecology & Hydrology Environmental Information Data Centre (Coxon et al., 2020; https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9). All DMEHO model code (`src/dmeho/`), automated physics-gate and exact-adjoint verification tests (`tests/test_dmeho_core.py`), full 40-catchment experiment scripts (`experiments/run_full_benchmark.py`), figure-generation scripts (`experiments/generate_figures.py`), and benchmark result tables (`results/full_40_benchmark_results.csv`, `results/full_40_statistical_summary.json`) are maintained under Git version control and prepared for archival on GitHub and Zenodo with a persistent DOI upon manuscript submission.

## Generative AI Disclosure (Inter-Research Policy Compliance)

In accordance with the Inter-Research Generative AI Policy, the authors disclose that a generative AI assistant (Google Gemini) was used to assist with literature synthesis, software engineering of the discrete-adjoint Python implementation, automated testing, and English-language editing for clarity. All mathematical formulations, physical constraints, experimental designs, statistical analyses, and scientific interpretations were verified against exact numerical tests and empirical CAMELS-GB outputs by the authors, who take full responsibility for the integrity and accuracy of the manuscript.

---

## References

- Beven, K. (2006). A manifesto for the equifinality thesis. *Journal of Hydrology*, 320(1–2), 18–36.
- Coxon, G., Addor, N., Bloomfield, J. P., Freer, J., Fry, M., Hannaford, J., et al. (2020). CAMELS-GB: hydrometeorological time series and landscape attributes for 671 catchments in Great Britain. *Earth System Science Data*, 12(4), 2459–2483.
- Feng, D., Liu, J., Lawson, K., & Shen, C. (2022). Differentiable, learnable, regionalized process-based models with multiphysical outputs can approach state-of-the-art hydrologic prediction accuracy. *Water Resources Research*, 58(10), e2022WR032404.
- Grossiord, C., Buckley, T. N., Cernusak, L. A., Novick, K. A., Poulter, B., Siegwolf, R. T., et al. (2020). Plant responses to rising vapor pressure deficit. *New Phytologist*, 226(6), 1550–1566.
- Jiang, S., et al. (2025). Differentiable land-surface and canopy modeling for ecohydrological parameterization (JAX-CanVeg). *Water Resources Research*.
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., & Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *Hydrology and Earth System Sciences*, 23(12), 5089–5110.
- Massmann, A., Gentine, P., & Lin, C. (2019). When does vapor pressure deficit drive or reduce evapotranspiration? *Journal of Advances in Modeling Earth Systems*, 11(10), 3305–3320.
- Novick, K. A., Ficklin, D. L., Stoy, P. C., Williams, C. A., Bohrer, G., Oishi, A. C., et al. (2016). The increasing importance of atmospheric demand for ecosystem water and carbon fluxes. *Nature Climate Change*, 6(11), 1023–1027.
- Shalev, G., & Kratzert, F. (2026). Caravan MultiMet: Extending Caravan with Multiple Weather Nowcasts and Forecasts. *arXiv preprint* arXiv:2411.09459.
- Shen, C., Appling, A. P., Gentine, P., Bandai, T., Gupta, H., Tartakovsky, A., et al. (2023). Differentiable modelling to unify machine learning and physical models for geosciences. *Nature Reviews Earth & Environment*, 4(8), 552–567.
- Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research*, 30(1), 79–82.
- Yuan, W., Zheng, Y., Piao, S., Ciais, P., Lombardozzi, D., Wang, Y., et al. (2019). Increased atmospheric vapor pressure deficit reduces global vegetation growth. *Science Advances*, 5(8), eaax1396.
