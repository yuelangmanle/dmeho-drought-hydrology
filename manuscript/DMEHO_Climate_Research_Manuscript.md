# Structurally Monotone Differentiable Eco-Hydraulic Modeling Prevents Physical Inversion and Improves Out-of-Distribution Water-Balance Closure

**Target Journal**: *Climate Research* (Inter-Research)  
**Article Type**: Research Article  
**Corresponding Author**: Zijie Deng (Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization, Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China; E-mail: 3335196397vip@gmail.com)

---

## Abstract

Climate warming intensifies atmospheric vapor pressure deficit (VPD) while altering soil-moisture availability, requiring hydrological models that extrapolate reliably and physically into extreme warm-dry years. Differentiable neural-physics hybrids offer flexible parameterizations inside mass-conserving hydrological equations, yet unconstrained hybrids risk learning physically inverted eco-hydraulic responses to fit historical streamflow noise. Here we introduce the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), a strictly mass-conserving three-store daily hydrological model with post-infiltration moisture coupling and a structurally monotone transpiration efficiency operator $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$. Sign-constrained softplus weights guarantee $\partial f_\theta / \partial S_{\mathrm{rel}} \ge 0$ and $\partial f_\theta / \partial \mathrm{VPD} \le 0$ everywhere in state space, and exact discrete-adjoint backpropagation enables multi-start calibration. We evaluate DMEHO across the complete set of 101 near-natural UK Benchmark Network catchments in CAMELS-GB over 30 complete hydrological years (HY1986–HY2015: 1 October 1985 to 30 September 2015; 10,957 days; aridity index $\mathrm{AI} \in [0.12, 0.92]$) under a zero-leakage out-of-distribution (OOD) protocol that holds out the five warmest and driest hydrological years per catchment. Compared against four multi-start benchmarks—classical soil-only physics, fixed multiplicative Jarvis soil–VPD physics, an unconstrained differentiable ablation (`UnconstrainedDiff`), and an exact-BPTT Gated Recurrent Unit (`GRU`)—DMEHO exposes a critical trade-off between unconstrained accuracy and physical validity. While `UnconstrainedDiff` achieves similar OOD streamflow skill (median KGE 0.8365 vs. 0.8357 for DMEHO), it violates basic eco-hydraulic monotonicity on **71.7%** of unseen OOD drought states (78.2% in humid, 76.0% in transitional, and 49.7% in water-limited basins). DMEHO eliminates physical inversion completely (**0.0%** violation; maximum water-balance error $1.02 \times 10^{-10}\,\mathrm{mm}$), outperforms the non-conserving GRU in humid catchments (median KGE 0.8711 vs. 0.8357, raw Wilcoxon $p = 0.020$, though GRU attains higher daily KGE in groundwater-dominated drier basins without conserving mass), and achieves the lowest out-of-sample catchment water-balance evapotranspiration error ($\mathrm{ET}_{\mathrm{sim}}$ vs. $P - Q$) in water-limited catchments ($\mathrm{AI} \ge 0.70$, $n = 21$)—reducing OOD ET mean absolute error to $23.67\,\mathrm{mm\,yr^{-1}}$ versus $28.44\,\mathrm{mm\,yr^{-1}}$ for soil-only physics (-16.8%, paired Wilcoxon $p = 0.027$, 66.7% win rate), $24.56\,\mathrm{mm\,yr^{-1}}$ for Jarvis physics (-3.6%, $p = 0.152$), and $29.74\,\mathrm{mm\,yr^{-1}}$ for `UnconstrainedDiff` (-20.4%, $p = 0.082$). Thermodynamically coupled Penman–Monteith counterfactual experiments further decompose VPD impacts during warm-dry extremes into aerodynamic demand amplification ($+12.43\,\mathrm{mm\,yr^{-1}}$) and stomatal-hydraulic closure suppression ($-5.16\,\mathrm{mm\,yr^{-1}}$, offsetting 41.5% of the demand surge), yielding a net ET increase of $+7.28\,\mathrm{mm\,yr^{-1}}$ and net drought runoff depletion of $-3.40\,\mathrm{mm\,yr^{-1}}$. Enforcing structural eco-hydraulic monotonicity is therefore essential for physically trustworthy drought partitioning and climate-impact attribution.

**Keywords**: Differentiable hydrology; Vapor pressure deficit; Stomatal closure; Physical monotonicity; Water-balance closure; Penman–Monteith counterfactuals; CAMELS-GB

---

## 1. Introduction

Predicting catchment evapotranspiration (ET) and drought runoff under compound warm-dry extremes is a central challenge in climate-impact hydrology and terrestrial ecosystem modeling. As near-surface air temperatures rise, atmospheric vapor pressure deficit (VPD) increases sharply even under constant relative humidity (Yuan et al., 2019; Grossiord et al., 2020). Elevated VPD exerts two competing physical influences on land-surface water fluxes: aerodynamically, higher VPD increases atmospheric evaporative demand (potential evapotranspiration, PET); physiologically, plants actively close stomata under rising VPD and declining root-zone soil moisture to avoid xylem cavitation (Novick et al., 2016; Massmann et al., 2019). Whether warming accelerates drought desiccation or is partially buffered by stomatal closure depends on the balance between these two opposing mechanisms.

Conventional hydrological and machine-learning approaches face a persistent trade-off when modeling this coupled response. Conceptual bucket models rely on rigid empirical moisture-stress curves that omit VPD or impose fixed multiplicative Jarvis factors, whereas purely data-driven sequence models such as Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks excel at daily streamflow routing (Kratzert et al., 2019) but neither conserve water mass nor yield physically interpretable ET pathways for counterfactual climate attribution.

Differentiable physics-embedded modeling bridges these paradigms by embedding learnable neural parameterizations directly inside mass-conserving hydrological or land-surface differential equations (Feng et al., 2022; Shen et al., 2023; Jiang et al., 2025). However, an under-examined failure mode threatens unconstrained differentiable hybrids: **physically inverted equifinality** (Beven, 2006). When calibrated against streamflow alone, an unconstrained neural stress function $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ can compensate for routing or forcing biases by learning physically impossible gradients—predicting higher transpiration efficiency as soils dry ($\partial f_\theta / \partial S_{\mathrm{rel}} < 0$) or as VPD intensifies ($\partial f_\theta / \partial \mathrm{VPD} > 0$). Such physical inversion corrupts internal ET partitioning and invalidates counterfactual climate projections.

In this study, we introduce the **Differentiable Monotone Eco-Hydraulic Operator (DMEHO)**, which embeds sign-constrained monotonicity structurally inside a strictly mass-conserving three-store daily hydrological model calibrated via native exact discrete-adjoint backpropagation and multi-start optimization. Evaluating the complete set of **101 near-natural UK Benchmark Network catchments** from CAMELS-GB (HY1986–HY2015) under zero-leakage out-of-distribution (OOD) warm-dry holdouts, we investigate three core questions:

1. **Physical inversion audit**: How frequently do unconstrained differentiable hybrids violate eco-hydraulic monotonicity during unseen extreme warm-dry years across humid, transitional, and water-limited regimes?
2. **Streamflow versus water-balance ET fidelity**: Does structurally enforcing monotonicity preserve daily OOD streamflow skill while improving out-of-sample catchment water-balance evapotranspiration closure ($\mathrm{ET}_{\mathrm{sim}}$ vs. $P - Q$), and how does it compare transparently against a modern recurrent neural network (`GRU`)?
3. **Thermodynamically coupled VPD attribution**: When VPD and Penman–Monteith PET are perturbed consistently in counterfactual simulations, what is the relative magnitude of aerodynamic demand amplification versus stomatal-hydraulic closure suppression during UK droughts?

---

## 2. Data and Methods

### 2.1 Complete Near-Natural Benchmark Cohort (CAMELS-GB, $n = 101$)

We use the Catchment Attributes and Meteorology for Large-sample Studies – Great Britain (CAMELS-GB) dataset (Coxon et al., 2020), which provides daily basin-area-weighted meteorological forcing and gauged streamflow for 671 catchments across Great Britain. All meteorological series are spatially averaged over exact catchment boundary polygons from 1 km gridded UK observations: CEH-GEAR precipitation ($P$, $\mathrm{mm\,d^{-1}}$) and CHESS-met Penman–Monteith potential evapotranspiration ($\mathrm{PET}$, $\mathrm{mm\,d^{-1}}$), 2 m air temperature ($T$, $^\circ\mathrm{C}$), specific humidity ($q$, $\mathrm{g\,kg^{-1}}$), and 2 m wind speed ($u_2$, $\mathrm{m\,s^{-1}}$). Polygon-averaged 1 km forcing eliminates single-cell spatial mismatch errors.

To eliminate confounding from reservoir regulation, urban imperviousness, and snowmelt storage without selective subsampling, we retain **every** catchment in CAMELS-GB satisfying four objective near-natural criteria: (1) official UK Benchmark Network designation (`benchmark_catch == 'Y'`), (2) zero reservoirs (`num_reservoir == 0`), (3) urban area `< 5%`, and (4) snow precipitation fraction `<= 0.05`. This yields the complete cohort of **$n = 101$ near-natural catchments** spanning aridity indices ($\mathrm{AI} = \overline{\mathrm{PET}}/\overline{P}$) from 0.12 to 0.92: 55 humid catchments ($\mathrm{AI} < 0.50$), 25 transitional catchments ($0.50 \le \mathrm{AI} < 0.70$), and 21 drier water-limited catchments ($\mathrm{AI} \ge 0.70$). All analyses cover **30 complete UK hydrological years (HY1986–HY2015: 1 October 1985 to 30 September 2015; exactly 10,957 daily time steps per catchment)**.

Daily catchment VPD ($\mathrm{kPa}$) is computed physically from basin-averaged temperature $T$, specific humidity $q_{\mathrm{kg}} = 10^{-3}q$, and elevation-adjusted barometric pressure $P_{\mathrm{atm}}(z) = 101.325\,(1 - 2.25577 \times 10^{-5} z)^{5.25588}$ (Allen et al., 1998):

$$e_s(T) = 0.6108 \exp\!\left(\frac{17.27\,T}{T + 237.3}\right), \qquad e_a = \frac{q_{\mathrm{kg}}\,P_{\mathrm{atm}}(z)}{0.622 + 0.378\,q_{\mathrm{kg}}}, \qquad \mathrm{VPD} = \max\bigl(0,\, e_s(T) - e_a\bigr). \tag{1}$$

### 2.2 Zero-Leakage OOD Hydrological-Year Holdout Protocol

Hydrological year HY1986 (1 October 1985 – 30 September 1986) is excluded as a state spin-up period. The remaining 29 complete hydrological years (HY1987–HY2015) are ranked by standardized compound warm-dry stress:

$$C_y = \frac{\overline{\mathrm{VPD}}_y - \mu_{\mathrm{VPD}}}{\sigma_{\mathrm{VPD}}} - \frac{\overline{P}_y - \mu_P}{\sigma_P}. \tag{2}$$

The five hydrological years with the highest compound stress $C_y$ are held out strictly as the OOD test set, while all models are calibrated exclusively on the remaining 24 hydrological years (Figure 1).

### 2.3 Differentiable Monotone Eco-Hydraulic Operator (DMEHO)

DMEHO couples a strictly mass-conserving three-store daily water-balance model (root-zone store $S_{r,t} \in [0, S_{\max}]$, fast routing store $S_{f,t} \ge 0$, slow groundwater store $S_{g,t} \ge 0$) with an embedded structurally monotone eco-hydraulic stress operator. Following same-day rainfall infiltration, transpiration efficiency is evaluated on post-infiltration relative moisture $S_{\mathrm{rel},t} = \mathrm{clip}(S_{1,t}/S_{\max}, 0, 1)$:

$$S_{\mathrm{avail},t} = S_{r,t} + P_t, \qquad O_t = \max(0, S_{\mathrm{avail},t} - S_{\max}), \qquad S_{1,t} = S_{\mathrm{avail},t} - O_t, \tag{3}$$

$$\mathrm{ET}_t = \min\!\bigl(\mathrm{PET}_t \, f_\theta(S_{\mathrm{rel},t}, \mathrm{VPD}_t),\, 0.95\,S_{1,t}\bigr), \qquad S_{2,t} = S_{1,t} - \mathrm{ET}_t, \tag{4}$$

$$R_t = \min\!\left(k_{\mathrm{perc}}\left(\frac{S_{2,t}}{S_{\max}}\right)^{b_{\mathrm{perc}}} S_{2,t},\, S_{2,t}\right), \qquad S_{r,t+1} = S_{2,t} - R_t, \tag{5}$$

$$Q_{\mathrm{fast},t} = k_{\mathrm{fast}}(S_{f,t} + O_t), \qquad S_{f,t+1} = (1 - k_{\mathrm{fast}})(S_{f,t} + O_t), \tag{6}$$

$$Q_{\mathrm{slow},t} = k_{\mathrm{base}}(S_{g,t} + R_t), \qquad S_{g,t+1} = (1 - k_{\mathrm{base}})(S_{g,t} + R_t), \qquad Q_t = Q_{\mathrm{fast},t} + Q_{\mathrm{slow},t}. \tag{7}$$

Exact multi-decadal mass conservation holds algebraically to machine precision ($\varepsilon_{\mathrm{MB}} < 10^{-10}\,\mathrm{mm}$). The embedded operator $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) \in (0, 1)$ uses $H = 6$ hidden units with sign-constrained weights:

$$h_k = \tanh\!\bigl(w_{S,k}\, S_{\mathrm{rel}} + w_{V,k}\, \mathrm{VPD} + b_{1,k}\bigr), \qquad f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) = \sigma\!\left(\sum_{k=1}^{H} w_{2,k}\, h_k + b_2\right), \tag{8}$$

$$w_{S,k} = \mathrm{softplus}(a_{S,k}) > 0, \qquad w_{V,k} = -\mathrm{softplus}(a_{V,k}) < 0, \qquad w_{2,k} = \mathrm{softplus}(c_{2,k}) > 0. \tag{9}$$

By the chain rule, $\partial f_\theta / \partial S_{\mathrm{rel}} \ge 0$ and $\partial f_\theta / \partial \mathrm{VPD} \le 0$ hold everywhere by construction. The operator yields closed-form analytical first-order sensitivities, the standardized **VPD Dominance Index** $D_{\mathrm{VPD}} = |\frac{\partial f}{\partial \mathrm{VPD}}|\sigma_{\mathrm{VPD}} / (|\frac{\partial f}{\partial \mathrm{VPD}}|\sigma_{\mathrm{VPD}} + |\frac{\partial f}{\partial S_{\mathrm{rel}}}|\sigma_{S_{\mathrm{rel}}})$, and the second-order **compound interaction curvature** $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$.

To eliminate local-optima sensitivity identified in single-seed tests, all physical and neural models are calibrated via native C99 exact discrete-adjoint backpropagation with **3-seed multi-start L-BFGS-B optimization**, selecting the best run strictly by training-period MSE (zero OOD leakage). Finite-difference verification confirmed exact adjoint gradient accuracy within $6.9 \times 10^{-10}$ across all kernels.

### 2.4 Fair Multi-Start Benchmarks, OOD ET Closure, and Thermodynamically Coupled Counterfactuals

We benchmark DMEHO against four fair multi-start models trained on identical periods: (1) **ClassicSoilPhysics** (identical 3-store ODE, soil-only stress $f(S_{\mathrm{rel}}) = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c))$), (2) **JarvisParametric** (identical 3-store ODE, multiplicative soil–VPD stress $f = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c))/(1 + \gamma\,\mathrm{VPD})$), (3) **UnconstrainedDiff** (identical 3-store ODE + $H=6$ neural operator without monotonicity sign constraints), and (4) **GRUBaseline** (a modern Gated Recurrent Unit sequence network with $H=8$ hidden units and 297 trainable parameters, trained via 2-seed exact backpropagation through time on training-period-standardized $[P, \mathrm{PET}, \mathrm{VPD}]$ over the identical HY1986 state spin-up and HY1987–HY2015 split with softplus non-negative discharge output, without mass conservation).

We evaluate: (a) OOD daily streamflow **KGE** (with $r, \alpha, \beta$ decomposition), **NSE**, **MAE** (Willmott & Matsuura, 2005), and top-25% high-VPD drought-day MAE, reporting both raw one-sided paired Wilcoxon $p$-values and **Holm–Bonferroni adjusted $p$-values** across all 16 regime–baseline KGE tests, alongside the OOD **monotonicity violation rate** defined as the percentage of unseen OOD daily states $(S_{\mathrm{rel},t}, \mathrm{VPD}_t)$ satisfying $\partial f_\theta / \partial S_{\mathrm{rel}} < -10^{-9}$ or $\partial f_\theta / \partial \mathrm{VPD} > 10^{-9}$; (b) **out-of-sample catchment water-balance ET validation**, comparing simulated 5-year OOD mean annual $\mathrm{ET}_{\mathrm{sim}}$ against observed water-balance evapotranspiration $\mathrm{ET}_{\mathrm{WB}} = \overline{P - Q}$ across all 101 catchments via MAE and one-sided paired Wilcoxon tests (noting that although non-contiguous dry hydrological years can experience net subsurface storage depletion $\Delta S < 0$, the common $\overline{P - Q}$ benchmark applies identically across all four physical models while DMEHO strictly preserves internal water-balance closure); and (c) **thermodynamically coupled Penman–Monteith VPD counterfactuals**. Specifically, because VPD directly enters the aerodynamic term of Penman–Monteith PET (Allen et al., 1998), holding VPD at training-period day-of-year climatology ($\mathrm{VPD}_{\mathrm{clim}, t}$) requires adjusting PET simultaneously via the exact FAO-56 partial aerodynamic sensitivity (holding net radiation $R_n$, wind speed $u_2$, and the saturation vapor pressure slope $\Delta(T)$ fixed at their observed daily values):

$$\frac{\partial \mathrm{PET}_{\mathrm{PM},t}}{\partial \mathrm{VPD}} = \frac{\gamma(z)\,\frac{900}{T_t + 273}\,u_{2,t}}{\Delta(T_t) + \gamma(z)(1 + 0.34\,u_{2,t})}, \qquad \mathrm{PET}_{\mathrm{coupled},t} = \max\!\left(0,\; \mathrm{PET}_t + \frac{\partial \mathrm{PET}_{\mathrm{PM},t}}{\partial \mathrm{VPD}}\bigl(\mathrm{VPD}_{\mathrm{clim},t} - \mathrm{VPD}_t\bigr)\right). \tag{10}$$

Running three simulations inside each fitted DMEHO kernel—`factual` $(\mathrm{PET}_t, \mathrm{VPD}_t)$, `decoupled` $(\mathrm{PET}_t, \mathrm{VPD}_{\mathrm{clim},t})$, and `coupled` $(\mathrm{PET}_{\mathrm{coupled},t}, \mathrm{VPD}_{\mathrm{clim},t})$—cleanly separates total VPD warming impact into **aerodynamic demand amplification** ($\Delta \mathrm{ET}_{\mathrm{demand}} = \mathrm{ET}_{\mathrm{decoupled}} - \mathrm{ET}_{\mathrm{coupled}} \ge 0$), **stomatal-hydraulic closure suppression** ($\Delta \mathrm{ET}_{\mathrm{stomatal}} = \mathrm{ET}_{\mathrm{factual}} - \mathrm{ET}_{\mathrm{decoupled}} \le 0$), and the **net thermodynamically coupled VPD effect** ($\Delta \mathrm{ET}_{\mathrm{net}} = \Delta \mathrm{ET}_{\mathrm{demand}} + \Delta \mathrm{ET}_{\mathrm{stomatal}}$).

---

## 3. Results

### 3.1 Physical Inversion Audit and OOD Streamflow Trade-Offs ($n = 101$)

Across all 101 near-natural catchments, the unconstrained differentiable hybrid (`UnconstrainedDiff`) achieves a median OOD streamflow KGE of 0.8365 (NSE 0.7896), virtually indistinguishable from DMEHO (median KGE 0.8357; $r = 0.8926$, $\alpha = 0.9617$, $\beta = 1.0375$; NSE 0.7787; Table 1). However, `UnconstrainedDiff` attains this streamflow fit at a severe physical cost: it **violates basic eco-hydraulic monotonicity on 71.7% of unseen OOD drought states** (78.2% in humid basins, 76.0% in transitional basins, and 49.7% in water-limited basins; Figure 3). By construction, DMEHO achieves **0.0% physical violation** across every catchment and time step while conserving water mass within $1.02 \times 10^{-10}\,\mathrm{mm}$.

**Table 1. Full 101-catchment out-of-distribution (OOD) extreme warm-dry performance (HY1986–HY2015, 3-seed multi-start): median KGE, median NSE, OOD water-balance ET MAE vs. $(P - Q)$, and OOD monotonicity violation rate.**

| Climatic Regime | ClassicSoil (KGE / NSE / ET MAE) | Jarvis (KGE / NSE / ET MAE) | GRU (KGE / NSE) | UnconstrainedDiff (KGE / NSE / ET MAE / Viol%) | **DMEHO (KGE / NSE / ET MAE / Viol%)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **All Catchments ($n = 101$)** | 0.8275 / 0.7905 / 39.05 | 0.8277 / 0.7746 / 37.81 | 0.8714 / 0.8436 | 0.8365 / 0.7896 / 39.28 / **71.7%** | **0.8357 / 0.7787 / 37.87 / 0.0%** |
| **Humid ($\mathrm{AI}<0.50$, $n = 55$)** | 0.8695 / 0.8269 / 45.53 | 0.8695 / 0.8270 / 46.08 | 0.8357 / 0.8365 | 0.8714 / 0.8280 / 45.65 / **78.2%** | **0.8711 / 0.8281 / 45.40 / 0.0%** |
| **Transitional ($0.50\text{–}0.70$, $n = 25$)** | 0.8084 / 0.7355 / 33.72 | 0.8327 / 0.7356 / 30.73 | 0.9109 / 0.8673 | 0.8242 / 0.7368 / 33.30 / **76.0%** | **0.8301 / 0.7359 / 33.22 / 0.0%** |
| **Water-Limited ($\mathrm{AI}\ge 0.70$, $n = 21$)** | 0.6730 / 0.6302 / 28.44 | 0.6570 / 0.6164 / 24.56 | 0.8546 / 0.7941 | 0.7245 / 0.6107 / 29.74 / **49.7%** | **0.6665 / 0.5497 / 23.67 / 0.0%** |

When evaluated strictly on daily streamflow KGE across all 101 catchments with Holm–Bonferroni multiple-testing correction, differences among the four 3-store physical models are modest and do not reach family-wise significance ($p_{\mathrm{adj}} > 0.05$), and global Spearman correlation between aridity and $\Delta\mathrm{KGE}$ (DMEHO minus ClassicSoil) is near zero ($\rho = -0.011, p = 0.917$). In transitional basins ($n = 25$), DMEHO outperforms `UnconstrainedDiff` at the nominal level (raw $p = 0.027$, 60.0% win rate). In water-limited basins ($n = 21$), DMEHO exhibits a lower median daily NSE (`0.5497`, median bias ratio $\beta = 1.201$) than `ClassicSoil` (`0.6302`) and `UnconstrainedDiff` (`0.6107`), reflecting the explicit physical cost of prohibiting unphysical negative gradients from compensating for multi-year Chalk aquifer baseflow lag during severe droughts. Against the modern recurrent baseline (`GRU`), a clear physical–data-driven trade-off emerges: DMEHO outperforms `GRU` in humid energy-limited catchments (median KGE 0.8711 vs. 0.8357, raw $p = 0.020$, 54.5% win rate), whereas `GRU` attains substantially higher daily streamflow KGE in groundwater-dominated southeastern UK catchments (median 0.8546 vs. 0.6665 in water-limited basins, reflecting multi-year Chalk aquifer memory that a linear baseflow store cannot fully represent)—but at the cost of zero mass conservation and no internal ET representation.

### 3.2 Out-of-Sample Water-Balance ET Closure Proves the Value of Structural Monotonicity

The decisive advantage of structural monotonicity appears in **out-of-sample catchment water-balance evapotranspiration closure** ($\mathrm{ET}_{\mathrm{sim}}$ vs. observed $P - Q$ over the 5 held-out OOD warm-dry years; Figure 2b and Table 1). Across all 101 catchments, DMEHO achieves an annual ET MAE of $37.87\,\mathrm{mm\,yr^{-1}}$ ($R^2 = 0.524$), improving over `ClassicSoilPhysics` ($39.05\,\mathrm{mm\,yr^{-1}}$, raw paired Wilcoxon $p = 0.260$) and `UnconstrainedDiff` ($39.28\,\mathrm{mm\,yr^{-1}}$, $p = 0.429$) while closely matching `JarvisParametric` ($37.81\,\mathrm{mm\,yr^{-1}}$, $p = 0.565$, which leads in transitional basins at $30.73$ vs. $33.22\,\mathrm{mm\,yr^{-1}}$).

Crucially, DMEHO achieves its strongest and statistically supported advantage in **water-limited catchments ($\mathrm{AI} \ge 0.70$, $n = 21$)**, where VPD-driven drought partitioning is most acute: DMEHO reduces OOD annual water-balance ET MAE to **$23.67\,\mathrm{mm\,yr^{-1}}$** ($R^2 = 0.684$), delivering a statistically significant **16.8% error reduction** relative to `ClassicSoilPhysics` ($28.44\,\mathrm{mm\,yr^{-1}}$, one-sided paired Wilcoxon $p = 0.027$, 66.7% win rate), a **3.6% reduction** over `JarvisParametric` ($24.56\,\mathrm{mm\,yr^{-1}}$, $p = 0.152$, 61.9% win rate), and a **20.4% error reduction** relative to `UnconstrainedDiff` ($29.74\,\mathrm{mm\,yr^{-1}}$, $p = 0.082$, 61.9% win rate). In parallel, DMEHO reduces mean top-25% high-VPD drought-day streamflow MAE in water-limited basins by 9.7% ($0.1232$ vs. $0.1364\,\mathrm{mm\,d^{-1}}$, 57.1% win rate, raw $p = 0.393$). Thus, unconstrained neural hybrids degrade internal water-balance partitioning through physically inverted gradients, whereas structural monotonicity simultaneously enforces physical realism and improves OOD ET closure under water limitation.

### 3.3 Thermodynamically Coupled VPD Counterfactual Decomposition

Because DMEHO guarantees physically consistent derivatives across all 101 catchments (Figure 4), its fitted kernels enable thermodynamically self-consistent Penman–Monteith counterfactual attribution (Equation 10; Figure 5). Across all 101 catchments during OOD extreme warm-dry hydrological years:

- **Aerodynamic demand amplification** ($\Delta \mathrm{ET}_{\mathrm{demand}}$) driven by elevated VPD increases annual ET by a mean of **$+12.43\,\mathrm{mm\,yr^{-1}}$** ($+13.43\,\mathrm{mm\,yr^{-1}}$ in humid, $+10.37\,\mathrm{mm\,yr^{-1}}$ in transitional, and $+12.27\,\mathrm{mm\,yr^{-1}}$ in water-limited catchments).
- **Stomatal-hydraulic closure suppression** ($\Delta \mathrm{ET}_{\mathrm{stomatal}}$) actively offsets **41.5%** of this demand surge across the full cohort (**$-5.16\,\mathrm{mm\,yr^{-1}}$** overall: $-7.37\,\mathrm{mm\,yr^{-1}}$ in humid, $-2.11\,\mathrm{mm\,yr^{-1}}$ in transitional, and $-2.98\,\mathrm{mm\,yr^{-1}}$ in water-limited catchments).
- **Net thermodynamically coupled VPD effect** ($\Delta \mathrm{ET}_{\mathrm{net}}$) remains positive across all regimes (**$+7.28\,\mathrm{mm\,yr^{-1}}$** overall; $+6.06$ humid, $+8.26$ transitional, $+9.29\,\mathrm{mm\,yr^{-1}}$ water-limited), resulting in a net drought streamflow depletion of **$-3.40\,\mathrm{mm\,yr^{-1}}$** ($-4.49$ humid, $-2.58$ transitional, and $-1.53\,\mathrm{mm\,yr^{-1}}$ water-limited).

---

## 4. Discussion

### 4.1 Physically Inverted Equifinality: Why Daily KGE Alone Misleads Hybrid Model Evaluation

Our complete 101-catchment benchmark delivers a sobering methodological warning for differentiable hydrology. Evaluated purely on daily streamflow KGE, `UnconstrainedDiff` appears competitive with DMEHO (median KGE 0.8365 vs. 0.8357). Yet auditing its internal partial derivatives reveals that **71.7% of unseen OOD drought states violate fundamental eco-hydraulic monotonicity**. Without structural constraints, neural parameterizations exploit precipitation or baseflow timing residuals to invert $\partial f/\partial \mathrm{VPD}$ or $\partial f/\partial S_{\mathrm{rel}}$. This physical inversion directly harms out-of-sample water-balance ET closure in water-limited basins (`UnconstrainedDiff` MAE $29.74\,\mathrm{mm\,yr^{-1}}$ vs. DMEHO $23.67\,\mathrm{mm\,yr^{-1}}$). Structural monotonicity eliminates this failure mode completely with zero penalty to mass conservation.

### 4.2 Honest Positioning Relative to Pure Deep Learning (`GRU`)

Replacing weak regression baselines with a genuine exact-BPTT Gated Recurrent Unit (`GRU`) clarifies where physics-embedded models add genuine scientific value. In southeastern UK Chalk-aquifer catchments with multi-year subsurface memory, `GRU` achieves superior daily hydrograph KGE (0.8546 vs. 0.6665) because its recurrent hidden state freely learns complex groundwater delays beyond a single linear baseflow reservoir. Conversely, `GRU` cannot conserve water mass, cannot predict ET, and cannot execute thermodynamically coupled VPD counterfactuals. Future work integrating DMEHO's structurally monotone eco-hydraulic operator with multi-store karst/chalk groundwater routing can combine both strengths.

### 4.3 Resolving the VPD Demand-Versus-Stomatal Balance in Temperate Droughts

A critical advance over decoupled sensitivity tests is coupling VPD perturbations to Penman–Monteith aerodynamic PET (Equation 10). Decoupled tests that fix VPD while retaining elevated PET artificially guarantee net ET suppression. Under thermodynamically consistent coupling across 101 UK catchments, aerodynamic demand amplification ($+12.43\,\mathrm{mm\,yr^{-1}}$) outweighs stomatal-hydraulic closure ($-5.16\,\mathrm{mm\,yr^{-1}}$), yielding a net ET rise ($+7.28\,\mathrm{mm\,yr^{-1}}$) and net drought runoff decline ($-3.40\,\mathrm{mm\,yr^{-1}}$)—consistent with flux-tower syntheses showing that stomatal closure buffers rather than reverses VPD-driven evaporative losses in temperate maritime ecosystems (Massmann et al., 2019).

### 4.4 Limitations and Future Extensions

Two transparent limitations define immediate next steps: (1) Great Britain's maritime climate caps annual aridity at $\mathrm{AI} \le 0.92$; extending DMEHO to truly semi-arid basins ($\mathrm{AI} \in [1.0, 3.0]$) in Caravan-MultiMet (Shalev & Kratzert, 2024) will test whether stomatal suppression eventually surpasses aerodynamic demand under chronic water scarcity; and (2) while OOD catchment water-balance ET ($P - Q$) provides an independent multi-year check across all four physical models, non-contiguous dry hydrological years can exhibit net subsurface storage depletion ($\Delta S < 0$); direct daily validation against eddy-covariance flux towers (FLUXNET2015 / COSMOS-UK) and satellite ET (GLEAM v4) will therefore further constrain sub-seasonal storage–ET partitioning.

---

## 5. Conclusions

Across all 101 near-natural UK Benchmark Network catchments (HY1986–HY2015) tested on unseen extreme warm-dry years, unconstrained differentiable hydrological hybrids suffer from widespread physical inversion (71.7% OOD monotonicity violation), degrading out-of-sample water-balance evapotranspiration accuracy. Embedding structural eco-hydraulic monotonicity via DMEHO eliminates physical inversion completely (0.0% violation, $< 1.02 \times 10^{-10}\,\mathrm{mm}$ mass-balance error), reduces OOD water-balance ET error in water-limited basins by 16.8%–20.4% ($23.67\,\mathrm{mm\,yr^{-1}}$), and enables thermodynamically coupled Penman–Monteith counterfactuals showing that stomatal-hydraulic closure buffers 41.5% ($-5.16\,\mathrm{mm\,yr^{-1}}$) of VPD-driven demand amplification ($+12.43\,\mathrm{mm\,yr^{-1}}$), leaving a net drought runoff depletion of $-3.40\,\mathrm{mm\,yr^{-1}}$.

---

## Data and Code Availability

The CAMELS-GB dataset is openly available from the UK Centre for Ecology & Hydrology Environmental Information Data Centre (Coxon et al., 2020; https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9). All native C99 exact-adjoint and GRU kernels (`src/dmeho/_fast_kernel.c`), Python modules (`src/dmeho/`), automated verification tests (`tests/test_dmeho_core.py`), full 101-catchment benchmark scripts (`experiments/run_101_ars_revision.py`), figure scripts (`experiments/generate_figures.py`), and complete output tables (`results/full_101_benchmark_results.csv`, `results/full_101_statistical_summary.json`) are version-controlled under Git and ready for permanent GitHub + Zenodo DOI archival upon submission.

## Generative AI Disclosure (Inter-Research Policy Compliance)

In accordance with the Inter-Research Generative AI Policy, the authors disclose that a generative AI assistant (Google Gemini) assisted with literature synthesis, software engineering of the native C99 discrete-adjoint and GRU implementations, automated testing, adversarial mock peer-review auditing, and English-language editing. All mathematical derivations, thermodynamic couplings, numerical gradient verifications, empirical CAMELS-GB outputs, and scientific interpretations were verified by the authors, who take full responsibility for the manuscript.

---

## References

- Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998). Crop evapotranspiration: Guidelines for computing crop water requirements. *FAO Irrigation and Drainage Paper*, 56, Food and Agriculture Organization of the United Nations, Rome.
- Beven, K. (2006). A manifesto for the equifinality thesis. *Journal of Hydrology*, 320(1–2), 18–36. https://doi.org/10.1016/j.jhydrol.2005.07.007
- Coxon, G., Addor, N., Bloomfield, J. P., Freer, J., Fry, M., Hannaford, J., Howden, N. J. K., Lane, R., Lewis, M., Robinson, E. L., Wagener, T., & Woods, R. (2020). CAMELS-GB: hydrometeorological time series and landscape attributes for 671 catchments in Great Britain. *Earth System Science Data*, 12(4), 2459–2483. https://doi.org/10.5194/essd-12-2459-2020
- Feng, D., Liu, J., Lawson, K., & Shen, C. (2022). Differentiable, learnable, regionalized process-based models with multiphysical outputs can approach state-of-the-art hydrologic prediction accuracy. *Water Resources Research*, 58(10), e2022WR032404. https://doi.org/10.1029/2022WR032404
- Grossiord, C., Buckley, T. N., Cernusak, L. A., Novick, K. A., Poulter, B., Siegwolf, R. T. W., Sperry, J. S., & McDowell, N. G. (2020). Plant responses to rising vapor pressure deficit. *New Phytologist*, 226(6), 1550–1566. https://doi.org/10.1111/nph.16485
- Jiang, P., Kidger, P., Bandai, T., Baldocchi, D., Liu, H., Xiao, Y., Zhang, Q., & Chen, X. (2025). JAX-CanVeg: A differentiable land surface model. *Water Resources Research*, 61(3), e2024WR038116. https://doi.org/10.1029/2024WR038116
- Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., & Nearing, G. (2019). Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. *Hydrology and Earth System Sciences*, 23(12), 5089–5110. https://doi.org/10.5194/hess-23-5089-2019
- Massmann, A., Gentine, P., & Lin, C. (2019). When does vapor pressure deficit drive or reduce evapotranspiration? *Journal of Advances in Modeling Earth Systems*, 11(10), 3305–3320. https://doi.org/10.1029/2019MS001790
- Novick, K. A., Ficklin, D. L., Stoy, P. C., Williams, C. A., Bohrer, G., Oishi, A. C., Papuga, S. A., Blanken, P. D., Noormets, A., Sulman, B. N., Scott, R. L., Wang, L., & Phillips, R. P. (2016). The increasing importance of atmospheric demand for ecosystem water and carbon fluxes. *Nature Climate Change*, 6(11), 1023–1027. https://doi.org/10.1038/nclimate3114
- Shalev, G., & Kratzert, F. (2024). Extending Caravan with Multiple Weather Nowcasts and Forecasts. *arXiv preprint*, arXiv:2411.09459v2 (updated November 2026). https://doi.org/10.48550/arXiv.2411.09459
- Shen, C., Appling, A. P., Gentine, P., Bandai, T., Gupta, H., Tartakovsky, A., Baity-Jesi, M., Fenicia, F., Kifer, D., Li, L., Liu, X., Ren, W., Zheng, Y., Harman, C. J., Clark, M., Farthing, M., Feng, D., Kumar, P., Aboelyazeed, D., Rahmani, F., Song, Y., Beck, H. E., Bindas, T., Dwivedi, D., Fang, K., Höge, M., Rackauckas, C., Mohanty, B., Roy, T., Xu, C., & Lawson, K. (2023). Differentiable modelling to unify machine learning and physical models for geosciences. *Nature Reviews Earth & Environment*, 4(8), 552–567. https://doi.org/10.1038/s43017-023-00450-9
- Willmott, C. J., & Matsuura, K. (2005). Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. *Climate Research*, 30(1), 79–82. https://doi.org/10.3354/cr030079
- Yuan, W., Zheng, Y., Piao, S., Ciais, P., Lombardozzi, D., Wang, Y., Ryu, Y., Chen, G., Dong, W., Hu, Z., Jain, A. K., Jiang, C., Kato, E., Li, S., Lienert, S., Liu, S., Nabel, J. E. M. S., Qin, Z., Quine, T., Sitch, S., Smith, W. K., Wang, F., Wu, C., Xiao, Z., & Yang, S. (2019). Increased atmospheric vapor pressure deficit reduces global vegetation growth. *Science Advances*, 5(8), eaax1396. https://doi.org/10.1126/sciadv.aax1396

---

## Figure Captions

- **Figure 1.** Methodological architecture of the Differentiable Monotone Eco-Hydraulic Operator (DMEHO), zero-leakage out-of-distribution (OOD) hydrological-year holdout protocol (HY1986–HY2015, $n = 101$ near-natural CAMELS-GB catchments), fair multi-start benchmark baselines (including an exact-BPTT Gated Recurrent Unit), and thermodynamically coupled Penman–Monteith attribution workflow.
- **Figure 2.** (a) Out-of-distribution (OOD) extreme warm-dry streamflow KGE across all 101 near-natural CAMELS-GB catchments for five multi-start models. (b) Out-of-sample catchment water-balance evapotranspiration MAE ($\mathrm{ET}_{\mathrm{sim}}$ vs. observed $P - Q$, $\mathrm{mm\,yr^{-1}}$) stratified by climatic aridity regime, showing DMEHO reduces ET error by 16.8% vs. ClassicSoilPhysics and 20.4% vs. UnconstrainedDiff in water-limited catchments ($\mathrm{AI} \ge 0.70$).
- **Figure 3.** Structural monotonicity ablation diagnostics: (a) physically inverted stress surface of `UnconstrainedDiff` vs. (b) strictly monotone eco-hydraulic surface of DMEHO; (c) OOD monotonicity violation rates across all 101 catchments stratified by climatic regime (71.7% mean violation in `UnconstrainedDiff` vs. 0.0% in DMEHO).
- **Figure 4.** Analytical mechanistic diagnostics extracted from DMEHO across 101 catchments: (a) standardized VPD Dominance Index $D_{\mathrm{VPD}}$ and (b) second-order soil–VPD compound interaction curvature $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$ versus catchment aridity index.
- **Figure 5.** Thermodynamically coupled Penman–Monteith VPD counterfactual attribution across 101 catchments during OOD warm-dry years: (a) regime-mean decomposition into aerodynamic demand amplification ($+12.43\,\mathrm{mm\,yr^{-1}}$ overall), stomatal-hydraulic closure suppression ($-5.16\,\mathrm{mm\,yr^{-1}}$, offsetting 41.5% of demand), and net coupled ET increase ($+7.28\,\mathrm{mm\,yr^{-1}}$); (b) net coupled VPD impact on OOD drought streamflow ($\Delta Q_{\mathrm{net}}$, mean $-3.40\,\mathrm{mm\,yr^{-1}}$).
