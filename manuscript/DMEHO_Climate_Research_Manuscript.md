# Structural Eco-Hydraulic Monotonicity Prevents Physical Inversion in Differentiable Drought Evapotranspiration and Runoff Modeling Across Great Britain

**Running page head**: Deng: Monotone differentiable drought ET modeling  
**Article type**: Research Article (Target journal: *Climate Research*, Inter-Research)  
**Author**: Zijie Deng\*  
**Affiliation**: Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization, Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China  
\*Corresponding author: 3335196397vip@gmail.com (ORCID: to be entered in Inter-Research submission portal)

---

## ABSTRACT

Climate warming intensifies atmospheric vapor pressure deficit (VPD) while altering catchment water availability. Projecting drought evapotranspiration (ET) and runoff under these compound extremes requires models that extrapolate both accurately and physically. Differentiable neural–physics hybrids promise flexible parameterizations inside mass-conserving hydrological equations. Yet when calibrated against streamflow alone, unconstrained hybrids harbor a pervasive, hidden failure mode: physically inverted eco-hydraulic responses.

Here, I present and audit a Differentiable Monotone Eco-Hydraulic parameterization (DMEHO) across the complete cohort of 101 near-natural UK Benchmark Network catchments in CAMELS-GB over 30 hydrological years (HY1986–HY2015; aridity index $\mathrm{AI} \in [0.12, 0.92]$). DMEHO embeds a sign-constrained monotone effective ET efficiency function $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ ($\partial f_\theta/\partial S_{\mathrm{rel}} \ge 0$, $\partial f_\theta/\partial \mathrm{VPD} \le 0$) inside a strictly mass-conserving three-store daily hydrological model trained via native C99 exact discrete-adjoint backpropagation. Holding out the five warmest and driest hydrological years per catchment (mean anomalies $\Delta T = +0.29\,^\circ\mathrm{C}$, $\Delta \mathrm{VPD} = +16.5\%$, $\Delta P = -18.5\%$), I benchmark DMEHO under equal 3-seed multi-start optimization against soil-only physics (ClassicSoil), multiplicative Jarvis physics (Jarvis), unconstrained differentiable ablations (UnconstrainedDiff and 100-fold L2-regularized Unc_L2), and an exact-BPTT Gated Recurrent Unit (GRU).

Three core findings emerge. First, hydrograph metrics and standard weight decay are blind to physical inversion. UnconstrainedDiff matches DMEHO in out-of-distribution (OOD) daily streamflow Kling–Gupta Efficiency (median KGE 0.8365 vs. 0.8357), yet violates basic eco-hydraulic monotonicity on 71.7% of unseen drought states (61.7% even at a non-trivial derivative threshold of $10^{-3}$). Strengthening L2 decay 100-fold exacerbates inversion (89.1% at $10^{-9}$; 63.4% at $10^{-3}$) and degrades ET closure ($57.67\,\mathrm{mm\,yr^{-1}}$). DMEHO eliminates physical inversion completely (0.0% violation; mass-balance error $\le 1.02 \times 10^{-10}\,\mathrm{mm}$). Second, multi-paradigm benchmarking maps clear operational boundaries under unified two-sided Wilcoxon tests with Holm–Bonferroni correction. Non-conserving GRU leads in daily streamflow KGE overall (0.8714, $p_{\mathrm{adj}} = 0.009$) and in Chalk groundwater basins (0.8434 vs. 0.6665, $p_{\mathrm{adj}} = 0.002$) without conserving mass or simulating ET, whereas the four mass-conserving physical models achieve comparable OOD KGE and annual water-balance ET errors ($p_{\mathrm{adj}} \ge 0.506$). In water-limited basins ($\mathrm{AI} \ge 0.70$, $n = 21$), DMEHO attains the lowest OOD water-balance ET MAE ($23.67\,\mathrm{mm\,yr^{-1}}$, $-16.8\%$ vs. ClassicSoil and $-20.4\%$ vs. UnconstrainedDiff), while exact mass-balance decomposition reveals how drought storage depletion ($\Delta S_{\mathrm{sim}} < 0$) and runoff bias ($\beta$) jointly govern apparent ET residuals against $P - Q_{\mathrm{obs}}$. Third, offline Penman–Monteith aerodynamic-forcing sensitivity decompositions across both strictly monotone models establish that elevated VPD increases net drought ET across temperate maritime Great Britain ($+7.28\,\mathrm{mm\,yr^{-1}}$ in DMEHO, 95% CI $[5.42, 9.09]$; $+10.58\,\mathrm{mm\,yr^{-1}}$ in Jarvis, $[9.15, 12.03]$) and depletes drought runoff ($-3.40$ to $-6.50\,\mathrm{mm\,yr^{-1}}$). At the same time, flexible DMEHO and single-parameter Jarvis diverge fourfold in VPD suppression ($-5.16$ vs. $-1.26\,\mathrm{mm\,yr^{-1}}$; 41.5% vs. 10.7% demand offset). Structural monotonicity is therefore an indispensable foundation for trustworthy differentiable hydrology, and pairing it with direct flux-tower ET constraints is the decisive next step for narrowing climate-impact attribution.

**KEY WORDS**: Climate warming; Vapor pressure deficit; Drought evapotranspiration; Differentiable hydrology; Physical monotonicity; Penman–Monteith sensitivity; CAMELS-GB

---

## 1. INTRODUCTION

Warming air increases atmospheric vapor pressure deficit (VPD) sharply even when relative humidity remains constant (Yuan et al. 2019, Grossiord et al. 2020). During warm-dry droughts, rising VPD pulls terrestrial water fluxes in two opposing directions. Aerodynamically, higher VPD accelerates atmospheric evaporative demand (potential evapotranspiration, PET). Physiologically, plants restrict stomatal conductance under elevated VPD and declining root-zone soil moisture to prevent xylem cavitation (Novick et al. 2016, Massmann et al. 2019). Predicting future drought runoff and ecosystem water stress hinges on resolving the balance between these two competing mechanisms.

Hydrological modeling has long navigated a structural trade-off. Conceptual bucket models preserve water mass but rely on rigid empirical moisture-stress curves that omit VPD or impose fixed multiplicative Jarvis factors (Jarvis 1976). Conversely, deep sequence networks such as Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) models excel at daily streamflow routing (Kratzert et al. 2019), yet neither conserve water mass nor resolve internal ET fluxes for climate attribution.

Differentiable physics-embedded modeling offers a compelling synthesis by embedding learnable neural parameterizations directly inside mass-conserving hydrological equations (Feng et al. 2022, Shen et al. 2023, Jiang et al. 2025). However, calibrating unconstrained neural hybrids against streamflow alone introduces a severe, rarely audited vulnerability: **physically inverted equifinality** (Beven 2006). Because soil moisture and VPD are strongly anti-correlated during droughts and catchment ET is unobserved in gauge records, an unconstrained neural stress function $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$ can fit historical discharge by learning physically impossible gradients—predicting higher ET efficiency as soils dry ($\partial f_\theta / \partial S_{\mathrm{rel}} < 0$) or as VPD rises ($\partial f_\theta / \partial \mathrm{VPD} > 0$). Once deployed under warmer climates, these inverted derivatives corrupt drought partitioning and invalidate climate attribution.

To eliminate this failure mode by construction, this study introduces a **Differentiable Monotone Eco-Hydraulic parameterization (DMEHO)** inside a strictly mass-conserving three-store daily hydrological model calibrated via native C99 exact discrete-adjoint backpropagation. Evaluating the complete cohort of 101 near-natural UK Benchmark Network catchments in CAMELS-GB (HY1986–HY2015) under extreme warm-dry holdouts, this work addresses three foundational questions:

1. **Prevalence of physical inversion**: How frequently do unconstrained differentiable hybrids—and strongly L2-regularized variants—violate eco-hydraulic monotonicity during unseen warm-dry droughts across humid, transitional, and water-limited regimes?
2. **Multi-paradigm performance boundaries**: How does structurally monotone differentiable modeling compare against soil-only physics, multiplicative Jarvis physics, unconstrained hybrids, and an equal-budget GRU under unified two-sided multiple-testing control and exact water-balance accounting?
3. **VPD demand versus suppression attribution**: Under consistent offline Penman–Monteith perturbations across 101 catchments, how do aerodynamic demand amplification and VPD-driven ET suppression balance during UK droughts, and how sensitive is this attribution to flexible monotone (DMEHO) versus rigid single-parameter (Jarvis) stress forms?

---

## 2. MATERIALS AND METHODS

### 2.1 Complete Near-Natural Benchmark Cohort (CAMELS-GB, $n = 101$)

All experiments use the Catchment Attributes and Meteorology for Large-sample Studies – Great Britain (CAMELS-GB) dataset (Coxon et al. 2020), which provides daily catchment-polygon-averaged meteorological forcing and gauged streamflow for 671 catchments across Great Britain. Meteorological variables are area-weighted over exact catchment polygons from 1 km gridded observations: CEH-GEAR precipitation ($P$, $\mathrm{mm\,d^{-1}}$) and CHESS-met Penman–Monteith potential evapotranspiration ($\mathrm{PET}$, $\mathrm{mm\,d^{-1}}$), 2 m air temperature ($T$, $^\circ\mathrm{C}$), specific humidity ($q$, $\mathrm{g\,kg^{-1}}$), and 2 m wind speed ($u_2$, $\mathrm{m\,s^{-1}}$). Polygon-averaged forcing eliminates single-cell spatial mismatch errors.

To isolate climate–hydrology coupling from reservoir regulation, urbanization, and snowmelt storage without selective subsampling, every catchment satisfying four objective near-natural criteria is retained: (1) UK Benchmark Network designation (benchmark_catch = Y), (2) zero reservoirs (num_reservoir = 0), (3) urban area $< 5\%$, and (4) snow precipitation fraction $\le 0.05$. This screening yields the complete cohort of $n = 101$ near-natural catchments spanning aridity indices ($\mathrm{AI} = \overline{\mathrm{PET}}/\overline{P}$) from 0.12 to 0.92 (Figure 2a): 55 humid catchments ($\mathrm{AI} < 0.50$), 25 transitional catchments ($0.50 \le \mathrm{AI} < 0.70$), and 21 drier water-limited catchments ($\mathrm{AI} \ge 0.70$). All analyses cover 30 complete UK hydrological years (HY1986–HY2015: 1 October 1985 to 30 September 2015; 10,957 daily steps per catchment).

Daily catchment VPD ($\mathrm{kPa}$) is derived from basin-averaged temperature $T$, specific humidity $q_{\mathrm{kg}} = 10^{-3}q$, and elevation-adjusted barometric pressure $P_{\mathrm{atm}}(z) = 101.325\,(1 - 2.25577 \times 10^{-5} z)^{5.25588}$ (Allen et al. 1998):

$$e_s(T) = 0.6108 \exp\!\left(\frac{17.27\,T}{T + 237.3}\right), \qquad e_a = \frac{q_{\mathrm{kg}}\,P_{\mathrm{atm}}(z)}{0.622 + 0.378\,q_{\mathrm{kg}}}, \qquad \mathrm{VPD} = \max\bigl(0,\, e_s(T) - e_a\bigr). \tag{1}$$

### 2.2 Out-of-Distribution (OOD) Extreme Warm-Dry Holdout Protocol

Hydrological year HY1986 (1 October 1985 – 30 September 1986) serves as an excluded state spin-up period. The remaining 29 complete hydrological years (HY1987–HY2015) are ranked per catchment by standardized compound warm-dry stress:

$$C_y = \frac{\overline{\mathrm{VPD}}_y - \mu_{\mathrm{VPD}}}{\sigma_{\mathrm{VPD}}} - \frac{\overline{P}_y - \mu_P}{\sigma_P}. \tag{2}$$

The five hydrological years with the highest $C_y$ form the strict OOD drought test set, while all models calibrate solely on streamflow from the remaining 24 hydrological years (Figure 1). Across all 101 catchments, these five held-out years capture pronounced warm-dry climate anomalies relative to training years: mean warming $\Delta T = +0.29\,^\circ\mathrm{C}$ (95% CI $[0.26, 0.32]$), mean VPD surge $\Delta \mathrm{VPD} = +16.5\%$ ($+0.04\,\mathrm{kPa}$, 95% CI $[15.8\%, 17.1\%]$), and mean precipitation deficit $\Delta P = -18.5\%$ ($-236.9\,\mathrm{mm\,yr^{-1}}$, 95% CI $[-259.5, -214.1]$). The holdout set is dominated by landmark UK drought years HY1989 (90/101 catchments), HY1995 (89/101), HY1996 (87/101), HY2003 (65/101), HY1990 (57/101), and HY2006 (54/101).

Forward integration runs continuously over HY1986–HY2015 to preserve physical storage continuity across non-contiguous drought years without artificial 1 October jumps, while masking all OOD streamflow observations from the training objective. No OOD streamflow observation enters parameter estimation or model selection. Because continuous-state adjoint backpropagation allows post-OOD training residuals to transmit minor second-order state-sensitivity gradients through OOD meteorological forcing, this standard continuous-simulation property is noted explicitly.

### 2.3 Differentiable Monotone Eco-Hydraulic Parameterization (DMEHO)

DMEHO couples a strictly mass-conserving three-store daily water-balance model—root-zone store $S_{r,t} \in [0, S_{\max}]$, fast routing store $S_{f,t} \ge 0$, and slow groundwater store $S_{g,t} \ge 0$, initialized prior to HY1986 spin-up at $S_{r,0} = 0.5\,S_{\max}$, $S_{f,0} = 5.0\,\mathrm{mm}$, and $S_{g,0} = 30.0\,\mathrm{mm}$—with a sign-constrained monotone effective catchment ET efficiency function $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) \in (0, 1)$. Because daily catchment PET aggregates plant transpiration, soil evaporation, and canopy interception, $f_\theta$ represents bulk effective eco-hydraulic ET efficiency rather than leaf-level stomatal conductance alone. Following same-day rainfall infiltration, relative moisture is evaluated as $S_{\mathrm{rel},t} = S_{1,t}/S_{\max} \in [0, 1]$:

$$S_{\mathrm{avail},t} = S_{r,t} + P_t, \qquad O_t = \max(0, S_{\mathrm{avail},t} - S_{\max}), \qquad S_{1,t} = S_{\mathrm{avail},t} - O_t, \tag{3}$$

$$\mathrm{ET}_t = \min\!\bigl(\mathrm{PET}_t \, f_\theta(S_{\mathrm{rel},t}, \mathrm{VPD}_t),\, 0.95\,S_{1,t}\bigr), \qquad S_{2,t} = S_{1,t} - \mathrm{ET}_t, \tag{4}$$

$$R_t = \min\!\left(k_{\mathrm{perc}}\left(\frac{S_{2,t}}{S_{\max}}\right)^{b_{\mathrm{perc}}} S_{2,t},\, S_{2,t}\right), \qquad S_{r,t+1} = S_{2,t} - R_t, \tag{5}$$

$$Q_{\mathrm{fast},t} = k_{\mathrm{fast}}(S_{f,t} + O_t), \qquad S_{f,t+1} = (1 - k_{\mathrm{fast}})(S_{f,t} + O_t), \tag{6}$$

$$Q_{\mathrm{slow},t} = k_{\mathrm{base}}(S_{g,t} + R_t), \qquad S_{g,t+1} = (1 - k_{\mathrm{base}})(S_{g,t} + R_t), \qquad Q_t = Q_{\mathrm{fast},t} + Q_{\mathrm{slow},t}. \tag{7}$$

Exact multi-decadal mass conservation holds algebraically to floating-point precision ($\varepsilon_{\mathrm{MB}} \le 1.02 \times 10^{-10}\,\mathrm{mm}$ across all 101 catchments). The embedded stress function $f_\theta$ employs $H = 6$ hidden units ($4H + 1 = 25$ neural parameters; 30 parameters total including the 5 physical store parameters):

$$h_k = \tanh\!\bigl(w_{S,k}\, S_{\mathrm{rel}} + w_{V,k}\, \mathrm{VPD} + b_{1,k}\bigr), \qquad f_\theta(S_{\mathrm{rel}}, \mathrm{VPD}) = \sigma\!\left(\sum_{k=1}^{H} w_{2,k}\, h_k + b_2\right), \tag{8}$$

$$w_{S,k} = \mathrm{softplus}(a_{S,k}) > 0, \qquad w_{V,k} = -\mathrm{softplus}(a_{V,k}) < 0, \qquad w_{2,k} = \mathrm{softplus}(c_{2,k}) > 0. \tag{9}$$

By the chain rule, $\partial f_\theta / \partial S_{\mathrm{rel}} \ge 0$ and $\partial f_\theta / \partial \mathrm{VPD} \le 0$ hold everywhere in state space by design. Differentiating $f_\theta$ yields closed-form analytical diagnostics: the standardized VPD Dominance Index $D_{\mathrm{VPD}} = |\frac{\partial f}{\partial \mathrm{VPD}}|\sigma_{\mathrm{VPD}} / (|\frac{\partial f}{\partial \mathrm{VPD}}|\sigma_{\mathrm{VPD}} + |\frac{\partial f}{\partial S_{\mathrm{rel}}}|\sigma_{S_{\mathrm{rel}}})$, and the second-order compound interaction curvature $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$.

All models calibrate per catchment via native C99 exact discrete-adjoint backpropagation (or exact BPTT for GRU) using equal 3-seed multi-start L-BFGS-B optimization (seeds 7, 42, 99; maximum 100 iterations for physical/hybrid models and 90 iterations for unbounded GRU). Optimization minimizes training-period variance-normalized MSE with mild L2 regularization on all neural parameters including bias terms ($\lambda = 10^{-4}$ for differentiable stress parameters; $10^{-3}$ for GRU), selecting the best seed strictly by training loss. Physical store parameters are box-constrained to $S_{\max} \in [30, 1200]\,\mathrm{mm}$, $k_{\mathrm{perc}} \in [10^{-4}, 0.6]$, $b_{\mathrm{perc}} \in [0.4, 6.0]$, $k_{\mathrm{fast}} \in [0.05, 0.95]$, and $k_{\mathrm{base}} \in [10^{-4}, 0.35]$ (ensuring $S_f, S_g \ge 0$), with neural stress parameters bounded to $[-6, 6]$. Finite-difference checks verified exact adjoint gradients within $6.9 \times 10^{-10}$ across all C99 kernels.

### 2.4 Multi-Paradigm Benchmarks, Unified Statistics, and Offline Penman–Monteith Sensitivity

DMEHO (30 parameters) is benchmarked against five equal-3-seed baselines trained on identical periods:
1. **ClassicSoil** (7 parameters): identical 3-store ODE with soil-only stress $f(S_{\mathrm{rel}}) = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c))$.
2. **Jarvis** (8 parameters): identical 3-store ODE with strictly monotone multiplicative soil–VPD stress $f = \sigma(\alpha_S(S_{\mathrm{rel}} - S_c))/(1 + \gamma\,\mathrm{VPD})$ (Jarvis 1976).
3. **UnconstrainedDiff** (30 parameters): identical 3-store ODE + $H=6$ neural stress ($\lambda = 10^{-4}$) without monotonicity sign constraints.
4. **Unc_L2** (30 parameters): identical UnconstrainedDiff trained with 100-fold stronger L2 decay ($\lambda = 10^{-2}$) to test whether standard regularization suppresses physical inversion.
5. **GRU** (297 parameters): a Gated Recurrent Unit sequence network ($H = 8$, 3-seed exact BPTT, training-period-standardized $[P, \mathrm{PET}, \mathrm{VPD}]$ inputs, softplus non-negative discharge output, identical HY1986 spin-up, without mass conservation or ET output).

Evaluation follows a unified four-part diagnostic protocol:
- **Streamflow and drought metrics**: OOD daily Kling–Gupta Efficiency (KGE, Gupta et al. 2009; with $r, \alpha, \beta$ components), Nash–Sutcliffe Efficiency (NSE, Nash & Sutcliffe 1970), MAE (Willmott & Matsuura 2005), and top-25% high-VPD drought-day MAE (within each catchment's OOD years). All pairwise comparisons apply two-sided paired Wilcoxon signed-rank tests with Holm–Bonferroni correction across all 16 KGE tests and all 12 water-balance ET tests.
- **Dual-threshold monotonicity audit**: OOD physical inversion is quantified as the catchment-mean percentage of unseen daily states violating monotonicity at both a strict threshold ($10^{-9}$) and a non-trivial physical-magnitude threshold ($10^{-3}$), ruling out flat-gradient floating-point noise.
- **Water-balance ET and storage accounting**: Simulated 5-year OOD mean annual $\mathrm{ET}_{\mathrm{sim}}$ (annualized as daily mean $\times 365.25$) is evaluated against observed $\mathrm{ET}_{\mathrm{WB}} = \overline{P - Q_{\mathrm{obs}}}$ via MAE and signed Mean Bias ($\mathrm{ET}_{\mathrm{sim}} - \mathrm{ET}_{\mathrm{WB}}$), paired with each model's simulated annual storage change $\Delta S_{\mathrm{sim}}$ across the five OOD hydrological years.
- **Offline Penman–Monteith aerodynamic-forcing sensitivity**: Because VPD enters the aerodynamic term of FAO-56 Penman–Monteith PET (Allen et al. 1998), restoring OOD VPD to training-period day-of-year climatology ($\mathrm{VPD}_{\mathrm{clim},t}$) while holding $R_n$, $u_2$, $T_t$, and $\Delta(T_t)$ fixed at observed daily values adjusts PET via a first-order FAO-56 aerodynamic sensitivity kernel (where psychrometric constant $\gamma(z)$ and $\Delta(T_t)$ follow Allen et al. 1998 from $P_{\mathrm{atm}}(z)$ and $T_t$, noting minor possible resistance differences relative to CHESS-met PET):

$$\frac{\partial \mathrm{PET}_{\mathrm{PM},t}}{\partial \mathrm{VPD}} = \frac{\gamma(z)\,\frac{900}{T_t + 273}\,u_{2,t}}{\Delta(T_t) + \gamma(z)(1 + 0.34\,u_{2,t})}, \qquad \mathrm{PET}_{\mathrm{adj},t} = \max\!\left(0,\; \mathrm{PET}_t + \frac{\partial \mathrm{PET}_{\mathrm{PM},t}}{\partial \mathrm{VPD}}\bigl(\mathrm{VPD}_{\mathrm{clim},t} - \mathrm{VPD}_t\bigr)\right). \tag{10}$$

Running three simulations (factual: $\mathrm{PET}_t, \mathrm{VPD}_t$; decoupled: $\mathrm{PET}_t, \mathrm{VPD}_{\mathrm{clim},t}$; adjusted: $\mathrm{PET}_{\mathrm{adj},t}, \mathrm{VPD}_{\mathrm{clim},t}$) inside both fitted DMEHO and Jarvis kernels decomposes the 5-year mean annual offline VPD impact into aerodynamic demand amplification ($\Delta \mathrm{ET}_{\mathrm{demand}} = \mathrm{ET}_{\mathrm{decoupled}} - \mathrm{ET}_{\mathrm{adjusted}}$), effective VPD suppression ($\Delta \mathrm{ET}_{\mathrm{supp}} = \mathrm{ET}_{\mathrm{factual}} - \mathrm{ET}_{\mathrm{decoupled}}$, incorporating dynamic soil-moisture feedbacks), and net VPD impact ($\Delta \mathrm{ET}_{\mathrm{net}} = \Delta \mathrm{ET}_{\mathrm{demand}} + \Delta \mathrm{ET}_{\mathrm{supp}}$). Cross-catchment uncertainty is quantified via median, IQR, and 2,000-replicate 95% bootstrap confidence intervals.

---

## 3. RESULTS

### 3.1 Physical Inversion Is Pervasive Under Unconstrained Training and Worsens Under Strong L2 Decay

Judged solely by daily streamflow hydrographs, unconstrained differentiable hybrids appear deceptively sound. Across all 101 catchments, UnconstrainedDiff attains a median OOD KGE of 0.8365 (NSE 0.7896), matching DMEHO (median KGE 0.8357; $r = 0.8926$, $\alpha = 0.9617$, $\beta = 1.0375$; NSE 0.7787; Table 1 and Figure 2b). Auditing internal derivatives, however, reveals severe physical breakdown: UnconstrainedDiff violates eco-hydraulic monotonicity on 71.7% of unseen OOD drought states at the $10^{-9}$ threshold (78.2% humid, 76.0% transitional, 49.7% water-limited; Figure 3a,c,d). This failure is structural rather than numerical noise. Even at a $10^6$-fold looser non-trivial threshold ($10^{-3}$), UnconstrainedDiff still inverts physical gradients on 61.7% of drought states (74.8% humid, 55.2% transitional, 35.2% water-limited).

Standard machine-learning regularization fails to cure this pathology. Increasing L2 weight decay 100-fold (Unc_L2, $\lambda = 10^{-2}$) compresses hidden weights into the near-linear region of $\tanh$, pushing OOD physical inversion higher to 89.1% at $10^{-9}$ (90/101 catchments) and 63.4% at $10^{-3}$ (95.2% in water-limited basins; Figure 3c,d). Simultaneously, Unc_L2 degrades daily KGE (0.8213) and severely damages OOD water-balance ET closure (MAE $57.67\,\mathrm{mm\,yr^{-1}}$, Mean Bias $-31.24\,\mathrm{mm\,yr^{-1}}$). Structural sign constraints in DMEHO eliminate physical inversion entirely (0.0% violation across every catchment and day; Figure 3b) while conserving water mass to $\le 1.02 \times 10^{-10}\,\mathrm{mm}$.

### 3.2 Multi-Paradigm Performance Boundaries and Exact Drought Water-Balance Accounting

Unified two-sided Wilcoxon tests with Holm–Bonferroni correction map clear functional boundaries across the five model paradigms (Table 1 and Figure 2b,c). Among the four 3-store physical models (ClassicSoil, Jarvis, UnconstrainedDiff, DMEHO), OOD daily KGE and annual water-balance ET MAE show no family-wise significant separation across regimes ($p_{\mathrm{adj}} \ge 0.645$ for KGE; $p_{\mathrm{adj}} \ge 0.506$ for ET). In groundwater-dominated Chalk catchments (water-limited regime, $n = 21$), the equal 3-seed GRU significantly leads on daily OOD streamflow KGE (0.8434 vs. 0.6665 for DMEHO, $p_{\mathrm{adj}} = 0.002$), as well as in transitional basins (0.9130 vs. 0.8301, $p_{\mathrm{adj}} = 4.1 \times 10^{-5}$) and across all 101 catchments (0.8714 vs. 0.8357, $p_{\mathrm{adj}} = 0.009$, DMEHO win rate 33.7%), while DMEHO holds a nominal unadjusted edge in humid basins (0.8711 vs. 0.8384, raw $p = 0.029$, $p_{\mathrm{adj}} = 0.382$, 54.5% win rate). Within the water-limited physical models, DMEHO records lower daily NSE (0.5497) than ClassicSoil (0.6302), Jarvis (0.6164), and UnconstrainedDiff (0.6107), reflecting the optimization challenge of fitting a 30-parameter monotone MLP to variance-normalized daily MSE in slow Chalk aquifers.

Across all 101 catchments, DMEHO ($37.87\,\mathrm{mm\,yr^{-1}}$, Bias $+2.38$) matches 8-parameter Jarvis ($37.81$, Bias $+0.67$, raw $p = 0.871$) and modestly improves over ClassicSoil ($39.05$, raw $p = 0.521$) and UnconstrainedDiff ($39.28$, raw $p = 0.858$). Jarvis leads ET MAE in transitional basins ($30.73$ vs. $33.22$, raw $p = 0.042$, $p_{\mathrm{adj}} = 0.506$). On top-25% high-VPD drought days, DMEHO lowers mean streamflow MAE in water-limited basins ($0.1232$ vs. $0.1364\,\mathrm{mm\,d^{-1}}$, $-9.7\%$, win rate 57.1%, exploratory raw $p = 0.785$) and transitional basins ($0.1732$ vs. $0.1758$, $-1.5\%$), increases it slightly in humid basins ($0.4035$ vs. $0.3989$, $+1.14\%$, raw $p = 0.0001$), and averages near parity across all 101 catchments ($0.2882$ vs. $0.2891$, win rate 33.7%, exploratory raw $p = 0.0045$, with the paired rank test favoring ClassicSoil in 66.3% of catchments).

In the driest water-limited regime ($\mathrm{AI} \ge 0.70$, $n = 21$; Figure 2c), DMEHO achieves the lowest OOD water-balance ET MAE ($23.67\,\mathrm{mm\,yr^{-1}}$), reducing error by 16.8% versus ClassicSoil ($28.44$, raw $p = 0.055$, $p_{\mathrm{adj}} = 0.602$, 66.7% win rate), 3.6% versus Jarvis ($24.56$, raw $p = 0.304$, 61.9% win rate), and 20.4% versus UnconstrainedDiff ($29.74$, raw $p = 0.164$, 61.9% win rate). Exact mass conservation ($P - Q_{\mathrm{sim}} = \mathrm{ET}_{\mathrm{sim}} + \Delta S_{\mathrm{sim}}$) provides a crucial diagnostic lens via the identity $\mathrm{ET}_{\mathrm{sim}} - (P - Q_{\mathrm{obs}}) = (Q_{\mathrm{obs}} - Q_{\mathrm{sim}}) - \Delta S_{\mathrm{sim}}$. During the five held-out drought years, all four physical models simulate substantial subsurface storage depletion ($\Delta S_{\mathrm{sim}}$: $-38.8$ ClassicSoil, $-39.6$ Jarvis, $-36.2$ UnconstrainedDiff, $-43.3\,\mathrm{mm\,yr^{-1}}$ DMEHO), creating a positive $-\Delta S_{\mathrm{sim}}$ offset relative to $P - Q_{\mathrm{obs}}$. Because DMEHO ($\beta_{\mathrm{median}} = 1.201$; mean $Q_{\mathrm{obs}} - Q_{\mathrm{sim}} = -29.41\,\mathrm{mm\,yr^{-1}}$) and Jarvis ($\beta_{\mathrm{median}} = 1.266$; mean $-34.22\,\mathrm{mm\,yr^{-1}}$) exhibit larger positive runoff biases than UnconstrainedDiff ($\beta_{\mathrm{median}} = 1.086$; mean $-11.18\,\mathrm{mm\,yr^{-1}}$), their smaller apparent ET biases ($+13.88$ and $+5.38$ vs. $+25.06\,\mathrm{mm\,yr^{-1}}$) partly reflect cancellation between $(Q_{\mathrm{obs}} - Q_{\mathrm{sim}}) < 0$ and $-\Delta S_{\mathrm{sim}} > 0$. This exact decomposition demonstrates why direct flux-tower or satellite ET observations are indispensable alongside $P - Q_{\mathrm{obs}}$ for auditing drought water balances.

### 3.3 Offline Penman–Monteith VPD Sensitivity: Robust Direction, Fourfold Structural Divergence

Analytical derivatives extracted from DMEHO reveal coherent eco-hydraulic controls across the UK aridity gradient (Figure 4). Running identical offline Penman–Monteith VPD perturbations (Equation 10) inside both strictly monotone models—DMEHO and Jarvis—establishes a consistent directional climate signal alongside a striking structural divergence in suppression magnitude (Table 2 and Figure 5).

Across all 101 catchments, aerodynamic demand amplification outweighs VPD-driven ET suppression in both models. Net drought ET rises significantly above zero in both DMEHO ($+7.28\,\mathrm{mm\,yr^{-1}}$, 95% CI $[5.42, 9.09]$) and Jarvis ($+10.58\,\mathrm{mm\,yr^{-1}}$, $[9.15, 12.03]$), driving net drought runoff depletion ($-3.40\,\mathrm{mm\,yr^{-1}}$, $[-4.64, -2.13]$ in DMEHO; $-6.50\,\mathrm{mm\,yr^{-1}}$, $[-7.64, -5.32]$ in Jarvis; Figure 5b). However, the estimated buffering capacity diverges fourfold (Figure 5a): flexible DMEHO estimates mean VPD suppression of $-5.16\,\mathrm{mm\,yr^{-1}}$ (median $-2.38$, offsetting 41.5% of demand), whereas single-parameter Jarvis collapses toward near-zero VPD sensitivity in over half of catchments (median $-0.02\,\mathrm{mm\,yr^{-1}}$, mean $-1.26$, offsetting 10.7% of demand) and projects nearly double the runoff loss.

---

## 4. DISCUSSION

### 4.1 Structural Monotonicity Is a Hard Prerequisite for Climate-Ready Differentiable Hydrology

This 101-catchment audit delivers a clear design principle for physics-embedded machine learning: daily hydrograph skill and generic L2 regularization cannot safeguard internal physical realism. UnconstrainedDiff matches DMEHO on daily KGE while inverting eco-hydraulic physics on 71.7% of unseen drought states (61.7% at $10^{-3}$). Applying 100-fold stronger L2 decay worsens inversion (89.1% / 63.4%) and destroys water-balance closure. Embedding structural monotonicity directly in network weights eliminates physical inversion with zero computational penalty and machine-precision mass conservation, establishing a necessary foundation for any differentiable model deployed under climate warming.

### 4.2 Complementary Strengths Across Deep Learning, Parametric Physics, and Monotone Hybrids

Benchmarking five paradigms under equal optimization budgets clarifies how each tool serves climate-impact hydrology:
- **Deep sequence routing (GRU)**: Recurrent hidden states capture multi-year Chalk aquifer memory beyond a single linear baseflow reservoir, delivering the highest daily OOD KGE in transitional and water-limited basins (0.8434 vs. 0.6665). Yet GRU neither conserves water mass nor partitions ET, precluding direct climate-flux attribution.
- **Classical parametric physics (Jarvis)**: With eight parameters and built-in monotonicity, Jarvis offers a compact, high-performing baseline for daily streamflow and bulk water-balance ET across temperate maritime basins ($\mathrm{AI} \le 0.92$). Yet its rigid single-parameter $\gamma$ collapses to near-zero VPD sensitivity in over half of catchments (median $-0.02\,\mathrm{mm\,yr^{-1}}$).
- **Monotone differentiable parameterization (DMEHO)**: DMEHO preserves exact mass conservation and 0% physical inversion while exposing how strongly drought attribution depends on the assumed functional form of eco-hydraulic stress. Coupling DMEHO's monotone ET module with multi-store nonlinear groundwater routing and KGE-weighted calibration objectives offers a direct path to combining GRU-level hydrograph memory with physically valid ET attribution.

### 4.3 Temperate Maritime Drought Partitioning and Physical Scope

Both strictly monotone models demonstrate that aerodynamic evaporative demand amplification dominates over VPD-driven ET suppression across temperate maritime Great Britain, yielding net drought ET increases ($+7.28$ to $+10.58\,\mathrm{mm\,yr^{-1}}$) and runoff declines ($-3.40$ to $-6.50\,\mathrm{mm\,yr^{-1}}$). This directional consensus matches flux-tower syntheses showing that stomatal closure buffers rather than reverses VPD-driven water losses in energy-rich temperate climates (Massmann et al. 2019). Three physical boundaries frame these estimates cleanly: (1) Equation (10) quantifies offline aerodynamic-forcing sensitivity with $T, R_n, u_2$, and $\Delta(T)$ held fixed (excluding land–atmosphere sensible-heat and humidity feedbacks); (2) lumped $f_\theta$ governs total catchment ET efficiency rather than separating canopy interception and soil evaporation from stomatal transpiration; and (3) 5-year $\Delta \mathrm{ET}_{\mathrm{supp}}$ integrates instantaneous VPD suppression with dynamic soil-moisture storage feedbacks across the drought sequence.

### 4.4 Priorities for Global Extension and Multi-Source Constraint

Three concrete extensions will advance this framework from diagnostic auditing to operational climate projection. First, Great Britain's maritime climate caps aridity at $\mathrm{AI} \le 0.92$, and CAMELS-GB ends in HY2015 (prior to the 2018 and 2022 UK heatwave-droughts); applying DMEHO across semi-arid basins ($\mathrm{AI} \in [1.0, 3.0]$) in Caravan MultiMet (Shalev & Kratzert 2024) will test where physiological suppression overtakes aerodynamic demand. Second, the fourfold VPD suppression spread between DMEHO (41.5%) and Jarvis (10.7%) proves that streamflow alone cannot uniquely identify catchment stomatal sensitivity; jointly training monotone differentiable models on streamflow plus eddy-covariance flux towers (FLUXNET2015, Pastorello et al. 2020; COSMOS-UK) and satellite ET (GLEAM, Martens et al. 2017) will constrain both magnitude and evaporation–transpiration partitioning. Third, upgrading the baseflow module to multi-store nonlinear groundwater routing under KGE/water-balance objectives will resolve Chalk-aquifer runoff biases ($\beta = 1.201$).

---

## 5. CONCLUSIONS

Across the complete cohort of 101 near-natural UK Benchmark Network catchments (HY1986–HY2015) tested on extreme warm-dry droughts ($\Delta T = +0.29\,^\circ\mathrm{C}$, $\Delta \mathrm{VPD} = +16.5\%$, $\Delta P = -18.5\%$), unconstrained differentiable hydrological hybrids exhibit pervasive physical inversion (71.7% OOD violation at $10^{-9}$; 61.7% at $10^{-3}$) that 100-fold stronger L2 decay fails to resolve (89.1% / 63.4%). Enforcing structural eco-hydraulic monotonicity via DMEHO eliminates physical inversion completely (0.0% violation; mass-balance error $\le 1.02 \times 10^{-10}\,\mathrm{mm}$) and attains the lowest water-limited OOD ET MAE ($23.67\,\mathrm{mm\,yr^{-1}}$), while exact mass-balance decomposition clarifies how drought storage depletion and runoff bias shape $P - Q_{\mathrm{obs}}$ residuals. Offline Penman–Monteith sensitivity decompositions across both DMEHO and Jarvis establish that aerodynamic demand amplification dominates over VPD suppression during temperate UK droughts (net ET $+7.28$ to $+10.58\,\mathrm{mm\,yr^{-1}}$; net runoff $-3.40$ to $-6.50\,\mathrm{mm\,yr^{-1}}$), while revealing a fourfold structural divergence in VPD buffering (41.5% vs. 10.7%) that calls for combining structural monotonicity with direct flux-tower ET constraints.

---

## ACKNOWLEDGEMENTS

**Data and Code Availability**: The CAMELS-GB dataset is openly available from the UK Centre for Ecology & Hydrology Environmental Information Data Centre (Coxon et al. 2020; https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9). All native C99 exact-adjoint and GRU kernels, Python modules, automated tests, full 101-catchment benchmark and audit scripts, figure scripts, and complete output tables will be archived in a permanent public GitHub release with a Zenodo DOI upon final submission (DOI link to be inserted prior to submission).

**Funding**: This work received no external commercial funding.

**Competing Interests**: The author declares no competing financial or non-financial interests.

**Author Contributions (CRediT)**: Zijie Deng — Conceptualization, Methodology, Software verification, Formal analysis, Visualization, Writing – original draft, Writing – review & editing.

**Generative AI Disclosure (Inter-Research Policy Compliance)**: In accordance with the Inter-Research Generative AI Policy, the author discloses that a generative AI assistant (Google Gemini) assisted with literature organization, software engineering of the native C99 discrete-adjoint and GRU kernels, automated testing, multi-agent adversarial mock peer-review auditing, conceptual illustration drafting, and English-language editing. All mathematical formulations, numerical gradient verifications, empirical CAMELS-GB analyses, reference metadata, and scientific interpretations were verified by the author, who assumes full responsibility for the manuscript.

---

## LITERATURE CITED

- Allen RG, Pereira LS, Raes D, Smith M (1998) Crop evapotranspiration: Guidelines for computing crop water requirements. FAO Irrigation and Drainage Paper 56, Food and Agriculture Organization of the United Nations, Rome
- Beven K (2006) A manifesto for the equifinality thesis. J Hydrol 320:18–36. https://doi.org/10.1016/j.jhydrol.2005.07.007
- Coxon G, Addor N, Bloomfield JP, Freer J and others (2020) CAMELS-GB: hydrometeorological time series and landscape attributes for 671 catchments in Great Britain. Earth Syst Sci Data 12:2459–2483. https://doi.org/10.5194/essd-12-2459-2020
- Feng D, Liu J, Lawson K, Shen C (2022) Differentiable, learnable, regionalized process-based models with multiphysical outputs can approach state-of-the-art hydrologic prediction accuracy. Water Resour Res 58:e2022WR032404. https://doi.org/10.1029/2022WR032404
- Grossiord C, Buckley TN, Cernusak LA, Novick KA and others (2020) Plant responses to rising vapor pressure deficit. New Phytol 226:1550–1566. https://doi.org/10.1111/nph.16485
- Gupta HV, Kling H, Yilmaz KK, Martinez GF (2009) Decomposition of the mean squared error and NSE performance criteria: Implications for improving hydrological modelling. J Hydrol 377:80–91. https://doi.org/10.1016/j.jhydrol.2009.08.003
- Jarvis PG (1976) The interpretation of the variations in leaf water potential and stomatal conductance found in canopies in the field. Philos Trans R Soc Lond B 273:593–610. https://doi.org/10.1098/rstb.1976.0035
- Jiang P, Kidger P, Bandai T, Baldocchi D, Liu H, Xiao Y, Zhang Q, Wang CT, Steefel C, Chen X (2025) JAX-CanVeg: A differentiable land surface model. Water Resour Res 61:e2024WR038116. https://doi.org/10.1029/2024WR038116
- Kratzert F, Klotz D, Shalev G, Klambauer G, Hochreiter S, Nearing G (2019) Towards learning universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets. Hydrol Earth Syst Sci 23:5089–5110. https://doi.org/10.5194/hess-23-5089-2019
- Martens B, Miralles DG, Lievens H, van der Schalie R and others (2017) GLEAM v3: satellite-based land evaporation and root-zone soil moisture. Geosci Model Dev 10:1903–1925. https://doi.org/10.5194/gmd-10-1903-2017
- Massmann A, Gentine P, Lin C (2019) When does vapor pressure deficit drive or reduce evapotranspiration? J Adv Model Earth Syst 11:3305–3320. https://doi.org/10.1029/2019MS001790
- Nash JE, Sutcliffe JV (1970) River flow forecasting through conceptual models part I — A discussion of principles. J Hydrol 10:282–290. https://doi.org/10.1016/0022-1694(70)90255-6
- Novick KA, Ficklin DL, Stoy PC, Williams CA and others (2016) The increasing importance of atmospheric demand for ecosystem water and carbon fluxes. Nat Clim Change 6:1023–1027. https://doi.org/10.1038/nclimate3114
- Pastorello G, Trotta C, Canfora E, Chu H and others (2020) The FLUXNET2015 dataset and the ONEFlux processing pipeline for eddy covariance data. Sci Data 7:225. https://doi.org/10.1038/s41597-020-0534-3
- Shalev G, Kratzert F (2024) Caravan MultiMet: Extending Caravan with Multiple Weather Nowcasts and Forecasts. arXiv:2411.09459. https://doi.org/10.48550/arXiv.2411.09459
- Shen C, Appling AP, Gentine P, Bandai T and others (2023) Differentiable modelling to unify machine learning and physical models for geosciences. Nat Rev Earth Environ 4:552–567. https://doi.org/10.1038/s43017-023-00450-9
- Willmott CJ, Matsuura K (2005) Advantages of the mean absolute error (MAE) over the root mean square error (RMSE) in assessing average model performance. Clim Res 30:79–82. https://doi.org/10.3354/cr030079
- Yuan W, Zheng Y, Piao S, Ciais P and others (2019) Increased atmospheric vapor pressure deficit reduces global vegetation growth. Sci Adv 5:eaax1396. https://doi.org/10.1126/sciadv.aax1396

---

## TABLES

**Table 1.** Complete 101-catchment out-of-distribution (OOD) extreme warm-dry performance (HY1986–HY2015, equal 3-seed multi-start across all models): median KGE, median NSE, OOD water-balance ET MAE / Mean Bias vs. $(P - Q_{\mathrm{obs}})$ ($\mathrm{mm\,yr^{-1}}$), and catchment-mean OOD monotonicity violation rate at $10^{-9}$ ($10^{-3}$). Note: 100-fold L2-regularized Unc_L2 (Section 3.1) yields All-101 KGE 0.8213, ET MAE $57.67\,\mathrm{mm\,yr^{-1}}$ (Bias $-31.24$), and 89.1% (63.4%) violation.

| Climatic Regime | ClassicSoil (KGE / NSE / ET MAE [Bias]) | Jarvis (KGE / NSE / ET MAE [Bias]) | GRU (KGE / NSE) | UnconstrainedDiff (KGE / NSE / ET MAE [Bias] / Viol%) | **DMEHO (KGE / NSE / ET MAE [Bias] / Viol%)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **All ($n = 101$)** | 0.8275 / 0.7905 / 39.05 [+0.20] | 0.8277 / 0.7746 / 37.81 [+0.67] | 0.8714 / 0.8515 | 0.8365 / 0.7896 / 39.28 [+4.45] / **71.7% (61.7%)** | **0.8357 / 0.7787 / 37.87 [+2.38] / 0.0%** |
| **Humid ($n = 55$)** | 0.8695 / 0.8269 / 45.53 [+3.15] | 0.8695 / 0.8270 / 46.08 [+4.48] | 0.8384 / 0.8365 | 0.8714 / 0.8280 / 45.65 [+5.07] / **78.2% (74.8%)** | **0.8711 / 0.8281 / 45.40 [+5.07] / 0.0%** |
| **Transitional ($n = 25$)** | 0.8084 / 0.7355 / 33.72 [-13.16] | 0.8327 / 0.7356 / 30.73 [-11.67] | 0.9130 / 0.8911 | 0.8242 / 0.7368 / 33.30 [-14.22] / **76.0% (55.2%)** | **0.8301 / 0.7359 / 33.22 [-13.18] / 0.0%** |
| **Water-Limited ($n = 21$)** | 0.6730 / 0.6302 / 28.44 [+8.39] | 0.6570 / 0.6164 / 24.56 [+5.38] | 0.8434 / 0.8077 | 0.7245 / 0.6107 / 29.74 [+25.06] / **49.7% (35.2%)** | **0.6665 / 0.5497 / 23.67 [+13.88] / 0.0%** |

**Table 2.** Offline Penman–Monteith VPD sensitivity decomposition during OOD warm-dry years across all 101 catchments (mean, median, [IQR], and 95% bootstrap CI in $\mathrm{mm\,yr^{-1}}$; unrounded means satisfy $\Delta\mathrm{ET}_{\mathrm{net}} = \Delta\mathrm{ET}_{\mathrm{demand}} + \Delta\mathrm{ET}_{\mathrm{supp}}$ and exact transient mass conservation $\Delta\mathrm{ET}_{\mathrm{net}} + \Delta Q_{\mathrm{net}} + \Delta(\Delta S_{\mathrm{sim}}) = 0$).

| Model & Regime | Aerodynamic Demand ($\Delta\mathrm{ET}_{\mathrm{demand}}$) | Effective VPD Suppression ($\Delta\mathrm{ET}_{\mathrm{supp}}$) | Net VPD ET Effect ($\Delta\mathrm{ET}_{\mathrm{net}}$) | Net Drought Runoff ($\Delta Q_{\mathrm{net}}$) |
| :--- | :--- | :--- | :--- | :--- |
| **DMEHO — All ($n=101$)** | **+12.43** (med 12.19; [8.45, 16.32]; CI [11.01, 13.94]) | **-5.16** (med -2.38; [-7.02, -0.62]; CI [-6.53, -3.86]) | **+7.28** (med 6.98; [2.46, 10.92]; CI [5.42, 9.09]) | **-3.40** (med -3.79; [-7.48, 0.23]; CI [-4.64, -2.13]) |
| **Jarvis — All ($n=101$)** | **+11.83** (med 11.33; [7.92, 14.66]; CI [10.39, 13.31]) | **-1.26** (med -0.02; [-0.97, -0.01]; CI [-1.99, -0.73]) | **+10.58** (med 10.09; [6.94, 13.36]; CI [9.15, 12.03]) | **-6.50** (med -6.94; [-10.69, -2.60]; CI [-7.64, -5.32]) |
| **DMEHO — Humid ($n=55$)** | +13.43 (CI [12.08, 14.74]) | -7.37 (CI [-8.97, -5.79]) | +6.06 (CI [4.07, 7.93]) | -4.49 (CI [-6.11, -2.78]) |
| **DMEHO — Transitional ($n=25$)** | +10.37 (CI [7.09, 14.31]) | -2.11 (CI [-4.21, -0.80]) | +8.26 (CI [4.70, 12.39]) | -2.58 (CI [-4.78, -0.27]) |
| **DMEHO — Water-Limited ($n=21$)** | +12.27 (CI [7.81, 17.60]) | -2.98 (CI [-6.41, -0.81]) | +9.29 (CI [4.14, 14.90]) | -1.53 (CI [-4.50, 1.49]) |

---

## FIGURE LEGENDS

- **Figure 1.** Conceptual mechanism and workflow of the Differentiable Monotone Eco-Hydraulic parameterization (DMEHO): competing aerodynamic demand amplification and eco-hydraulic suppression under warming VPD across a three-store catchment water balance, contrasted with physical inversion in unconstrained differentiable hybrids (71.7%) versus strictly monotone DMEHO (0.0%).
- **Figure 2.** Multi-paradigm OOD drought benchmark across all 101 UK Benchmark catchments (HY1986–HY2015): (a) spatial distribution across Great Britain colored by aridity index and scaled by unconstrained physical inversion; (b) raincloud distributions (half-violin density, individual catchments, median and IQR) of daily OOD streamflow KGE for five equal-3-seed models; (c) connected dumbbell comparison of OOD water-balance ET MAE (circles) and signed Mean Bias (diamonds) across four physical models in water-limited basins ($n = 21$).
- **Figure 3.** Structural monotonicity ablation diagnostics: (a, b) fitted effective ET efficiency surfaces overlaid with analytical gradient vector fields ($\nabla f_\theta$) for a representative catchment (Gauge 36003), contrasting inverted gradients in UnconstrainedDiff with strictly monotone gradients in DMEHO; (c) 101-catchment OOD inversion barcode sorted by aridity index; (d) regime-mean dual-threshold ($10^{-9}$ and $10^{-3}$) and 100-fold L2 regularization lollipop audit.
- **Figure 4.** Analytical eco-hydraulic controls extracted from DMEHO across 101 catchments with 95% bootstrap trend bands and marginal density distributions: (a) standardized VPD Dominance Index $D_{\mathrm{VPD}}$ separating atmospheric-demand and soil-moisture regimes; (b) second-order soil–VPD compound interaction curvature $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$ along the aridity gradient.
- **Figure 5.** Offline Penman–Monteith VPD sensitivity decomposition across 101 catchments during OOD warm-dry years: (a) waterfall decomposition comparing flexible DMEHO ($-41.5\%$ demand offset) against single-parameter Jarvis ($-10.7\%$ offset); (b) forest plot of mean annual net drought ET ($\Delta \mathrm{ET}_{\mathrm{net}}$) and runoff ($\Delta Q_{\mathrm{net}}$) responses with 95% bootstrap confidence intervals across all climatic regimes.
