# Extended methods and additional tables

This document complements the article *Separating a learned residual from adaptive multimodel feedback in delayed temperature tracking on TCLab*. It gives the extended methods and the additional tables A1–A12, which `reproduce_results.py` recomputes from the records in `data/` (`output/tables/Table_A*.csv`).

## 1. Controller and simulation details

### Protocol and simulation details

At the nominal sampling interval of 1 s, the two temperature readings, elapsed time, active setpoint, applied Q1 command and solver diagnostics were recorded. Internal controller states were reset at the beginning of each run and retained at all subsequent setpoint changes. Hardware tests were started only after a check for stable temperatures within 25–35 °C, and a test was stopped and recorded as interrupted if either channel reached 50 °C or returned an invalid value after heating had begun. The acquisition log distinguishes pre-start rejections from interruptions. On T04, the attempts that did not produce a complete run were precheck rejections before heating, except for one aborted start of the original NMPC and the interrupted TD3-on-PI trial (Table A11).

The baseline PI, NMPC and SAC implementations were first assessed in a 600 s baseline development campaign with a reference sequence of 35, 48, 28 and 40 °C at 150 s intervals. The nominal first-order plus dead time (FOPDT) model of that campaign, which provided the starting point for classical tuning and simulator calibration, is:

$$
G(s)=\frac{0.6052\exp(-22.19s)}{179.08s+1}
$$

Here $s$ is the Laplace variable, the gain is in °C per percentage point and the time constant and delay are in seconds. The convection and heater parameters of the energy-balance model were calibrated to the gain and time constant of this response, with the delay omitted from that fit. In the simulator the command entered the thermal balance without input delay, and the observation supplied to the controller was:

$$
y_k=T^{\mathrm C}_{k-d}+\eta_k,\qquad \eta_k\sim\mathcal N(0,\sigma_y^2)
$$

where $T^{\mathrm C}$ is the simulated internal temperature in °C, $d$ is the observation delay in samples and $\eta_k$ is Gaussian noise with standard deviation $\sigma_y$. In the identified FOPDT models the effective delay was applied to the input, so the two representations address different aspects of sensitivity to delay. The identified models were fitted on closed-loop data, so their effective parameters support the comparison of simulated responses without being interpreted as independent physical measurements. The eight controllers were simulated on each model with zero command prehistory and no added noise.

### Outcome measures and numerical conventions

The tracking and actuation measures were defined as:

$$
\mathrm{ISE}=\int_{0}^{t_f}e(t)^2\,\mathrm dt,\qquad \mathrm{IAE}=\int_{0}^{t_f}|e(t)|\,\mathrm dt
$$

$$
\mathrm{TV}=\sum_k|u_k-u_{k-1}|,\qquad Q_\Sigma=\sum_k u_k(t_{k+1}-t_k)
$$

where $t_f$ is the end of the evaluation window, $e(t)=r(t)-y(t)$ is the observed tracking error, $u_k$ is the applied command and $t_k$ is the recorded or simulated sample time. ISE is in $^\circ\mathrm C^2\cdot\mathrm s$, TV in percentage points and the cumulative command $Q_\Sigma$ in %·s. Converting $Q_\Sigma$ to energy would require a calibrated power relation or a power measurement. Directional overshoot is the maximum positive excursion beyond the reference in the direction of its last change. The 1700 s benchmark used rectangular sums (samples 0–1699) and the identified-model comparisons used trapezoids. Hardware integration used the actual timestamps and the reference at the left endpoint of each interval, and the command was integrated by zero-order hold. Absolute values are therefore compared within a protocol, and relative changes use the same window and convention for both conditions. The fixed and stepped intervals in simulation are 0–800 and 800–1700 s. The 35 simulations per controller are repeated evaluations of fixed weights over seven scenarios and five noise realizations, so they do not estimate the variance due to the training seed. Within-unit physical changes were calculated only where both conditions completed the profile, and consecutive samples of a trajectory were used to compute its error integral, not as independent replications.

### Adaptive observer and command update

At the 1 s sampling interval, the command $u_k$ is filtered for each time constant $\tau_j$ using $a_j=\exp(-1/\tau_j)$:

$$
h_{j,k+1}=a_jh_{j,k}+(1-a_j)u_k
$$

For model $i$, corresponding to time constant $\tau_j$ and delay $d_i$, $x_{i,k}$ is the delayed value $h_{j,k-d_i}$. The history was initialized to zero. With $y_k$ the measured temperature and $T_{\mathrm{init}}$ the initial measured temperature, the accumulators were updated as follows:

$$
A_{i,k}=0.998A_{i,k-1}+x_{i,k}^2,\qquad B_{i,k}=0.998B_{i,k-1}+x_{i,k}(y_k-T_{\mathrm{init}})
$$

The nominal gain $K_0=0.7274268$ °C per percentage point was determined from closed-loop development traces from T01. The corresponding development fit had a time constant of 180.76 s, a delay of 27 s and a pooled RMSE of 1.32 °C. This fit differs from the independent per-unit identification exercise in Section 2, which used one PI trace per unit. Every fourth sample, the gain and loss were computed as follows:

$$
\widehat K_{i,k}=\operatorname{clip}_{[0.27,1.55]}\!\left(\frac{B_{i,k}+75K_0}{A_{i,k}+75}\right)
$$

$$
L_{i,k}=A_{i,k}\widehat K_{i,k}^{2}-2B_{i,k}\widehat K_{i,k}+75(\widehat K_{i,k}-K_0)^2
$$

Weights were proportional to $\exp[-(L_{i,k}-\min_j L_{j,k})/(1+0.003k)]$ and were normalized to sum to one. Gains started at $K_0$ and weights were initially uniform. Each bias was updated by exponential smoothing (0.95 times the previous bias plus 0.05 times the current prediction error $y_k-T_{\mathrm{init}}-\widehat K_{i,k}x_{i,k}$). The estimate of the current temperature was $T_{\mathrm{init}}$ plus the weighted mean of $\widehat K_{i,k}h_{j,k}+b_{i,k}$, where $b_{i,k}$ is the smoothed bias. The fused gain and bias were the weighted means of the individual gains and biases. The weighted standard deviation of the temperature predictions was used in the command law. Command and reference histories were advanced with the actual command and the currently available reference.

### Residual policy

Let $e$ denote the margin-adjusted error, $\sigma$ the prediction standard deviation, $z=\operatorname{clip}_{[-1,1]}[(\widehat T_k-y_k)/3]$ the normalized gap between predicted and measured temperature, and $b$ the fused bias. Define $E=\exp(-k/110)$ and $H=\exp(-a/75)$, where $a$ is the number of samples since the last change in setpoint and $D$ is the last signed change in °C divided by 6. The first six components of the feature vector were:

$$
(E,E\sigma,z,\tanh(e),\max(0,D)H,\min(0,D)H)
$$

The remaining four components were:

$$
(\operatorname{clip}_{[-1,1]}(b/2),(\widehat K/K_0-1)E,zE,\tanh(e)H)
$$

The activity factor was $\operatorname{clip}_{[0,1]}[2(|e|+|z|)+E+|D|H]$. The weighting vector and selection history are archived with the controller implementation. The search used seed 731254 and a Gaussian population with an initial standard deviation of 0.48 per weight. The population included the current mean and 23 sampled candidates. Five elites were used with smoothing. The mean combined the previous and elite means with weights 0.20 and 0.80. The spread combined the previous and elite standard deviations with weights 0.22 and 0.78 and had a floor of 0.075. The candidate with the best mean cost on the 12 selection cases was kept.

The normalized training criterion combined relative change in ISE with penalties for increases in overshoot, relative TV and the final 60 s mean absolute error of the 500–800 s segment. The weights were 0.12, 0.08 and 0.20 for those three penalties, respectively. Ten cost units were added if the internal temperature reached 50 °C. The 14 training cases comprised nine energy-balance and five FOPDT cases. The 12 selection cases comprised eight energy-balance and four FOPDT cases. The two 20-case reserves used different seeds. Across these case banks, the sampled ranges included thermal factors 0.83–1.17, integer delays 16–34 s, ambient temperatures 25.7–31.0 °C and initial temperatures up to 2.8 °C above ambient. Noise standard deviations were 0.07–0.16 °C and the reference profile had a random offset within ±0.6 °C. A mass or time-constant scale factor varied from 0.88 to 1.12.

### Energy-balance simulator and matched cases

The simulator integrated the following thermal balance using explicit Euler at a 1 s interval:

$$
mc_p\dot T=U_hA(T_a-T)+\epsilon\sigma_{\mathrm{SB}}A(T_a^4-T^4)+\alpha Ku
$$

Here $T$ is the internal temperature, $T_a$ the ambient temperature, $m$ the effective heated mass, $c_p$ its specific heat, $A$ the heat-transfer area, $U_h$ the effective convection coefficient, $\epsilon$ the emissivity, $\sigma_{\mathrm{SB}}$ the Stefan–Boltzmann constant and $\alpha K$ the effective heater coefficient. Temperature in the balance equation was in kelvin and $u$ was the command on the 0–100% scale. The nominal values were $m=0.004$ kg, $c_p=10000$ J/(kg·K), $A=0.012$ $\mathrm m^2$, $U_h=11.8628$ $\mathrm{W}/(\mathrm m^2\cdot\mathrm K)$, $\epsilon=0.9$, $\sigma_{\mathrm{SB}}=5.67\times 10^{-8}$ $\mathrm W/(\mathrm m^2\cdot\mathrm K^4)$, $\alpha=0.019$ and $K=6.9655$. The two heater coefficients in this implementation enter as a product. $U_h$ and $K$ had been selected using an analytical first-order response with a gain of 0.6052 °C per percentage point and a time constant of 179.08 s. The energy-balance calibration script fits that reference curve; raw measurements are not an input to that fitting step. The parameters are effective and do not represent separately measured material properties.

A thermal factor $f$ multiplied $K$ and divided $U_h$ in the main scenario comparison. The observation read from a delay queue with independent Gaussian measurement noise. Table A1 gives the factor and delay pairs. Each row was evaluated with five matched seeds shared across controllers. The reserve designated FOPDT in the policy search used an alternative first-order simulator with delayed observations. The FOPDT test based on identified units in Section 2 uses delayed input and is a separate exercise.

**Table A1.** Thermal factor and observation delay in the matched energy-balance simulations.

| Scenario | Thermal factor | Delay (s) | Realizations |
|---|---|---|---|
| nominal | 1.00 | 22 | 5 |
| k lo | 0.85 | 22 | 5 |
| k hi | 1.15 | 28 | 5 |
| k hi d22 | 1.15 | 22 | 5 |
| k lo d28 | 0.85 | 28 | 5 |
| k09 d33 | 0.90 | 33 | 5 |
| k11 d18 | 1.10 | 18 | 5 |

*Each realization was shared across controllers. The nominal initial and ambient temperatures were 29.5 and 26.75 °C, respectively.*

### Reference implementations

The original and conservative PI controllers used conditional integration for anti-windup. The conservative version also accounted for the rate bound when updating the integrator. The original NMPC had a prediction horizon of 30 samples and a control horizon of five samples. Stage weights were 0.0113 for squared error and 0.001 for squared normalized command, with a terminal error weight of 0.1513. Sequential least-squares programming (SLSQP) used the previous command as its initial guess, a tolerance of 0.001 and at most 30 iterations. The candidate minimized the maximum of the same objective across three delay and thermal-factor pairs. Within each scenario, the measured temperature was propagated using the history of recent commands to initialize predictions, with command bounds applied to the optimization and the resulting closed-loop temperature evaluated in the corresponding test.

The original SAC policy had 46 inputs, including scaled tracking error, its integral and derivative, measured temperature, setpoint, an ambient input, 25 past actions and 15 reference slots. During the causal test the reference slots were filled with the current setpoint. The original checkpoint, which records 29,988 transitions, was fine-tuned using seed 731 for 100,000 training transitions in fixed-reference episodes of 500 s. The network used two hidden layers of 64 units with rectified linear activation. The discount factor was 0.99, soft update factor 0.005, learning rate 0.0001 and batch size 256. The buffer held up to 100,000 transitions, with the checkpoint selected at step 45,000 using fixed validation episodes whose reward combined squared true error, observed absolute error, squared input, command variation and excess temperature above the target. The reward used during fine-tuning was given by:

$$
R_k=-0.01(e_k^{\mathrm{true}})^2-0.0001u_k^2-0.3(|e_k|+0.1|u_k-u_{k-1}|)-0.02\max(0,T_k^{\mathrm C}-r_k)^2
$$

Here $e_k^{\mathrm{true}}$ is the error based on the internal temperature and $e_k$ uses the delayed observation. Only the latter was available to the policy. The two thermal parameters were varied independently over factors of 0.75–1.25, the ambient temperature over 25–34 °C, the delay over 15–30 s and noise standard deviation over 0.05–0.20 °C.

The original NMPC–SAC implementation used an inner NMPC with prediction and control horizons of 20 and five, refreshed every five samples, and a continuous correction bounded by 15 percentage points before clipping. The attenuated form multiplied the learned correction by 0.7 and limited the command change to 10 percentage points per second. The SAC and TD3 residual alternatives combined a bounded learned action with the original PI. The conditional SAC correction used a model-based thermal adjustment when its estimated gain lay in the configured activation interval during tracking. It remained inactive in the simulated benchmark and reproduced the original SAC policy there.

### Reference controller equations

At sample $k$ the unbounded PI command was:

$$
u_k^{*}=K_c\left(e_k+\frac{I_{k-1}+e_k\Delta t}{\tau_I}\right),\qquad e_k=r_k-y_k
$$

where $K_c$ is the proportional gain, $\tau_I$ is the integral time, $I_{k-1}$ is the accepted integral of error and $\Delta t=1$ s. The original PI accepted the proposed integral if the action was within the 0–100% bound. The NMPC objective, for a candidate command sequence $U$ and initial temperature $T_0$, was:

$$
J(U;T_0)=\sum_{j=1}^{30}\left[0.0113(r-T_j^{\mathrm C})^2+0.001(u_j/100)^2\right]+0.1513(r-T_{30}^{\mathrm C})^2
$$

where $j$ indexes prediction steps, $T_j^{\mathrm C}$ is the predicted temperature and $u_j$ the planned command, with the final decision held over the rest of the horizon. The three-scenario version selected:

$$
U_k^*=\arg\min_{U\in[0,100]^5}\max_{i\in\{1,2,3\}}J_i(U;\widehat T_{i,k})
$$

where $\widehat T_{i,k}$ is the current temperature estimate obtained by replaying the commands over the assumed delay of scenario $i$. The first optimized command was applied, the delay-compensation history was initialized to zero and the previous command was held if the optimizer did not report success. This design compares three assumed dynamics and does not establish robust satisfaction of temperature constraints between or outside them. The original SAC policy mapped a bounded actor output $a_k$ to $u_k=50(a_k+1)$, and its 25 past commands covered fewer seconds than the longest simulated delay. The original SAC checkpoint records 29,988 transitions. The fine-tuned checkpoint was selected at 45,000 transitions by the mean validation reward on six fixed episodes (−352.35, compared with −366.44 at initialization and −412.07 at the end of the 100,000-transition run), which provides no estimate of variability across independently trained policies. The original NMPC–SAC used prediction and control horizons of 20 and five, with its predictive action refreshed every five samples, and the actor in the multimodel controller is a different policy obtained by the cross-entropy search.

## 2. Identification and separate replay test

One baseline PI trace from each unit was resampled to the 1 s grid. Measured temperature was linearly interpolated and Q1 was held over each sampling interval. A first-order model with input delay was fitted by testing integer delays from 0 to 60 s and, for each delay, optimizing the time constant over 40–600 s, with the gain and equilibrium temperature estimated by linear least squares for every combination. The solution minimized mean squared prediction error with positive gain.

For the replay test, the actual command and first temperature of a separate trial were supplied to the fitted model. The replay was performed within each unit, using commands from the three-scenario NMPC on T01, T02 and T04 and the zero-residual multimodel run on T03. This procedure assesses the model against an observed input sequence before its subsequent use to simulate closed-loop behaviour. That comparison leaves the model error under controllers without an observed hardware trajectory undetermined.

## 3. Additional simulation results

**Table A2.** Scenario-level integral of squared error for five representative controllers.

| Thermal factor / delay (s) | Multimodel + residual | Multimodel zero residual | PI original | PI conservative | NMPC three scenarios |
|---|---|---|---|---|---|
| 1.00 / 22 | 6933.2 | 6970.5 | 7403.1 | 8651.4 | 7822.1 |
| 0.85 / 22 | 7217.4 | 7277.7 | 7799.9 | 9565.0 | 10866.4 |
| 1.15 / 28 | 7881.3 | 7902.7 | 8837.1 | 9263.0 | 8975.2 |
| 1.15 / 22 | 6715.5 | 6730.6 | 7241.2 | 8136.5 | 7355.1 |
| 0.85 / 28 | 8519.7 | 8596.9 | 8863.9 | 10381.2 | 11859.3 |
| 0.90 / 33 | 9341.6 | 9414.7 | 9940.2 | 10853.1 | 11497.9 |
| 1.10 / 18 | 6001.3 | 6012.2 | 6494.3 | 7670.8 | 6491.7 |

*Each cell is mean ISE (°C²·s) over five matching noise realizations for a given virtual scenario.*

**Table A3.** Effect of enabling the residual in simulation.

| Bank | ISE off (°C²·s) | ISE on (°C²·s) | ΔISE (%) | Lower ISE | ΔQ1 (%) |
|---|---|---|---|---|---|
| Matched benchmark | 7557.89 | 7515.72 | -0.56 | 35/35 | +0.12 |
| Energy-balance reserve | 7384.89 | 7360.28 | -0.33 | 19/20 | +0.12 |
| First-order reserve | 7513.49 | 7485.49 | -0.37 | 19/20 | +0.13 |

*Changes compare the two means in each bank. Lower ISE gives the count of pairs for which enabling the residual lowered ISE.*

## 4. Physical reference comparisons and identified-model comparisons

The original PI had the lowest ISE among the five common conditions on T01, T02 and T04, and the conservative PI increased the ISE in each of the three comparisons, with lower TV on two units. The conditional thermal correction to the original SAC actor was tested on hardware only in additional pilots. On T02 its gain estimate (0.622 °C per percentage point) remained below the activation threshold, so the two complete SAC runs on that unit applied an identical policy (full-profile ISE of 10144.83 against 11222.88 °C²·s, a difference of 9.85% in cumulative command). On T01 the correction became active, but that unit contributed to nominal development and the original-policy trace was reused as the reference. T03 contributed a complete original PI trajectory and a zero-residual multimodel trajectory, and the residual was not evaluated on that unit. On T04, one TD3-on-PI trial ended after T2 reached 51.85 °C, so its full-profile performance is unavailable. The residual-enabled T04 run started at 31.86 °C and the zero-residual run at 32.51 °C, and over the step interval (800–1700 s) the residual-enabled run had 9.74% higher ISE and 23.53% lower cumulative command. In the identified models, the T01 model exceeded the physical cutoff with the original NMPC (peak 50.14 °C), and the simulation continued to 1700 s.

**Table A4.** ISE and TV in the complete physical runs included in the common-profile comparison.

| Controller | T01 | T02 | T03 | T04 |
|---|---|---|---|---|
| Multimodel + residual | — | — | — | 4956 / 1064 |
| Multimodel, zero residual | — | — | 4447 / 980 | 4394 / 1094 |
| PI, original | 6415 / 1724 | 6435 / 715 | 4961 / 633 | 5317 / 1820 |
| PI, conservative | 7222 / 1448 | 7559 / 718 | — | 5592 / 1404 |
| NMPC, three scenarios | 8035 / 331 | 7852 / 382 | — | 6630 / 345 |
| NMPC, original | 15299 / 476 | 10404 / 477 | — | 9909 / 455 |
| SAC, original | 9231 / 1111 | 11223 / 1032 | — | 7295 / 1236 |
| SAC, fine-tuned | 11452 / 933 | — | — | 11242 / 1172 |

*Cells report ISE (°C²·s) / TV (percentage points). A dash indicates that the result is outside the comparison for that unit. T03 is included for its original PI and zero-residual pilot. The zero-residual run on T01 was a development pilot. T05 had no physical record. Other exploratory physical runs and incomplete traces remain in the archive.*

**Table A5.** Models identified from four physical units.

| Unit | Gain (°C/p.p.) | Time const. (s) | Delay (s) | Equil. (°C) | Fit RMSE (°C) | Replay RMSE (°C) |
|---|---|---|---|---|---|---|
| T01 | 0.700 | 180.18 | 27 | 31.33 | 0.36 | 0.48 |
| T02 | 0.486 | 159.98 | 27 | 30.83 | 0.39 | 0.42 |
| T03 | 0.606 | 183.61 | 26 | 32.67 | 0.32 | 1.16 |
| T04 | 0.580 | 160.55 | 24 | 32.46 | 0.27 | 0.61 |

*Equil.: equilibrium temperature estimated during fitting. RMSE: root mean square error. Replay: prediction for an archived physical input different from the fitting run.*

**Table A6.** Simulated ISE under common initial conditions for the identified models.

| Controller | T01 | T02 | T03 | T04 |
|---|---|---|---|---|
| Multimodel + residual | 5768 | 5920 | 5814 | 5272 |
| Multimodel, zero residual | 5775 | 5963 | 5840 | 5294 |
| PI, original | 6621 | 6511 | 6483 | 5876 |
| PI, conservative | 6766 | 7101 | 6914 | 6345 |
| NMPC, three scenarios | 7147 | 7014 | 6723 | 6153 |
| NMPC, original | 13464 | 10501 | 11674 | 10626 |
| SAC, original | 7211 | 9766 | 7480 | 7777 |
| SAC, fine-tuned | 10215 | 11292 | 9854 | 9693 |

*ISE in °C²·s. Each cell is a deterministic simulation of 1700 s. The original NMPC crossed 50 °C in the T01 simulation, which continued to the common endpoint.*

## 5. Development campaigns

The 500 s constant-setpoint campaigns were used for controller assessment and development before the 1700 s comparisons. Their starting and ambient temperatures were 30 °C, the setpoint was 40.8 °C and the measurement noise standard deviation was 0.10 °C. Five thermal factor and delay pairs were used with five noise realizations per pair. The joint eight-condition comparison used factors of 0.85, 0.925, 1, 1.075 and 1.15 with delays of 18, 20, 22, 25 and 28 s, respectively. Five simulations of the original NMPC interrupted in the last virtual scenario; the common complete cohort therefore comprised 20 runs per condition and four virtual scenarios. The values in Table A7 refer to this common cohort. The reports preserved separate within-family comparisons with different denominators when all pairs for that family completed.

In the initial 500 s comparison, the lower PI gain and rate limit reduced both directional overshoot and TV, with an increase in ISE, and attenuating the original NMPC–SAC correction decreased TV at the expense of tracking. The first scenario-based NMPC design included uncertainty in its cost but used the delayed measurement without propagating the state through the command history. Nine trials were interrupted in that comparison, all for the original or modified NMPC in the fifth virtual plant. The subsequent scenario and delay compensation reduced mean ISE by 21.81% across the 20 complete pairs, with reductions in TV (22.69%) and directional overshoot (4.326 °C), and the delay-compensated version completed all 25 trials. In the first virtual plant it increased mean ISE by 20.32%, and in the remaining plants with matched observations the reductions ranged from 6.77% to 43.26%. The fine-tuned SAC reduced mean ISE by 11.61% and TV by 38.32%, with an increase of 0.770 °C in directional overshoot and a small increase of 0.21% in the last plant. In the joint fixed-reference comparison, the original PI had the smallest mean ISE (4267.5 °C²·s), followed by the fine-tuned SAC (4360.1 °C²·s) and the three-scenario NMPC (4769.4 °C²·s), which had the lowest TV (154.7 percentage points). In the 1700 s simulations, five trials of the original NMPC–SAC and ten of its attenuated configuration crossed the simulated thermal threshold and continued after the crossing.

**Table A7.** Results from the complete common cohort of the 500 s development simulation.

| Controller | ISE (°C²·s) | IAE (°C·s) | Overshoot (°C) | TV (p.p.) | Completed of 25 |
|---|---|---|---|---|---|
| PI, original | 4267.5 | 568.5 | 1.17 | 436.1 | 25 |
| PI, conservative | 5147.0 | 710.2 | 0.29 | 388.2 | 25 |
| NMPC, original | 6166.1 | 1014.0 | 5.62 | 202.2 | 20 |
| NMPC, three scenarios | 4769.4 | 695.7 | 0.79 | 154.7 | 25 |
| SAC, original | 5284.3 | 819.8 | 0.19 | 384.7 | 25 |
| SAC, fine-tuned | 4360.1 | 766.6 | 0.21 | 247.4 | 25 |
| NMPC–SAC, original | 6656.4 | 1210.2 | 4.38 | 239.1 | 25 |
| NMPC–SAC, attenuated | 7506.6 | 1304.5 | 5.15 | 239.3 | 25 |

*Means use four virtual scenarios, with five runs per scenario and controller. Completed trials count all 25 attempts per controller. IAE: integral of absolute error.*

The 600 s baseline development campaign used four repeats per condition and a different reference profile (35, 48, 28 and 40 °C). Its replicate summaries are given in Table A8. At 28 °C, the setpoint was below the simulated ambient temperature (32 °C), which cannot be reached on that simulator by passive cooling, so the balances among error and actuator activity in that protocol are contextual. The baseline PI, NMPC and SAC implementations and the original SAC checkpoint used in this study were those assessed in that campaign.

**Table A8.** Tracking and actuator activity in the 600 s baseline development campaign.

| Controller | Simulation ISE | Reported hardware ISE | Simulation TV | Reported hardware TV |
|---|---|---|---|---|
| PI | 45214.9 ± 407.3 | 44650.4 ± 270.9 | 507.5 ± 14.8 | 392.4 ± 4.9 |
| NMPC | 48384.3 ± 653.7 | 44556.6 ± 513.2 | 258.9 ± 4.0 | 369.2 ± 13.8 |
| SAC | 31475.2 ± 241.7 | 30136.6 ± 300.7 | 485.9 ± 11.2 | 725.2 ± 22.8 |
| NMPC–SAC | 63597.2 ± 689.5 | 55492.8 ± 1545.2 | 301.2 ± 12.1 | 302.1 ± 12.8 |

*Mean ± sample standard deviation of four replicates for each condition and source. ISE is in °C²·s and TV in percentage points. Hardware designation follows the campaign record, which does not identify the physical unit of each trial.*

## 6. Record locations

The links below point to the analysis script and the records in this repository.

- [Analysis script that reproduces all tables and figures](reproduce_results.py)
- [1700 s simulation configuration and per-run results](data/simulation_1700s)
- [Residual ablation in the matched benchmark and the reserved banks](data/residual_ablation/corridas.csv)
- [T04 campaign metrics and run metadata](data/hardware_T04_campaign/resultados.json)
- [T04 multimodel hardware traces](data/runs/pilot/f59197deb4a8/hardware/multimodel-residual-rl-pilot)
- [Hardware runs of the reference controllers on T01 and T04](data/runs/pilot/ba11f73b209d/hardware/boards)
- [Hardware runs of the reference controllers on T02](data/runs/pilot/ba11f73b209d/hardware/bounded-1793862014479129700-T02)
- [T03 hardware pilot](data/runs/pilot/a288cd50cf30/hardware/causal-transfer-pilot)
- [Identified models and simulated tracking](data/identified_models/resultados.json)
- [500 s development campaigns](data/runs/pilot)
- [600 s baseline development campaign](data/baseline_600s/baseline_600s_replicates.csv)

## 7. Thermal-condition indicators for the T04 pilot

Table A9 summarizes two quantities extracted from the complete T04 traces after the pilot. During a hold, the mean command needed to keep T1 at a given temperature is set by heat loss to the surroundings, so a lower command at the same temperature indicates lower heat loss during that run. The residual-enabled multimodel run needed 11.33% at 40.78 °C, whereas the other seven complete runs needed 13.59–15.38% at 39.89–41.20 °C. With the heater at 0% in both multimodel runs, T1 fell by 3.84 °C (residual enabled) and 4.77 °C (residual disabled) between the 10 s means centred at 1105 and 1205 s. On T02, two complete runs of the original SAC actor, with the conditional correction inactive, differed by 9.61% in full-profile ISE, 27.70% in ISE over 500–1700 s, 9.85% in cumulative command and 16.44% in holding command, with hold temperatures of 40.22 and 40.79 °C. Ambient temperature was not logged, and T2 is affected by conduction from the heated side of the board. These indicators are post hoc and descriptive.

**Table A9.** Thermal-condition indicators in the complete T04 runs.

| Controller | Initial T1 (°C) | Hold T1 (°C) | Hold Q1 (%) | Hold T2 (°C) |
|---|---|---|---|---|
| Multimodel + residual | 31.86 | 40.78 | 11.33 | 37.72 |
| Multimodel, zero residual | 32.51 | 40.69 | 15.38 | 37.21 |
| PI, original | 32.51 | 40.73 | 14.83 | 37.20 |
| PI, conservative | 33.15 | 40.85 | 13.91 | 37.42 |
| NMPC, three scenarios | 30.90 | 40.90 | 14.12 | 36.79 |
| NMPC, original | 31.54 | 41.20 | 13.59 | 36.45 |
| SAC, original | 31.54 | 40.74 | 14.47 | 37.34 |
| SAC, fine-tuned | 32.83 | 39.89 | 14.04 | 36.97 |

*Hold values are means over 650–800 s, the last 150 s at the 40.8 °C setpoint before the first step. The command needed to hold a given temperature depends on heat loss to the surroundings. Initial T1 is the first logged sample. Q2 was off and T2 was not controlled.*

## 8. Paired uncertainty of the simulated comparisons

Table A10 summarizes the paired comparisons that support the simulated results. In the matched benchmark every controller saw the same seven scenarios and the same five noise sequences, so the pairs share the scenario and the realization. The bootstrap intervals resample the realizations within each scenario and keep the seven scenarios fixed, which means that they reflect measurement-noise variation and not the choice of scenarios. The reserved banks contain 20 independent cases each, which were resampled as pairs.

**Table A10.** Paired comparisons of ISE in the simulated banks.

| Comparison | Mean change (%) | 95% bootstrap interval (%) | Median paired change (%) | Range of paired changes (%) | Lower ISE | Sign test p |
|---|---|---|---|---|---|---|
| Hybrid vs PI, original | -7.02 | -7.04 to -6.99 | -7.29 | -10.90 to -3.78 | 35/35 | 6e-11 |
| Hybrid vs PI, conservative | -18.46 | -18.48 to -18.44 | -17.95 | -24.61 to -13.85 | 35/35 | 6e-11 |
| Hybrid vs NMPC, three scenarios | -18.90 | -18.93 to -18.86 | -12.17 | -33.72 to -7.34 | 35/35 | 6e-11 |
| Residual on vs off, matched benchmark | -0.56 | -0.56 to -0.55 | -0.54 | -0.91 to -0.16 | 35/35 | 6e-11 |
| Residual on vs off, energy-balance reserve | -0.33 | -0.41 to -0.25 | -0.34 | -0.79 to +0.03 | 19/20 | 4e-05 |
| Residual on vs off, first-order reserve | -0.37 | -0.50 to -0.26 | -0.37 | -0.94 to +0.06 | 19/20 | 4e-05 |

*Changes are relative to the second controller. The mean change uses the ratio of mean ISE (equal scenario weights in the matched benchmark). The matched-benchmark interval resamples the five noise realizations within each of the seven fixed scenarios (so it reflects measurement-noise variation only), and the reserve intervals resample the 20 cases (10,000 bootstrap replicates). Two-sided exact sign test on the number of pairs with lower ISE.*

## 9. Acquisition attempts and computation on T04

Table A11 lists every acquisition attempt of the T04 campaign with its final status. Table A12 gives the computation time per sample, the loop time including serial communication with the TCLab and the largest interval between samples in the complete runs.

**Table A11.** Acquisition attempts in the T04 campaign.

| Controller | Attempts | Precheck rejections | Interrupted or aborted | Complete | Start of complete run (UTC) |
|---|---|---|---|---|---|
| Multimodel + residual | 6 | 5 | 0 | 1 | 2026-11-22 04:31 |
| Multimodel, zero residual | 2 | 1 | 0 | 1 | 2026-11-22 07:44 |
| PI, original | 1 | 0 | 0 | 1 | 2026-11-22 07:09 |
| PI, conservative | 1 | 0 | 0 | 1 | 2026-11-22 06:34 |
| NMPC, three scenarios | 4 | 3 | 0 | 1 | 2026-11-20 13:19 |
| NMPC, original | 4 | 2 | 1 | 1 | 2026-11-20 14:11 |
| SAC, original | 4 | 3 | 0 | 1 | 2026-11-22 05:25 |
| SAC, fine-tuned | 2 | 1 | 0 | 1 | 2026-11-22 06:00 |
| TD3 residual on PI | 6 | 5 | 1 | 0 | — |

*Precheck rejections occurred before heating, when the temperatures were not stable or the two sensors were not in equilibrium. No complete 1700 s run was discarded. The TD3-on-PI trial stopped when T2 reached 51.85 °C.*

**Table A12.** Computation and sampling times in the complete T04 runs.

| Controller | Compute mean (ms) | Compute p95 (ms) | Compute max (ms) | Loop mean (s) | Max sample gap (s) | Optimizer fallbacks |
|---|---|---|---|---|---|---|
| Multimodel + residual | 0.17 | 0.35 | 1.89 | 0.366 | 1.016 | 0 |
| Multimodel, zero residual | 0.28 | 0.74 | 3.57 | 0.369 | 1.015 | 0 |
| PI, original | 0.07 | 0.17 | 0.60 | 0.382 | 1.015 | 0 |
| PI, conservative | 0.08 | 0.22 | 0.75 | 0.383 | 1.015 | 0 |
| NMPC, three scenarios | 4.53 | 11.90 | 32.25 | 0.378 | 1.020 | 0 |
| NMPC, original | 1.62 | 4.47 | 14.91 | 0.383 | 1.020 | 0 |
| SAC, original | 1.08 | 2.68 | 5.87 | 0.391 | 1.016 | 0 |
| SAC, fine-tuned | 1.02 | 2.42 | 5.35 | 0.391 | 1.016 | 0 |

*Compute is the time to calculate the command at each sample. Loop includes the serial reading and writing of the TCLab. The nominal sampling interval was 1 s.*
