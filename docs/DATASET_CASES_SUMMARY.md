# 四大基准数据集极值与局部形态标注样本汇总

本文档按统一标准汇总了 **`Synth-EX`** 与三个真实世界基准（**`Traffic-18k`**、**`Precipitation-16k`**、**`HH-POWER-16k`**）的测试集代表性标注样本、波形可视化、阈值定义与文本描述（Caption）。

## 统一定义与图例说明

* **合成数据集 (`Synth-EX`)**：采用去真值背景 $b_{gt}$ 后的局部突起度 $a_e = \max_{t \in [t_s, t_e]} \sigma(x_t - b_t)$ 划分等级（可见阈值 $\theta_{\mathrm{vis}}=0.45$，极值阈值 $\theta_{\mathrm{ext}}=1.80$）。图中蓝色实线为序列 $x_{gt}$，灰色虚线为背景 $b_{gt}$，红色点线为 $b_{gt} \pm 1.80$；**红色阴影**为 `extreme` 事件窗，**黄色阴影**为 `sub_threshold` 事件窗。
* **真实数据集 (`Traffic-18k` / `Precipitation-16k` / `HH-POWER-16k`)**：还原至原始物理单位（`occ.` / `mm/hr` / `kW`），以对应物理阈值 $\theta_{\mathrm{ext}}$（`0.097` / `2.0 mm/hr` / `2.4905 kW`）判定极值越界；`prom_z` 为标准化尺度下的事件突起度。

---

## 1. `Synth-EX`（合成基准，`test_extreme`，$\theta_{\mathrm{ext}} = 1.80$）

![Synth-EX Representative Extreme Samples](assets/cases/synthex_extreme_cases.png)

| 样本编号 | 包含事件（区间 / 拓扑 / 极性 / 等级 / 突起度） | 对应文本描述（Caption） |
| :--- | :--- | :--- |
| **`#11`** | `[28,38] sharp_impulse(+) ext (prom=2.86)`<br>`[90,98] slow_fall_drop(+) ext (prom=2.92)` | *"The underlying trend is exponential and moves down, superimposed on 1 seasonal cycle. There is a severe sharp spike at the beginning. A extreme ramps up then plunges occurs in the final stage."* |
| **`#33`** | `[51,57] sharp_impulse(-) ext (prom=2.41)` | *"The overall series follows a quadratic upward trend, superimposed on a single periodic cycle. There is an extreme sharp dip during the central part."* |
| **`#5`** | `[15,33] double_peaks(+) sub (prom=0.75)`<br>`[55,67] skewed_surge(+) ext (prom=2.29)`<br>`[89,99] slow_fall_drop(-) ext (prom=2.91)` | *"The overall series follows a linear upward trend, superimposed on 3 seasonal cycles. The segment at the beginning contains a visible yet sub-threshold pair of closely spaced peaks. The segment midway through contains an abruptly large steep jump with a gradual tail. There is an extreme gradual dip with abrupt recovery in the final stage."* |
| **`#0`** | `[16,34] double_peaks(+) ext (prom=2.85)`<br>`[68,76] skewed_surge(+) sub (prom=0.71)` | *"The underlying trend is logistic and moves up, accompanied by periodic oscillation of 3 cycles. There is an abruptly large pair of closely spaced peaks during the initial phase. The segment around the mid-section contains a visible yet sub-threshold rapid-rise slow-decay surge."* |
| **`#8`** | `[3,21] double_peaks(+) ext (prom=3.44)`<br>`[89,100] slow_fall_drop(-) ext (prom=2.41)` | *"Globally, the curve exhibits a logistic downward trajectory, accompanied by 1 seasonal cycle. A severe two-peak burst occurs in the early stage. The segment towards the end contains an extreme slow-fall fast-rebound trough."* |
| **`#6`** | `[10,25] double_peaks(+) ext (prom=3.64)`<br>`[57,67] skewed_surge(+) sub (prom=1.42)` | *"Globally, the curve exhibits an exponential downward trajectory, accompanied by no seasonal cycle. A abruptly large double peaks occurs near the start. The segment in the middle contains a mild rapid-rise slow-decay surge."* |

---

## 2. `Traffic-18k`（加州 Caltrans PeMS 交通占有率，`test`，$\theta_{\mathrm{ext}} = 0.097\;\mathrm{occ.}$）

![Traffic-18k Annotated Cases](assets/cases/traffic18k_cases.png)

| 样本编号 | 类型与峰值 | 标注事件（区间 / 拓扑 / `prom_z`） | 对应文本描述（Caption） |
| :--- | :--- | :--- | :--- |
| **`#0`** | Extreme<br>`max = 0.251 occ.` | `[20,26] sharp_impulse(+) prom_z=4.17`<br>`[34,51] double_peaks(+) prom_z=1.19`<br>`[68,74] sharp_impulse(+) prom_z=2.72` | *"Hourly traffic density evolves along a calm background. It exhibits a severe narrow congestion surge at the beginning. It exhibits a moderate double-peak congestion wave in the early stage. It exhibits an abruptly large sharp traffic spike in the middle."* |
| **`#3`** | Extreme<br>`max = 0.150 occ.` | `[17,35] double_peaks(+) prom_z=0.96`<br>`[65,83] slow_fall_drop(+) prom_z=0.99`<br>`[99,106] skewed_surge(+) prom_z=1.78` | *"The road sensor records a steady underlying flow. It exhibits a visible yet sub-threshold twin-peak traffic surge during the initial phase. It exhibits a normal-range broad congestion plateau in the middle. It exhibits a mild skewed traffic surge towards the end."* |
| **`#4`** | Extreme<br>`max = 0.159 occ.` | `[7,18] sharp_impulse(+) prom_z=1.88`<br>`[32,42] skewed_surge(+) prom_z=2.06`<br>`[103,114] sharp_impulse(+) prom_z=1.59` | *"Vehicular occupancy exhibits a gradual diurnal baseline. It exhibits a normal-range narrow congestion surge in the early stage. It exhibits a visible yet sub-threshold steep-onset peak during the initial phase. It exhibits a visible yet sub-threshold sharp traffic spike near the tail."* |
| **`#32`** | Sub-threshold<br>`max = 0.096 occ.` | `[98,105] sharp_impulse(+) prom_z=1.90` | *"Vehicular occupancy exhibits a gradual diurnal baseline. It exhibits a visible yet sub-threshold narrow congestion surge in the final stage."* |

---

## 3. `Precipitation-16k`（小时降水量，`test`，$\theta_{\mathrm{ext}} = 2.0\;\mathrm{mm/hr}$）

![Precipitation-16k Annotated Cases](assets/cases/precip16k_cases.png)

| 样本编号 | 类型与峰值 | 标注事件（区间 / 拓扑 / `prom_z`） | 对应文本描述（Caption） |
| :--- | :--- | :--- | :--- |
| **`#5`** | Extreme<br>`max = 37.600 mm/hr` | `[30,36] sharp_impulse(+) prom_z=20.77`<br>`[54,60] sharp_impulse(+) prom_z=3.80`<br>`[91,97] sharp_impulse(+) prom_z=5.56` | *"Precipitation was sporadic, with significant rainfall occurring on a few days, including a notable peak of 37.6 mm, indicating a generally dry period with occasional heavy showers. It has an extreme rainfall spike at the beginning. It has a moderate rainfall spike in the middle. It has an extreme rainfall spike at the end."* |
| **`#1`** | Extreme<br>`max = 2.450 mm/hr` | `[96,104] double_peaks(+) prom_z=1.35` | *"Precipitation was sporadic, with several days recording no rain, but notable rainfall events occurred on specific days, including a peak of 2.45 mm. It has a moderate rainfall spike at the end."* |
| **`#4`** | Extreme<br>`max = 5.800 mm/hr` | `[0,6] skewed_surge(+) prom_z=1.66` | *"Total precipitation was significant at the beginning of the week, with a peak of 5.8 mm, followed by several days of little to no precipitation. It has a moderate rainfall spike at the beginning."* |
| **`#2`** | Normal / Sub<br>`max = 0.500 mm/hr` | `No annotated event` | *"Consistent light precipitation was recorded throughout the week, with most hours showing around 0.4 mm, indicating a stable wet condition. Overall, no local spikes appear."* |

---

## 4. `HH-POWER-16k`（UCI 家庭用电有功功率，`test`，$\theta_{\mathrm{ext}} = 2.4905\;\mathrm{kW}$）

![HH-POWER-16k Annotated Cases](assets/cases/hhpower16k_cases.png)

| 样本编号 | 类型与峰值 | 标注事件（区间 / 拓扑 / `prom_z`） | 对应文本描述（Caption） |
| :--- | :--- | :--- | :--- |
| **`#0`** | Extreme<br>`max = 3.937 kW` | `[67,68] sharp_impulse(+) prom_z=0.75`<br>`[79,80] sharp_impulse(+) prom_z=1.63`<br>`[87,89] sharp_impulse(+) prom_z=1.88` | *"Household electricity power consumption with steady baseline demand, featuring a high sharp spike in the middle period and a high sharp spike in the middle period and a severe sharp spike in the late period."* |
| **`#262`** | Extreme<br>`max = 3.420 kW` | `[31,62] double_peaks(+) prom_z=0.21`<br>`[69,70] sharp_impulse(+) prom_z=1.01`<br>`[73,74] sharp_impulse(+) prom_z=1.39` | *"Household electricity power consumption with falling baseline demand, featuring a high sustained surge in the middle period and a high sharp spike in the middle period and a high sharp spike in the middle period."* |
| **`#6`** | Extreme<br>`max = 3.456 kW` | `[37,48] skewed_surge(+) prom_z=1.06` | *"Household electricity power consumption with falling baseline demand, featuring a high sustained surge in the early period."* |
| **`#2`** | Normal / Sub<br>`max = 1.541 kW` | `No annotated event` | *"Household electricity power consumption with steady baseline demand and normal usage below extreme threshold."* |
