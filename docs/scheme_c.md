# 方案 C：STFT 逐格仿射 + 实/虚双支路扩散

> **2026-10-24 起拆为 C1 / C2。** 定义与全部后续修改记录见 [C1_C2_change_log.md](C1_C2_change_log.md)。  
> **C1**（当前实现）：时域扩散，频域仿射后再回时域。  
> **C2**（规划）：加噪、仿射、去噪均在频域谱状态上完成。

## 定位

用 **短时傅里叶** 把带噪序列变成频率–帧格子；文本为 **每个 \((f,\tau)\)** 产生实数缩放与复平移；实部、虚部两条支路自注意力后经交互 FFN（PaCoDi 思路），再 `istft` 得到时域噪声 \(\hat\varepsilon\)。

相对 VerbalTS：条件作用在谱格子上，而不是少数 AdaLN 查询。相对 A/B：用 STFT 时间–频率瓦片，逆变换在 COLA 设置下可近乎精确。

逐步模块说明见 [../scheme_c_workflow.md](../scheme_c_workflow.md)。

## 代码

| 角色 | 路径 |
|---|---|
| 模型 | `src/ours/stft_space.py`（`STFTSpaceDenoiser`、`CellAffine`、`ParallelBlock`） |
| synth-0 训练 | `scripts/run_synth0_c.py` |
| synth-u（VerbalTS 论文训练旋钮） | `scripts/run_synthu_c.py` |
| 可视化 | `scripts/vis_synth0_c.py` |
| 输出 | `outputs/synth0_c`、`outputs/synthu_c` |

## 配置快照（synth-0 默认脚本）

| 项 | 值 |
|---|---|
| \(L\) | 128 |
| `n_fft` / hop | 32 / **4**（帧数 \(T=33\)，\(F=17\)，格子 561） |
| 窗 | Hann，`center`，`normalized`，`onesided` |
| \(d\) / 层 / 头 | 64 / 4 / 4 |
| 扩散 | 50 步；synth-0 脚本为线性 β；synth-u 脚本为 VerbalTS **quad** \(10^{-4}\to 0.5\) |
| 文本 | 冻结 Qwen token → 64 维 |
| 损失 | MSE\((\hat\varepsilon,\varepsilon)\) |
| 评测采样 | synth-u 脚本当前为 **每条描述 1 次** |

`istft(stft(x))` 相对误差约 \(10^{-7}\)（未改系数时）。

## 前向要点

1. Qwen 编码字幕 → `CellAffine`：阶段查询 + 频率/帧格子查询 → \(\alpha, \beta_r, \beta_i\)（直流与奈奎斯特虚部强制 0）。
2. \(Y=\alpha\cdot\mathrm{STFT}(x_t)+(\beta_r+j\beta_i)\)。
3. 实/虚网格分别嵌入（频率、帧、扩散步），展平为 561 令牌。
4. `ParallelBlock`×N：各支路自注意力；虚部掩掉直流/奈奎斯特键；拼接后交互 FFN 再拆回。
5. 头预测 \(\hat E_r,\hat E_i\) → `istft` → \(\hat\varepsilon\)。

## 采样

标准噪声预测 DDIM 式退回（见 `run_synth0_c.py` / `run_synthu_c.py`）。

## synth-u 对齐 VerbalTS 训练旋钮时

`run_synthu_c.py`：700 epoch、有效 batch 256（微批累积）、lr \(10^{-3}\)、cosine、weight decay \(10^{-4}\)、早停 patience 50、quad 日程、层/头可与论文对齐为 3/8；架构仍是方案 C。

## 和 A / B 的差别

- **相对 A**：无四小波支路交叉注意力；格子是 STFT 而非 CWT；预测噪声；逆变换精确。
- **相对 B**：精确 STFT/iSTFT；实/虚双支路 + 交互 FFN；hop 控制时间分辨率（更密则令牌更多、更贵）。

## 适用直觉

整段周期与局部事件都要谱上可调；要和 VerbalTS 比分布指标时，用 synth-u + 论文训练配置跑 C。细粒度事件仍可用 synth-0 的 sign/height/order 协议对照。
