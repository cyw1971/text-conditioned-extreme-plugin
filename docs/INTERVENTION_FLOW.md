# 完整干预流程与统一训练范式说明

> 本文档为当前项目的活文档（Living Spec），记录**统一训练范式**、**完整 STFT 时频干预流程**、**推理期抗削峰与门控开关**以及**后续变更记录**。后续任何架构、损失或采样策略调整均直接同步至本文档。

---

## 1. 统一训练范式（Single-Stage Unified Paradigm）

**结论：统一采用「单阶段端到端联合训练 + 无类别重加权 + `thresh_0.35` 推理去稀释」作为唯一默认范式**，不再对不同数据集分别使用一阶段或二阶段训练。

### 为什么统一选单阶段（而不是二阶段）？

在两个数据集上的控制变量实验表明：

| 数据集 | 范式 | `CTTP ↑` | `J-FTSD ↓` | `FID ↓` | `ACCR-All ↑` | `Ext-Hit ↑` | `Sub-Comp ↑` | `FTR ↓` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Precip-Pure`**（纯非形态学真实文本） | **`V0`（宿主）** | 30.52 | 0.443 | 0.194 | 0.6238 | 0.1812 | 0.3220 | 0.2622 |
| `Precip-Pure` | **单阶段 `LSIH` + `thresh_0.35`** | **32.49 (+1.97)** | **0.416 (-0.027)** | **0.188 (-0.006)** | **0.6280 (+0.42 pp)** | **0.2246 (+4.34 pp)** | 0.3019 (-2.01 pp) | **0.2545 (-0.77 pp)** |
| `Precip-Pure` | 二阶段（无重加权 + `PosRefine`） | 26.27 (-4.25) | 0.473 (+0.030) | 0.227 (+0.033) | 0.6292 (+0.54 pp) | 0.1812 (0.00) | 0.3111 (-1.09 pp) | 0.2532 (-0.90 pp) |
| **`Synth-EX`**（模板/形态学文本） | **`V0`（宿主）** | 38.68 | 0.627 | — | 0.4574 | 0.2766 | 0.6979 | 0.6322 |
| `Synth-EX` | **单阶段 `LSIH` + `thresh_0.35`** | 42.26 (+3.58) | 0.595 (-0.032) | — | 0.4895 (+3.21 pp) | 0.6766 (+40.00 pp) | 0.7393 (+4.14 pp) | **0.6188 (-1.34 pp)** |
| `Synth-EX` | 二阶段（重加权 + 无 Pos/bnd） | 42.69 (+4.01) | 0.593 (-0.034) | — | 0.4940 (+3.66 pp) | 0.6894 (+41.28 pp) | 0.7283 (+3.04 pp) | 0.6188 (-1.34 pp) |

- **真实噪声文本（`Precip-Pure`）**：二阶段单独预训练 `LSIH` 会让文本头在伪相关词上过拟合，Stage 2 低学习率（`0.2×`）无法纠回，导致 `CTTP` 和 `FID` 明显恶化；**单阶段联合训练是唯一在 9/10 项指标上全面优于 `V0` 的方案**。
- **结构化文本（`Synth-EX`）**：单阶段与二阶段的差距极小（`ACCR-All` 差 `0.45 pp`，`Ext-Hit` 差 `1.28 pp`，`Sub-Comp` 单阶段反而高 `+1.10 pp`）。
- 因此，统一为单阶段不仅流程干净、可复现，而且**跨合成与真实文本都最稳健**。

### 统一默认超参与开关

| 模块 | 默认配置 | 说明 |
| :--- | :--- | :--- |
| 宿主模型 | 完全冻结（`requires_grad=False`） | 兼容 Diffusion 与 Flow Matching |
| 文本意图头 | `LSIH-Seg3`（`mode="segment", n_segments=3`） | 零正则，波形标签监督 |
| 训练方式 | **单阶段端到端联合训练（20 epoch, `lr=2.5e-4`）** | 类别权重 `[1, 1, 1]`、无 Focal、无 `pos_weight` |
| 核库 | `k-Shape -> STFT` 复数单位核（`15 × 9`） | `Synth-EX`: 16 核；单尾真实数据: 8 核 |
| `PosRefine` | 默认 `False`（作为消融开关） | 可降低 `Loc-MAE` / `FID` / `J-FTSD`，但会降低 `Extreme-Hit` |
| `l_sub_bnd` | 默认关闭（`0.0`） | 共享 `gain_head` 会连带压低 `ext` 增益 |
| 推理增益模式 | **`thresh_0.35`** | 消除 `p_none` 软平均对 `g_ext` 的稀释 |
| 采样期抗削峰 | Diffusion 默认 `smooth_out`；Flow Matching 默认 `t_lock=2`（或无超参 `smooth_out`） | 仅作为采样期稳定开关 |

---

## 2. 插件前向结构（单步 $\hat{x}_0 \rightarrow \tilde{x}_0$）

```text
输入: x0_hat (B, 128), t (B,), q_feats (B, L, 1024), q_mask (B, L)
  │
  ├─ 1. STFT 时频变换
  │      S = STFT(x0_hat)                     # (B, 17, 33) 复数谱
  │      S_ev = S[:, 2:, :]                   # (B, 15, 33) 中高频事件子带 (f=2..16)
  │      lf   = [S[:,0].re, S[:,1].re/im]     # 低频趋势上下文
  │
  ├─ 2. 文本编码与零正则意图预测 (LSIH)
  │      txt_h = txt_adapter(q_feats)         # (B, L, 64)
  │      intent = LSIH(txt_h, ~q_mask)        # 输出:
  │        - g_txt_prob   (B,)     全局是否有局部事件
  │        - active_prob  (B, S)   各段活跃概率
  │        - regime_probs (B, S, 3)[p_none, p_sub, p_ext]
  │        - pol_prob     (B, S)   极性概率 P(pol=+1)
  │        - frame_mask   (B, 33)  段概率合成的帧掩码
  │
  ├─ 3. 2D 时频主干
  │      inp = [S_ev.re/std, S_ev.im/std, lf, frame_mask, (f, t) coords]  # 8 通道
  │      feat = Block3(Attn2(Block2(Attn1(Block1(in_conv(inp), t_vec), txt_h))))
  │
  ├─ 4. 三个物理约束输出头
  │      (a) 门控擦除 rho = sigmoid(erasure_head(feat))      # (B, 15, 33)
  │      (b) 复数原型核印章 (proto_r, proto_i):
  │          - 段内帧寻址: addr_scores (+ 可选 PosRefine 16 参数先验)
  │            -> 训练: softmax(logits / 0.20) | 推理: one_hot(argmax)
  │          - 核混合权重 w_k（受极性软先验 pol_prob 约束）
  │          - 亚帧相位平移: dt_s = 2 * tanh(phase_head) -> exp(-j 2pi f dt_s / N_FFT)
  │          - 物理双阈值增益 gamma_s:
  │              g_sub = THETA_VIS + (THETA_EXT - 0.10 - THETA_VIS) * sigmoid(z)
  │              g_ext = THETA_EXT + 0.15 + softplus(z)
  │              训练: p_sub * g_sub + p_ext * g_ext
  │              推理 (thresh_0.35): p_ext>=0.35 -> g_ext; elif p_sub>=0.35 -> g_sub; else soft
  │          - conv_transpose1d 将旋转/缩放后的核印在目标帧上
  │      (c) 零初始化有界复数残差 (res_r, res_i)
  │
  ├─ 5. 仿射频域合成
  │      gate_map = g_txt_prob * frame_mask
  │      Y_ev = (1 - gate_map * rho) * S_ev + gate_map * (proto + res)
  │      Y    = cat([S[:, :2], Y_ev], dim=1)  # 低频 f=0,1 严格保留
  │
  └─ 6. ISTFT 回到时域
         x0_tilde = ISTFT(Y)                  # (B, 128)
```

---

## 3. 干预步数窗口（总步数 = `50`）

| 宿主范式 | 采样方向 | 允许干预窗口 | 前 30 步 | 动态门控与兜底 |
| :--- | :--- | :--- | :--- | :--- |
| **Diffusion (`VerbalTS`)** | `step = 49 -> 0` | `step <= 20`（最后 **21 步**：`20..0`） | `49..21` 不干预 | `SpectralScheduler` 判定 `g_time > 0`；`t_min_always=4`（最后 `4..0` 步必触发） |
| **Flow Matching (`T2S`)** | `j = 0 -> 49` (`t_rf = j/50`, `t_step_int = round((1-t_rf)*50)`) | `t_step_int <= 20`（即 `t_rf >= 0.60`，最后 **20 步**） | `j = 0..29` 不干预 | 同左，`t_step_int <= 4`（`t_rf >= 0.92`）必触发 |

---

## 4. 单步反向采样完整流程（以 `smooth_out`, `step = 10` 为例）

```text
输入: x_10（当前带噪序列）, x0_prev（上一步已修正的干净估计）, text
  │
  ├─ 1. 宿主去噪预测
  │      pred_noise = Host(x_10, t=10, text)
  │      x0_hat     = predict_x0(x_10, pred_noise, t=10)
  │
  ├─ 2. 独立背景分支（保证非事件区零扰动）
  │      pred_noise_bg = Host(x_bg_10, t=10, text)
  │      x0_bg         = predict_x0(x_bg_10, pred_noise_bg, t=10)
  │      x_bg_9        = DDIM_step(x_bg_10, pred_noise_bg, t=10)
  │
  ├─ 3. 插件前向（输入端始终看新鲜的 x0_hat，避免反复叠加过冲）
  │      x0_plugin = Plugin(x0_hat, t=10, text)
  │
  ├─ 4. 输出端平滑接管（smooth_out，无额外超参）
  │      lam_10 = 1 - alpha_bar_10          # Flow Matching 用 1 - t_rf
  │      x0_ev  = lam_10 * x0_plugin + (1 - lam_10) * x0_prev
  │               (第一次触发 x0_prev is None 时直接 x0_ev = x0_plugin)
  │
  ├─ 5. 掩码拼回并更新缓存
  │      x0_tilde = m_time * x0_ev + (1 - m_time) * x0_bg
  │      x0_prev  = x0_tilde
  │
  └─ 6. 反算等效噪声并推进到下一步
         eff_noise = (x_10 - sqrt(alpha_bar_10) * x0_tilde) / sqrt(1 - alpha_bar_10)
         x_9       = DDIM_step(x_10, eff_noise, t=10)
         (若 step == 0，直接输出 x_0 = x0_tilde)
```

> **为什么先跟 `x0_prev` 融合再跟 `x0_bg` 掩码融合？**
> 冻结宿主在训练时未见过高幅值尖峰，若直接用每步的 `x0_plugin` 往回推，下一步宿主会把峰压平（Pushback）。通过 $\lambda_t$ 在**输出端**从“信当前步”平滑过渡到“锁住 `x0_prev`”，既防削峰，又避免输入端混合带来的复合过冲；而背景分支 `x0_bg` 始终隔离在 `1 - m_time` 区域内不受影响。

---

## 5. 统一训练损失

单阶段端到端总损失（权重无须按数据集切换）：

$$\mathcal{L} = \mathcal{L}_{\text{wav}} + 0.5\,\mathcal{L}_{\text{diff}} + 0.5\,\mathcal{L}_{\text{ext\_pk}} + 0.5\,\mathcal{L}_{\text{spec}} + 0.5\,\mathcal{L}_{\text{bg}} + 0.5\,\mathcal{L}_{\text{intent}}$$

其中：
- $\mathcal{L}_{\text{wav}}$：事件掩码内时域 L1；
- $\mathcal{L}_{\text{diff}}$：事件掩码内一阶差分 L1（保斜率/锐度）；
- $\mathcal{L}_{\text{ext\_pk}}$：含极值样本的事件峰值高度 L1；
- $\mathcal{L}_{\text{spec}}$：事件帧内中高频复数谱（实部/虚部/幅值）L1；
- $\mathcal{L}_{\text{bg}}$：非事件区 `1 - m_time` 的 MSE（保持背景不变）；
- $\mathcal{L}_{\text{intent}} = \mathcal{L}_g + \mathcal{L}_a + \mathcal{L}_r + 0.5\,\mathcal{L}_p$：波形标签监督的 `LSIH` 意图损失（无类别重加权）。

---

## 6. 变更记录（Sync Log）

| 日期 | 变更内容 | 依据 / 对应结果 |
| :--- | :--- | :--- |
| 2026-12-14 | 确立**单阶段无重加权 + `thresh_0.35`** 为唯一统一默认范式；关闭默认 `PosRefine` 与 `l_sub_bnd` | `outputs/lsih_gain_sharpening/all_results.json`、`outputs/lsih_v2_ablation/all_results.json`、`outputs/lsih_v2_nopos/all_results.json`、`outputs/precip_lsih_unweighted_pos/results.json` |
| 2026-12-15 | `Synth-EX` 移除准直流 `flat_plateau`（`f >= 2` 仅 `3.3%` 能量），替换为 `slow_fall_drop`（缓升骤降，`skewed_surge` 相位共轭镜像，`f >= 2` 能量 `18.8%`）；重建数据集、Qwen3 缓存、核库（`mean retention = 0.8215`）、评估器及双宿主；`VerbalTS` DDIM 切回官方默认 `is_determin=False` 消除 `1.2%–2%` 采样发散（`0/4000` 爆炸）；加入 `KernelFix`（混合后单位峰归一化 + `l_topo`）与 `diff_lock_4_1 / 4_0s` | `outputs/lsih_kernel_fix/results_with_v0.json`、`outputs/spectral_kernels/kernel_summary.json`、`checkpoints/evaluators/val_sanity.json`（`VerbalTS`: `CTTP +6.18`, `J-FTSD -0.053`, `ACCR-All +4.21pp`, `Ext-Hit +62.98pp`, `Dbl-Recall +39.63pp`） |
