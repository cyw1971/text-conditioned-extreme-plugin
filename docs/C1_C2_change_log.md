# 方案 C1 / C2 变更记录

> 自 2026-10-24 起，模型相关修改一律记入本文件。  
> 每一条至少填：**修改位置**、**目的**、**效果**（无则写 `—`）、**修改时间**。

---

## 方案定义

| 代号 | 扩散在哪 | 仿射在哪 | 一句话 |
|---|---|---|---|
| **C1** | **时域**加噪 / 时域预测 \(\varepsilon\) | STFT 格子上仿射，再 ISTFT 回时域出噪声 | `C1TimeDomainDenoiser`（别名 `STFTSpaceDenoiser`）；频域只当可寻址控制面 |
| **C2** | **频域（STFT 系数）**加噪 / 去噪全过程 | 同一谱状态上仿射 | `C2SpectralDenoiser`；实/虚并行估计谱噪声，ISTFT 仅读出序列 |

共用：Hann STFT，\(L=128\)，\(n_{\mathrm{fft}}=32\)，hop=4 → \(F=17\times T=33=561\) 格；冻结文本编码 + 逐格 \(\alpha,\beta_r,\beta_i\)；格子 query 带连续时间 \(t_\tau\approx\tau\cdot\mathrm{hop}\)（无 beg/mid/end 三等分）。

代码锚点：

| 角色 | 路径 |
|---|---|
| 模型 | `src/ours/stft_space.py` |
| C1 训练 | `scripts/run_synthu_c.py`、`scripts/run_synth0_c.py` |
| C2 训练 | `scripts/run_synthu_c2.py` → `outputs/synthu_c2/` |
| 指标 | `scripts/eval_synthu_compare.py`（`SYNTH_OUT` 指向输出目录） |
| 旧方案 C 说明 | `docs/schemes/scheme_c.md`、`docs/scheme_c_workflow.md` |

---

## 正式改代码前的设计备忘（2026-10-24）

### A. 交互 / 查询（先不转结构化标签）

目标句例：「20–40 时间点有一个峰」——仍用自由文本，但查询应对 **时频地址**，不要生硬 early/mid/late 三等分。

可行方向（未改代码，仅备忘）：

1. **连续时间位置编码进格子 query**  
   每个帧 \(\tau\) 对应窗中心时间 \(t_\tau\approx \tau\cdot\mathrm{hop}\)（center 时再校正）。query 带 \(t_\tau\)（正弦或可学习），让交叉注意自己对齐 “20”“40”“peak”，而不是先切成 3 段。
2. **软时间核，而非 3 个 stage_query**  
   从文本侧抽出或注意力得到一个时间兴趣分布 \(w(\tau)\)（或对 token 的注意力再投影到帧），格子只用 \(w(\tau)\) 加权，避免固定 beg/mid/end。
3. **二次注意保留整句 token**  
   格子 Q = \(e_f+e_\tau(+t_\tau)\)，直接 K/V=字幕；去掉「先 3 焦点平均再分发」若实验证明其无帮助。
4. **结构化映射**（后置，本阶段不做）  
   LLM → 区间/形态标签 → 掩膜；与上面自由文本查询可并存。

原则：用户仍说自然语言；模型内部用 **\((f,\tau)\) 地址** 接住「哪里有峰」，不把数据集的 beg/mid/end 词表写进网络先验。

### B. 仿射是否每扩散步、是否每层？PaCoDi 骨干？

| 问题 | 结论 |
|---|---|
| 每扩散步都要仿射吗？ | **要。** 每一步都有新的 \(x_t\)（C1）或 \(Y_t\)（C2）和步 \(t\)；条件应随 \(t\) 再算（或至少调制随 \(t\)）。VerbalTS 的 AdaLN 也是每步注入。 |
| 每一层网络都要仿射吗？ | **不必须。** C1 现状：进主干前仿射一次即可。每层再仿射 ≈ 格子版 AdaLN，算力↑，适合后期消融。C2 同理：谱状态上每步一次仿射是基线；层内再调是增强项。 |
| PaCoDi 用 Transformer 吗？ | **是。** 官方实现骨干为 **并行实/虚 DiT（Transformer）**（`DiTSolverV1`），交互在 FFN/concat 路径；用 Hermitian 对称减半 attention 长度。方案 C 的 `ParallelBlock` 是同思路的轻量自注意力+交互 FFN，不是完整 DiT 配置拷贝。 |

---

## 变更日志

格式：

```
### [C1|C2|共享] YYYY-MM-DD HH:MM
- 修改位置:
- 目的:
- 效果:
```

### [C1] 2026-10-24（此前已合入，补记）

- 修改位置: `src/ours/stft_space.py` → `CellAffine`（时间带 `stage_query`、`diff_emb`、`gate_head`；`scale_gain`/`shift_gain`=0.25）；`scripts/run_synthu_c.py` → `load_state_dict(..., strict=False)`
- 目的: 减轻仿射 \(\tanh\) 饱和与全图同一 \(\alpha\)；给 early/mid/late 帧不同文本偏置；门控稀疏 \(\beta\)
- 效果: —（旧 `best.pt` 缺新键，需重训后才能公平评测；对齐可视化脚本曾中断）

### [共享] 2026-10-24 19:58

- 修改位置: 本文件 `docs/schemes/C1_C2_change_log.md`（新建）；将原「方案 C」拆为 C1/C2 定义
- 目的: 之后所有模型改动集中记账；区分时域扩散+频域仿射（C1）与频域全程扩散（C2）
- 效果: —

### [共享] 2026-10-24 20:25

- 修改位置:
  - `src/ours/stft_space.py`：拆 `C1TimeDomainDenoiser` / `C2SpectralDenoiser`；`CellAffine` 去掉 `stage_query`（beg/mid/end），改为帧中心连续时间 `sinusoidal(τ·hop)` + `time_proj`；共用 `predict_spec_noise`
  - `scripts/run_synthu_c2.py`（新建）：谱域 `q_sample`（`STFT(ε_time)`）、谱噪声 MSE、ISTFT 读出；VerbalTS 对齐 knobs → `outputs/synthu_c2/`
  - `scripts/run_synthu_c.py`：仍走 C1（`STFTSpaceDenoiser` 别名）
- 目的: 落实 C1/C2 双线；用连续时间 query 对齐「20–40 有峰」类自由文本，不再依赖三等分 stage
- 效果: —（待 C2 synth-u 训完后报 FID / J-FTSD / ACCR）

---

## 后续条目（模板）

### [C?] YYYY-MM-DD HH:MM

- 修改位置:
- 目的:
- 效果: —
