# 方案 C：逐层工作流

> **维护约定**：改 `src/ours/stft_space.py` 或 `scripts/run_synth0_c.py` 时，同步更新本文；文末「变更记录」追加一条。
>
> **代码入口**：`WaveletSpace` 无；实现为 `STFTSpaceDenoiser`（`src/ours/stft_space.py`），训练脚本 `scripts/run_synth0_c.py`。

---

## 1. 当前配置快照

| 项 | 值 | 说明 |
|---|---|---|
| 序列长度 \(L\) | 128 | synth-0 |
| `n_fft` / 窗长 | 32 | 每个短时窗的 FFT 点数 |
| `hop` | **4** | 相邻窗间隔；帧数 \(T=1+L/\mathrm{hop}=33\) |
| 频率档 \(F\) | \(32/2+1=17\) | 单边谱，含直流与奈奎斯特 |
| 格子数 | \(F\times T=17\times 33=561\) | 每条支路的令牌数 |
| `d_model` | 64 | 令牌宽度 |
| `n_layers` | 4 | `ParallelBlock` 层数 |
| `n_heads` | 4 | 自注意力头数 |
| 扩散步 | 50 | \(\beta\in[10^{-4},0.02]\) 线性 |
| 文本 | 冻结 Qwen3-Embedding-0.6B | 逐 token 隐状态，投到 64 维 |
| 损失 | 时间域噪声 MSE | 预测 \(\varepsilon\)，不是 \(x_0\) |
| 输出目录 | `outputs/synth0_c` | |

窗：Hann，`center=True`，`normalized=True`，`onesided=True`。未改系数时 `istft(stft(x))≈x`（相对误差 \(\sim10^{-7}\)）。

---

## 2. 训练一步总览

```
x0, caption, t
    │
    ├─ ε ~ N(0,I)
    └─ x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε
            │
            ▼
    ┌───────────────────────────────────────┐
    │ ① 文本编码 (Qwen)                      │
    │ ② 逐格仿射参数 (CellAffine)            │
    │ ③ STFT(x_t) → 仿射 → 复数谱 Y          │
    │ ④ 实/虚嵌入 → 561×64 令牌              │
    │ ⑤ ParallelBlock × 4                   │
    │ ⑥ 线性头 → Ê → ISTFT → ε̂              │
    │ ⑦ loss = MSE(ε̂, ε)                    │
    └───────────────────────────────────────┘
```

采样：从 \(x\sim\mathcal N(0,I)\) 出发，每步重复 ①–⑥ 得 \(\hat\varepsilon\)，再按 DDIM 式噪声预测退回上一 \(\bar\alpha\)；50 步后留下生成序列。

---

## 3. 逐层 / 逐模块工作流

### 层 ① 文本编码 `QwenTokenEncoder`

| | |
|---|---|
| 输入 | 字幕字符串列表 |
| 过程 | 冻结 Qwen 前向 → `last_hidden_state`；`Linear(1024→512)→LN→LeakyReLU→Linear(512→64)` |
| 输出 | `tokens (B, L_text, 64)`，`pad (B, L_text)`（True=pad） |
| 训练 | `caption.model` 始终 `eval`，无梯度 |

---

### 层 ② 逐格仿射 `CellAffine`

为每个 \((f,\tau)\) 产生实数缩放 \(\alpha\) 与复数平移 \((\beta_r,\beta_i)\)。

1. **阶段查询**（3 个）对字幕做 2 层 `TransformerDecoder`；按 \(t\) 落入前/中/后段取一个 `stage (B, 64)`。
2. **格子查询**：`freq_emb[f] + frame_emb[τ] + stage` → 展平为 `(B, 561, 64)`。
3. **格子交叉注意力**：再 2 层 decoder，memory=字幕 tokens。
4. **头** `Linear(64→3)`，**零初始化** → 训练起点 \(\alpha=1,\beta=0\)。
   - \(\alpha = 1 + \tanh(\cdot)\)
   - \(\beta_r,\beta_i = 0.5\cdot\tanh(\cdot)\)
   - 强制：频率 \(f=0\) 与 \(f=F-1\)（奈奎斯特）的 \(\beta_i=0\)。

| 输出张量 | 形状 |
|---|---|
| `scale` | `(B, 17, 33)` |
| `shift_r` / `shift_i` | `(B, 17, 33)` |

---

### 层 ③ STFT + 仿射

1. \(S = \mathrm{STFT}(x_t)\) → 复数 `(B, 17, 33)`。
2. \(Y_{f\tau} = \alpha_{f\tau}\,S_{f\tau} + (\beta^r_{f\tau} + j\beta^i_{f\tau})\)。
3. 再次将 \(Y\) 的直流/奈奎斯特虚部置 0。

仿射只改送入网络的谱，不加噪公式仍在时间域（因 STFT 线性，等价于频谱上的同系数加噪）。

---

### 层 ④ 双支路嵌入

对实部网格、虚部网格分别：

1. `Linear(1 → 64)`
2. \(+\) 频率嵌入 `(17, 64)`（广播到帧）
3. \(+\) 帧嵌入 `(33, 64)`（广播到频率）
4. \(+\) 扩散步嵌入 `Embedding(50, 64)`
5. 展平 → **`(B, 561, 64)`**

虚部支路额外构造 `imag_pad`：直流与奈奎斯特对应的 33+33 个令牌位置为 True（注意力里不可作 key）。

---

### 层 ⑤ `ParallelBlock` × 4（核心堆叠）

每一层对实部令牌 \(R\)、虚部令牌 \(I\) 做：

```
R ← R + MHA(LN(R))          # 实部自注意力，全 561 令牌
I ← I + MHA(LN(I), pad)     # 虚部自注意力，掩掉直流/奈奎斯特
[ΔR, ΔI] ← MLP(LN(Concat(R,I)))   # 交互修正（PaCoDi 式）
R ← R + ΔR
I ← I + ΔI
```

- 自注意力：令牌轴是「频率×帧」展平，无单独的轴向拆分。
- 交互 FFN：宽 \(2d\to 2d\)（中间同宽），再拆回两路，补偿实/虚相位耦合。

四层串联，形状始终 `(B, 561, 64)`。

---

### 层 ⑥ 输出头 + ISTFT

1. `out_r` / `out_i`：`Linear(64→1)`，**零初始化** → 初始 \(\hat\varepsilon\approx 0\)，噪声损失从 ~1 起。
2. 收成 \(\hat E_r,\hat E_i\) 形状 `(B, 17, 33)`；虚部两端再置 0。
3. \(\hat\varepsilon = \mathrm{ISTFT}(\hat E_r + j\hat E_i)\) → `(B, 128)`。

---

### 层 ⑦ 损失

\[
\mathcal L = \mathrm{MSE}(\hat\varepsilon,\varepsilon)
\]

与归一化 STFT 下频谱马氏噪声损失等价（Parseval）；实现上直接在时间域算。

---

## 4. 采样工作流（推理）

对 \(t = 49,\ldots,0\)：

1. 字幕 → 仿射参数（同训练 ①②）。
2. 当前 \(x\) → STFT → 仿射 → 双支路 → ISTFT 得 \(\hat\varepsilon\)。
3. \(\hat x_0 = (x - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon)/\sqrt{\bar\alpha_t}\)
4. \(x \leftarrow \sqrt{\bar\alpha_{t-1}}\,\hat x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\hat\varepsilon\)（\(t=0\) 时后项系数为 0）。

---

## 5. 与 VerbalTS 条件粒度对照（备忘）

| | VerbalTS | 方案 C |
|---|---|---|
| 条件作用域 | 去噪 patch 特征上的 AdaLN | STFT 每个 \((f,\tau)\) 的 \(\alpha,\beta\) |
| 文本查询数 | 变量 + 3 尺度 + 3 阶段 | 561 个格子查询（+3 阶段） |
| 时间下标 | 不由文本直接写出 | 帧嵌入 \(\tau\) 显式进入查询 |

---

## 6. 可调参数（调什么、怎么调）

主旋钮在 `scripts/run_synth0_c.py`；结构细节在 `src/ours/stft_space.py`。一次只改一类，用同一套：噪声曲线、ID/OOD sign·height·order、FID、gen_std vs 0.947、可视化峰是否落在蓝线附近。

### 6.1 优先（已有对照）

| 参数 | 默认 | 可试 | 作用 | 观察 |
|---|---|---|---|---|
| `HOP` | 4 | 4 / 8（曾用） | 时间分辨率；格子数 \(17\times(1+128/\mathrm{hop})\) | hop=4 细粒度明显好于 8；再密（如 2）令牌翻倍、更慢，未必更好 |
| `N_FFT` | 32 | 16 / 32 / 64 | 窗长与频率档数 \(F=n_{fft}/2+1\)；频率分辨率 | 窗太短→事件宽峰糊；太长→时间糊。改后 `hop` 宜保持约 \(n_{fft}/8\)～\(n_{fft}/4\) |
| `EPOCHS` | 20 | 40～80 | 拟合时长 | 噪声已缓慢下降但峰仍矮时可加长；flat 后加 epoch 帮助有限 |
| `lr` | 2e-3 | 5e-4～1e-3 | AdamW | 仿射头从恒等起步，过大易抖；过小则 20 epoch 仿射几乎不动 |

### 6.2 容量与注意力

| 参数 | 默认 | 可试 | 作用 |
|---|---|---|---|
| `D_MODEL` | 64 | 96 / 128 | 令牌宽度；仿射与双支路容量 |
| `N_LAYERS` | 4 | 6 / 8 | `ParallelBlock` 深度；相位交互更深 |
| `N_HEADS` | 4 | 与 `d_model` 整除 | 自注意力头数 |
| 交互 FFN 宽度 | `2d→2d` | `2d→4d→2d` | 实/虚耦合（PaCoDi 消融里交互很关键） |

显存：令牌数 \(N=F\cdot T\)，注意力 \(\propto N^2\)。hop=4 时 \(N=561\)；再加大 `n_fft` 或减小 hop 前先估 batch。

### 6.3 扩散与损失

| 参数 | 默认 | 可试 | 作用 |
|---|---|---|---|
| `N_STEPS` | 50 | 100 | 训练与采样步数 |
| \(\beta\) 日程 | 线性 1e-4→0.02 | 略加大 \(\beta_{end}\) | VerbalTS 用到 0.5（quad）；过大改变噪声尺度，勿与旧 run 直接比噪声数值 |
| 损失 | 时间域 MSE(\(\hat\varepsilon,\varepsilon\)) | 频谱上按频率方差加权 | 更贴 PaCoDi 马氏距离；实现复杂，收益不确定 |
| 预测目标 | 噪声 \(\varepsilon\) | \(x_0\) | 换目标后采样公式必须一起改 |

### 6.4 文本与仿射（精细控制相关）

| 参数 | 默认 | 可试 | 作用 |
|---|---|---|---|
| 文本塔 | 冻结 Qwen | 预训练 49 词表 / 可训练投影 | 冻结通用语义对 small/large 控制弱；领域词表曾抬高 ID |
| 仿射头 | \(\alpha=1+\tanh\)，\(\beta=0.5\tanh\)，零初始化 | 增大 \(\beta\) 系数；或去掉对 \(\alpha\) 的 tanh 饱和 | \(\|\beta\|\) 太小则平移弱；饱和则大幅值难学 |
| 阶段数 | 3 | 1 或 5 | 扩散时段条件；对局部峰次要 |
| 格子查询 | freq+frame+stage | 加 segment 偏置 | 显式对齐 beginning/middle/end 三句 |

当前主要瓶颈不只是 hop：生成 **std≈0.46 vs 真实 0.95**，峰被压矮。调参顺序建议：

1. 固定 **hop=4** 重跑，确认指标（磁盘曾被 hop=8 覆盖）。
2. 若峰仍矮：略降 lr 或加 epoch；或放宽仿射 \(\beta\) 幅度。
3. 若 ID 好、OOD order 仍差：换/加强文本塔（词表），而不是只加宽 STFT。
4. 若只要 FID：加大 `d_model`/层数或加长扩散，往往比再加密度 hop 更有效。

### 6.5 一般不要先动

- 训练集与字幕模板（会打乱与旧实验对比）
- 评测阈值与真实上限读数方式
- 在未确认 COLA/精确 `istft` 前乱改窗型

---

## 7. 相关文件

| 路径 | 角色 |
|---|---|
| `src/ours/stft_space.py` | STFT、仿射、双支路、ISTFT |
| `src/ours/sparse_map.py` | `QwenTokenEncoder` |
| `scripts/run_synth0_c.py` | 训练 / 采样 / 细粒度 summary |
| `scripts/vis_synth0_c.py` | 生成 vs 真实可视化 |
| `scripts/eval_verbalts_metrics.py` | FID / J-FTSD / CTTP |
| `outputs/synth0_c/` | `gen_test.npy`, `summary.json`, `sample_vis.png` |

---

## 8. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-10-01 | 初版：记录当前实现；默认 `hop=4`（\(F\times T=17\times 33=561\)）。磁盘上曾跑过 `hop=8`（289 令牌）并覆盖 `outputs/synth0_c`；脚本默认已改回 4，重跑前以本表为准。 |
| 2026-10-01 | 增补 §6 可调参数：STFT / 容量 / 扩散 / 文本仿射与建议顺序。 |
| 2026-10-07 | 课题说明见 `docs/开题汇报_频域可控生成.md`（与本文交叉引用）。 |
| 2026-10-22 | 课题说明改为直接给老师阅读的书面稿，去掉口头汇报口径。 |
