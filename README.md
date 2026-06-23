# Edge-Crack FEM — 计算断裂力学有限元教学程序

> 基于 **8 节点等参单元 (Q8)** 和 **交互积分法** 求解边缘裂纹板的应力强度因子 (SIF)，
> 支持裂纹绕裂纹口旋转的 $K_I(\beta)$、$K_{II}(\beta)$ 混合模式研究

---

## 物理问题

求解 **单边缺口拉伸 (SENT)** 试样在均匀拉伸载荷下的应力强度因子：

```
        ┌──────────────────────┐  ← σ = 1 MPa (顶部牵引力)
        │                      │
        │                      │
  mouth •┤==== tip             │  裂纹自左边界裂纹口出发
        │   a = 0.03 m         │  可绕裂纹口旋转角度 β
        │                      │
        │                      │
        └──────────────────────┘  ← 底部滚支 (v = 0) + 中点锚定 (u = 0)
        |←─── W = 0.1 m ──────→|        高度 H（默认 H = W）
```

β = 0 时的手册参考解（长条板假设）：
$$K_I = \sigma\sqrt{\pi a} \cdot F(a/W), \quad F(0.3) \approx 1.66$$

> 注意：该公式假设 $H \gg W$ 的长条板。方板 (H=W) 收敛解高出约 +3 %，
> `--height-factor 3` 时与手册解相差约 −1.5 % —— 这本身是一节几何效应课。

---

## 项目架构

```
CFM2/
├── run.py                      # 🚀 命令行启动脚本（推荐入口）
├── README.md                   # 本文件
├── guidence.md                 # 教学指导文档（理论+代码设计）
├── edge_crack_fem/             # Python 包
│   ├── main.py                 # solve_sent / sweep_angles / 报告
│   ├── mesh.py                 # 渐变太阳花网格（奇异核心+圆环区+过渡带）
│   ├── crack_tip_mesh.py       # 独立裂尖 rosette 教学演示模块
│   ├── material.py             # 本构矩阵 C（平面应力/应变）
│   ├── element.py              # Q8 形函数、Jacobian、B 矩阵、Ke
│   ├── quadrature.py           # Gauss-Legendre 积分点与权重
│   ├── assembly.py             # COO 全局组装 + 载荷 + 滚支边界
│   ├── solver.py               # 稀疏线性求解器
│   ├── postprocess.py          # 应力恢复 + 场绘图 + 网格可视化
│   ├── fracture.py             # 交互积分 + COD 外推（裂纹局部坐标系）
│   └── visualize.py            # Rosette 网格教学可视化
├── plans/                      # 设计文档
│   ├── plan.md                 # 实现规范（含勘误汇总）
│   └── crack_tip_mesh_algorithm.md  # 渐变太阳花网格算法（推导+实测）
└── ref_figure/                 # 参考图片
```

---

## 环境要求

Python ≥ 3.8，`pip install numpy scipy matplotlib`

---

## 快速开始

```bash
python run.py                      # 单次分析，水平裂纹 β=0
python run.py --beta -20           # 斜裂纹（绕裂纹口顺时针 20°）
python run.py --sweep -30 30 5     # 裂纹角扫描 → K_vs_beta.csv / .png
python run.py --height-factor 3    # 高板 H=3W（手册几何）
python run.py --help               # 全部选项
```

输出：`mesh.png`（网格）、`stress_overview.png`（四面板应力总览：σ_xx, σ_yy, σ_xy, von Mises）、
`sigma_yy.png`（σ_yy 单图 + 等值线）、`von_mises.png`、`displacement_overview.png`
（三面板位移总览：u_x, u_y, |u|）、终端 SIF 报告；
扫描模式额外输出 `K_vs_beta.csv` 与 `K_vs_beta.png`。

---

## 网格：几何级数渐变太阳花

整板由以裂尖为中心的**单一太阳花** Q8 网格覆盖，分三个径向区
（详见 [plans/crack_tip_mesh_algorithm.md](plans/crack_tip_mesh_algorithm.md)）：

| 分区 | 单元 | 作用 |
|------|------|------|
| 奇异核心 | 退化 1/4 节点 Q8（节点 1=4=8 塌缩于共享裂尖节点） | 全射向精确 $r^{-1/2}$ 奇异性 |
| 圆环渐变区 | 几何级数半径的无畸变圆楔 | 裂尖与裂纹面**密集加密**，长宽比恒定 |
| 过渡带 | 3 层圆→矩形混合 | 畸变全部限制在光滑远场 |

角向布点向裂纹面 $\theta=\pm\pi$ 聚集（`--face-bias`）；裂纹绕裂纹口
$M=(0,H/2)$ 旋转时整个太阳花随动，网格对任意中等 β 自动共形。

主要参数（`python run.py --help`）：

```
--r1 R              奇异环半径 [m]，默认 a/15
--growth Q          径向几何级数比，默认 1.35（越小越细）
--n-sectors N       角向扇区数，默认 24
--face-bias B       裂纹面角向聚集 0~0.95，默认 0.5
--n-transition N    过渡层数，默认 3
--beta DEG          裂纹倾角（绕裂纹口，逆时针为正）
--sweep B0 B1 DB    裂纹角扫描
```

---

## SIF 提取方法

### 交互积分（I-integral）— 主要方法

$$I = \int_A \left[\sigma_{ij} u_{i,1}^{\text{aux}} + \sigma_{ij}^{\text{aux}} u_{i,1} - W^{\text{int}} \delta_{1j}\right] q_{,j} \, dA,
\qquad K = \frac{E'}{2}\,I$$

- 全部场量旋转到**裂纹局部坐标系**（$x_1$ = 裂纹扩展方向）→ 斜裂纹精确成立
- 被积函数为完整张量缩并（含剪切交叉项 —— 缺失它们曾导致 −87 % 偏差）
- q 环取 `r_cap` 的分数，默认同时算 3 个环 → 域独立性检验免费获得

### COD 外推法 — 交叉验证

利用网格生成时记录的裂纹面**配对节点** `info['face_pairs']`：

$$\Delta u_2(r) = K_I\frac{\kappa+1}{\mu}\sqrt{\frac{r}{2\pi}},\qquad
\Delta u_1(r) = K_{II}\frac{\kappa+1}{\mu}\sqrt{\frac{r}{2\pi}}$$

线性拟合 $K^*(r)$ 外推 $r\to0$，同时给出 $K_I$ 与 $K_{II}$。

---

## 编程调用

```python
from edge_crack_fem.main import solve_sent, sweep_angles

res = solve_sent(beta_deg=0.0, save_plots=True)
print(res['KI'], res['KII'], res['KI_cod'])

rows = sweep_angles(range(-30, 35, 5))     # K(β) 表 + CSV + PNG
```

---

## 验证清单（实测）

| # | 测试 | 结果 |
|---|------|------|
| 1 | 网格收敛 (312→612 单元) | K_I 变化 0.13 % |
| 2 | q 环域独立性（3 环） | spread ≈ 0.4 % |
| 3 | COD 外推 vs 交互积分 | K_I 相差 ≈ 0.6 % |
| 4 | 模式纯度 (β=0, H=3W) | K_II ≈ 1e-5·K_I |
| 5 | 对比手册解 (H=3W) | −1.5 % |
| 6 | 斜裂纹扫描 −30°…+30° | 平滑曲线，K_I 峰值在 β≈+8° |

---

## 教学要点

1. **弱形式 → Ku = F**：从虚功原理到离散方程
2. **等参元**：同一组形函数插值几何和位移
3. **裂尖奇异性**：退化 1/4 节点单元（零额外积分代价）
4. **加密跟随解而非几何**：几何级数径向渐变匹配 $r^{-1/2}$ 场
5. **畸变是预算**：花在远场过渡带，绝不花在裂尖
6. **路径独立积分**：交互积分在裂纹局部坐标系分离 K_I/K_II

---

## 许可证

教学用途，自由使用。
