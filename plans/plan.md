# Edge-Crack FEM 项目实现规范

> 基于 [`guidence.md`](../guidence.md) 的教学级计算断裂力学有限元程序

---

## 1. 项目概述

### 1.1 目标
构建模块化 Python FEM 程序，求解 **单边缺口拉伸 (SENT)** 试样的应力强度因子 (SIF)，与解析解 `K_I = σ√(πa)·F(a/W)` 对比验证。

### 1.2 技术栈
- Python 3.x + NumPy + SciPy + Matplotlib
- 仅依赖标准科学计算库

### 1.3 架构

```
edge_crack_fem/
├── __init__.py
├── main.py          # 驱动脚本
├── mesh.py          # 网格生成
├── material.py      # 本构关系
├── element.py       # Q8 单元
├── quadrature.py    # 数值积分
├── assembly.py      # 全局组装
├── solver.py        # 求解器
├── postprocess.py   # 后处理
└── fracture.py      # SIF 提取
```

### 1.4 数据流

```mermaid
graph TD
    MESH["mesh.py<br/>nodes, elements"] --> ASSEMBLY
    MAT["material.py<br/>C matrix"] --> ASSEMBLY
    QUAD["quadrature.py<br/>Gauss points"] --> ELEM["element.py<br/>Ke, B, J"]
    ELEM --> ASSEMBLY["assembly.py<br/>K global, F"]
    ASSEMBLY --> SOLVER["solver.py<br/>u = K⁻¹F"]
    SOLVER --> POST["postprocess.py<br/>stress recovery"]
    SOLVER --> FRAC["fracture.py<br/>KI, KII"]
    MAT --> FRAC
```

---

## 2. 模块详细规范

### 2.1 `__init__.py`

**职责**: 包初始化，可选导出公共 API。

**内容**:
```python
# edge_crack_fem/__init__.py
"""Edge-crack FEM package for SIF computation (Q8 elements)."""
```

---

### 2.2 `quadrature.py` — 数值积分

**职责**: 提供 1D/2D Gauss-Legendre 积分点和权重。

**来源**: guidence.md §D — 代码完整提供，无需修改。

**实现要点**:
- `_G` 字典存储 n=1,2,3 的一维 Gauss 规则
- `gauss_2d(n=3)` 生成器：笛卡尔积产生 2D 积分点，权重为乘积

**代码**:
```python
import numpy as np

_G = {
    1: (np.array([0.0]),                     np.array([2.0])),
    2: (np.array([-0.5773502692, 0.5773502692]), np.array([1.0, 1.0])),
    3: (np.array([-0.7745966692, 0.0, 0.7745966692]),
        np.array([0.5555555556, 0.8888888889, 0.5555555556])),
}

def gauss_2d(n=3):
    """Generate (xi, eta, weight) for n×n Gauss quadrature."""
    p, w = _G[n]
    for i in range(n):
        for j in range(n):
            yield p[i], p[j], w[i] * w[j]
```

---

### 2.3 `material.py` — 本构矩阵

**职责**: 提供平面应力/应变的弹性矩阵 `C`、有效模量 `E'`、材料属性查询接口。

**来源**: guidence.md §B — 代码完整提供。

**代码**:
```python
import numpy as np

def C_matrix(E, nu, plane='stress'):
    """Plane-stress / plane-strain elasticity matrix (Voigt: [xx, yy, xy])."""
    if plane == 'stress':
        f = E / (1 - nu**2)
        return f * np.array([[1,   nu, 0],
                             [nu,  1,  0],
                             [0,   0,  (1-nu)/2]])
    else:  # plane strain
        f = E / ((1+nu) * (1-2*nu))
        return f * np.array([[1-nu, nu,   0],
                             [nu,   1-nu, 0],
                             [0,    0,    (1-2*nu)/2]])

def Eprime(E, nu, plane='stress'):
    """Effective modulus for K-J relations."""
    return E if plane == 'stress' else E / (1 - nu**2)

def material_at(x, y, props):
    """Hook for spatially varying material. Returns C at a Gauss point."""
    return props['C']
```

---

### 2.4 `element.py` — Q8 单元核心

**职责**: 8 节点等参四边形单元的形函数、Jacobian、B 矩阵、单元刚度矩阵。

**来源**: guidence.md §C-§D — 代码基本完整。

**⚠️ 需要的修复**:
1. 添加 `from quadrature import gauss_2d` 导入
2. `jacobian_B` 返回 4 个值 `(B, detJ, N, dN_xy)`，调用方需统一解包方式

**代码**:
```python
import numpy as np
from quadrature import gauss_2d

# Natural coordinates of the 8 nodes (corners 1-4, mid-sides 5-8, CCW)
XI  = np.array([-1, 1, 1, -1,  0, 1, 0, -1], dtype=float)
ETA = np.array([-1,-1, 1,  1, -1, 0, 1,  0], dtype=float)

def shape_q8(xi, eta):
    """Return N (8,) and dN_dnat (2,8) = [dN/dxi; dN/deta]."""
    N = np.zeros(8); dxi = np.zeros(8); det = np.zeros(8)
    for i in range(8):
        xi_i, eta_i = XI[i], ETA[i]
        if xi_i != 0 and eta_i != 0:                       # corner
            N[i]   = 0.25*(1+xi*xi_i)*(1+eta*eta_i)*(xi*xi_i+eta*eta_i-1)
            dxi[i] = 0.25*xi_i*(1+eta*eta_i)*(2*xi*xi_i+eta*eta_i)
            det[i] = 0.25*eta_i*(1+xi*xi_i)*(xi*xi_i+2*eta*eta_i)
        elif xi_i == 0:                                    # mid-side, eta=±1
            N[i]   = 0.5*(1-xi**2)*(1+eta*eta_i)
            dxi[i] = -xi*(1+eta*eta_i)
            det[i] = 0.5*eta_i*(1-xi**2)
        else:                                              # mid-side, xi=±1
            N[i]   = 0.5*(1+xi*xi_i)*(1-eta**2)
            dxi[i] = 0.5*xi_i*(1-eta**2)
            det[i] = -eta*(1+xi*xi_i)
    return N, np.vstack([dxi, det])

def jacobian_B(xi, eta, xy):
    """xy: (8,2) element node coords. Returns B (3,16), detJ, N (8,), dN_xy (2,8)."""
    N, dN_nat = shape_q8(xi, eta)            # dN_nat: (2,8)
    J = dN_nat @ xy                          # (2,2): rows d/dxi, d/deta
    detJ = np.linalg.det(J)
    dN_xy = np.linalg.solve(J, dN_nat)       # (2,8): rows d/dx, d/dy
    B = np.zeros((3, 16))
    B[0, 0::2] = dN_xy[0]                     # eps_xx = du/dx
    B[1, 1::2] = dN_xy[1]                     # eps_yy = dv/dy
    B[2, 0::2] = dN_xy[1]                     # gamma_xy
    B[2, 1::2] = dN_xy[0]
    return B, detJ, N, dN_xy

def element_stiffness(xy, C, t=1.0, ngp=3):
    """Q8 element stiffness via Gauss integration. K^e = Σ Bᵀ C B t |J| w."""
    Ke = np.zeros((16, 16))
    for xi, eta, w in gauss_2d(ngp):
        B, detJ, *_ = jacobian_B(xi, eta, xy)
        Ke += (B.T @ C @ B) * t * detJ * w
    return Ke
```

---

### 2.5 `mesh.py` — 网格生成 ⭐ 已重新设计

**职责**: 生成**几何级数渐变太阳花 (graded sunburst)** 共形 Q8 网格——
1/4 节点退化奇异核心 + 几何级数圆环渐变区 + 边界过渡带，支持裂纹绕裂纹口
(mouth) 旋转任意角度 β。

**算法全文**: [`crack_tip_mesh_algorithm.md`](crack_tip_mesh_algorithm.md)（含推导与实测数据）。

**设计要点**（取代旧的 structured_q8 + introduce_crack + make_quarter_point 流程）:

| 分区 | 半径范围 | 单元形态 | 作用 |
|------|---------|---------|------|
| 奇异核心 (ring 0) | $[0, r_1]$, 默认 $r_1=a/15$ | 退化 1/4 节点 Q8（节点 1=4=8 塌缩到共享裂尖节点，5/7 位于 $r_1/4$） | 精确 $r^{-1/2}$ 奇异性 |
| 圆环渐变区 | $r_{k+1}=q\,r_k$ 直到 $r_{cap}=0.75\,d_{min}$ | 无畸变圆楔 | 裂尖 + 裂纹面**密集加密**，长宽比按构造恒定 |
| 过渡带 | $n_t$ 层（默认 3） | 沿射线圆→矩形混合 | 全部畸变限制在光滑远场 |

角向布点用正弦拉伸 $\theta(u)=\pi[(1-b)u+b\sin(\pi u/2)]$（`face_bias`=b）
向裂纹面 $\theta=\pm\pi$ 聚集；指向 4 个矩形角点的射线被吸附/插入，保证每个
边界扇区落在单一板边上。$\theta=-\pi$ 与 $+\pi$ 射线几何重合但节点列独立
→ 裂纹可张开。

**裂纹旋转**: 裂纹口固定于 $M=(0, H/2)$（左边界），裂尖
$T=M+a(\cos\beta,\sin\beta)$，整个太阳花随 β 旋转；背向射线恒过 $M$，
任意中等 β 下网格自动共形。

**公开接口**:
```python
nodes, elements, tip_id, info = generate_sent_mesh(
    W=0.1, a=0.03, H=None, beta=0.0, r1=None,
    n_sectors=24, growth=1.35, n_transition=3,
    face_bias=0.5, cap_frac=0.75)
# info['face_pairs']: [(r, lower_id, upper_id)] — COD 外推直接使用
# info['r_cap']     : 圆环区外半径 — q 环取其分数
mesh_quality(nodes, elements, tip_id)   # 非奇异单元长宽比/角度报告
```

**实现注意**:
- 几何级数比 $q$ 由 `growth` 目标值反算，使末圆精确落在 $r_{cap}$；
- 过渡层节点仍在原射线上（边界点与圆点共线），拓扑不变；
- `mesh_quality` 排除含裂尖单元（设计性退化）。

---

### 2.6 `assembly.py` — 全局组装

**职责**: 组装全局稀疏刚度矩阵 `K`、计算顶部一致节点力 `F`、施加底部 Dirichlet 边界条件。

**来源**: guidence.md §E-§F — 代码完整提供。

**⚠️ 注意**:
1. 需要 `from element import element_stiffness`（非从 `quadrature` 导入）。
2. **必须用 COO 累加组装**：退化裂尖单元的 DOF 列表含重复索引，
   `K[np.ix_(dofs, dofs)] += Ke` 的花式索引是"末写覆盖"语义，会丢失
   塌缩节点的刚度贡献；`coo_matrix(...).tocsr()` 自动求和重复项。

**代码**:
```python
import numpy as np
from scipy.sparse import coo_matrix
from element import element_stiffness

def element_dofs(conn):
    """Node ids -> interleaved DOF ids [2i, 2i+1, ...]."""
    d = np.empty(2*len(conn), dtype=int)
    d[0::2] = 2*np.asarray(conn)
    d[1::2] = 2*np.asarray(conn) + 1
    return d

def assemble_K(nodes, elements, C, t=1.0, ngp=3):
    """COO accumulation -> duplicate (i,j) summed on tocsr()."""
    ndof = 2 * len(nodes)
    I, J, V = [], [], []
    for conn in elements:
        Ke = element_stiffness(nodes[conn], C, t, ngp)
        dofs = element_dofs(conn)            # may contain duplicates!
        I.append(np.repeat(dofs, 16)); J.append(np.tile(dofs, 16))
        V.append(Ke.ravel())
    return coo_matrix((np.concatenate(V),
                       (np.concatenate(I), np.concatenate(J))),
                      shape=(ndof, ndof)).tocsr()

def top_traction(nodes, elements, W, sigma, t=1.0, tol=1e-9):
    """Consistent nodal load from uniform traction σ on top edge y=W."""
    F = np.zeros(2*len(nodes))
    gp1d = [(-0.7745966692, 0.5555555556), (0.0, 0.8888888889),
            (0.7745966692, 0.5555555556)]
    for conn in elements:
        for (c1, mid, c2) in [(0,4,1), (1,5,2), (2,6,3), (3,7,0)]:
            ids = [conn[c1], conn[mid], conn[c2]]
            if np.all(np.abs(nodes[ids, 1] - W) < tol):
                xs = nodes[ids, 0]
                for s, wq in gp1d:
                    N = np.array([0.5*s*(s-1), 1-s**2, 0.5*s*(s+1)])
                    dxds = np.array([s-0.5, -2*s, s+0.5]) @ xs
                    Jl = abs(dxds)
                    fy = N * sigma * t * Jl * wq
                    for k, nid in enumerate(ids):
                        F[2*nid + 1] += fy[k]
    return F

def apply_fixed_bottom(K, F, nodes, tol=1e-9, penalty=None):
    """Bottom edge: roller (v=0) + one mid-width horizontal anchor (u=0).

    1) 全约束 u=v=0 会抑制底边横向 Poisson 收缩、引入伪 σ_xx —— SENT
       正确边界条件是滚支 + 单点锚定。
    2) 罚因子必须随刚度标度: penalty = 1e8 * max(diag K)。固定 1e12 仅
       比 K 的对角元 (~E·t) 高一个量级，支座呈现可见柔度，污染 K_I。
    """
    if penalty is None:
        penalty = 1e8 * K.diagonal().max()
    bottom = np.where(np.abs(nodes[:, 1]) < tol)[0]
    mid_x = 0.5 * (nodes[bottom, 0].min() + nodes[bottom, 0].max())
    anchor = bottom[np.argmin(np.abs(nodes[bottom, 0] - mid_x))]
    K = K.tolil()
    for nid in bottom:
        K[2*nid+1, 2*nid+1] += penalty; F[2*nid+1] = 0.0   # v = 0
    K[2*anchor, 2*anchor] += penalty; F[2*anchor] = 0.0     # u = 0 (1 点)
    return K.tocsr(), F
```

---

### 2.7 `solver.py` — 线性求解

**职责**: 封装稀疏线性求解器。

**来源**: guidence.md §F — 代码完整提供。

**代码**:
```python
from scipy.sparse.linalg import spsolve

def solve(K, F):
    """Solve Ku = F for global displacement vector u."""
    return spsolve(K, F)
```

---

### 2.8 `postprocess.py` — 后处理

**职责**: 节点应力恢复（外推+平均）、场云图绘制。

**来源**: guidence.md §G — 代码完整提供。

**代码**:
```python
import numpy as np
import matplotlib.pyplot as plt
from element import jacobian_B
from quadrature import gauss_2d

def recover_stresses(nodes, elements, u, C, ngp=3):
    """Average element-Gauss-point stresses onto nodes for plotting."""
    n = len(nodes)
    s_sum = np.zeros((n, 3)); count = np.zeros(n)
    for conn in elements:
        xy = nodes[conn]
        ue = u[np.ravel([(2*i, 2*i+1) for i in conn])]
        savg = np.zeros(3)
        for xi, eta, _ in gauss_2d(ngp):
            B, *_ = jacobian_B(xi, eta, xy)
            savg += C @ (B @ ue)
        savg /= ngp*ngp
        for i in conn:
            s_sum[i] += savg; count[i] += 1
    return s_sum / count[:, None]      # (n,3): [sxx, syy, sxy] per node

def plot_field(nodes, elements, value, title='sigma_yy'):
    """Tripcolor plot of a nodal scalar field."""
    fig, ax = plt.subplots(figsize=(5,5))
    tri = nodes[elements[:, :4]]                  # corner triangulation
    tcf = ax.tripcolor(nodes[:,0], nodes[:,1], value, shading='gouraud')
    fig.colorbar(tcf, ax=ax, label=title)
    ax.set_aspect('equal')
    ax.set_title(title)
    fig.tight_layout()
    return fig
```

---

### 2.9 `fracture.py` — SIF 提取 ⭐ 关键模块

**职责**: 交互积分 (I-integral) + 位移外推法提取 `K_I` 和 `K_II`。

**来源**: guidence.md §H — 主函数框架完整，**6 个辅助函数需要自行实现**。

---

#### 2.9.1 辅助函数：数学推导与实现

##### (a) 裂纹局部坐标系 `_rot` / `_stress_to_local` ⭐ 斜裂纹关键

交互积分中的 $x_1$ 必须是**裂纹扩展方向**。设裂纹方向角为 α
（β 旋转工况下 α=β），$Q=\begin{bmatrix}c&s\\-s&c\end{bmatrix}$
（$c=\cos\alpha,\ s=\sin\alpha$，$v_{loc}=Q\,v_{glob}$）。

- 极坐标: $d_{loc}=Q\,(x_{GP}-T)$，$r=|d_{loc}|$，$\theta=\mathrm{atan2}(d_{loc,2},d_{loc,1})$
- 应力旋转 (Voigt):
  $\sigma_{11}'=c^2\sigma_{xx}+s^2\sigma_{yy}+2cs\,\sigma_{xy}$,
  $\sigma_{22}'=s^2\sigma_{xx}+c^2\sigma_{yy}-2cs\,\sigma_{xy}$,
  $\sigma_{12}'=(c^2-s^2)\sigma_{xy}+cs(\sigma_{yy}-\sigma_{xx})$
- ∇q 旋转: $\nabla q_{loc}=Q\,\nabla q_{glob}$
- 各向同性 C 在旋转坐标系不变，辅助场应变仍可用 $C^{-1}\sigma^{aux}$。

```python
def _rot(crack_angle):
    c, s = np.cos(crack_angle), np.sin(crack_angle)
    return np.array([[c, s], [-s, c]])

def _stress_to_local(sig, c, s):
    sxx, syy, sxy = sig
    return np.array([c*c*sxx + s*s*syy + 2*c*s*sxy,
                     s*s*sxx + c*c*syy - 2*c*s*sxy,
                     (c*c - s*s)*sxy + c*s*(syy - sxx)])
```

---

##### (b) `_fe_disp_grad(dN_xy, ue)` — 完整位移梯度

**功能**: 计算完整 2×2 梯度 $G_{ij}=\partial u_i/\partial x_j$（全局系），
随后旋转 $G_{loc}=Q\,G\,Q^T$ 并取第一列得 $\partial u_i/\partial x_1$。
（旧版只算 ∂/∂x 列，无法支持旋转坐标系。）

```python
def _fe_disp_grad(dN_xy, ue):
    """G[i,j] = du_i/dx_j (global frame), shape (2,2)."""
    ux, uy = ue[0::2], ue[1::2]
    return np.array([[dN_xy[0] @ ux, dN_xy[1] @ ux],
                     [dN_xy[0] @ uy, dN_xy[1] @ uy]])
```

---

##### (c) `_strain_from_stress(sig, C)`

**功能**: 通过本构关系反算应变：ε = C⁻¹σ。

```python
def _strain_from_stress(sig, C):
    """ε = C⁻¹ σ in Voigt notation. Returns (3,) = [ε_xx, ε_yy, ε_xy]."""
    return np.linalg.solve(C, sig)
```

---

##### (d) `_voigt_dot(sig, eps)`

**功能**: Voigt 记号下的全张量缩并。

**注意**: Voigt 存储的是 [ε_xx, ε_yy, ε_xy]（非工程剪应变 γ_xy = 2ε_xy），因此：

$$W_{\text{int}} = \sigma_{ij}\varepsilon_{ij} = \sigma_{xx}\varepsilon_{xx} + \sigma_{yy}\varepsilon_{yy} + 2\sigma_{xy}\varepsilon_{xy}$$

```python
def _voigt_dot(sig, eps):
    """σ_ij ε_ij in Voigt notation (with factor 2 for shear)."""
    return sig[0]*eps[0] + sig[1]*eps[1] + 2.0 * sig[2]*eps[2]
```

---

##### (e) `_aux_disp_grad(r, theta, mu, kappa, mode)` ⭐ 核心推导

**功能**: 计算 Williams 辅助位移场的解析导数 ∂uᵢ^aux/∂x₁。

**理论基础**:

Williams 位移场（单位 K 幅值）：

| 模式 | u_x(r,θ) | u_y(r,θ) |
|------|----------|----------|
| **I** | $\frac{1}{2\mu}\sqrt{\frac{r}{2\pi}}\cos\frac{\theta}{2}[\kappa - \cos\theta]$ | $\frac{1}{2\mu}\sqrt{\frac{r}{2\pi}}\sin\frac{\theta}{2}[\kappa - \cos\theta]$ |
| **II** | $\frac{1}{2\mu}\sqrt{\frac{r}{2\pi}}\sin\frac{\theta}{2}[\kappa + 2 + \cos\theta]$ | $-\frac{1}{2\mu}\sqrt{\frac{r}{2\pi}}\cos\frac{\theta}{2}[\kappa - 2 + \cos\theta]$ |

**链式法则**:
$$\frac{\partial}{\partial x_1} = \cos\theta \frac{\partial}{\partial r} - \frac{\sin\theta}{r}\frac{\partial}{\partial\theta}$$

设:
$$u(r,\theta) = C_0 \cdot r^{1/2} \cdot g(\theta), \quad C_0 = \frac{1}{2\mu\sqrt{2\pi}}$$

则:
$$\frac{\partial u}{\partial x_1} = C_0 \cdot r^{-1/2} \left[ \frac{1}{2}\cos\theta \cdot g(\theta) - \sin\theta \cdot g'(\theta) \right]$$

**模式 I 角函数及其导数**:
$$\begin{aligned}
g_x^I(\theta) &= \cos\frac{\theta}{2}(\kappa - \cos\theta) \\
g_x^{I\prime}(\theta) &= -\frac{1}{2}\sin\frac{\theta}{2}(\kappa - \cos\theta) + \cos\frac{\theta}{2}\sin\theta \\
g_y^I(\theta) &= \sin\frac{\theta}{2}(\kappa - \cos\theta) \\
g_y^{I\prime}(\theta) &= \frac{1}{2}\cos\frac{\theta}{2}(\kappa - \cos\theta) + \sin\frac{\theta}{2}\sin\theta
\end{aligned}$$

**模式 II 角函数及其导数**:
$$\begin{aligned}
g_x^{II}(\theta) &= \sin\frac{\theta}{2}(\kappa + 2 + \cos\theta) \\
g_x^{II\prime}(\theta) &= \frac{1}{2}\cos\frac{\theta}{2}(\kappa + 2 + \cos\theta) - \sin\frac{\theta}{2}\sin\theta \\
g_y^{II}(\theta) &= -\cos\frac{\theta}{2}(\kappa - 2 + \cos\theta) \\
g_y^{II\prime}(\theta) &= \frac{1}{2}\sin\frac{\theta}{2}(\kappa - 2 + \cos\theta) + \cos\frac{\theta}{2}\sin\theta
\end{aligned}$$

**实现**:
```python
def _aux_disp_grad(r, theta, mu, kappa, mode='I'):
    """Analytic ∂u_i^aux/∂x₁ for Williams unit-K field. Returns (2,)."""
    if r < 1e-15:
        return np.zeros(2)
    C0 = 1.0 / (2.0 * mu * np.sqrt(2.0 * np.pi))
    ct = np.cos(theta)
    st = np.sin(theta)
    c2 = np.cos(theta / 2.0)
    s2 = np.sin(theta / 2.0)

    if mode == 'I':
        # g(θ) and g'(θ) for mode I
        gx  = c2 * (kappa - ct)
        gxp = -0.5 * s2 * (kappa - ct) + c2 * st
        gy  = s2 * (kappa - ct)
        gyp =  0.5 * c2 * (kappa - ct) + s2 * st
    else:  # mode II
        gx  = s2 * (kappa + 2.0 + ct)
        gxp = 0.5 * c2 * (kappa + 2.0 + ct) - s2 * st
        gy  = -c2 * (kappa - 2.0 + ct)
        gyp = 0.5 * s2 * (kappa - 2.0 + ct) + c2 * st

    inv_sqrt_r = 1.0 / np.sqrt(r)
    dux_dx1 = C0 * inv_sqrt_r * (0.5 * ct * gx - st * gxp)
    duy_dx1 = C0 * inv_sqrt_r * (0.5 * ct * gy - st * gyp)
    return np.array([dux_dx1, duy_dx1])
```

---

##### (f) `build_q_ring(nodes, tip, r_in, r_out)`

**功能**: 构造交互积分所需的 q 权函数（环形平台函数）。

**算法**: 对每个节点计算到裂尖的距离 `r`:
- `r ≤ r_in` → `q = 1`
- `r_in < r < r_out` → `q = (r_out - r) / (r_out - r_in)`（线性衰减）
- `r ≥ r_out` → `q = 0`

```python
def build_q_ring(nodes, tip, r_in, r_out):
    """Nodal q-values: 1 inside r_in, 0 outside r_out, linear ramp between."""
    q = np.zeros(len(nodes))
    for i, node in enumerate(nodes):
        r = np.hypot(node[0] - tip[0], node[1] - tip[1])
        if r <= r_in:
            q[i] = 1.0
        elif r < r_out:
            q[i] = (r_out - r) / (r_out - r_in)
        else:
            q[i] = 0.0
    return q
```

---

#### 2.9.2 主函数（来自 guidence.md §H）

```python
def auxiliary_fields(r, theta, mu, kappa, mode='I'):
    """Williams unit-K stress and disp-gradient fields.
    Returns sig_aux (3,), du_aux_dx1 (2,)."""
    sr = np.sqrt(1.0 / (2.0 * np.pi * r)) if r > 1e-15 else 0.0
    c, s = np.cos(theta/2.0), np.sin(theta/2.0)
    c3, s3 = np.cos(3.0*theta/2.0), np.sin(3.0*theta/2.0)
    if mode == 'I':
        sig = sr * np.array([c*(1.0 - s*s3), c*(1.0 + s*s3), c*s*c3])
    else:
        sig = sr * np.array([-s*(2.0 + c*c3), s*c*c3, c*(1.0 - s*s3)])
    du_dx1 = _aux_disp_grad(r, theta, mu, kappa, mode)
    return sig, du_dx1


def interaction_integral(nodes, elements, u, C, Eprime, mu, kappa,
                         tip, q_nodal, crack_angle=0.0, mode='I', ngp=3):
    """I-integral domain form → K_mode = (E'/2)·I  (裂纹局部坐标系)."""
    Q = _rot(crack_angle); c, s = Q[0, 0], Q[0, 1]
    I_sum = 0.0
    for conn in elements:
        if np.all(q_nodal[conn] == 0):
            continue
        xy = nodes[conn]
        ue = u[np.ravel([(2*i, 2*i+1) for i in conn])]
        qe = q_nodal[conn]
        for xi, eta, w in gauss_2d(ngp):
            B, detJ, N, dN_xy = jacobian_B(xi, eta, xy)
            d_loc = Q @ np.array([N@xy[:,0]-tip[0], N@xy[:,1]-tip[1]])
            r, theta = np.hypot(*d_loc), np.arctan2(d_loc[1], d_loc[0])
            sig = _stress_to_local(C @ (B @ ue), c, s)
            G_loc = Q @ _fe_disp_grad(dN_xy, ue) @ Q.T
            d1, d2 = G_loc[0, 0], G_loc[1, 0]            # du_i/dx1
            sig_a, (a1, a2) = auxiliary_fields(r, theta, mu, kappa, mode)
            dq = Q @ (dN_xy @ qe)                        # [q,_1; q,_2]
            W_int = _voigt_dot(sig, _strain_from_stress(sig_a, C))
            # ⭐ 完整被积函数 —— 含剪切交叉项 σ12·a2 / σa12·d2。
            #    漏掉它们（早期版本的错误）K_I 偏差可达 -87%。
            P1 = sig[0]*a1 + sig[2]*a2 + sig_a[0]*d1 + sig_a[2]*d2 - W_int
            P2 = sig[2]*a1 + sig[1]*a2 + sig_a[2]*d1 + sig_a[1]*d2
            I_sum += (P1*dq[0] + P2*dq[1]) * detJ * w
    return 0.5 * Eprime * I_sum


def K_by_cod_extrapolation(nodes, u, tip, mu, kappa, face_pairs,
                           crack_angle=0.0, r_fit_max=None):
    """交叉验证: 由裂纹面相对位移外推 (K_I, K_II)。

    Δu2(r) = K_I ·(κ+1)/μ·√(r/2π)   (张开，局部 x2)
    Δu1(r) = K_II·(κ+1)/μ·√(r/2π)   (滑移，局部 x1)
    face_pairs 来自 mesh info['face_pairs']；拟合限制 r ≤ r_cap。
    """
    Q = _rot(crack_angle)
    r_v, kI, kII = [], [], []
    for r, lo, up in face_pairs:
        if r < 1e-12 or (r_fit_max and r > r_fit_max):
            continue
        du = Q @ (u[2*up:2*up+2] - u[2*lo:2*lo+2])
        fac = mu / (kappa + 1.0) * np.sqrt(2.0*np.pi/r)
        r_v.append(r); kII.append(fac*du[0]); kI.append(fac*du[1])
    if len(r_v) < 2:
        return 0.0, 0.0
    return np.polyfit(r_v, kI, 1)[-1], np.polyfit(r_v, kII, 1)[-1]
```

**`fracture.py` 完整导入列表**:
```python
import numpy as np
from element import jacobian_B
from quadrature import gauss_2d
```

---

### 2.10 `main.py` / `run.py` — 驱动与裂纹角扫描

**职责**: 单次分析 (`solve_sent`)、控制台报告 (`report_single`)、
裂纹角扫描 (`sweep_angles`)；`run.py` 提供 CLI。

**接口**:
```python
res = solve_sent(W=0.1, a=0.03, H=None, beta_deg=0.0,
                 E=200e9, nu=0.3, sigma=1e6, t=1.0, plane='stress',
                 r1=None, n_sectors=24, growth=1.35, n_transition=3,
                 face_bias=0.5, q_rings=((0.35, 0.85),),
                 save_plots=False)
# res: KI, KII, KI_all/KII_all(各 q 环), KI_cod, KII_cod, Kref,
#      mesh_info, quality, nodes, elements, tip_id, u

rows = sweep_angles(betas_deg, csv_path='K_vs_beta.csv',
                    png_path='K_vs_beta.png', **solve_kwargs)
```

**编排要点**:
1. **q 环跟随网格**: `r_in/r_out = 分数 × info['r_cap']`，积分域永远落在
   圆环渐变区内，与 `a`、β、细化程度无关；
2. **默认 3 个 q 环** → 域独立性检验免费获得（报告 spread %）；
3. **β 全程贯通**: `solve_sent` 将 `crack_angle=β` 传给两个提取器；
4. **手册参考解只在 β=0 适用**，且假设长条板（见 §5 第 7 条）；
5. 控制台输出使用 ASCII（`Pa*sqrt(m)`），避免 Windows GBK 控制台乱码。

**CLI** (`run.py`):
```bash
python run.py                      # 单次, β=0
python run.py --beta -20           # 斜裂纹
python run.py --sweep -30 30 5     # K(β) 扫描 → CSV + PNG
python run.py --height-factor 3    # H=3W（手册几何）
python run.py --n-sectors 32 --r1 0.001 --growth 1.25   # 细化
```

---

## 3. 跨模块依赖关系

```
run.py (CLI)
 └── main.py  (solve_sent / sweep_angles / report_single)
      ├── mesh.py          (generate_sent_mesh, mesh_quality)
      ├── material.py      (C_matrix, Eprime)
      ├── assembly.py      (assemble_K, top_traction, apply_fixed_bottom)
      │    └── element.py  (element_stiffness)
      │         └── quadrature.py (gauss_2d)
      ├── solver.py        (solve)
      ├── postprocess.py   (recover_stresses, plot_field, plot_mesh)
      │    ├── element.py  (jacobian_B)
      │    └── quadrature.py (gauss_2d)
      └── fracture.py      (interaction_integral, K_by_cod_extrapolation,
           │                build_q_ring)
           ├── element.py  (jacobian_B)
           └── quadrature.py (gauss_2d)
```

---

## 4. 实现顺序

| 步骤 | 文件 | 依赖 | 说明 |
|------|------|------|------|
| 1 | `__init__.py` | 无 | 包初始化 |
| 2 | `quadrature.py` | 无 | 无依赖，最底层 |
| 3 | `material.py` | 无 | 无依赖 |
| 4 | `element.py` | `quadrature` | 形函数 + 单元刚度 |
| 5 | `mesh.py` | 无 | 渐变太阳花网格（§2.5 + 算法文档） |
| 6 | `assembly.py` | `element` | COO 组装 + 滚支边界 |
| 7 | `solver.py` | 无 | 求解器封装 |
| 8 | `postprocess.py` | `element`, `quadrature` | 应力恢复 + 网格/云图绘制 |
| 9 | `fracture.py` | `element`, `quadrature` | SIF 提取（裂纹局部坐标系） |
| 10 | `main.py` + `run.py` | 全部 | solve_sent / sweep_angles / CLI |

---

## 5. 验证检查清单（含实测值）

参照 guidence.md §Validation checklist:

1. **补片测试**: 单单元均匀拉伸 → 常应力
2. **无裂纹板**: 移除裂纹后 `σ_yy = σ` 处处相等
3. **网格收敛**: 312 → 612 单元，`K_I` 变化 0.13 % → 已收敛
4. **域独立性**: 3 个默认 q 环 spread ≈ 0.4 %
5. **交叉验证**: COD 外推与交互积分 `K_I` 相差 ≈ 0.6 %（各 β 下 ~1 %）
6. **模式纯度**: β=0、H=3W 时 `K_II ≈ 1e-5·K_I`（≈0）；方板上的残余
   `K_II ≈ -0.055·K_I` 是短试样非对称约束的真实物理，不是误差
7. **参考解几何**: 手册 F≈1.66 假设长条板；方板收敛解 ≈ +3 %，
   H=3W 时 ≈ −1.5 % —— 对比时必须同几何
8. **斜裂纹扫描**: `--sweep -30 30 5` 平滑无网格失败；`K_I(β)` 在
   β≈+8° 附近达到峰值，`K_II(β)` 随 |β| 单调增长

---

## 6. 勘误与缺陷修复汇总（按时间）

| # | 位置 | 问题 | 修复 |
|---|------|------|------|
| E1 | guidence §A 旧 mesh 流程 | 结构化网格 + 节点加倍：裂尖分辨率不足、无裂纹面加密 | 整体替换为渐变太阳花算法（§2.5） |
| E2 | element.py | 缺少 `from quadrature import gauss_2d` | 补全导入 |
| E3 | main.py | `build_q_ring` 未定义 | 在 fracture.py 中实现并导入 |
| E4 | fracture.py | 辅助函数标记为 "guided exercise" | 按 §2.9.1 数学推导实现 |
| **E5** | fracture.py `interaction_integral` | **被积函数缺剪切交叉项** `σ12·∂u2ᵃ/∂x1` 等 4 项，`K_I` 偏差 −87 % | §2.9.2 完整 P1/P2 |
| **E6** | assembly.py `apply_fixed_bottom` | 固定罚因子 1e12 仅比刚度对角元高一个量级 → 支座柔度污染 K | `penalty = 1e8·max(diag K)` |
| **E7** | assembly.py 同上 | 底边全约束 u=v=0 抑制 Poisson 收缩 | 滚支 (v=0) + 中点单点锚定 (u=0) |
| **E8** | assembly.py `assemble_K` | 退化单元 DOF 重复时 `K[ix_] +=` 末写覆盖丢刚度 | COO 累加组装 |
| **E9** | 旧 morphed-rosette 网格 | 所有环参与圆→矩形 morph，全场畸变细长单元 | 圆环区 + 过渡带分离（§2.5） |
| **E10** | fracture.py 两个提取器 | 只支持水平裂纹（全局系） | 裂纹局部坐标系 + `crack_angle` 参数 |
