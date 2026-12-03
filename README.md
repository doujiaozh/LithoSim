[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24719704.svg)](https://doi.org/10.5281/zenodo.24719704)
[![Bilibili](https://img.shields.io/badge/Bilibili-%E8%A7%82%E7%9C%8B%E8%A7%86%E9%A2%91-blue)](https://b23.tv/6Aaji7S)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24719704.svg)](https://doi.org/10.5281/zenodo.24719704)
[![Bilibili](https://img.shields.io/badge/Bilibili-%E8%A7%82%E7%9C%8B%E8%A7%86%E9%A2%91-blue)](https://b23.tv/6Aaji7S)

# LithoSim — 全链路半导体光刻仿真引擎（教学/科研缩比模型）

LithoSim 是一个完全由 **Python + NumPy** 实现的轻量光刻仿真框架，覆盖从
DUV 空间像、EUV 多层膜、光刻胶显影/OPC 到双工件台纳米伺服的四段链路。
它刻意保持“零商业软件依赖”，用可读的数值方法复现光刻中的核心物理趋势，
适合教学、算法原型和 OPC/控制联合演示；它不是经过产线标定的商业 OPC
引擎。

> 目标验收命令：`python lithosim.py --target line --width 100nm`

---

## 1. 快速开始

在 `D:\Code\LithoSim` 下执行：

```powershell
# 安装依赖（若环境已具备 numpy/matplotlib/pytest 可跳过）
python -m pip install -r requirements.txt

# 可选：安装为 editable 包，之后可用 `lithosim` 或 `python -m lithosim_core`
# python -m pip install -e .

# 默认：四个模块全部运行，生成 PNG/CSV/NPY 到 results/
python lithosim.py --target line --width 100nm

# 只跑 DUV 空间像 + 光刻胶 + OPC
python lithosim.py --module litho --target line --width 100nm --grid 512

# 只跑 EUV 多层膜反射率
python lithosim.py --module euv --angle-max 60 --bilayers 40

# 只跑双工件台伺服
python lithosim.py --module control --distance 350mm --vmax 0.6

# 指定输出目录
python lithosim.py --module all --target contact --width 100nm `
    --outdir results_accept

# 测试
python -m pytest -q
```

`lithosim.py` 会显式把项目根目录加入 `sys.path`，因此在当前 Python 发行版
启用了 `safe_path` 时也能直接运行。

---

## 2. 项目结构

```text
D:\Code\LithoSim
├─ lithosim.py                  # CLI 入口（python lithosim.py ...）
├─ lithosim_core/
│  ├─ __init__.py               # 公共 API 与版本号
│  ├─ __main__.py               # 包入口（安装后 python -m lithosim_core）
│  ├─ optics.py                 # 模块一：Abbe + FFT 角谱空间像
│  ├─ euv_mirror.py             # 模块二：Mo/Si 多层膜 TMM
│  ├─ resist_opc.py             # 模块三：阈值显影 + 边缘 OPC
│  ├─ control.py                # 模块四：S 曲线 + PID + 前馈伺服
│  ├─ plotting.py               # 2D/3D matplotlib 出图
│  └─ cli.py                    # argparse 命令行与结果落盘
├─ tests/
│  ├─ test_optics.py
│  ├─ test_euv_mirror.py
│  ├─ test_resist_opc.py
│  ├─ test_control.py
│  └─ test_cli.py
├─ conftest.py                  # pytest 路径引导
├─ pyproject.toml               # 项目元数据、pytest 配置、console script
├─ requirements.txt
├─ results_accept/              # 默认验收运行输出（已生成）
└─ README.md
```

---

## 3. 模块一：DUV 空间像（`optics.py`）

### 3.1 物理模型

采用 **Abbe 部分相干成像**：把有效光源离散成若干点，每个点代表一个斜入
射平面波；掩膜频谱固定，光瞳在频域中随光源点平移，经过角谱传播后得到
该点产生的复振幅，最后按光源权重非相干叠加：

```text
I(x, y) = Σ_s w_s · | IFFT{ H(fx − s_x·NA/λ, fy − s_y·NA/λ)
                              · M(fx, fy) } |²
```

其中

```text
H(fx, fy) = circ(sqrt(fx² + fy²) / (NA/λ))
            · exp[i (kz − k0) Δz]
kz = 2π sqrt((n_immersion/λ)² − fx² − fy²)
```

- clear mask 归一化为强度 1.0；
- 支持 annular / conventional / dipole 光源；
- 支持离焦、NA、浸没介质折射率、像素尺寸和网格数；
- 掩膜边缘采用 **面积覆盖率抗锯齿**，可表达亚像素边缘，供 OPC 使用。

> 关键实现细节：必须平移光瞳函数，而不是对掩膜频谱做双线性插值。后者会
> 把 delta 频谱插值成多频分量，导致 clear field 不再是 1、CD 严重失真。
> 本项目的 `simulate_aerial_image` 使用解析的 `(fx − s_x·NA/λ)` 求值。

### 3.2 输入/输出

```python
from lithosim_core.optics import OpticalParameters, make_pattern, simulate_aerial_image

params = OpticalParameters(wavelength_nm=193.0, na=1.35,
                           grid_size=512, pixel_nm=2.0,
                           source_shape="annular", sigma=0.8, sigma_in=0.55)
pattern = make_pattern("line", 100.0, grid_size=512, pixel_nm=2.0)
aerial = simulate_aerial_image(pattern.transmission, params)

pattern.transmission   # 掩膜矩阵 (512, 512)，1=clear，0=opaque
aerial.intensity       # 空间光强矩阵 (512, 512)
aerial.contrast        # 对比度
aerial.cross_section() # 中心截线
```

支持的目标图形：

| `kind` | 掩膜 | 目标显影图形 |
|---|---|---|
| `line` | clear 背景上的暗线 | 中心 resist line |
| `contact` | clear 背景上的暗方块 | 中心 resist dot |
| `space` | dark 背景上的 clear trench | trench 外 resist 保留 |

---

## 4. 模块二：EUV 多层膜（`euv_mirror.py`）

### 4.1 TMM

对每一层使用特征矩阵：

```text
[ B ]   [ cos δ        −i sin δ / η ] [ 1 ]
[ C ] = [ −i η sin δ    cos δ       ] [ η_sub ]
δ = 2π n d cosθ / λ
η_s = n cosθ,   η_p = n / cosθ
r = (η_0 B − C) / (η_0 B + C)
R = |r|²,   φ = arg(r)
```

时间约定为 `exp(−iωt)`，所以非对角元取 `−i`；若取 `+i`，会得到 `R > 1`
的非物理结果。复数折射率采用 `n + i k`，并用 `Im(n cosθ) > 0` 选择
passive branch。

默认结构（从入射侧到基底）：

```text
Ru cap 2.0 nm
[ Si 4.1 nm / Mo 2.8 nm ] × 40
Si substrate
```

材料常数取 13.5 nm 附近的常见值：

```text
Mo: 0.9238 + 0.0064i
Si: 0.9993 + 0.0018i
Ru: 0.8868 + 0.0169i
```

### 4.2 API 与输出

```python
from lithosim_core.euv_mirror import EUVStack

stack = EUVStack(bilayers=40)
angle_scan = stack.scan_angles(0.0, 60.0, 181)
wave_scan  = stack.scan_wavelength(12.5, 14.5, 241)

angle_scan.reflectivity_s      # s 偏振 R(θ)
angle_scan.reflectivity_p      # p 偏振 R(θ)
angle_scan.phase_s_deg         # 反射相位
wave_scan.peak_wavelength_nm   # Bragg 峰
angle_scan.to_csv("euv.csv")
```

默认结果：`R(0°) ≈ 0.7444`，Bragg 峰约 `13.483 nm`，10° 时
`R_s ≈ 0.5219`、`R_p ≈ 0.4202`；角度增大后反射率快速下降，符合多层膜
Bragg 条件随入射角蓝移的物理趋势。

---

## 5. 模块三：显影与 OPC（`resist_opc.py`）

### 5.1 阈值显影

正胶：`resist = (I < threshold)`；负胶：`resist = (I >= threshold)`。
可选 Gaussian latent blur：

```python
from lithosim_core.resist_opc import ResistParameters, develop

resist = develop(aerial.intensity,
                 ResistParameters(threshold=0.35, diffusion_sigma_nm=0.0),
                 pixel_nm=params.pixel_nm)
```

### 5.2 亚像素边缘测量

在中心截线上对 `I(x) = threshold` 做线性插值，得到左右边缘 `x_left`、
`x_right`，CD = `x_right − x_left`。接触孔则分别沿 x/y 中心线测量，取
`sqrt(CD_x · CD_y)`。

### 5.3 边缘偏置 OPC

阻尼定点迭代：

```text
edge_mask ← edge_mask + gain · (edge_target − edge_printed)
```

- line / space：左右边缘独立修正；
- contact：x/y 半宽独立修正；
- 带最小线宽、视场边界和最大迭代次数保护；
- 记录每次迭代的 mask 宽度、printed CD、误差和边缘位置；
- 若最终迭代劣于历史最优，返回历史最优结果。

```python
from lithosim_core.resist_opc import run_opc

result = run_opc(pattern, params, max_iter=8, tolerance_nm=0.75)
print(result.final_cd_nm, result.final_error_nm, result.converged)
```

默认 512/2 nm、100 nm line：未校正 `102.52 nm`，2 次迭代后 `99.87 nm`
（误差 `−0.13 nm`）；256 网格下 `97.54 → 99.97 nm`。
space 同样支持 OPC：256/2 nm 下 `90.08 → 99.67 nm`（3 次迭代，误差 `−0.33 nm`）。

---

## 6. 模块四：双工件台伺服（`control.py`）

### 6.1 参考轨迹

jerk-limited S 曲线，加速段速度：

```text
v(t) = 0.5 · v_peak · (1 − cos(π t / T_a))
```

因此加速度在加速段两端为零、jerk 有限；支持加速—匀速—减速—停留，
短行程自动退化为三角形速度曲线。默认 350 mm、0.6 m/s、Ta=70 ms，
峰值加速度约 13.46 m/s²。

### 6.2 控制器

```text
F = feedforward_scale · (m·a_ff + c·v_ff + k·x_ff)
    + kp·(x_ref − x) + kd·(v_ref − v) + ki·∫(x_ref − x)dt
```

- 前馈使用中点参考预览，补偿数字控制的零阶保持；
- 积分项限幅；
- 力限幅 600 N；
- 被控对象质量可加入 `model_error_fraction` 失配；
- 默认扰动为 7 Hz 力纹波 + 速度相关摩擦；
- 积分采用精确常加速度更新
  `x += v·dt + 0.5·a·dt²`，避免一阶 Euler 的伪位置滞后。

```python
from lithosim_core.control import SCurveProfile, simulate_stage

result = simulate_stage(SCurveProfile(distance_m=0.35), dt_s=4e-6)
print(result.max_abs_error_nm, result.rms_error_nm, result.within_spec)
```

默认全行程：`max |error| = 0.388 nm`，RMS `0.138 nm`，满足 `< 1 nm`。

---

## 7. CLI 与输出文件

```powershell
python lithosim.py --target line --width 100nm
```

主要参数：

| 参数 | 含义 | 默认 |
|---|---|---|
| `--module` | `all/litho/euv/control` | `all` |
| `--target` | `line/contact/space` | `line` |
| `--width` | 目标 CD，支持 `100nm`、`0.1um`、`350mm` | `100nm` |
| `--grid` | 网格边长（偶数 ≥32） | `512` |
| `--pixel` | 像素 nm | `2.0` |
| `--na` / `--n-immersion` | 投影 NA / 浸没介质 | `1.35/1.44` |
| `--source` / `--sigma` / `--sigma-in` | 照明 | annular/0.8/0.55 |
| `--threshold` | 光刻胶阈值 | `0.35` |
| `--max-iter` / `--tolerance` | OPC 迭代/收敛阈值 | `8/0.75nm` |
| `--no-opc` | 跳过 OPC | off |
| `--bilayers` / `--angle-max` | EUV 层数/最大角 | `40/60` |
| `--distance` / `--vmax` / `--control-dt` | 伺服行程/速度/采样 | 350mm/0.6/4µs |
| `--outdir` | 输出目录 | `results` |
| `--no-plots` / `--show` / `--quiet` | 出图/显示/静默 | 写 PNG/不显示/详细 |

`--module all` 输出（默认目录 `results/`）：

```text
mask.npy                          # 最终掩膜（OPC 后）
target.npy                        # 理想显影目标
aerial_intensity.npy              # 空间像强度
resist.npy                        # 显影结果（0/1）
litho_cross_section.csv           # x, intensity, resist
euv_reflectivity_vs_angle.csv     # R_s/R_p/phase vs angle
euv_reflectivity_vs_wavelength.csv
euv_scan.npz
control_error.csv                 # t, target, pos, error, vel, force
lithography_2d.png                # mask/aerial/resist/cross-section
target_vs_resist.png              # 目标图 / 显影图 / 一致度图
aerial_3d.png                     # 3D 空间像
euv_reflectivity.png              # R/phase vs angle + R vs wavelength
control_error.png                 # 位置/速度/误差/力
overview.png                      # 一页总览
```

---

## 8. 验收结果

以下为默认参数（512×512，2 nm 像素，193 nm，NA 1.35，annular σ=0.8/0.55，
40 层 Mo/Si，350 mm 行程，4 µs 采样）的一次运行结果：

| 模块 | 指标 | 结果 |
|---|---|---|
| DUV + OPC | 目标 / 初始 / OPC CD | 100.00 / 102.52 / **99.87 nm** |
| DUV + OPC | CD 误差 / 迭代 | **−0.13 nm** / 2 次，收敛 |
| EUV | R(0°) / Bragg 峰 | **0.7444** / **13.483 nm** |
| EUV | 10° R_s / R_p | 0.5219 / 0.4202 |
| 伺服 | max / RMS 误差 | **0.388 nm** / 0.138 nm |
| 伺服 | < 1 nm 规范 | **PASS** |
| 测试 | pytest | **37 passed** |

图中已包含：目标显影图、实际显影图、2D 空间像、3D 空间像、EUV 反射率/
相位曲线、伺服位置/速度/误差/力曲线。

---

## 9. 测试

```powershell
python -m pytest -q
```

覆盖：

- clear mask 归一化、光源权重、掩膜/目标几何、空间像暗线中心、离焦对比度
  下降、坐标与参数校验；
- EUV 的 R(0)、R≤1、角度衰减、Bragg 峰、s/p 差异、CSV 往返；
- 正/负胶、扩散、亚像素边缘、CD 测量、line/space/contact OPC 收敛、非法参数；
- S 曲线端点/连续性/三角形退化、闭环 <1 nm、PID 符号、参数校验；
- CLI 单位解析、默认值、四模块输出文件、PNG 签名、错误码。

> 测试中的 OPC/CLI 用例使用 128/256 网格以缩短时间；验收图使用 512 网格。

---

## 10. 适用边界

这是一个**缩比、标量、薄掩膜**模型，明确不包含：

- 矢量成像/偏振像差、严格电磁掩膜（RCWA/FDTD）；
- 光刻胶的化学放大、扩散/淬灭动力学、后烘与刻蚀；
- 真实 EUV 光源的带宽、镜面粗糙度与热变形；
- 工件台的多体柔性模态、编码器噪声、线圈非线性；
- 与产线数据标定的 OPC 模型。

因此它适合验证算法链路和教学演示，不能直接用于工艺签核。若要扩展，
优先替换：`optics.py` 的标量传递函数 → 矢量 Hopkins；`resist_opc.py`
的 CTM → 标定后的 SOCS/ANN 模型；`control.py` 的刚体 → 柔性多体模型。

---

## 11. 参考

- J. W. Goodman, *Introduction to Fourier Optics*（角谱/傅里叶光学）。
- M. Born & E. Wolf, *Principles of Optics*（多层膜特征矩阵）。
- H. J. Levinson, *Principles of Lithography*（部分相干成像与 OPC 概念）。
- CXRO/Henke 数据库（EUV 光学常数；本项目使用固定近似值）。
