# LithoSim 嵌入式伺服固件（RISC-V 定点实现）

把 `lithosim_core/control.py` 里验证过的伺服算法（PID + 速度规划 S 曲线 +
质量/阻尼前馈）重写成 **纯整数 C99 固件**，交叉编译成 RISC-V 裸机汇编，在
`D:\Code\RISC-V-Emu` 模拟器的解释器与 JIT 两种模式下运行，并逐字节比对输出。

## 结论

| 项目 | 结果 |
| --- | --- |
| 固件指标（10000 周期 = 40 ms，每周期 4 µs） | 最大误差 **0.151 nm**，RMS **0.096 nm**，峰值推力 163.40 N |
| Python 浮点参考（同一时间窗） | 最大误差 0.142 nm，RMS 0.106 nm |
| C 与 Python 的位置曲线偏差 | ≤ 0.258 nm；参考轨迹偏差 ≤ 0.057 nm |
| 交叉编译 | `riscv-none-elf-gcc`，`pid_test.s` 2925 行，镜像 9943 字节 |
| 模拟器验证 | interp 与 JIT **输出与宿主机逐字节一致**（4692 字节），`checksum=0x825d07a8a3199200` |
| 浮点依赖 | 无 `<math.h>`、无 `float`/`double`；ELF 无任何未定义符号，不链接 libgcc/crt0，也没有软浮点辅助函数 |
| 交付物 | `docs/exec_flow.gif`（10 s 汇编执行流）、`docs/error_curve.png`、4 张终端截图 |

## 1. 目录结构

```
embedded/
  include/fxmath.h          整数 sin/cos(BAM)、tanh 查表、64 位除法/开方
  include/pid_control.h     PID、S 曲线、前馈的全部定点约定
  include/servo_sim.h       被控对象 + 扰动 + 10000 周期基准
  include/tanh_table.h      257 点 Q15 tanh 表（由 tools/gen_tanh_table.py 生成）
  include/platform.h        宿主机 / 裸机两套 I/O 定义的开关
  src/fxmath.c              整数超越函数实现
  src/pid_control.c         控制核心（无任何浮点）
  src/servo_sim.c           被控对象、摩擦力、7 Hz 扰动、误差统计
  src/console.c             自写十进制/十六进制打印 + 带缓冲 putc
  src/main.c                基准入口：每 100 周期打印一行 + 汇总行
  src/start_rv32.s          RISC-V 裸机启动代码（设置 sp、清 bss、调 main）
  link.ld                   裸机链接脚本
  build.ps1                 一键构建 + 安装测试用例 + 双模式校验
  tools/merge_asm.py        把 6 个模块的 .s 合并成单文件 pid_test.s
  tools/gen_tanh_table.py   生成 tanh 表
  tools/compare_python.py   C 固件 vs Python 参考模型逐点对比
  tools/make_report_assets.py 生成误差曲线图与终端截图
  tools/make_trace_animation.py 从模拟器指令 trace 渲染 10 s 执行流动画
  out/                      host_stdout.txt（参考输出）、pid_test.s、对比 CSV
  docs/                     交付图片
```

## 2. 定点数设计

真实 MCU 没有 FPU，`float` 会退化成 libgcc 的软件浮点（每次运算上百周期）。
因此全部状态量都是整数，单位在编译期固定：

| 物理量 | 类型 | 格式 | 1 LSB 等于 |
| --- | --- | --- | --- |
| 时间 | `int64_t` | Q16 周期 | 4 µs / 65536 = 61 ps |
| 位置 | `fx_pos_t` | Q17 nm | 2⁻¹⁷ nm = 7.45e-12 m |
| 位置累加器 | `int64_t` | Q18 nm | 2⁻¹⁸ nm（让 `0.5·a` 项可精确表示） |
| 速度 | `fx_vel_t` | Q17 nm/周期 | 1.907e-9 m/s |
| 加速度 | `fx_acc_t` | Q17 nm/周期² | 4.768e-4 m/s² |
| 力 | `fx_force_t` | Q20 N | 0.954 µN |
| 相位 | `uint32_t` | BAM，整圈 2³² | 相位回绕免费 |

几个关键取舍：

* **位置累加器用 Q18。** 梯形积分 `x += v + a/2`（以周期为单位）在 Q17 下
  `a/2` 会被截断，10000 步累积成可见偏置；Q18 下该项是整数，积分精确。
  PID 拿到的是 `x << 1`。
* **相位用二进制角（BAM）。** `servo_profile_eval()` 直接用
  `phase = (t_q16 * inv_ta_q56) >> 25` 得到 32 位相位，省掉一次除法；代价是
  `inv_ta_q56 = 2⁵⁶ / ta_q16` 必须用 56 位精度，早期用 Q40 版本（截断到 958）
  造成的 5.4e-4 相位误差会把 120 µm 的斜坡项放大成 0.1 µm 的轨迹错误。
* **正弦是 7 项泰勒级数**（到 x¹⁵，Q30，四舍五入除法），整圈误差 < 1e-9；
  `tanh` 用 257 点 Q15 查表 + 线性插值（误差 ≈5e-5），足够 0.004 N 的摩擦项。
* **不链接 libgcc。** 64 位除法会引入 `__udivdi3`，所以固件自带
  `fx_udivmod64()` 长除法，十进制打印和牛顿开方都走它；`-ffreestanding
  -fno-builtin`，镜像中 0 个软浮点符号。
* **缩放一律四舍五入。** `fx_shift_round()` 做 half-away-from-zero；如果所有
  定点乘积都截断，每项都有单向 ≤0.5 LSB 的偏置，累加后就是几 nm 的跟踪偏移。

## 3. 算法

**S 曲线**（与 `SCurveProfile` 同式，`ta` 为加/减速时间，`ω = πt/ta`）：

```
加速段 0..ta :  x = vp·t − (vp·ta/2π)·sin(ω)
               v = (vp − vp·cos(ω))/2
               a = (vp·π/(2ta))·sin(ω)
匀速段       :  x = vp·t1/2 + vp·(t−t1)      v = vp
减速段       :  x = D − vp·ta/2 + vp·u + (vp·ta/2π)·sin(ω),  u = t−t1
```

`t1 = move − ta`，`D`=0.35 m、`vp`=0.6 m/s、`ta`=70 ms，减速末端 80 ms 用于
稳定，与 Python 的 `move_time=0.65333 s`、`total=0.73333 s` 完全一致。

**PID**：`e = x_ref − x`，`ff = m·a_mid + c·v_mid`（用**半步提前**的参考，
抵消数字-模拟执行器的零阶保持滞后），`u = ff + kp·e + kd·ė + ki·∫e`，
输出饱和 ±600 N。抗积分饱和：积分量夹到 ±2e-6 m·s；误差进 PID 前夹到
±256 nm（放大器早于该值保护，同时保证 32×64 乘积不溢出）；`ki` 乘积另有
3.3e13 上限。

**被控对象**（镜像 `simulate_stage()`）：

```
u_total = u_cmd + 0.012·sin(2π·7t) + 0.004·tanh(v/0.01)   # 7 Hz 扰动 + 摩擦
a       = (u_total − c·v) / m_plant                       # m_plant = 12.0024 kg (+0.02%)
x      += v + a/2 ;  v += a                               # 梯形积分
```

误差在**采样时刻**（周期边界）计算，再让对象前进，与 Python 的采样约定一致；
`pos` 列打印的是该采样时刻的位置，所以 `pos + err = target` 恒成立。

## 4. 构建与运行

```powershell
# 一键：宿主机构建 → RISC-V 汇编 → 链接 → 安装到模拟器 → 双模式校验
cd D:\Code\LithoSim\embedded
pwsh -File build.ps1                # 加 -SkipEmulator 只出镜像

# 只要宿主机版本
gcc -std=c99 -O2 -Wall -Wextra -I include src/*.c -o build/servo_host.exe
.\build\servo_host.exe
```

RISC-V 侧（`build.ps1` 内部实际执行）：

```powershell
riscv-none-elf-gcc -std=c99 -O2 -march=rv32ima_zicsr -mabi=ilp32 `
    -mcmodel=medany -mno-relax -msmall-data-limit=0 -ffreestanding `
    -fno-builtin -fno-stack-protector -DSERVO_BARE_METAL -I include `
    -S src/fxmath.c -o build/asm/fxmath.s     # 每个模块一次
python tools/merge_asm.py --out build/pid_test.s start=src/start_rv32.s ...
riscv-none-elf-as -march=rv32ima_zicsr -mabi=ilp32 -o build/pid_test.o build/pid_test.s
riscv-none-elf-ld -m elf32lriscv --no-relax -T link.ld -o build/pid_test.elf build/pid_test.o
riscv-none-elf-objcopy -O binary build/pid_test.elf build/pid_test.bin
```

`merge_asm.py` 会把各模块的 `.attribute`/`.file` 去掉、给 `.L*` 局部标签加
模块前缀——否则把多个 `.s` 拼成一个文件时标签重名（且汇编器要求
`.attribute` 出现在任何指令之前）。

模拟器侧：

```powershell
cd D:\Code\RISC-V-Emu
.\build\rv32emu.exe tests\bin\pid_control.bin              # 解释器
.\build\rv32emu.exe --jit tests\bin\pid_control.bin        # JIT
python tests\run_tests.py                                  # 全套件（含 pid_control）
```

## 5. 输出格式

前 3 行是表头，之后每 100 个周期一行 CSV，最后两行是轨迹时长与汇总：

```
LithoSim fixed-point servo benchmark (integer PID)
plant: m=12.0024kg c=6Ns/m, 10000 cycles x 4us = 40.000ms
step,time_us,target_nm_milli,pos_nm_milli,err_nm_milli,force_un
0,0,0,0,0,17166
100,400,6444,6621,17,2777531
...
9900,39600,5337435915,5337435824,90,160316991
PROFILE move_us=653333 total_us=733333
PID_SUMMARY steps=10000 time_us=40000 max_err_nm_milli=151 rms_err_nm_milli=96 force_peak_un=163395158 checksum=0x825d07a8a3199200
```

单位是 milli-nm（0.001 nm）与 µN，整数打印——刻意避开 `printf` 的浮点格式，
保证宿主机与裸机输出逐字节相同。`checksum` 是所有 10000 个周期 `(err, force)`
的 FNV-1a，任何一位偏差都会变。

## 6. 三级验证

1. **宿主机 C vs Python**（`python embedded/tools/compare_python.py`）

   | 指标 | C 固件 | Python |
   | --- | --- | --- |
   | 采样点 max\|e\| | 0.1400 nm | 0.1423 nm |
   | 采样点 RMS | 0.0963 nm | 0.1059 nm |
   | 全周期 max\|e\|（固件汇总） | 0.1510 nm | 0.1423 nm |
   | 全周期 RMS | 0.0960 nm | 0.1059 nm |
   | 峰值推力 | 163.3924 N | 163.3938 N |
   | 参考轨迹偏差 | ≤ 0.0574 nm | — |
   | 位置偏差 | ≤ 0.2584 nm | — |

   RMS 差 0.01 nm、峰值差 0.009 nm：来自定点量化与积分器离散化的差别
   （Python 用 `0.5a·dt²` 浮点累加，固件用 Q18 精确累加），量级远小于
   0.14 nm 的工艺指标。

2. **模拟器解释器 vs 宿主机**：同一份 `pid_test.bin` 输出 4692 字节与
   `tests/expected/pid_control_stdout.txt` 逐字节相同。

3. **JIT vs 解释器**：同样 4692 字节相同，`checksum` 相同。

> 说明：JIT 在本工作负载上比解释器**慢约 50 倍**（62.7 s vs 1.20 s），
> 因为每次进入 `servo_sim_step` 都要做一次基本块翻译/失效检查，而这里每个
> 基本块平均只执行一次。JIT 在此的价值是语义交叉验证，不是性能演示。

## 7. 模拟器侧改动（`D:\Code\RISC-V-Emu`）

* `tests/run_tests.py` 新增用例 `pid_control`：从
  `tests/expected/pid_control_stdout.txt` 读期望输出，interp/JIT 都做
  **逐字节**比较，超时放宽到 120 s / 300 s；输出只打印一行摘要，避免把
  105 行 CSV 刷屏；失败时定位到第一个不同的字节。
* `src/main.c` 新增指令级 trace：`--trace-log FILE`、`--trace-skip N`、
  `--trace-count N`（0 表示不限）、`--trace-regs`（附带 32 个寄存器），
  每行 `"%08x"`，用于生成执行流动画。

## 8. 交付物

| 文件 | 内容 |
| --- | --- |
| `docs/exec_flow.gif` | 10.0 s / 200 帧：第 5000 个伺服周期的 20 个周期窗口内逐条执行的 RISC-V 汇编（高亮当前指令、寄存器变化、跟踪误差与误差曲线游标） |
| `docs/exec_flow_frame.png` | 同一动画的封面帧 |
| `docs/error_curve.png` | 三联图：C vs Python 误差曲线、两者偏差、推力与参考位置 |
| `docs/shot_host_run.png` | 宿主机编译 + 运行 |
| `docs/shot_rv32_interp.png` | 模拟器解释器运行 |
| `docs/shot_rv32_jit.png` | 解释器与 JIT 的汇总行对照 |
| `docs/shot_test_suite.png` | `python tests\run_tests.py` 全套件结果 |

重新生成：

```powershell
cd D:\Code\LithoSim\embedded
D:\Python311\python.exe tools\make_report_assets.py       # 误差曲线 + 截图
D:\Python311\python.exe tools\make_trace_animation.py     # 10 s 执行流动画
```

动画需要模拟器先导出整段 trace（生成一次即可，约 30 M 行 / 257 MB）：

```powershell
cd D:\Code\RISC-V-Emu
.\build\rv32emu.exe --trace-log build/full_trace_pc.txt tests\bin\pid_control.bin > $null
```

`make_trace_animation.py` 会流式扫描这份 trace，找到 `servo_sim_step` 的
第 5000 次进入点，再以 `--trace-regs` 重跑一小段窗口，然后用
`riscv-none-elf-objdump` 反汇编标注函数与符号。

## 9. 已知差异与限制

* 基准只覆盖 40 ms（10000 个周期）——这是任务要求的时间窗；完整 0.35 m 移动
  为 733.333 ms（`PROFILE` 行给出），Python 结束态误差 0.14 nm 量级。
* 固件误差与 Python 差 0.01 nm 量级，属于实现差异而非算法差异：两者都受
  同样 7 Hz 扰动与摩擦项，轨迹形状一致（图示见 `docs/error_curve.png`）。
* 定点开方 `fx_isqrt64()` 只在统计 RMS 时使用，不在控制回路里；控制回路
  每周期只做乘加、一次 32 位除法（相位）与若干移位。
* 中断/编码器接口、PWM 输出等真实硬件抽象层不在本次范围内；`platform.h`
  只是把 `exit`/`write` 换成 `ecall`（a7=93 / a7=64）。

## 10. 复现清单

```powershell
cd D:\Code\LithoSim\embedded
pwsh -File build.ps1                                   # 构建 + 双模式验证
cd D:\Code\LithoSim; python embedded\tools\compare_python.py
cd D:\Code\RISC-V-Emu; python tests\run_tests.py
```
