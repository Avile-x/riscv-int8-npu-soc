<div align="center">

<img src="assets/readme-hero.svg" alt="RISC-V INT8 NPU SoC：Ibex、4×4 脉动阵列与跨时钟域通信" width="100%">

# RISC-V INT8 NPU SoC

**从 INT8 矩阵计算到 RISC-V 软硬件协同的小型 SoC 设计。**

4×4 脉动阵列 · 裸机 MMIO · 异步 FIFO · 仿真与 FPGA 验证

![Stage: V1–V2 done, V3 RTL/sim](https://img.shields.io/badge/Stage-V1--V2%20done%2C%20V3%20RTL%2Fsim-2ea043?style=flat-square)
![RTL: SystemVerilog](https://img.shields.io/badge/RTL-SystemVerilog-2563eb?style=flat-square)
![CPU: Ibex](https://img.shields.io/badge/CPU-Ibex-334155?style=flat-square)
![Compute: INT8](https://img.shields.io/badge/Compute-INT8-0891b2?style=flat-square)

[项目概览](#overview) · [系统架构](#architecture) · [计算与接口](#design) · [开发路线](#roadmap) · [工具链](#toolchain) · [文档导航](#docs)

</div>

> [!NOTE]
> **当前公开内容包括 V2 的单时钟 SoC、16×16 量化全连接层与周期测量，以及 V3 的双时钟 SoC RTL 和仿真。** FIFO 形式验证和 FPGA 上板仍待完成。各阶段的完成情况见 [ROADMAP](docs/ROADMAP.md)。

<a id="overview"></a>

## 项目概览

这个项目将一个 4×4 INT8 脉动阵列接入 Ibex RISC-V 系统，由裸机程序提交矩阵乘任务、读取结果，并与 Python 参考模型逐项比对。单时钟版本直接连接 MMIO 与任务控制器，双时钟版本通过异步 FIFO 分离 CPU 与 NPU 时钟域。

测试会逐项比对矩阵结果，也检查逐拍数据流和任务在背压、复位时的行为。双时钟版本另外覆盖了不同时钟频率和相位下的命令与结果传输。

### 设计范围

| 层次 | 设计内容 | 主要验证问题 |
|---|---|---|
| **计算核** | 4×4 weight-stationary 脉动阵列，INT8 输入、32 位累加 | 数值是否一致，逐拍数据流是否符合规格 |
| **系统集成** | Ibex 裸机程序通过 MMIO 控制 NPU | 提交、忙状态、结果读取与确认是否一致 |
| **跨时钟域** | 命令与结果分别经过异步 FIFO | 背压、满空边界与复位是否导致丢失或错序 |
| **工作负载** | 一个 16×16 量化全连接层 | 分块、部分和合并与重新量化是否正确 |
| **FPGA 验证** | 上板运行并记录时序、资源与性能（待验证） | 计算开销和系统开销各占多少 |

当前范围不包含完整 CNN 推理、DMA/AXI 子系统或 Linux 驱动。完整阶段范围见 [ROADMAP](docs/ROADMAP.md)。

<a id="architecture"></a>

## 系统架构

下图为 **V3 的双时钟结构**。V2 先在同一时钟域内连接 MMIO 与任务控制器，V3 再加入命令和结果两个异步 FIFO。

```mermaid
flowchart LR
    subgraph CPU["CPU 时钟域"]
        SW["Ibex / 裸机程序<br/>分块 · 累加 · 比对"]
        MMIO["MMIO 寄存器<br/>操作数 · 提交 · 结果"]
        SW --> MMIO
    end

    subgraph CDC["跨时钟域接口 · V3"]
        CMD["异步命令 FIFO<br/>任务快照"]
        RES["异步结果 FIFO<br/>结果数据"]
    end

    subgraph NPU["NPU 时钟域"]
        CTRL["执行控制器<br/>一次执行一条命令"]
        ARRAY["4×4 INT8 脉动阵列<br/>weight-stationary"]
        CTRL -->|操作数与控制| ARRAY
        ARRAY -->|4×4 INT32 结果| CTRL
    end

    MMIO --> CMD --> CTRL
    CTRL --> RES --> MMIO

    classDef cpu fill:#eff6ff,stroke:#2563eb,color:#172554
    classDef cdc fill:#f0fdfa,stroke:#0f766e,color:#134e4a
    classDef npu fill:#f5f3ff,stroke:#7c3aed,color:#3b0764
    class SW,MMIO cpu
    class CMD,RES cdc
    class CTRL,ARRAY npu
```

[单时钟顶层](rtl/soc/ibex_npu_system.sv) · [双时钟顶层](rtl/soc/ibex_npu_dualclock_system.sv)

### 一次任务的处理过程

| 步骤 | CPU / 软件侧 | NPU / 接口侧 |
|:---:|---|---|
| 1 | 写入 16 个 A 元素和 16 个 B 元素 | MMIO 暂存操作数 |
| 2 | 提交任务 | 复制任务 ID 与 A、B。V2 忙时拒绝提交，V3 在命令 FIFO 满时拒绝 |
| 3 | 等待并查询结果 | 阵列执行一个 4×4 矩阵乘任务 |
| 4 | 逐项读取结果 | 输出 16 个 32 位结果，最后一项带 `last` 标记 |
| 5 | 每读一项就写 `RESULT_ACK` | 消费当前项。V2 在最后一项确认后可接受新任务 |

双时钟版本中，结果 FIFO 满时暂停写入。软件看到结果有效就逐项读取和确认，等整批结果到齐再读会堵住 FIFO。

<a id="design"></a>

## 计算与接口

### 计算核

一次硬件任务计算 `C = A × B`，其中 A、B 均为 4×4 矩阵，输出为 16 个 32 位结果。软件负责将更大的矩阵拆成多个任务，并合并部分和。

```text
C[i][j] = Σ(k=0..3) A[i][k] × B[k][j]
```

| 项目 | 设计约定 |
|---|---|
| 输入 | 有符号 INT8 |
| 累加与输出 | 32 位，首版不引入饱和运算 |
| 数据流 | weight-stationary，`PE(r,c)` 驻留 `B[r][c]` |
| PE 间传递 | 激活向东、部分和向南，每级寄存一拍 |
| 任务并发 | 单个在途任务 |
| 计算核复位 | 同步高有效，复位期间对外 `valid` 为 0 |

周期编号、权重装载、数据注入与结果捕获的时序见 [V1 阵列规格](docs/architecture/v1-array-spec.md)，实现见 `rtl/core/systolic_array_4x4.sv`，取舍见 [ADR-0002](docs/decisions/ADR-0002-v1-array-contract.md)。

### 从矩阵任务到网络层

当前工作负载是量化模型中的一个 16×16 全连接层。软件按以下步骤调用阵列并检查结果。

1. 按阵列大小拆分输入和权重。
2. 提交各分块任务，沿完整 K 维合并部分和。
3. 进行零点修正，加一次 bias，执行 ReLU 和重新量化。
4. 与独立 Python 参考结果逐项比较。

模型为 `hello_world_int8.tflite` 的第二层 `sequential/dense_1`（16×16、融合 ReLU、全整数 PTQ），来源版本和量化参数记录在 [设计说明](docs/design.md) 第 7 节。

<a id="roadmap"></a>

## 开发路线

| 阶段 | 目标 | 主要交付 | 状态 |
|:---:|---|---|:---:|
| **S0** | 工具链验证 | 最小 RTL、自检测试、仿真与综合入口 | 已完成 |
| **V1** | 独立计算核 | PE 与阵列、参考模型、逐拍测试、综合报告 | 已完成 |
| **V2** | 单时钟 SoC | Ibex 裸机基线、MMIO、真实网络层比对 | 已完成 |
| **V3** | 双时钟 SoC | 异步 FIFO、复位与背压测试 | RTL 与仿真完成，形式验证未运行 |
| **V4** | FPGA 验证 | 板卡配置、时序约束、资源与性能记录 | 未完成 |

<details>
<summary><strong>查看各阶段的验证重点</strong></summary>

- **S0**：除正常通过路径外，验证错误期望值和 X/Z 注入能使回归失败，失败退出码能传递到统一入口。
- **V1**：手算样例、单位阵、极值和固定种子随机向量逐元素一致；逐拍检查能够发现时序错误。
- **V2**：由真实 Ibex 裸机程序提交任务并读回结果，同时保留纯软件计算的周期基线。
- **V3**：仿真覆盖不同时钟比、非对齐相位、满空边界和在途复位。
- **V4**：区分阵列计算时间与端到端时间，记录测量条件，比较频率比与 FIFO 深度的影响。

完整设计约束、交付物与验收条件见 [docs/ROADMAP.md](docs/ROADMAP.md)。

</details>

<a id="toolchain"></a>

## 工具链

以下命令在 WSL2 Ubuntu 下运行。Verilator 用于主仿真，Icarus Verilog 用于四态检查。

| 工具 | 已用版本 | 用途 |
|---|---|---|
| Verilator | 5.032 | 主仿真 |
| Yosys | 0.52 | PE 与阵列综合 |
| Python | 3.14.4（WSL） | 整数参考模型、向量生成与结果检查 |
| Icarus Verilog | 14.0（Windows） | 四态仿真与 X/Z 注入测试 |

这些版本来自 [环境记录](env/tool_versions.txt)。四态检查可使用 PATH 中的 Icarus，或通过 `FOUR_STATE_IVERILOG` 指向 WSL 可访问的 Windows `iverilog.exe`。Ibex 版本与裸机交叉编译工具链已在 V2 固定，选型理由见 [ADR-0001](docs/decisions/ADR-0001-s0-toolchain.md)。

## 怎么跑

在仓库根目录运行。检查脚本用退出码 1 表示失败、2 表示超时、3 表示缺少工具或依赖。

- 首次跑 SoC 检查时，`check_ibex.py` 按 `deps/ibex.lock.json` 下载并校验依赖。它也会检查本机已有的 RISC-V 工具链版本。
- 模型导出需要 Python 3.14.4 以及 NumPy 2.5.4、tflite 2.18.0、FlatBuffers 25.12.19 和 ai-edge-litert 2.3.0。先执行下方的下载和导出命令。
- `check_v1.py all` 会跑全仓 Python 单测。相关用例还读取 `artifacts/model-probe/` 下的 `hello_world_int8.tflite`、`LICENSE`，以及 `build/export/` 下的导出包（用 `export_dense1.py` 生成）。缺少这些文件会跳过用例，回归会判失败。仅做 V1 综合时可运行 `check_v1.py synth`。

```bash
python3 scripts/check_smoke.py sim     # S0：计数器二态仿真
python3 scripts/check_smoke.py sim4    # S0：四态 X/Z 注入
python3 scripts/check_pe.py sim        # 单 PE 逐拍对拍
python3 scripts/check_array.py sim     # 4×4 阵列，1009 例对拍
python3 scripts/check_v1.py synth      # 分别综合 PE 和阵列

# V2：单时钟 SoC
python3 scripts/check_ibex.py all      # Ibex 裸机基线 + 两条负路径
python3 scripts/check_mmio.py all      # NPU MMIO 单元 + 系统对拍
python3 scripts/fetch_model.py --fetch
python3 scripts/export_dense1.py
python3 scripts/check_export.py
python3 scripts/check_layer.py         # 真实层集成（16×16 分块）
python3 scripts/check_timing.py        # 周期测量

# V3：双时钟
python3 scripts/check_fifo.py all      # 异步 FIFO：仿真、四态、综合、变异
python3 scripts/check_cdc.py all       # 双时钟桥与系统
```

<a id="docs"></a>

## 文档导航

| 文档 | 内容 |
|---|---|
| [阶段计划](docs/ROADMAP.md) | S0–V4 的范围、检查项与完成情况 |
| [工具链选型](docs/decisions/ADR-0001-s0-toolchain.md) | 开发环境的选择理由与验证范围 |
| [V1 阵列规格](docs/architecture/v1-array-spec.md) | 数值、接口、PE 映射与逐拍时序 |
| [V1 阵列设计决策](docs/decisions/ADR-0002-v1-array-contract.md) | 阵列映射方案与取舍 |
| [设计说明](docs/design.md) | 分层、阵列映射、MMIO 协议、FIFO 与复位的取舍 |
| [本地环境记录](env/tool_versions.txt) | 工具版本、开发环境与调用方式 |

### 部分文件与目录

```text
.
├── README.md
├── assets/
│   └── readme-hero.svg                    # 首页横幅
├── docs/
│   ├── ROADMAP.md                         # 阶段计划
│   ├── design.md                          # SoC 设计说明
│   ├── architecture/
│   │   └── v1-array-spec.md               # V1 阵列规格
│   └── decisions/                         # 设计决策
└── env/
    └── tool_versions.txt                  # 本地环境记录
```

<details>
<summary><strong>代码目录</strong></summary>

| 目录 | 内容 |
|---|---|
| `rtl/core/` | PE、阵列与公共类型 |
| `rtl/soc/` | MMIO、系统顶层与结果适配 |
| `rtl/cdc/` | 异步 FIFO 与跨域接口 |
| `tb/` | 计算核、MMIO 与 SoC 自检测试 |
| `model/`、`vectors/` | Python 参考模型与确定性向量 |
| `sw/` | 裸机启动代码、链接脚本与自检程序 |
| `scripts/` | 向量生成、检查与回归入口 |

</details>

## 参考项目

- [lowRISC Ibex](https://github.com/lowRISC/ibex)：V2 引入的 RISC-V CPU 核，版本锁在 `deps/ibex.lock.json`。
- [TensorFlow Lite Micro](https://github.com/tensorflow/tflite-micro)：量化网络层的数据来源。

## 许可

本项目采用 [MIT License](LICENSE)。

引用的第三方组件遵循其原有许可，清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

<div align="right">

[返回顶部 ↑](#risc-v-int8-npu-soc)

</div>
