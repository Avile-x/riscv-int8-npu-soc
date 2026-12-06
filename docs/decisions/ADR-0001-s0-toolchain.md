# ADR-0001：S0 工具链选择

- 日期：2026-10-27
- 状态：已采纳，S0 已验证

## 背景

开发机是 Windows，已有 WSL2 Ubuntu。S0 用一个 8 位计数器验证仿真、综合和脚本退出码。

## 备选方案

| 方案 | 优点 | 代价 |
|---|---|---|
| WSL：Verilator + Yosys | 主仿真与综合在同一 shell 下执行，便于编写统一脚本 | Windows 侧的四态仿真器仍需跨环境调用 |
| Windows：Icarus / Questa + 另行配置综合工具 | 可复用现有仿真器 | 需要补充综合工具，并维护对应的路径和命令配置 |

## 决策

在 WSL 中运行构建和回归，主仿真与综合共用一套 shell 环境。

- 系统：WSL2 Ubuntu 26.04.1 LTS，x86_64，bash。
- 主仿真器：Verilator 5.032。
- 综合工具：Yosys 0.52。
- 脚本解释器：Python 3.14.4，统一使用 `python3` 命令。
- 四态仿真使用 Windows 上的 Icarus Verilog 14.0，脚本用 `wslpath` 转换路径。
- FPGA 厂商工具在 V4 阶段按板卡选择。

[完整工具版本](../../env/tool_versions.txt)

## 影响与验证

S0 已跑过普通仿真、X/Z 注入、错误期望值和综合。从仓库根目录运行以下命令。

```bash
python3 scripts/check_smoke.py sim
python3 scripts/check_smoke.py sim4
python3 scripts/check_smoke.py synth
```

Windows 版 Icarus 的安装位置可通过 `FOUR_STATE_IVERILOG` 指定。
