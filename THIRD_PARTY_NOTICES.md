# 第三方组件说明

项目代码采用 [MIT 许可](LICENSE)。以下组件沿用各自的上游许可；Apache-2.0 的完整文本附在 [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)。

## lowRISC Ibex

单时钟和双时钟 SoC 使用 Ibex v2.1.0。检查脚本按锁文件下载源码并校验归档与许可文件的 SHA-256。Ibex 源码保存在本地构建目录。

- 版本与校验值见 [deps/ibex.lock.json](deps/ibex.lock.json)
- 上游许可为 [Apache-2.0](https://github.com/lowRISC/ibex/blob/v2.1.0/LICENSE)

仓库中的 `tb/soc/ibex_npu_system.cc` 和 `tb/soc/ibex_npu_system_main.cc` 派生自 Ibex 的 `ibex_simple_system` 仿真框架。这两个文件调整了系统装配和仿真入口，并保留 Apache-2.0 SPDX 标记。

## OpenTitan RAM 包装器

`deps/ibex_build/generated/prim_ram_2p.sv` 是 Ibex 构建使用的生成文件。文件头保留 OpenTitan 的 lowRISC 版权和 Apache-2.0 标记。

[OpenTitan 许可](https://github.com/lowRISC/opentitan/blob/master/LICENSE)

## TensorFlow Lite Micro

模型测试使用 `hello_world_int8.tflite` 中的 `sequential/dense_1`。下载脚本同时获取模型和固定版本的上游许可。导出包包含权重、量化数据、来源记录和 `LICENSE.tflite-micro`，保存在本地构建目录。

- 来源与校验值见 [scripts/fetch_model.py](scripts/fetch_model.py)
- 上游许可为 [Apache-2.0](https://github.com/tensorflow/tflite-micro/blob/18aec279a0f35af82e4543feae00e1c87a75c8bf/LICENSE)
