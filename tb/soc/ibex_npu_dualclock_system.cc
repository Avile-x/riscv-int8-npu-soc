// V3 dual-clock system simulation harness. The two clocks are driven from a
// common integer tick base with independent half-periods and phase; this is a
// deterministic asynchronous scheduling, not a single-clock substitution.

#include "ibex_npu_dualclock_system.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "verilated.h"

DualClockSystem::DualClockSystem(const char *ram_hier_path, int ram_size_words)
    : _ram(ram_hier_path, ram_size_words, 4) {}

int DualClockSystem::Main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  _memutil.RegisterMemoryArea("ram", 0x100000, &_ram);

  const char *elf = nullptr;
  int cpu_half = 5;
  int npu_half = 7;
  int npu_phase = 1;
  uint64_t max_ticks = 20000000ULL;

  for (int i = 1; i < argc; i++) {
    std::string arg(argv[i]);
    if (arg.rfind("--elf=", 0) == 0)
      elf = argv[i] + 6;
    else if (arg.rfind("--cpu-half=", 0) == 0)
      cpu_half = std::atoi(argv[i] + 11);
    else if (arg.rfind("--npu-half=", 0) == 0)
      npu_half = std::atoi(argv[i] + 11);
    else if (arg.rfind("--npu-phase=", 0) == 0)
      npu_phase = std::atoi(argv[i] + 12);
    else if (arg.rfind("--max-ticks=", 0) == 0)
      max_ticks = std::strtoull(argv[i] + 12, nullptr, 0);
    else if (arg.size() > 0 && arg[0] != '-')
      elf = argv[i];
  }

  if (elf == nullptr) {
    std::cerr << "ERROR: missing ELF path" << std::endl;
    return 2;
  }
  if (cpu_half <= 0 || npu_half <= 0 || npu_phase < 0) {
    std::cerr << "ERROR: invalid clock parameters" << std::endl;
    return 2;
  }

  try {
    _memutil.GetUnderlying()->LoadElfToMemories(true, elf);
  } catch (const std::exception &err) {
    std::cerr << "ERROR: ELF load failed: " << err.what() << std::endl;
    return 2;
  }

  _top.clk_cpu = 0;
  _top.clk_npu = 0;
  _top.por_n = 0;
  _top.rst_global_n = 0;
  _top.rst_cpu_req_n = 0;
  _top.rst_npu_req_n = 0;

  const uint64_t cpu_period = 2ULL * (uint64_t)cpu_half;
  const uint64_t npu_period = 2ULL * (uint64_t)npu_half;
  const uint64_t por_tick = 4ULL * (uint64_t)cpu_half;
  const uint64_t global_tick = 6ULL * (uint64_t)cpu_half;
  const uint64_t cpu_req_tick = 8ULL * (uint64_t)cpu_half;
  const uint64_t npu_req_tick =
      cpu_req_tick + 2ULL * (uint64_t)npu_half;

  for (uint64_t tick = 0; tick < max_ticks; ++tick) {
    // Start each clock low so a real first rising edge occurs while the
    // global reset is still asserted.
    _top.clk_cpu = (tick % cpu_period) >= (uint64_t)cpu_half;
    _top.clk_npu =
        ((tick + (uint64_t)npu_phase) % npu_period) >= (uint64_t)npu_half;
    if (tick == por_tick)
      _top.por_n = 1;
    if (tick == global_tick)
      _top.rst_global_n = 1;
    if (tick == cpu_req_tick)
      _top.rst_cpu_req_n = 1;
    if (tick == npu_req_tick)
      _top.rst_npu_req_n = 1;
    _top.eval();
    if (Verilated::gotFinish())
      break;
  }

  _top.final();
  if (!Verilated::gotFinish()) {
    std::cerr << "ERROR: simulation timed out" << std::endl;
    return 1;
  }
  return 0;
}
