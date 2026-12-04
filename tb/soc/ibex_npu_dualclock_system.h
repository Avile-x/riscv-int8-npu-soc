// V3 dual-clock system simulation harness.

#ifndef IBEX_NPU_DUALCLOCK_SYSTEM_H_
#define IBEX_NPU_DUALCLOCK_SYSTEM_H_

#include "verilated_toplevel.h"
#include "verilator_memutil.h"

class DualClockSystem {
 public:
  DualClockSystem(const char *ram_hier_path, int ram_size_words);
  virtual ~DualClockSystem() {}
  int Main(int argc, char **argv);

 protected:
  tb_ibex_npu_dualclock_system _top;
  VerilatorMemUtil _memutil;
  MemArea _ram;
};

#endif  // IBEX_NPU_DUALCLOCK_SYSTEM_H_
