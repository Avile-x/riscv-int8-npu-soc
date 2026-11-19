// V2-T02-B system simulation harness (Verilator), derived from the upstream
// ibex_simple_system harness (lowRISC Ibex v2.1.0, Apache-2.0). The RAM
// hierarchy path and SimCtrl log name follow the tb_ibex_npu_system wrapper.
//
// SPDX-License-Identifier: MIT

#include "verilated_toplevel.h"
#include "verilator_memutil.h"

class NpuSystem {
 public:
  NpuSystem(const char *ram_hier_path, int ram_size_words);
  virtual ~NpuSystem() {}
  virtual int Main(int argc, char **argv);

 protected:
  tb_ibex_npu_system _top;
  VerilatorMemUtil _memutil;
  MemArea _ram;

  virtual int Setup(int argc, char **argv, bool &exit_app);
  virtual void Run();
  virtual bool Finish();
};
