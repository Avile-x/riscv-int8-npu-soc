// V2-T02-B system simulation main (Verilator), derived from the upstream
// ibex_simple_system main (lowRISC Ibex v2.1.0, Apache-2.0).
//
// SPDX-License-Identifier: MIT

#include "ibex_npu_system.h"

int main(int argc, char **argv) {
  NpuSystem npu_system(
      "TOP.tb_ibex_npu_system.u_sys.u_ram.u_ram.gen_generic.u_impl_generic",
      1024 * 1024);

  return npu_system.Main(argc, argv);
}
