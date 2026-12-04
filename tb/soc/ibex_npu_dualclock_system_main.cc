// V3 dual-clock system simulation main.

#include "ibex_npu_dualclock_system.h"

int main(int argc, char **argv) {
  DualClockSystem system(
      "TOP.tb_ibex_npu_dualclock_system.u_sys.u_ram.u_ram.gen_generic."
      "u_impl_generic",
      0x40000);
  return system.Main(argc, argv);
}
