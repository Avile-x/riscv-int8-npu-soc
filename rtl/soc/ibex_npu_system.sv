// V2-T02-B NPU system: upstream ibex_simple_system (lowRISC Ibex v2.1.0,
// Apache-2.0) with a fourth bus device (NPU MMIO), the V1 systolic array and
// the result-drain adapter (v2-mmio-spec.md §8). Upstream RTL is unmodified;
// all NPU logic lives here, in npu_mmio.sv and npu_types.sv.
//
// Simulation-only fault injection (`ifndef SYNTHESIS`):
//   +npu_block_issue            hold cmd_ready=0 until the injected reset
//   firmware writes 0x52 ('R') to SimCtrl offset 0x20004 (unlogged, unmapped
//   within the window) -> injected reset pulse
// Both are deterministic, bounded and printed as NPU_SYS_INJECT lines.
//
// SPDX-License-Identifier: MIT

`timescale 1ns/1ps
`include "npu_types.sv"

`ifndef RV32M
  `define RV32M ibex_pkg::RV32MFast
`endif

`ifndef RV32B
  `define RV32B ibex_pkg::RV32BNone
`endif

`ifndef RegFile
  `define RegFile ibex_pkg::RegFileFF
`endif

module ibex_npu_system (
  input IO_CLK,
  input IO_RST_N
);

  parameter bit                 SecureIbex               = 1'b0;
  parameter bit                 ICacheScramble           = 1'b0;
  parameter bit                 PMPEnable                = 1'b0;
  parameter int unsigned        PMPGranularity           = 0;
  parameter int unsigned        PMPNumRegions            = 4;
  parameter int unsigned        MHPMCounterNum           = 0;
  parameter int unsigned        MHPMCounterWidth         = 40;
  parameter bit                 RV32E                    = 1'b0;
  parameter ibex_pkg::rv32m_e   RV32M                    = `RV32M;
  parameter ibex_pkg::rv32b_e   RV32B                    = `RV32B;
  parameter ibex_pkg::regfile_e RegFile                  = `RegFile;
  parameter bit                 BranchTargetALU          = 1'b0;
  parameter bit                 WritebackStage           = 1'b0;
  parameter bit                 ICache                   = 1'b0;
  parameter bit                 DbgTriggerEn             = 1'b0;
  parameter bit                 ICacheECC                = 1'b0;
  parameter bit                 BranchPredictor          = 1'b0;
  parameter                     SRAMInitFile             = "";

  logic clk_sys = 1'b0, rst_sys_n;
  logic rst_sys_n_eff;

  typedef enum logic {
    CoreD
  } bus_host_e;

  typedef enum logic[1:0] {
    Ram,
    SimCtrl,
    Timer,
    Npu
  } bus_device_e;

  localparam int NrDevices = 4;
  localparam int NrHosts = 1;

  // interrupts
  logic timer_irq;

  // host and device signals
  logic           host_req    [NrHosts];
  logic           host_gnt    [NrHosts];
  logic [31:0]    host_addr   [NrHosts];
  logic           host_we     [NrHosts];
  logic [ 3:0]    host_be     [NrHosts];
  logic [31:0]    host_wdata  [NrHosts];
  logic           host_rvalid [NrHosts];
  logic [31:0]    host_rdata  [NrHosts];
  logic           host_err    [NrHosts];

  logic [6:0]     data_rdata_intg;
  logic [6:0]     instr_rdata_intg;

  // devices (slaves)
  logic           device_req    [NrDevices];
  logic [31:0]    device_addr   [NrDevices];
  logic           device_we     [NrDevices];
  logic [ 3:0]    device_be     [NrDevices];
  logic [31:0]    device_wdata  [NrDevices];
  logic           device_rvalid [NrDevices];
  logic [31:0]    device_rdata  [NrDevices];
  logic           device_err    [NrDevices];

  // Device address mapping
  logic [31:0] cfg_device_addr_base [NrDevices];
  logic [31:0] cfg_device_addr_mask [NrDevices];
  assign cfg_device_addr_base[Ram] = 32'h100000;
  assign cfg_device_addr_mask[Ram] = ~32'hFFFFF; // 1 MB
  assign cfg_device_addr_base[SimCtrl] = 32'h20000;
  assign cfg_device_addr_mask[SimCtrl] = ~32'h3FF; // 1 kB
  assign cfg_device_addr_base[Timer] = 32'h30000;
  assign cfg_device_addr_mask[Timer] = ~32'h3FF; // 1 kB
  assign cfg_device_addr_base[Npu] = 32'h40000;
  assign cfg_device_addr_mask[Npu] = ~32'h3FF; // 1 kB

  // Instruction fetch signals
  logic instr_req;
  logic instr_gnt;
  logic instr_rvalid;
  logic [31:0] instr_addr;
  logic [31:0] instr_rdata;
  logic instr_err;

  assign instr_gnt = instr_req;
  assign instr_err = '0;

  `ifdef VERILATOR
    assign clk_sys = IO_CLK;
    assign rst_sys_n = IO_RST_N;
  `else
    initial begin
      rst_sys_n = 1'b0;
      #8
      rst_sys_n = 1'b1;
    end
    always begin
      #1 clk_sys = 1'b0;
      #1 clk_sys = 1'b1;
    end
  `endif

  // NPU command / result and drain adapter signals
  npu_cmd_t    npu_cmd;
  logic        npu_cmd_valid;
  logic        npu_cmd_ready;
  npu_result_t npu_result;
  logic        npu_result_valid;
  logic        npu_result_ready;

  logic [3:0]  res_index;
  logic        task_active;
  logic [31:0] task_id_q;

  matrix8_t  array_req_a;
  matrix8_t  array_req_b;
  logic      array_req_valid;
  logic      array_req_ready;
  logic      array_rsp_valid;
  logic      array_rsp_ready;
  matrix32_t array_rsp_c;

  // Simulation-only issue blockage: armed by +npu_block_issue, disarmed when
  // the injected reset completes. Zero in synthesis.
  logic block_issue;
`ifdef SYNTHESIS
  assign block_issue = 1'b0;
`endif

  // Command handshake: MMIO ISSUE holds cmd_valid until the gated ready; the
  // array sees req_valid only when it can actually accept, so all three sides
  // observe the same t0 edge.
  assign npu_cmd_ready = array_req_ready && !block_issue;
  assign array_req_valid = npu_cmd_valid && npu_cmd_ready;

  // Unpack the packed command into the array's matrix ports (row-major,
  // v2-mmio-spec.md §4.3).
  always_comb begin
    for (int r = 0; r < 4; r++) begin
      for (int c = 0; c < 4; c++) begin
        array_req_a[r][c] = npu_cmd.a_codes[8*(4*r+c) +: 8];
        array_req_b[r][c] = npu_cmd.b_codes[8*(4*r+c) +: 8];
      end
    end
  end

  // Drain adapter (v2-mmio-spec.md §8.2): converts the array's single
  // 16-element response into 16 sequential npu_result_t beats. The array is
  // only released when the last beat (index 15) is accepted.
  always_ff @(posedge clk_sys) begin
    if (!rst_sys_n_eff) begin
      res_index   <= 4'd0;
      task_active <= 1'b0;
      task_id_q   <= 32'd0;
    end else begin
      if (npu_cmd_valid && npu_cmd_ready) begin
        task_active <= 1'b1;
        task_id_q   <= npu_cmd.task_id;
        res_index   <= 4'd0;
      end
      if (npu_result_valid && npu_result_ready) begin
        if (res_index == 4'd15) begin
          task_active <= 1'b0;
          res_index   <= 4'd0;
        end else begin
          res_index <= res_index + 4'd1;
        end
      end
    end
  end

  assign npu_result_valid = task_active && array_rsp_valid;
  assign npu_result.task_id = task_id_q;
  assign npu_result.index   = res_index;
  assign npu_result.last    = (res_index == 4'd15);
  assign npu_result.value   = array_rsp_c[res_index[3:2]][res_index[1:0]];
  assign array_rsp_ready    = task_active && (res_index == 4'd15) &&
                              npu_result_ready;

  // Tie-off unused error signals
  assign device_err[Ram] = 1'b0;
  assign device_err[SimCtrl] = 1'b0;

  bus #(
    .NrDevices    ( NrDevices ),
    .NrHosts      ( NrHosts   ),
    .DataWidth    ( 32        ),
    .AddressWidth ( 32        )
  ) u_bus (
    .clk_i               (clk_sys),
    .rst_ni              (rst_sys_n_eff),

    .host_req_i          (host_req     ),
    .host_gnt_o          (host_gnt     ),
    .host_addr_i         (host_addr    ),
    .host_we_i           (host_we      ),
    .host_be_i           (host_be      ),
    .host_wdata_i        (host_wdata   ),
    .host_rvalid_o       (host_rvalid  ),
    .host_rdata_o        (host_rdata   ),
    .host_err_o          (host_err     ),

    .device_req_o        (device_req   ),
    .device_addr_o       (device_addr  ),
    .device_we_o         (device_we    ),
    .device_be_o         (device_be    ),
    .device_wdata_o      (device_wdata ),
    .device_rvalid_i     (device_rvalid),
    .device_rdata_i      (device_rdata ),
    .device_err_i        (device_err   ),

    .cfg_device_addr_base,
    .cfg_device_addr_mask
  );

  if (SecureIbex) begin : g_mem_rdata_ecc
    logic [31:0] unused_data_rdata;
    logic [31:0] unused_instr_rdata;

    prim_secded_inv_39_32_enc u_data_rdata_intg_gen (
      .data_i (host_rdata[CoreD]),
      .data_o ({data_rdata_intg, unused_data_rdata})
    );

    prim_secded_inv_39_32_enc u_instr_rdata_intg_gen (
      .data_i (instr_rdata),
      .data_o ({instr_rdata_intg, unused_instr_rdata})
    );
  end else begin : g_no_mem_rdata_ecc
    assign data_rdata_intg = '0;
    assign instr_rdata_intg = '0;
  end

  ibex_top_tracing #(
      .SecureIbex      ( SecureIbex       ),
      .ICacheScramble  ( ICacheScramble   ),
      .PMPEnable       ( PMPEnable        ),
      .PMPGranularity  ( PMPGranularity   ),
      .PMPNumRegions   ( PMPNumRegions    ),
      .MHPMCounterNum  ( MHPMCounterNum   ),
      .MHPMCounterWidth( MHPMCounterWidth ),
      .RV32E           ( RV32E            ),
      .RV32M           ( RV32M            ),
      .RV32B           ( RV32B            ),
      .RegFile         ( RegFile          ),
      .BranchTargetALU ( BranchTargetALU  ),
      .ICache          ( ICache           ),
      .ICacheECC       ( ICacheECC        ),
      .WritebackStage  ( WritebackStage   ),
      .BranchPredictor ( BranchPredictor  ),
      .DbgTriggerEn    ( DbgTriggerEn     ),
      .DmHaltAddr      ( 32'h00100000     ),
      .DmExceptionAddr ( 32'h00100000     )
    ) u_top (
      .clk_i                  (clk_sys),
      .rst_ni                 (rst_sys_n_eff),

      .test_en_i              (1'b0),
      .scan_rst_ni            (1'b1),
      .ram_cfg_i              (prim_ram_1p_pkg::RAM_1P_CFG_DEFAULT),

      .hart_id_i              (32'b0),
      // First instruction executed is at 0x0 + 0x80
      .boot_addr_i            (32'h00100000),

      .instr_req_o            (instr_req),
      .instr_gnt_i            (instr_gnt),
      .instr_rvalid_i         (instr_rvalid),
      .instr_addr_o           (instr_addr),
      .instr_rdata_i          (instr_rdata),
      .instr_rdata_intg_i     (instr_rdata_intg),
      .instr_err_i            (instr_err),

      .data_req_o             (host_req[CoreD]),
      .data_gnt_i             (host_gnt[CoreD]),
      .data_rvalid_i          (host_rvalid[CoreD]),
      .data_we_o              (host_we[CoreD]),
      .data_be_o              (host_be[CoreD]),
      .data_addr_o            (host_addr[CoreD]),
      .data_wdata_o           (host_wdata[CoreD]),
      .data_wdata_intg_o      (),
      .data_rdata_i           (host_rdata[CoreD]),
      .data_rdata_intg_i      (data_rdata_intg),
      .data_err_i             (host_err[CoreD]),

      .irq_software_i         (1'b0),
      .irq_timer_i            (timer_irq),
      .irq_external_i         (1'b0),
      .irq_fast_i             (15'b0),
      .irq_nm_i               (1'b0),

      .scramble_key_valid_i   ('0),
      .scramble_key_i         ('0),
      .scramble_nonce_i       ('0),
      .scramble_req_o         (),

      .debug_req_i            (1'b0),
      .crash_dump_o           (),
      .double_fault_seen_o    (),

      .fetch_enable_i         (ibex_pkg::IbexMuBiOn),
      .alert_minor_o          (),
      .alert_major_internal_o (),
      .alert_major_bus_o      (),
      .core_sleep_o           ()
    );

  // SRAM block for instruction and data storage
  ram_2p #(
      .Depth(1024*1024/4),
      .MemInitFile(SRAMInitFile)
    ) u_ram (
      .clk_i       (clk_sys),
      .rst_ni      (rst_sys_n_eff),

      .a_req_i     (device_req[Ram]),
      .a_we_i      (device_we[Ram]),
      .a_be_i      (device_be[Ram]),
      .a_addr_i    (device_addr[Ram]),
      .a_wdata_i   (device_wdata[Ram]),
      .a_rvalid_o  (device_rvalid[Ram]),
      .a_rdata_o   (device_rdata[Ram]),

      .b_req_i     (instr_req),
      .b_we_i      (1'b0),
      .b_be_i      (4'b0),
      .b_addr_i    (instr_addr),
      .b_wdata_i   (32'b0),
      .b_rvalid_o  (instr_rvalid),
      .b_rdata_o   (instr_rdata)
    );

  simulator_ctrl #(
    .LogName("ibex_npu_system.log")
    ) u_simulator_ctrl (
      .clk_i     (clk_sys),
      .rst_ni    (rst_sys_n_eff),

      .req_i     (device_req[SimCtrl]),
      .we_i      (device_we[SimCtrl]),
      .be_i      (device_be[SimCtrl]),
      .addr_i    (device_addr[SimCtrl]),
      .wdata_i   (device_wdata[SimCtrl]),
      .rvalid_o  (device_rvalid[SimCtrl]),
      .rdata_o   (device_rdata[SimCtrl])
    );

  timer #(
    .DataWidth    (32),
    .AddressWidth (32)
    ) u_timer (
      .clk_i          (clk_sys),
      .rst_ni         (rst_sys_n_eff),

      .timer_req_i    (device_req[Timer]),
      .timer_we_i     (device_we[Timer]),
      .timer_be_i     (device_be[Timer]),
      .timer_addr_i   (device_addr[Timer]),
      .timer_wdata_i  (device_wdata[Timer]),
      .timer_rvalid_o (device_rvalid[Timer]),
      .timer_rdata_o  (device_rdata[Timer]),
      .timer_err_o    (device_err[Timer]),
      .timer_intr_o   (timer_irq)
    );

  npu_mmio u_npu_mmio (
      .clk_i           (clk_sys),
      .rst_ni          (rst_sys_n_eff),
      .req_i           (device_req[Npu]),
      .we_i            (device_we[Npu]),
      .be_i            (device_be[Npu]),
      .addr_i          (device_addr[Npu]),
      .wdata_i         (device_wdata[Npu]),
      .rvalid_o        (device_rvalid[Npu]),
      .err_o           (device_err[Npu]),
      .rdata_o         (device_rdata[Npu]),
      .cmd_valid_o     (npu_cmd_valid),
      .cmd_ready_i     (npu_cmd_ready),
      .cmd_o           (npu_cmd),
      .result_valid_i  (npu_result_valid),
      .result_ready_o  (npu_result_ready),
      .result_i        (npu_result)
    );

  systolic_array_4x4 u_array (
      .clk        (clk_sys),
      .rst        (!rst_sys_n_eff),
      .req_valid  (array_req_valid),
      .req_ready  (array_req_ready),
      .req_a      (array_req_a),
      .req_b      (array_req_b),
      .rsp_valid  (array_rsp_valid),
      .rsp_ready  (array_rsp_ready),
      .rsp_c      (array_rsp_c)
    );

  export "DPI-C" function mhpmcounter_num;

  function automatic int unsigned mhpmcounter_num();
    return u_top.u_ibex_top.u_ibex_core.cs_registers_i.MHPMCounterNum;
  endfunction

  export "DPI-C" function mhpmcounter_get;

  function automatic longint unsigned mhpmcounter_get(int index);
    return u_top.u_ibex_top.u_ibex_core.cs_registers_i.mhpmcounter[index];
  endfunction

`ifndef SYNTHESIS
  // Deterministic simulation-only fault injection. The injected reset is
  // triggered by a firmware write of 0x52 ('R') to SimCtrl offset 0x20004
  // (outside CHAR_OUT/SIM_CTRL, so it is not written into the device log)
  // and lasts 9 cycles (>= 2 required by v2-mmio-spec.md §2.3).
  // +npu_block_issue holds the command handshake until that injected reset
  // completes.
  logic [7:0] inj_cnt;
  logic       inj_rst;

  initial begin
    inj_cnt = 8'd0;
    inj_rst = 1'b0;
    block_issue = 1'b0;
    if ($test$plusargs("npu_block_issue")) begin
      block_issue = 1'b1;
      $display("NPU_SYS_INJECT issue_block armed");
    end
  end

  always_ff @(posedge clk_sys) begin
    if (rst_sys_n && device_req[SimCtrl] && device_we[SimCtrl] &&
        (device_addr[SimCtrl] == 32'h00020004) &&
        (device_wdata[SimCtrl][7:0] == 8'h52) && (inj_cnt == 8'd0)) begin
      inj_cnt <= 8'd11;
      $display("NPU_SYS_INJECT reset_triggered");
    end else if (inj_cnt != 8'd0) begin
      inj_cnt <= inj_cnt - 8'd1;
    end
    if (inj_cnt >= 8'd4) begin
      inj_rst <= 1'b1;
    end else begin
      inj_rst <= 1'b0;
    end
    if (inj_cnt == 8'd4) begin
      $display("NPU_SYS_INJECT reset_pulse");
    end
    if (inj_cnt == 8'd3) begin
      if (block_issue) begin
        $display("NPU_SYS_INJECT issue_block disarmed");
      end
      block_issue <= 1'b0;
    end
  end

  assign rst_sys_n_eff = rst_sys_n && !inj_rst;
`else
  assign rst_sys_n_eff = rst_sys_n;
`endif

endmodule
