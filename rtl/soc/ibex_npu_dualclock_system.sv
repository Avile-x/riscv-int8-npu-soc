`timescale 1ns/1ps
`include "npu_types.sv"

// V3 dual-clock NPU system. CPU domain: Ibex, bus, RAM, SimCtrl, Timer and
// the V3 MMIO adapter. NPU domain: bridge, array adapter and the V1 array.
// Reset release is synchronized in each domain; local request inputs support
// the single-side reset injection required by the accepted verification plan.
module ibex_npu_dualclock_system (
    input  logic clk_cpu,
    input  logic clk_npu,
    input  logic por_n,
    input  logic rst_global_n,
    input  logic rst_cpu_req_n,
    input  logic rst_npu_req_n
`ifndef SYNTHESIS
    , input logic inj_cpu_fault
    , input logic [3:0] inj_cpu_code
    , input logic inj_npu_fault
    , input logic [3:0] inj_npu_code
    , input logic inj_suppress_c12
    , input logic inj_suppress_c14
`endif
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

  logic timer_irq;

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

  logic           device_req    [NrDevices];
  logic [31:0]    device_addr   [NrDevices];
  logic           device_we     [NrDevices];
  logic [ 3:0]    device_be     [NrDevices];
  logic [31:0]    device_wdata  [NrDevices];
  logic           device_rvalid [NrDevices];
  logic [31:0]    device_rdata  [NrDevices];
  logic           device_err    [NrDevices];

  logic [31:0] cfg_device_addr_base [NrDevices];
  logic [31:0] cfg_device_addr_mask [NrDevices];
  assign cfg_device_addr_base[Ram] = 32'h100000;
  assign cfg_device_addr_mask[Ram] = ~32'hFFFFF;
  assign cfg_device_addr_base[SimCtrl] = 32'h20000;
  assign cfg_device_addr_mask[SimCtrl] = ~32'h3FF;
  assign cfg_device_addr_base[Timer] = 32'h30000;
  assign cfg_device_addr_mask[Timer] = ~32'h3FF;
  assign cfg_device_addr_base[Npu] = 32'h40000;
  assign cfg_device_addr_mask[Npu] = ~32'h3FF;

  logic instr_req;
  logic instr_gnt;
  logic instr_rvalid;
  logic [31:0] instr_addr;
  logic [31:0] instr_rdata;
  logic instr_err;

  assign instr_gnt = instr_req;
  assign instr_err = '0;

  // Global release synchronizers and local request gating.
  logic [1:0] cpu_rel_sync_q;
  logic [1:0] npu_rel_sync_q;
  logic       global_release_cpu_n;
  logic       global_release_npu_n;
  logic       rst_cpu_n;
  logic       rst_npu_n;

  always_ff @(posedge clk_cpu or negedge rst_global_n) begin
    if (!rst_global_n)
      cpu_rel_sync_q <= 2'b00;
    else
      cpu_rel_sync_q <= {cpu_rel_sync_q[0], 1'b1};
  end

  always_ff @(posedge clk_npu or negedge rst_global_n) begin
    if (!rst_global_n)
      npu_rel_sync_q <= 2'b00;
    else
      npu_rel_sync_q <= {npu_rel_sync_q[0], 1'b1};
  end

  assign global_release_cpu_n = cpu_rel_sync_q[1];
  assign global_release_npu_n = npu_rel_sync_q[1];
  assign rst_cpu_n = global_release_cpu_n && rst_cpu_req_n;
  assign rst_npu_n = global_release_npu_n && rst_npu_req_n;

  // Bridge CPU-side interface.
  logic        cmd_push;
  logic [287:0] cmd_snapshot;
  logic        cmd_full;
  logic        cmd_busy;
  logic        bridge_ready;
  logic        bridge_fault;
  logic [3:0]  bridge_fault_code;
  logic        bridge_reset_mismatch;
  logic        bridge_cpu_halt;
  logic        result_valid;
  logic [68:0] result_beat;
  logic        result_ack;
  logic        result_fifo_full;
  logic [3:0]  session_epoch;

  // Bridge NPU-side interface.
  logic        cmd_pop;
  logic [287:0] cmd_data;
  logic        cmd_empty;
  logic        npu_run;
  logic        array_req_valid;
  logic        array_req_ready;
  logic [127:0] array_req_a;
  logic [127:0] array_req_b;
  logic        array_rsp_valid;
  logic        array_rsp_ready;
  logic [511:0] array_rsp_c;

  npu_cdc_bridge u_bridge (
      .clk_cpu(clk_cpu), .rst_cpu_n(rst_cpu_n),
      .rst_global_n(rst_global_n), .por_n(por_n),
      .cmd_push(cmd_push), .cmd_snapshot(cmd_snapshot),
      .cmd_full(cmd_full), .cmd_busy(cmd_busy), .ready(bridge_ready),
      .fault(bridge_fault), .fault_code(bridge_fault_code),
      .reset_mismatch(bridge_reset_mismatch), .cpu_halt(bridge_cpu_halt),
      .result_valid(result_valid), .result_beat(result_beat),
      .result_ack(result_ack), .result_fifo_full(result_fifo_full),
      .session_epoch(session_epoch),
      .clk_npu(clk_npu), .rst_npu_n(rst_npu_n),
      .cmd_pop(cmd_pop), .cmd_data(cmd_data), .cmd_empty(cmd_empty),
      .npu_run(npu_run),
      .array_req_valid(array_req_valid), .array_req_ready(array_req_ready),
      .array_req_a(array_req_a), .array_req_b(array_req_b),
      .array_rsp_valid(array_rsp_valid), .array_rsp_ready(array_rsp_ready),
      .array_rsp_c(array_rsp_c)
`ifndef SYNTHESIS
      , .inj_cpu_fault(inj_cpu_fault), .inj_cpu_code(inj_cpu_code)
      , .inj_npu_fault(inj_npu_fault), .inj_npu_code(inj_npu_code)
      , .inj_suppress_c12(inj_suppress_c12)
      , .inj_suppress_c14(inj_suppress_c14)
`endif
  );

  v3_array_adapter u_array_adapter (
      .clk(clk_npu), .rst(!rst_npu_n),
      .req_valid(array_req_valid), .req_ready(array_req_ready),
      .req_a(array_req_a), .req_b(array_req_b),
      .rsp_valid(array_rsp_valid), .rsp_ready(array_rsp_ready),
      .rsp_c(array_rsp_c)
  );

  assign device_err[Ram] = 1'b0;
  assign device_err[SimCtrl] = 1'b0;

  bus #(
    .NrDevices    ( NrDevices ),
    .NrHosts      ( NrHosts   ),
    .DataWidth    ( 32        ),
    .AddressWidth ( 32        )
  ) u_bus (
    .clk_i               (clk_cpu),
    .rst_ni              (rst_cpu_n),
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
      .clk_i                  (clk_cpu),
      .rst_ni                 (rst_cpu_n),
      .test_en_i              (1'b0),
      .scan_rst_ni            (1'b1),
      .ram_cfg_i              (prim_ram_1p_pkg::RAM_1P_CFG_DEFAULT),
      .hart_id_i              (32'b0),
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

  ram_2p #(
      .Depth(1024*1024/4),
      .MemInitFile(SRAMInitFile)
    ) u_ram (
      .clk_i       (clk_cpu),
      .rst_ni      (rst_cpu_n),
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
    .LogName("ibex_npu_dualclock_system.log")
    ) u_simulator_ctrl (
      .clk_i     (clk_cpu),
      .rst_ni    (rst_cpu_n),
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
      .clk_i          (clk_cpu),
      .rst_ni         (rst_cpu_n),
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

  npu_mmio_v3 u_npu_mmio_v3 (
      .clk_i           (clk_cpu),
      .rst_ni          (rst_cpu_n),
      .req_i           (device_req[Npu]),
      .we_i            (device_we[Npu]),
      .be_i            (device_be[Npu]),
      .addr_i          (device_addr[Npu]),
      .wdata_i         (device_wdata[Npu]),
      .rvalid_o        (device_rvalid[Npu]),
      .err_o           (device_err[Npu]),
      .rdata_o         (device_rdata[Npu]),
      .cmd_push_o      (cmd_push),
      .cmd_snapshot_o  (cmd_snapshot),
      .cmd_full_i      (cmd_full),
      .cmd_busy_i      (cmd_busy),
      .ready_i         (bridge_ready),
      .fault_i         (bridge_fault),
      .fault_code_i    (bridge_fault_code),
      .reset_mismatch_i(bridge_reset_mismatch),
      .reset_epoch_i   (session_epoch),
      .result_valid_i  (result_valid),
      .result_beat_i   (result_beat),
      .result_ack_o    (result_ack),
      .result_fifo_full_i(result_fifo_full)
  );

  export "DPI-C" function mhpmcounter_num;
  function automatic int unsigned mhpmcounter_num();
    return u_top.u_ibex_top.u_ibex_core.cs_registers_i.MHPMCounterNum;
  endfunction

  export "DPI-C" function mhpmcounter_get;
  function automatic longint unsigned mhpmcounter_get(int index);
    return u_top.u_ibex_top.u_ibex_core.cs_registers_i.mhpmcounter[index];
  endfunction

endmodule
