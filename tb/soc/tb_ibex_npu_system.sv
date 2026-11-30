// V2-T02-B system-level TB wrapper: instantiates ibex_npu_system unchanged
// (upstream C++ drives IO_CLK/IO_RST_N through VerilatorSimCtrl) and adds
// independent bus-protocol and timing observations:
//   - every device response arrives exactly one cycle after its request
//   - the first result beat is accepted no earlier than 26 cycles after a
//     legal COMMIT request (v2-mmio-spec.md §9.1)
// Reset/fault injection itself lives in ibex_npu_system (`ifndef SYNTHESIS`,
// plusarg- and marker-driven). The wrapper observes normal runs; its explicit
// +npu_assert_negative mode alone forces a PE protocol fault.
//
// SPDX-License-Identifier: MIT

`timescale 1ns/1ps

module tb_ibex_npu_system (
    input logic IO_CLK,
    input logic IO_RST_N
);

    // Parameter pass-through: the build filelist carries the locked
    // configuration as -G defines (deps/ibex.lock.json build.defines).
    // The Verilator -G switch only targets the top module, so the wrapper
    // mirrors ibex_npu_system's parameter set (same types/defaults) and
    // forwards it.
    parameter bit          SecureIbex               = 1'b0;
    parameter bit          ICacheScramble           = 1'b0;
    parameter bit          PMPEnable                = 1'b0;
    parameter int unsigned PMPGranularity           = 0;
    parameter int unsigned PMPNumRegions            = 4;
    parameter int unsigned MHPMCounterNum           = 0;
    parameter int unsigned MHPMCounterWidth         = 40;
    parameter bit          RV32E                    = 1'b0;
    parameter bit          BranchTargetALU          = 1'b0;
    parameter bit          WritebackStage           = 1'b0;
    parameter bit          ICache                   = 1'b0;
    parameter bit          DbgTriggerEn             = 1'b0;
    parameter bit          ICacheECC                = 1'b0;
    parameter bit          BranchPredictor          = 1'b0;

    localparam int NumDevices  = 4;
    localparam int SimCtrlIndex = 1;
    localparam int NpuIndex    = 3;

    ibex_npu_system #(
        .SecureIbex      (SecureIbex),
        .ICacheScramble  (ICacheScramble),
        .PMPEnable       (PMPEnable),
        .PMPGranularity  (PMPGranularity),
        .PMPNumRegions   (PMPNumRegions),
        .MHPMCounterNum  (MHPMCounterNum),
        .MHPMCounterWidth(MHPMCounterWidth),
        .RV32E           (RV32E),
        .BranchTargetALU (BranchTargetALU),
        .WritebackStage  (WritebackStage),
        .ICache          (ICache),
        .DbgTriggerEn    (DbgTriggerEn),
        .ICacheECC       (ICacheECC),
        .BranchPredictor (BranchPredictor)
    ) u_sys (
        .IO_CLK   (IO_CLK),
        .IO_RST_N (IO_RST_N)
    );

`ifndef SYNTHESIS
    // Explicit negative: exercise the production PE assertion in this system
    // executable. The normal path never drives either signal.
    logic assert_negative;
    initial assert_negative = $test$plusargs("npu_assert_negative");
    always @(negedge IO_CLK) begin
        if (assert_negative && u_sys.rst_sys_n_eff) begin
            force u_sys.u_array.g_row[0].g_col[0].u_pe.weight_we = 1'b1;
            force u_sys.u_array.g_row[0].g_col[0].u_pe.pipe_en = 1'b1;
        end
    end

    logic [NumDevices-1:0] prev_device_req;
    logic                  commit_seen;
    logic [7:0]            since_commit;

    // Optional test-side transaction monitor. It observes the real NPU bus
    // requests, command handshakes, result handshakes and ACK writes after
    // the fact; it never drives the device. check_layer.py enables it with
    // +npu_txn_trace and reads npu_txn.log from the run directory.
    integer txn_fd;
    logic   prev_inj_rst;

    initial begin
        txn_fd      = 0;
        prev_inj_rst = 1'b0;
        if ($test$plusargs("npu_txn_trace")) begin
            txn_fd = $fopen("npu_txn.log", "w");
            if (txn_fd == 0) begin
                $fatal(1, "SYS_ASSERT_FAIL reason=txn_log_open");
            end
        end
    end

    always_ff @(posedge IO_CLK) begin
        if (txn_fd != 0) begin
            if (u_sys.rst_sys_n_eff && u_sys.device_req[NpuIndex]) begin
                $fwrite(txn_fd, "ACCESS %08x %0d %08x\n",
                        u_sys.device_addr[NpuIndex],
                        u_sys.device_we[NpuIndex],
                        u_sys.device_wdata[NpuIndex]);
                $fflush(txn_fd);
            end
            if (u_sys.rst_sys_n_eff &&
                u_sys.device_req[SimCtrlIndex] &&
                u_sys.device_we[SimCtrlIndex] &&
                (u_sys.device_addr[SimCtrlIndex] == 32'h00020000)) begin
                $fwrite(txn_fd, "UART %02x\n",
                        u_sys.device_wdata[SimCtrlIndex][7:0]);
                $fflush(txn_fd);
            end
            if (u_sys.rst_sys_n_eff && u_sys.npu_cmd_valid &&
                u_sys.npu_cmd_ready) begin
                $fwrite(txn_fd,
                    "CMD %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
                    u_sys.u_npu_mmio.task_id_snap,
                    u_sys.u_npu_mmio.a_snap[0],
                    u_sys.u_npu_mmio.a_snap[1],
                    u_sys.u_npu_mmio.a_snap[2],
                    u_sys.u_npu_mmio.a_snap[3],
                    u_sys.u_npu_mmio.b_snap[0],
                    u_sys.u_npu_mmio.b_snap[1],
                    u_sys.u_npu_mmio.b_snap[2],
                    u_sys.u_npu_mmio.b_snap[3]);
                $fflush(txn_fd);
            end
            if (u_sys.rst_sys_n_eff && u_sys.npu_result_valid &&
                u_sys.npu_result_ready) begin
                $fwrite(txn_fd, "RSP %08x %0d %0d %08x\n",
                        u_sys.npu_result.task_id,
                        u_sys.npu_result.index,
                        u_sys.npu_result.last,
                        u_sys.npu_result.value);
                $fflush(txn_fd);
            end
            if (u_sys.rst_sys_n_eff && u_sys.device_req[NpuIndex] &&
                u_sys.device_we[NpuIndex] &&
                (u_sys.device_addr[NpuIndex] == 32'h0004003C) &&
                (u_sys.device_wdata[NpuIndex] == 32'd1)) begin
                $fwrite(txn_fd, "ACK %08x %0d %0d %08x\n",
                        u_sys.u_npu_mmio.result_q_vec[68:37],
                        u_sys.u_npu_mmio.result_q_vec[36:33],
                        u_sys.u_npu_mmio.result_q_vec[32],
                        u_sys.u_npu_mmio.result_q_vec[31:0]);
                $fflush(txn_fd);
            end
            if (u_sys.inj_rst && !prev_inj_rst) begin
                $fwrite(txn_fd, "RESET\n");
                $fflush(txn_fd);
            end
            prev_inj_rst <= u_sys.inj_rst;
        end
    end

    always_ff @(posedge IO_CLK) begin
        for (int i = 0; i < NumDevices; i++) begin
            prev_device_req[i] <= u_sys.rst_sys_n_eff ?
                                  u_sys.device_req[i] : 1'b0;
        end
    end

    // Upstream bus contract: device_rvalid must equal the request delayed by
    // exactly one cycle (v2-mmio-spec.md §2.1). Skipped while any (possibly
    // injected) reset is active.
    always_ff @(posedge IO_CLK) begin
        if (u_sys.rst_sys_n_eff) begin
            for (int i = 0; i < NumDevices; i++) begin
                if (u_sys.device_rvalid[i] !== prev_device_req[i]) begin
                    $fatal(1,
                        "SYS_ASSERT_FAIL reason=bus_rvalid_timing device=%0d",
                        i);
                end
            end
        end
    end

    // First result accept must be >= 26 cycles after a legal COMMIT request.
    // A COMMIT is only counted when the MMIO is IDLE (i.e. the access is
    // legal); busy commits are expected to trap and re-arming on them would
    // false-positive against the next in-flight beat.
    always_ff @(posedge IO_CLK) begin
        if (!u_sys.rst_sys_n_eff) begin
            commit_seen  <= 1'b0;
            since_commit <= 8'd0;
        end else begin
            if (u_sys.device_req[NpuIndex] && u_sys.device_we[NpuIndex] &&
                (u_sys.device_addr[NpuIndex] == 32'h00040008) &&
                (u_sys.device_wdata[NpuIndex] == 32'h00000001) &&
                (u_sys.u_npu_mmio.state == 2'd0)) begin
                // Count in the spec's C0+k notation (v2-mmio-spec.md
                // §9.1): the COMMIT edge ends C0, so the counter starts
                // at 1 to read k at the edge ending C0+k. The spec-
                // compliant first accept edge ends C0+26 (cycles=26).
                commit_seen  <= 1'b1;
                since_commit <= 8'd1;
            end else if (commit_seen && (since_commit != 8'hFF)) begin
                since_commit <= since_commit + 8'd1;
            end
            if (commit_seen && u_sys.npu_result_valid &&
                u_sys.npu_result_ready) begin
                if (since_commit < 8'd26) begin
                    $fatal(1,
                        "SYS_ASSERT_FAIL reason=first_result_too_early cycles=%0d",
                        since_commit);
                end
                commit_seen <= 1'b0;
            end
        end
    end
`endif

`ifndef SYNTHESIS
    // Optional V2-T05-B timing trace. This monitor is passive: it samples
    // the accepted array handshakes and a free-running clk_sys cycle count
    // at posedge IO_CLK. cycle is the value before the edge increment, so
    // end_cycle - start_cycle is the number of elapsed cycles.
    integer timing_fd;
    logic [63:0] timing_cycle;
    logic prev_timing_rsp_valid;
    logic prev_timing_rst_n_eff;
    logic timing_uart_seen;
    logic prev_timing_trap;
    logic prev_timing_inhibit;
    logic timing_inhibit_seen;
    logic [31:0] timing_cmd_seq;
    logic [31:0] timing_done_seq;
    logic [31:0] timing_reset_epoch;
    logic [31:0] timing_insn_lo;
    logic [31:0] timing_insn_hi;
    logic        timing_insn_enable;

    initial begin
        timing_fd              = 0;
        timing_cycle           = 64'd0;
        prev_timing_rsp_valid  = 1'b0;
        prev_timing_rst_n_eff  = 1'b0;
        timing_uart_seen       = 1'b0;
        prev_timing_trap       = 1'b0;
        prev_timing_inhibit    = 1'b0;
        timing_inhibit_seen    = 1'b0;
        timing_cmd_seq         = 32'd0;
        timing_done_seq        = 32'd0;
        timing_reset_epoch     = 32'd0;
        timing_insn_lo         = 32'd0;
        timing_insn_hi         = 32'd0;
        timing_insn_enable     = 1'b0;
        if ($value$plusargs("npu_timing_insn_lo=%h", timing_insn_lo)) begin
            if ($value$plusargs("npu_timing_insn_hi=%h", timing_insn_hi)) begin
                timing_insn_enable = 1'b1;
            end
        end
        if ($test$plusargs("npu_timing_trace")) begin
            timing_fd = $fopen("npu_timing.log", "w");
            if (timing_fd == 0) begin
                $fatal(1, "SYS_ASSERT_FAIL reason=timing_log_open");
            end
            $fwrite(timing_fd, "HEADER schema=v2-timing-trace/1\n");
            $fflush(timing_fd);
        end
    end

    always_ff @(posedge IO_CLK) begin
        // Observe every effective system reset once firmware output has
        // started, not just the fault-injected pulse. Boot resets before the
        // first UART byte carry no measurement evidence and are ignored; the
        // epoch is test-side state and is never cleared by the DUT reset.
        if (timing_uart_seen && prev_timing_rst_n_eff &&
            !u_sys.rst_sys_n_eff) begin
            timing_reset_epoch <= timing_reset_epoch + 32'd1;
            timing_uart_seen   <= 1'b0;
            if (timing_fd != 0) begin
                $fwrite(timing_fd, "RESET epoch=%0d cycle=%0d\n",
                        timing_reset_epoch + 32'd1, timing_cycle);
                $fflush(timing_fd);
            end
        end
        prev_timing_rst_n_eff <= u_sys.rst_sys_n_eff;

        if (!u_sys.rst_sys_n_eff) begin
            timing_cycle          <= 64'd0;
            prev_timing_rsp_valid <= 1'b0;
            prev_timing_trap      <= 1'b0;
            prev_timing_inhibit   <= 1'b0;
            timing_inhibit_seen   <= 1'b0;
            timing_cmd_seq        <= 32'd0;
            timing_done_seq       <= 32'd0;
        end else begin
            timing_cycle <= timing_cycle + 64'd1;
            if (timing_fd != 0) begin
                if (u_sys.device_req[SimCtrlIndex] &&
                    u_sys.device_we[SimCtrlIndex] &&
                    (u_sys.device_addr[SimCtrlIndex] == 32'h00020000)) begin
                    timing_uart_seen <= 1'b1;
                    $fwrite(timing_fd, "UART cycle=%0d value=%02x\n",
                            timing_cycle,
                            u_sys.device_wdata[SimCtrlIndex][7:0]);
                    $fflush(timing_fd);
                end
                if (u_sys.array_req_valid && u_sys.array_req_ready) begin
                    timing_cmd_seq <= timing_cmd_seq + 32'd1;
                    $fwrite(timing_fd,
                        "CMD seq=%0d task_id=%08x cycle=%0d inhibit=%0d\n",
                        timing_cmd_seq, u_sys.npu_cmd.task_id,
                        timing_cycle,
                        u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0]);
                    $fflush(timing_fd);
                end
                if (u_sys.array_rsp_valid && !prev_timing_rsp_valid) begin
                    timing_done_seq <= timing_done_seq + 32'd1;
                    $fwrite(timing_fd,
                        "ARRAY_DONE seq=%0d task_id=%08x cycle=%0d inhibit=%0d\n",
                        timing_done_seq, u_sys.task_id_q, timing_cycle,
                        u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0]);
                    $fflush(timing_fd);
                end
                if (u_sys.u_top.rvfi_trap && !prev_timing_trap) begin
                    $fwrite(timing_fd, "TRAP cycle=%0d\n", timing_cycle);
                    $fflush(timing_fd);
                end
                if (!timing_inhibit_seen) begin
                    timing_inhibit_seen <= 1'b1;
                    $fwrite(timing_fd, "MCOUNTINHIBIT cycle=%0d value=%0d\n",
                            timing_cycle,
                            u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0]);
                    $fflush(timing_fd);
                end else if (u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0]
                             != prev_timing_inhibit) begin
                    $fwrite(timing_fd, "MCOUNTINHIBIT cycle=%0d value=%0d\n",
                            timing_cycle,
                            u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0]);
                    $fflush(timing_fd);
                end
                if (u_sys.u_top.rvfi_valid) begin
                    if (u_sys.u_top.rvfi_insn[6:0] == 7'h73) begin
                        $fwrite(timing_fd,
                            "CSR pc=%08x insn=%08x rd=%08x cycle=%0d\n",
                            u_sys.u_top.rvfi_pc_rdata, u_sys.u_top.rvfi_insn,
                            u_sys.u_top.rvfi_rd_wdata, timing_cycle);
                        $fflush(timing_fd);
                    end
                    if ((u_sys.u_top.rvfi_insn[6:0] == 7'h6f) ||
                        (u_sys.u_top.rvfi_insn[6:0] == 7'h67) ||
                        ((u_sys.u_top.rvfi_insn[1:0] == 2'b01) &&
                         ((u_sys.u_top.rvfi_insn[15:13] == 3'b001) ||
                          (u_sys.u_top.rvfi_insn[15:13] == 3'b100)))) begin
                        $fwrite(timing_fd,
                            "CALL pc=%08x insn=%08x rd=%08x target=%08x cycle=%0d\n",
                            u_sys.u_top.rvfi_pc_rdata, u_sys.u_top.rvfi_insn,
                            u_sys.u_top.rvfi_rd_wdata,
                            u_sys.u_top.rvfi_pc_wdata, timing_cycle);
                        $fflush(timing_fd);
                    end
                    if (((u_sys.u_top.rvfi_insn[6:0] == 7'h67) &&
                         (u_sys.u_top.rvfi_rd_wdata == 32'd0)) ||
                        ((u_sys.u_top.rvfi_insn[1:0] == 2'b10) &&
                         (u_sys.u_top.rvfi_insn[15:13] == 3'b100) &&
                         (u_sys.u_top.rvfi_insn[12] == 1'b0) &&
                         (u_sys.u_top.rvfi_insn[6:2] == 5'b00000))) begin
                        $fwrite(timing_fd,
                            "RET pc=%08x insn=%08x target=%08x cycle=%0d\n",
                            u_sys.u_top.rvfi_pc_rdata, u_sys.u_top.rvfi_insn,
                            u_sys.u_top.rvfi_pc_wdata, timing_cycle);
                        $fflush(timing_fd);
                    end
                    if (timing_insn_enable &&
                        (u_sys.u_top.rvfi_pc_rdata >= timing_insn_lo) &&
                        (u_sys.u_top.rvfi_pc_rdata < timing_insn_hi)) begin
                        $fwrite(timing_fd,
                            "INSN pc=%08x insn=%08x cycle=%0d\n",
                            u_sys.u_top.rvfi_pc_rdata, u_sys.u_top.rvfi_insn,
                            timing_cycle);
                        $fflush(timing_fd);
                    end
                end
            end
            prev_timing_rsp_valid <= u_sys.array_rsp_valid;
            prev_timing_trap      <= u_sys.u_top.rvfi_trap;
            prev_timing_inhibit   <= u_sys.u_top.u_ibex_top.u_ibex_core.cs_registers_i.mcountinhibit_q[0];
        end
    end

`endif

endmodule
