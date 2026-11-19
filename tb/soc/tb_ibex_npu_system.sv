// V2-T02-B system-level TB wrapper: instantiates ibex_npu_system unchanged
// (upstream C++ drives IO_CLK/IO_RST_N through VerilatorSimCtrl) and adds
// independent bus-protocol and timing observations:
//   - every device response arrives exactly one cycle after its request
//   - the first result beat is accepted no earlier than 26 cycles after a
//     legal COMMIT request (v2-mmio-spec.md §9.1)
// Reset/fault injection itself lives in ibex_npu_system (`ifndef SYNTHESIS`,
// plusarg- and marker-driven); this wrapper only observes.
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

    localparam int NumDevices = 4;
    localparam int NpuIndex   = 3;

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
    logic [NumDevices-1:0] prev_device_req;
    logic                  commit_seen;
    logic [7:0]            since_commit;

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

endmodule
