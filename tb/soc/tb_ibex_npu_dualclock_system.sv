// V3 dual-clock system TB wrapper. The C++ harness drives the two clocks and
// reset sequence; this wrapper exposes passive transaction observations for
// the independent system checker.
//
// SPDX-License-Identifier: MIT

`timescale 1ns/1ps

module tb_ibex_npu_dualclock_system (
    input logic clk_cpu,
    input logic clk_npu,
    input logic por_n,
    input logic rst_global_n,
    input logic rst_cpu_req_n,
    input logic rst_npu_req_n
);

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

    ibex_npu_dualclock_system #(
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
        .clk_cpu(clk_cpu),
        .clk_npu(clk_npu),
        .por_n(por_n),
        .rst_global_n(rst_global_n),
        .rst_cpu_req_n(rst_cpu_req_n),
        .rst_npu_req_n(rst_npu_req_n),
        .inj_cpu_fault(1'b0),
        .inj_cpu_code(4'd0),
        .inj_npu_fault(1'b0),
        .inj_npu_code(4'd0),
        .inj_suppress_c12(1'b0),
        .inj_suppress_c14(1'b0)
    );

`ifndef SYNTHESIS
    integer txn_fd;
    int commits;
    int array_accepts;
    int result_writes;
    int acks;
    logic prev_fault;
    logic prev_ready;

    initial begin
        txn_fd = $fopen("v3_sys_txn.log", "w");
        commits = 0;
        array_accepts = 0;
        result_writes = 0;
        acks = 0;
        prev_fault = 1'b0;
        prev_ready = 1'b0;
    end

    always @(posedge clk_cpu) begin
        if (u_sys.bridge_fault && !prev_fault)
            $fwrite(txn_fd, "FAULT code=%0d mismatch=%0d\n",
                    u_sys.bridge_fault_code, u_sys.bridge_reset_mismatch);
        if (u_sys.bridge_ready && !prev_ready) begin
            $fwrite(txn_fd,
                    "READY session=%0d evt=%0d cpu_rel=%0d npu_rel_sync=%0d rst_cpu=%0d rst_global=%0d por=%0d\n",
                    u_sys.u_bridge.session_q, u_sys.u_bridge.global_evt_q,
                    u_sys.u_bridge.cpu_rel_q,
                    u_sys.u_bridge.npu_rel_sync_q,
                    u_sys.rst_cpu_n, u_sys.rst_global_n, u_sys.por_n);
        end
        if (!u_sys.bridge_ready && prev_ready)
            $fwrite(txn_fd, "READY_DROP\n");
        prev_fault <= u_sys.bridge_fault;
        prev_ready <= u_sys.bridge_ready;
        if (u_sys.rst_cpu_n && u_sys.device_req[3] && !u_sys.device_we[3] &&
            (u_sys.device_addr[3] == 32'h00040030)) begin
            $fwrite(txn_fd,
                    "RESULT_READ valid=%0d ready=%0d fault=%0d mismatch=%0d read_ok=%0d sel=%0d full_be=%0d\n",
                    u_sys.result_valid, u_sys.bridge_ready,
                    u_sys.bridge_fault, u_sys.bridge_reset_mismatch,
                    u_sys.u_npu_mmio_v3.read_ok,
                    u_sys.u_npu_mmio_v3.sel_result_id,
                    u_sys.u_npu_mmio_v3.full_be);
        end
        if (u_sys.rst_cpu_n && u_sys.device_req[3]) begin
            $fwrite(txn_fd, "ACCESS %08x %0d %08x\n",
                    u_sys.device_addr[3], u_sys.device_we[3],
                    u_sys.device_wdata[3]);
            if (u_sys.device_we[3] &&
                (u_sys.device_addr[3] == 32'h00040008) &&
                (u_sys.device_wdata[3] == 32'd1)) begin
                commits++;
                $fwrite(txn_fd, "COMMIT\n");
            end
            if (u_sys.device_we[3] &&
                (u_sys.device_addr[3] == 32'h0004003C) &&
                (u_sys.device_wdata[3] == 32'd1)) begin
                acks++;
                $fwrite(txn_fd, "ACK\n");
            end
            $fflush(txn_fd);
        end
    end

    always @(posedge clk_npu) begin
        if (u_sys.rst_npu_n && u_sys.array_req_valid &&
            u_sys.array_req_ready) begin
            array_accepts++;
            $fwrite(txn_fd, "ARRAY\n");
            $fflush(txn_fd);
        end
        if (u_sys.rst_npu_n && u_sys.u_bridge.res_winc) begin
            result_writes++;
            $fwrite(txn_fd, "RSP %08x %0d %0d %08x\n",
                    u_sys.u_bridge.res_beat[68:37],
                    u_sys.u_bridge.res_beat[36:33],
                    u_sys.u_bridge.res_beat[32],
                    u_sys.u_bridge.res_beat[31:0]);
            $fflush(txn_fd);
        end
    end

    final begin
        $fwrite(txn_fd,
                "DONE commits=%0d array_accepts=%0d result_writes=%0d acks=%0d\n",
                commits, array_accepts, result_writes, acks);
        $fflush(txn_fd);
        $fclose(txn_fd);
        $display("V3_SYS_TB_DONE commits=%0d array_accepts=%0d result_writes=%0d acks=%0d",
                 commits, array_accepts, result_writes, acks);
    end
`endif

endmodule
