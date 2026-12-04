`timescale 1ns/1ps

// Flat 288/69-bit mirrors of npu_cmd_t/npu_result_t. The packed layouts are
// locked by rtl/core/npu_types.sv: {task_id,a_codes,b_codes} and
// {task_id,index,last,value}.
/* verilator lint_off SYNCASYNCNET */

// V3 CPU<->NPU bridge. Command/result payloads cross only through the
// accepted async_fifo instances; every other crossing is a 2FF level or a
// four-phase handshake. See docs/architecture/v3-cdc-fifo-spec.md.
module npu_cdc_bridge (
    // CPU domain
    input  logic        clk_cpu,
    input  logic        rst_cpu_n,
    input  logic        rst_global_n,
    input  logic        por_n,

    input  logic        cmd_push,
    input  logic [287:0] cmd_snapshot,
    output logic        cmd_full,
    output logic        cmd_busy,
    output logic        ready,
    output logic        fault,
    output logic [3:0]  fault_code,
    output logic        reset_mismatch,
    output logic        cpu_halt,
    output logic        result_valid,
    output logic [68:0]  result_beat,
    input  logic        result_ack,
    output logic        result_fifo_full,
    output logic [3:0]  session_epoch,

    // NPU domain
    input  logic        clk_npu,
    input  logic        rst_npu_n,

    output logic        cmd_pop,
    output logic [287:0] cmd_data,
    output logic        cmd_empty,
    output logic        npu_run,

    output logic        array_req_valid,
    input  logic        array_req_ready,
    output logic [127:0] array_req_a,
    output logic [127:0] array_req_b,
    input  logic        array_rsp_valid,
    output logic        array_rsp_ready,
    input  logic [511:0] array_rsp_c
`ifndef SYNTHESIS
    , input  logic        inj_cpu_fault
    , input  logic [3:0]  inj_cpu_code
    , input  logic        inj_npu_fault
    , input  logic [3:0]  inj_npu_code
    , input  logic        inj_suppress_c12
    , input  logic        inj_suppress_c14
`endif
);

    // ------------------------------------------------------------------
    // Command FIFO (CPU write, NPU read)
    // ------------------------------------------------------------------
    logic        cmd_winc;
    logic        cmd_wfull;
    logic        cmd_wovf;
    logic        cmd_rempty;
    logic        cmd_rundf;
    logic [287:0] cmd_wdata_vec;
    logic [287:0] cmd_rdata_vec;

    assign cmd_wdata_vec = cmd_snapshot;
    assign cmd_data      = cmd_rdata_vec;
    assign cmd_full      = cmd_wfull;
    assign cmd_empty     = cmd_rempty;

    async_fifo #(.DATA_W(288), .ADDR_W(1)) u_cmd_fifo (
        .wclk_i  (clk_cpu),
        .wrst_ni (rst_cpu_n),
        .winc_i  (cmd_winc),
        .wdata_i (cmd_wdata_vec),
        .wfull_o (cmd_wfull),
        .wovf_o  (cmd_wovf),
        .rclk_i  (clk_npu),
        .rrst_ni (rst_npu_n),
        .rinc_i  (cmd_pop),
        .rdata_o (cmd_rdata_vec),
        .rempty_o(cmd_rempty),
        .rundf_o (cmd_rundf)
    );

    // ------------------------------------------------------------------
    // Result FIFO (NPU write, CPU read)
    // ------------------------------------------------------------------
    logic        res_winc;
    logic        res_wfull;
    logic        res_wovf;
    logic        res_rempty;
    logic        res_rundf;
    logic [68:0] res_wdata_vec;
    logic [68:0] res_rdata_vec;
    logic        res_rinc;
    logic        hold_valid;
    logic [68:0] hold_data;
    logic        hold_load;

    async_fifo #(.DATA_W(69), .ADDR_W(2)) u_res_fifo (
        .wclk_i  (clk_npu),
        .wrst_ni (rst_npu_n),
        .winc_i  (res_winc),
        .wdata_i (res_wdata_vec),
        .wfull_o (res_wfull),
        .wovf_o  (res_wovf),
        .rclk_i  (clk_cpu),
        .rrst_ni (rst_cpu_n),
        .rinc_i  (res_rinc),
        .rdata_o (res_rdata_vec),
        .rempty_o(res_rempty),
        .rundf_o (res_rundf)
    );

    // ------------------------------------------------------------------
    // Reset / session / READY
    // ------------------------------------------------------------------
    logic [3:0] session_q;
    logic       global_evt_q;
    logic       cpu_rel_q;
    logic       npu_rel_q;
    logic [1:0] npu_rel_sync_q;
    logic       armed_cpu_q;
    logic       armed_npu_q;
    logic       single_cpu_q;
    logic       single_npu_q;

    logic       cpu_fault_q;
    logic [3:0] cpu_fault_code_q;
    logic       cpu_single_fault_q;
    logic       npu_fault_q;
    logic       npu_single_fault_q;
    logic       peer_halt_q;

    logic       fault_sticky;
    logic       mismatch_sticky;
    logic [3:0] fault_code_sticky;

    wire cpu_state_n = por_n && rst_global_n;
    wire npu_state_n = por_n && rst_global_n;
    wire cpu_local_n = cpu_state_n && rst_cpu_n;
    wire npu_local_n = npu_state_n && rst_npu_n;

    logic       cpu_halt_level;
    logic       npu_halt_level;
    assign cpu_halt_level = cpu_fault_q | cpu_single_fault_q | single_cpu_q;
    assign npu_halt_level = npu_fault_q | npu_single_fault_q | single_npu_q;
    assign cpu_halt       = cpu_halt_level;
    assign session_epoch  = session_q;
    assign fault          = fault_sticky;
    assign fault_code     = fault_code_sticky;
    assign reset_mismatch = mismatch_sticky;

    // C18: CPU halt level -> NPU 2FF + local latch.
    logic [1:0] cpu_halt_sync_q;
    logic       cpu_halt_sync;
    always_ff @(posedge clk_npu or negedge npu_local_n) begin
        if (!npu_local_n)
            cpu_halt_sync_q <= 2'b00;
        else
            cpu_halt_sync_q <= {cpu_halt_sync_q[0], cpu_halt_level};
    end
    assign cpu_halt_sync = cpu_halt_sync_q[1];

    always_ff @(posedge clk_npu or negedge npu_state_n) begin
        if (!npu_state_n)
            peer_halt_q <= 1'b0;
        else if (cpu_halt_sync)
            peer_halt_q <= 1'b1;
    end

    // C12: NPU fault request/code -> CPU 2FF, four-phase ACK.
    logic       npu_fault_event;
    logic [3:0] npu_fault_code_event;
    logic       npu_array_bad;
    logic       npu_beat_bad;
    logic       fault_req_q;
    logic [3:0] fault_code_q;
    logic       fault_reported_q;
    logic [1:0] fault_ack_sync_q;
    logic       fault_ack_q;
    logic [1:0] fault_req_sync_q;
    logic [3:0] fault_code_sync_q0;
    logic [3:0] fault_code_sync_q1;

    logic fault_req;
    logic [3:0] fault_code_npu;
`ifndef SYNTHESIS
    assign fault_req      = inj_suppress_c12 ? 1'b0 : fault_req_q;
    assign fault_code_npu = inj_suppress_c12 ? 4'd0 : fault_code_q;
`else
    assign fault_req      = fault_req_q;
    assign fault_code_npu = fault_code_q;
`endif

    always_ff @(posedge clk_npu or negedge npu_local_n) begin
        if (!npu_local_n) begin
            fault_req_q    <= 1'b0;
            fault_code_q   <= 4'd0;
            fault_reported_q <= 1'b0;
            fault_ack_sync_q <= 2'b00;
        end else begin
            fault_ack_sync_q <= {fault_ack_sync_q[0], fault_ack_q};
            if (!fault_reported_q &&
                (npu_fault_event || npu_single_fault_q)) begin
                fault_req_q      <= 1'b1;
                fault_code_q     <= npu_single_fault_q ? 4'd1
                                                       : npu_fault_code_event;
                fault_reported_q <= 1'b1;
            end else if (fault_ack_sync_q[1]) begin
                fault_req_q  <= 1'b0;
                fault_code_q <= 4'd0;
            end
        end
    end

    always_ff @(posedge clk_cpu or negedge cpu_local_n) begin
        if (!cpu_local_n) begin
            fault_req_sync_q  <= 2'b00;
            fault_ack_q       <= 1'b0;
            fault_code_sync_q0 <= 4'd0;
            fault_code_sync_q1 <= 4'd0;
        end else begin
            fault_req_sync_q <= {fault_req_sync_q[0], fault_req};
            fault_code_sync_q0 <= fault_code_npu;
            fault_code_sync_q1 <= fault_code_sync_q0;
            if (fault_req_sync_q[1] && !fault_ack_q)
                fault_ack_q <= 1'b1;
            else if (!fault_req_sync_q[1] && fault_ack_q)
                fault_ack_q <= 1'b0;
        end
    end

    logic [3:0] fault_code_seen;
    assign fault_code_seen = fault_code_sync_q1;

    // C14: NPU single-side reset event -> CPU 2FF.
    logic [1:0] single_npu_sync_q;
    logic       single_npu_seen;
    always_ff @(posedge clk_cpu or negedge cpu_local_n) begin
        if (!cpu_local_n)
            single_npu_sync_q <= 2'b00;
        else
            single_npu_sync_q <= {single_npu_sync_q[0], npu_single_fault_q};
    end
`ifndef SYNTHESIS
    assign single_npu_seen = single_npu_sync_q[1] && !inj_suppress_c14;
`else
    assign single_npu_seen = single_npu_sync_q[1];
`endif

    // Session: CPU-only authority. global_evt is asynchronously set by the
    // global reset and consumed once by the CPU.
    always_ff @(posedge clk_cpu or negedge rst_global_n) begin
        if (!rst_global_n)
            global_evt_q <= 1'b1;
        else if (global_evt_q && rst_cpu_n)
            global_evt_q <= 1'b0;
    end

    always_ff @(posedge clk_cpu or negedge por_n) begin
        if (!por_n)
            session_q <= 4'd0;
        else if (rst_global_n && rst_cpu_n && global_evt_q)
            session_q <= session_q + 4'd1;
    end

    always_ff @(posedge clk_cpu or negedge cpu_state_n) begin
        if (!cpu_state_n) begin
            cpu_rel_q  <= 1'b0;
            armed_cpu_q <= 1'b0;
        end else begin
            if (rst_cpu_n)
                cpu_rel_q <= 1'b1;
            if (rst_cpu_n && rst_global_n)
                armed_cpu_q <= 1'b1;
        end
    end

    always_ff @(posedge clk_npu or negedge npu_state_n) begin
        if (!npu_state_n) begin
            npu_rel_q  <= 1'b0;
            armed_npu_q <= 1'b0;
        end else begin
            if (rst_npu_n)
                npu_rel_q <= 1'b1;
            if (rst_npu_n && rst_global_n)
                armed_npu_q <= 1'b1;
        end
    end

    always_ff @(posedge clk_cpu or negedge rst_global_n) begin
        if (!rst_global_n)
            npu_rel_sync_q <= 2'b00;
        else
            npu_rel_sync_q <= {npu_rel_sync_q[0], npu_rel_q};
    end

    always_ff @(posedge clk_cpu or negedge cpu_state_n or negedge rst_cpu_n) begin
        if (!cpu_state_n) begin
            single_cpu_q <= 1'b0;
            cpu_single_fault_q <= 1'b0;
        end else if (!rst_cpu_n) begin
            single_cpu_q <= armed_cpu_q;
            cpu_single_fault_q <= armed_cpu_q;
        end
    end

    always_ff @(posedge clk_npu or negedge npu_state_n or negedge rst_npu_n) begin
        if (!npu_state_n) begin
            single_npu_q <= 1'b0;
            npu_single_fault_q <= 1'b0;
        end else if (!rst_npu_n) begin
            single_npu_q <= armed_npu_q;
            npu_single_fault_q <= armed_npu_q;
        end
    end

    // CPU fault sources and first-code capture.
    logic cpu_fault_event;
    logic [3:0] cpu_fault_event_code;
    logic cmd_overflow_attempt;
    logic result_order_bad;
    logic result_task_bad;

    assign cmd_winc = cmd_push && !cmd_wfull && ready &&
                      !fault_sticky && !mismatch_sticky;
    assign cmd_overflow_attempt = cmd_push && cmd_wfull;

    logic [3:0] cpu_res_index_q;
    logic [31:0] cpu_res_task_q;
    logic [3:0] load_index;
    logic       load_last;
    logic [31:0] load_task_id;
    assign load_index   = res_rdata_vec[36:33];
    assign load_last    = res_rdata_vec[32];
    assign load_task_id = res_rdata_vec[68:37];
    assign result_order_bad = res_rinc &&
        ((load_index != cpu_res_index_q) ||
         (load_last != (cpu_res_index_q == 4'd15)));
    assign result_task_bad = res_rinc && (load_index != 4'd0) &&
                             (load_task_id != cpu_res_task_q);

`ifndef SYNTHESIS
    logic inj_cpu_event;
    logic [3:0] inj_cpu_code_eff;
    assign inj_cpu_event    = inj_cpu_fault;
    assign inj_cpu_code_eff = inj_cpu_code;
`else
    logic inj_cpu_event;
    logic [3:0] inj_cpu_code_eff;
    assign inj_cpu_event    = 1'b0;
    assign inj_cpu_code_eff = 4'd0;
`endif

    always_comb begin
        cpu_fault_event      = 1'b0;
        cpu_fault_event_code = 4'd0;
        if (inj_cpu_event) begin
            cpu_fault_event      = 1'b1;
            cpu_fault_event_code = inj_cpu_code_eff;
        end else if (cmd_wovf || cmd_overflow_attempt) begin
            cpu_fault_event      = 1'b1;
            cpu_fault_event_code = 4'd2;
        end else if (res_rundf || (result_ack && !result_valid)) begin
            cpu_fault_event      = 1'b1;
            cpu_fault_event_code = 4'd3;
        end else if (result_order_bad || result_task_bad) begin
            cpu_fault_event      = 1'b1;
            cpu_fault_event_code = 4'd5;
        end
    end

    always_ff @(posedge clk_cpu or negedge cpu_state_n) begin
        if (!cpu_state_n) begin
            cpu_fault_q      <= 1'b0;
            cpu_fault_code_q <= 4'd0;
        end else if (!cpu_fault_q && cpu_fault_event) begin
            cpu_fault_q      <= 1'b1;
            cpu_fault_code_q <= cpu_fault_event_code;
        end
    end

    // NPU fault sources; clocked fault and C12 request are asserted on the
    // same NPU edge.
`ifndef SYNTHESIS
    logic inj_npu_event;
    logic [3:0] inj_npu_code_eff;
    assign inj_npu_event    = inj_npu_fault;
    assign inj_npu_code_eff = inj_npu_code;
`else
    logic inj_npu_event;
    logic [3:0] inj_npu_code_eff;
    assign inj_npu_event    = 1'b0;
    assign inj_npu_code_eff = 4'd0;
`endif

    always_comb begin
        npu_fault_event      = 1'b0;
        npu_fault_code_event = 4'd0;
        if (inj_npu_event) begin
            npu_fault_event      = 1'b1;
            npu_fault_code_event = inj_npu_code_eff;
        end else if (cmd_rundf) begin
            npu_fault_event      = 1'b1;
            npu_fault_code_event = 4'd2;
        end else if (res_wovf) begin
            npu_fault_event      = 1'b1;
            npu_fault_code_event = 4'd3;
        end else if (npu_array_bad) begin
            npu_fault_event      = 1'b1;
            npu_fault_code_event = 4'd4;
        end else if (npu_beat_bad) begin
            npu_fault_event      = 1'b1;
            npu_fault_code_event = 4'd5;
        end
    end

    always_ff @(posedge clk_npu or negedge npu_state_n) begin
        if (!npu_state_n)
            npu_fault_q <= 1'b0;
        else if (!npu_fault_q && npu_fault_event)
            npu_fault_q <= 1'b1;
    end

    // CPU-visible sticky fault/mismatch and first fault code.
    logic c12_seen;
    logic c14_seen;
    logic any_fault_seen;
    logic [3:0] fault_code_next;
    assign c12_seen = fault_req_sync_q[1];
    assign c14_seen = single_npu_seen;
    assign any_fault_seen = cpu_fault_q | cpu_single_fault_q |
                            c12_seen | c14_seen;
    assign fault_code_next = cpu_single_fault_q ? 4'd1 :
                             cpu_fault_q        ? cpu_fault_code_q :
                             c12_seen           ? fault_code_seen : 4'd1;

    always_ff @(posedge clk_cpu or negedge cpu_state_n) begin
        if (!cpu_state_n) begin
            fault_sticky       <= 1'b0;
            mismatch_sticky    <= 1'b0;
            fault_code_sticky  <= 4'd0;
        end else begin
            if (any_fault_seen && !fault_sticky) begin
                fault_sticky      <= 1'b1;
                fault_code_sticky <= fault_code_next;
            end
            if (cpu_single_fault_q || c14_seen ||
                (c12_seen && (fault_code_seen == 4'd1)))
                mismatch_sticky <= 1'b1;
        end
    end

    // READY: CPU-domain registered output with T_SETTLE=4 CPU cycles.
    logic raw_ready;
    logic [1:0] settle_q;
    assign raw_ready = rst_global_n && rst_cpu_n && cpu_rel_q &&
                       npu_rel_sync_q[1] && !global_evt_q &&
                       !fault_sticky && !mismatch_sticky;

    always_ff @(posedge clk_cpu or negedge cpu_local_n) begin
        if (!cpu_local_n) begin
            ready    <= 1'b0;
            settle_q <= 2'd0;
        end else if (!raw_ready) begin
            ready    <= 1'b0;
            settle_q <= 2'd0;
        end else if (!ready) begin
            if (settle_q == 2'd3)
                ready <= 1'b1;
            else
                settle_q <= settle_q + 2'd1;
        end
    end

    // ------------------------------------------------------------------
    // CPU-side result hold slot
    // ------------------------------------------------------------------
    assign result_valid = hold_valid;
    assign result_beat  = hold_data;
    assign hold_load    = !hold_valid && !res_rempty && ready &&
                          !fault_sticky && !mismatch_sticky;
    assign res_rinc     = hold_load;

    always_ff @(posedge clk_cpu or negedge cpu_local_n) begin
        if (!cpu_local_n) begin
            hold_valid  <= 1'b0;
            hold_data   <= 69'd0;
            cpu_res_index_q <= 4'd0;
            cpu_res_task_q  <= 32'd0;
        end else begin
            if (hold_load) begin
                hold_data  <= res_rdata_vec;
                hold_valid <= 1'b1;
                if (load_index == 4'd0)
                    cpu_res_task_q <= load_task_id;
                if (load_last)
                    cpu_res_index_q <= 4'd0;
                else
                    cpu_res_index_q <= load_index + 4'd1;
            end
            if (result_ack && hold_valid)
                hold_valid <= 1'b0;
        end
    end

    // ------------------------------------------------------------------
    // NPU-side command executor and result drain
    // ------------------------------------------------------------------
    typedef enum logic [1:0] {
        EX_IDLE   = 2'd0,
        EX_ACCEPT = 2'd1,
        EX_RUN    = 2'd2
    } exec_state_t;

    exec_state_t exec_state_q;
    logic [287:0] exec_cmd_q;
    logic        exec_valid_q;
    logic [3:0]  beat_index_q;
    logic [31:0] exec_task_q;
    logic [68:0] res_beat;

    assign cmd_pop = (exec_state_q == EX_IDLE) && npu_run && !cmd_rempty;
    assign npu_run = rst_global_n && rst_npu_n && npu_rel_q &&
                     !npu_halt_level && !peer_halt_q && !cpu_halt_sync;

    assign array_req_valid = (exec_state_q == EX_ACCEPT) && exec_valid_q &&
                             npu_run;
    assign res_wdata_vec   = res_beat;
    assign res_winc        = array_rsp_valid && (exec_state_q == EX_RUN) &&
                             npu_run && !res_wfull;
    assign array_rsp_ready = res_winc && (beat_index_q == 4'd15);
    assign npu_array_bad   = array_rsp_valid && (exec_state_q != EX_RUN);
    assign npu_beat_bad    = res_winc && (res_beat[36:33] != beat_index_q);

    logic [127:0] cmd_a_flat;
    logic [127:0] cmd_b_flat;
    logic [31:0]  rsp_word;

    always_comb begin
        case (beat_index_q)
            4'd0:  rsp_word = array_rsp_c[31:0];
            4'd1:  rsp_word = array_rsp_c[63:32];
            4'd2:  rsp_word = array_rsp_c[95:64];
            4'd3:  rsp_word = array_rsp_c[127:96];
            4'd4:  rsp_word = array_rsp_c[159:128];
            4'd5:  rsp_word = array_rsp_c[191:160];
            4'd6:  rsp_word = array_rsp_c[223:192];
            4'd7:  rsp_word = array_rsp_c[255:224];
            4'd8:  rsp_word = array_rsp_c[287:256];
            4'd9:  rsp_word = array_rsp_c[319:288];
            4'd10: rsp_word = array_rsp_c[351:320];
            4'd11: rsp_word = array_rsp_c[383:352];
            4'd12: rsp_word = array_rsp_c[415:384];
            4'd13: rsp_word = array_rsp_c[447:416];
            4'd14: rsp_word = array_rsp_c[479:448];
            4'd15: rsp_word = array_rsp_c[511:480];
            default: rsp_word = 32'd0;
        endcase
    end

    assign cmd_a_flat = exec_cmd_q[255:128];
    assign cmd_b_flat = exec_cmd_q[127:0];
    assign array_req_a = cmd_a_flat;
    assign array_req_b = cmd_b_flat;
    assign res_beat = {exec_task_q, beat_index_q,
                       (beat_index_q == 4'd15), rsp_word};

    always_ff @(posedge clk_npu or negedge npu_local_n) begin
        if (!npu_local_n) begin
            exec_state_q <= EX_IDLE;
            exec_cmd_q   <= 288'd0;
            exec_valid_q <= 1'b0;
            beat_index_q <= 4'd0;
            exec_task_q  <= 32'd0;
        end else begin
            if (cmd_pop) begin
                exec_cmd_q   <= cmd_data;
                exec_valid_q <= 1'b1;
                exec_state_q <= EX_ACCEPT;
            end else if (exec_state_q == EX_ACCEPT) begin
                if (array_req_valid && array_req_ready) begin
                    exec_valid_q <= 1'b0;
                    exec_task_q  <= exec_cmd_q[287:256];
                    beat_index_q <= 4'd0;
                    exec_state_q <= EX_RUN;
                end
            end else if (exec_state_q == EX_RUN) begin
                if (res_winc) begin
                    if (beat_index_q == 4'd15) begin
                        beat_index_q <= 4'd0;
                        exec_state_q <= EX_IDLE;
                    end else begin
                        beat_index_q <= beat_index_q + 4'd1;
                    end
                end
            end
        end
    end

    // ------------------------------------------------------------------
    // CPU-side status synchronization
    // ------------------------------------------------------------------
    logic npu_busy;
    logic [1:0] cmd_busy_sync_q;
    logic [1:0] res_full_sync_q;

    assign npu_busy = (exec_state_q != EX_IDLE) || !cmd_rempty;

    always_ff @(posedge clk_cpu or negedge cpu_local_n) begin
        if (!cpu_local_n) begin
            cmd_busy_sync_q <= 2'b00;
            res_full_sync_q <= 2'b00;
        end else begin
            cmd_busy_sync_q <= {cmd_busy_sync_q[0], npu_busy};
            res_full_sync_q <= {res_full_sync_q[0], res_wfull};
        end
    end

    assign cmd_busy         = cmd_busy_sync_q[1];
    assign result_fifo_full = res_full_sync_q[1];

`ifndef SYNTHESIS
    always_ff @(posedge clk_cpu) begin
        if (rst_cpu_n) begin
            if (cmd_winc && cmd_wfull)
                $fatal(1, "CDC_BRIDGE_ASSERT_FAIL reason=cmd_full_write");
            if (res_rinc && res_rempty)
                $fatal(1, "CDC_BRIDGE_ASSERT_FAIL reason=res_empty_read");
        end
    end
    always_ff @(posedge clk_npu) begin
        if (rst_npu_n) begin
            if (cmd_pop && cmd_rempty)
                $fatal(1, "CDC_BRIDGE_ASSERT_FAIL reason=cmd_empty_pop");
            if (res_winc && res_wfull)
                $fatal(1, "CDC_BRIDGE_ASSERT_FAIL reason=res_full_write");
        end
    end
`endif

endmodule
