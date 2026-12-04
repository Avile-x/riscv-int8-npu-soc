`timescale 1ns/1ps

// Behavioral array model for bridge verification only. It implements the
// accepted req/rsp handshake and returns 16 INT32 results after 24 cycles.
module tb_array_model (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        req_valid,
    output logic        req_ready,
    input  logic [127:0] req_a,
    input  logic [127:0] req_b,
    output logic        rsp_valid,
    input  logic        rsp_ready,
    output logic [511:0] rsp_c
);
    logic        busy;
    logic        rsp_valid_q;
    logic [5:0]  delay_q;
    logic [511:0] result_q;

    function automatic logic [511:0] compute(
        input logic [127:0] ac,
        input logic [127:0] bc
    );
        logic signed [7:0] a [0:15];
        logic signed [7:0] b [0:15];
        logic signed [31:0] acc;
        logic [511:0] out;
        for (int i = 0; i < 16; i++) begin
            a[i] = ac[8*i +: 8];
            b[i] = bc[8*i +: 8];
        end
        out = '0;
        for (int r = 0; r < 4; r++) begin
            for (int n = 0; n < 4; n++) begin
                acc = 0;
                for (int k = 0; k < 4; k++)
                    acc += a[4*r+k] * b[4*k+n];
                out[32*(4*r+n) +: 32] = acc;
            end
        end
        return out;
    endfunction

    assign req_ready = !busy;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy       <= 1'b0;
            rsp_valid_q <= 1'b0;
            delay_q    <= 6'd0;
            result_q   <= 512'd0;
        end else begin
            if (req_valid && req_ready) begin
                busy       <= 1'b1;
                delay_q    <= 6'd24;
                result_q   <= compute(req_a, req_b);
            end else if (busy && !rsp_valid_q) begin
                if (delay_q == 6'd0)
                    rsp_valid_q <= 1'b1;
                else
                    delay_q <= delay_q - 6'd1;
            end
            if (rsp_valid_q && rsp_ready) begin
                rsp_valid_q <= 1'b0;
                busy        <= 1'b0;
            end
        end
    end

    assign rsp_valid = rsp_valid_q;
    assign rsp_c     = result_q;
endmodule

module tb_npu_cdc_bridge_case #(
    parameter int CASE_ID = 0,
    parameter int MODE = 0,
    parameter int W_HALF_NS = 5,
    parameter int R_HALF_NS = 7,
    parameter int R_PHASE_NS = 1
) (
    output logic done,
    output int checks_out
);
    localparam int MAX_TASKS = 8;

    logic clk_cpu;
    logic clk_npu;
    logic por_n;
    logic rst_global_n;
    logic rst_cpu_n;
    logic rst_npu_n;

    logic        cmd_push;
    logic [287:0] cmd_snapshot;
    logic        cmd_full;
    logic        cmd_busy;
    logic        ready;
    logic        fault;
    logic [3:0]  fault_code;
    logic        reset_mismatch;
    logic        cpu_halt;
    logic        result_valid;
    logic [68:0] result_beat;
    logic        result_ack;
    logic        result_fifo_full;
    logic [3:0]  session_epoch;

    logic        array_req_valid;
    logic        array_req_ready;
    logic [127:0] array_req_a;
    logic [127:0] array_req_b;
    logic        array_rsp_valid;
    logic        array_rsp_ready;
    logic [511:0] array_rsp_c;

    logic        cmd_pop;
    logic [287:0] cmd_data_unused;
    logic        cmd_empty_unused;
    logic        npu_run_unused;

    logic        inj_cpu_fault;
    logic [3:0]  inj_cpu_code;
    logic        inj_npu_fault;
    logic [3:0]  inj_npu_code;
    logic        inj_suppress_c12;
    logic        inj_suppress_c14;

    int checks;
    int expected_tasks;
    int consumed_tasks;
    int beat_idx;
    int exp_task_id [MAX_TASKS];
    int exp_vals [MAX_TASKS][16];
    int cpu_cycles;
    int npu_cycles;
    int bp_seen;
    int cfull_seen;
    int cmd_push_count;
    int cmd_accept_count;
    int array_accept_count;
    int res_write_count;
    int ack_count;
    int cmd_pop_count;

    always #(W_HALF_NS) clk_cpu = ~clk_cpu;
    initial begin
        clk_cpu = 1'b0;
        clk_npu = 1'b0;
        #(R_PHASE_NS);
        forever #(R_HALF_NS) clk_npu = ~clk_npu;
    end

    npu_cdc_bridge dut (
        .clk_cpu(clk_cpu), .rst_cpu_n(rst_cpu_n),
        .rst_global_n(rst_global_n), .por_n(por_n),
        .cmd_push(cmd_push), .cmd_snapshot(cmd_snapshot),
        .cmd_full(cmd_full), .cmd_busy(cmd_busy), .ready(ready),
        .fault(fault), .fault_code(fault_code),
        .reset_mismatch(reset_mismatch), .cpu_halt(cpu_halt),
        .result_valid(result_valid), .result_beat(result_beat),
        .result_ack(result_ack), .result_fifo_full(result_fifo_full),
        .session_epoch(session_epoch),
        .clk_npu(clk_npu), .rst_npu_n(rst_npu_n),
        .cmd_pop(cmd_pop), .cmd_data(cmd_data_unused),
        .cmd_empty(cmd_empty_unused), .npu_run(npu_run_unused),
        .array_req_valid(array_req_valid), .array_req_ready(array_req_ready),
        .array_req_a(array_req_a), .array_req_b(array_req_b),
        .array_rsp_valid(array_rsp_valid), .array_rsp_ready(array_rsp_ready),
        .array_rsp_c(array_rsp_c),
        .inj_cpu_fault(inj_cpu_fault), .inj_cpu_code(inj_cpu_code),
        .inj_npu_fault(inj_npu_fault), .inj_npu_code(inj_npu_code),
        .inj_suppress_c12(inj_suppress_c12),
        .inj_suppress_c14(inj_suppress_c14)
    );

    tb_array_model u_array (
        .clk(clk_npu), .rst_n(rst_npu_n),
        .req_valid(array_req_valid), .req_ready(array_req_ready),
        .req_a(array_req_a), .req_b(array_req_b),
        .rsp_valid(array_rsp_valid), .rsp_ready(array_rsp_ready),
        .rsp_c(array_rsp_c)
    );

    always_ff @(posedge clk_cpu) begin
        if (!rst_cpu_n) cpu_cycles <= 0;
        else cpu_cycles <= cpu_cycles + 1;
        if (result_fifo_full) bp_seen <= 1;
        if (cmd_full) cfull_seen <= 1;
        if (result_ack && result_valid) ack_count <= ack_count + 1;
    end

    always_ff @(posedge clk_npu) begin
        if (!rst_npu_n) npu_cycles <= 0;
        else npu_cycles <= npu_cycles + 1;
        if (array_req_valid && array_req_ready)
            array_accept_count <= array_accept_count + 1;
        if (cmd_pop) cmd_pop_count <= cmd_pop_count + 1;
        if (dut.res_winc) res_write_count <= res_write_count + 1;
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk_cpu) begin
        if (rst_cpu_n && (dut.cmd_winc && dut.cmd_wfull))
            $fatal(1, "CDC_TB_FAIL case=%0d reason=cmd_full_write", CASE_ID);
        if (rst_cpu_n && (dut.res_rinc && dut.res_rempty))
            $fatal(1, "CDC_TB_FAIL case=%0d reason=res_empty_read", CASE_ID);
    end
    always_ff @(posedge clk_npu) begin
        if (rst_npu_n && (dut.cmd_pop && dut.cmd_rempty))
            $fatal(1, "CDC_TB_FAIL case=%0d reason=cmd_empty_pop", CASE_ID);
        if (rst_npu_n && (dut.res_winc && dut.res_wfull))
            $fatal(1, "CDC_TB_FAIL case=%0d reason=res_full_write", CASE_ID);
    end
`endif

    task automatic fail(input int code);
        $display("CDC_CASE_FAIL case=%0d code=%0d", CASE_ID, code);
        $fatal(1, "bridge case failure");
    endtask

    task automatic boot(input bit cpu_first);
        por_n = 1'b0;
        rst_global_n = 1'b0;
        rst_cpu_n = 1'b0;
        rst_npu_n = 1'b0;
        repeat (3) @(posedge clk_cpu);
        repeat (3) @(posedge clk_npu);
        @(negedge clk_cpu);
        por_n = 1'b1;
        repeat (2) @(posedge clk_cpu);
        @(negedge clk_cpu);
        rst_global_n = 1'b1;
        if (cpu_first) begin
            @(negedge clk_cpu);
            rst_cpu_n = 1'b1;
            repeat (6) @(posedge clk_npu);
            @(negedge clk_npu);
            rst_npu_n = 1'b1;
        end else begin
            @(negedge clk_npu);
            rst_npu_n = 1'b1;
            repeat (6) @(posedge clk_cpu);
            @(negedge clk_cpu);
            rst_cpu_n = 1'b1;
        end
        wait_ready(4000);
        if (session_epoch !== 4'd1)
            fail(30);
        checks++;
    endtask

    task automatic wait_ready(input int limit);
        int n;
        n = 0;
        while (!ready && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!ready)
            fail(31);
    endtask

    task automatic wait_session(input int value, input int limit);
        int n;
        n = 0;
        while (session_epoch !== value[3:0] && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (session_epoch !== value[3:0])
            fail(32);
    endtask

    task automatic make_command(input int t);
        logic [31:0] tid;
        logic [127:0] ac;
        logic [127:0] bc;
        logic signed [7:0] a [0:15];
        logic signed [7:0] b [0:15];
        int acc;
        tid = 32'h1000 + t;
        ac = '0;
        bc = '0;
        for (int i = 0; i < 16; i++) begin
            a[i] = ((t * 7 + i * 5) % 11) - 5;
            b[i] = ((t * 3 + i * 7) % 9) - 4;
            ac[8*i +: 8] = a[i];
            bc[8*i +: 8] = b[i];
        end
        for (int r = 0; r < 4; r++) begin
            for (int n = 0; n < 4; n++) begin
                acc = 0;
                for (int k = 0; k < 4; k++)
                    acc += a[4*r+k] * b[4*k+n];
                exp_vals[t][4*r+n] = acc;
            end
        end
        exp_task_id[t] = tid;
        cmd_snapshot = {tid, ac, bc};
    endtask

    task automatic push_task(input int t);
        make_command(t);
        while (cmd_full || !ready) @(negedge clk_cpu);
        @(negedge clk_cpu);
        cmd_push = 1'b1;
        cmd_push_count++;
        @(posedge clk_cpu);
        if (!dut.cmd_winc)
            fail(20);
        cmd_accept_count++;
        @(negedge clk_cpu);
        cmd_push = 1'b0;
        expected_tasks++;
        checks++;
    endtask

    task automatic consume_task(input int ack_delay);
        int beats;
        logic [31:0] got_id;
        logic [3:0] got_idx;
        logic got_last;
        int got_val;
        beats = 0;
        while (beats < 16) begin
            while (!result_valid) @(negedge clk_cpu);
            got_id  = result_beat[68:37];
            got_idx = result_beat[36:33];
            got_last = result_beat[32];
            got_val = $signed(result_beat[31:0]);
            if (got_id !== exp_task_id[consumed_tasks]) fail(40);
            if (got_idx !== beats[3:0]) fail(41);
            if (got_last !== (beats == 15)) fail(42);
            if (got_val !== exp_vals[consumed_tasks][beats]) fail(43);
            checks += 4;
            if (ack_delay > 0)
                repeat (ack_delay) @(negedge clk_cpu);
            result_ack = 1'b1;
            @(posedge clk_cpu);
            @(negedge clk_cpu);
            result_ack = 1'b0;
            beats++;
        end
        consumed_tasks++;
    endtask

    task automatic run_pipeline(input int tasks, input int ack_delay);
        for (int t = 0; t < tasks; t++)
            push_task(consumed_tasks + t);
        for (int t = 0; t < tasks; t++)
            consume_task(ack_delay);
        if (consumed_tasks != expected_tasks)
            fail(44);
        if (fault || reset_mismatch)
            fail(45);
        if (cmd_accept_count != tasks)
            fail(46);
        if (array_accept_count != tasks)
            fail(47);
        if (res_write_count != tasks * 16)
            fail(48);
        if (ack_count != tasks * 16)
            fail(49);
        checks += 6;
    endtask

    task automatic clear_scoreboard;
        expected_tasks = 0;
        consumed_tasks = 0;
        beat_idx = 0;
        cmd_push_count = 0;
        cmd_accept_count = 0;
        array_accept_count = 0;
        res_write_count = 0;
        ack_count = 0;
        cmd_pop_count = 0;
        bp_seen = 0;
        cfull_seen = 0;
    endtask

    task automatic measure_thalt(input int limit);
        int start;
        int n;
        n = 0;
        while (!dut.cpu_halt && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!dut.cpu_halt)
            fail(56);
        start = npu_cycles;
        n = 0;
        while (!dut.peer_halt_q && n < limit) begin
            @(posedge clk_npu);
            n++;
        end
        if (!dut.peer_halt_q)
            fail(57);
        if ((npu_cycles - start) > 3)
            fail(58);
        checks++;
    endtask

    task automatic measure_tdetect_c12(input bit want_mismatch, input int limit);
        int start;
        int n;
        n = 0;
        while (!dut.fault_req_q && n < limit) begin
            @(posedge clk_npu);
            n++;
        end
        if (!dut.fault_req_q)
            fail(64);
        start = cpu_cycles;
        n = 0;
        while ((want_mismatch ? !reset_mismatch : !fault) && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (want_mismatch ? !reset_mismatch : !fault)
            fail(59);
        if ((cpu_cycles - start) > 3)
            fail(63);
        checks++;
    endtask

    task automatic measure_tdetect_c14(input int limit);
        int start;
        int n;
        n = 0;
        while (!dut.single_npu_q && n < limit) begin
            @(posedge clk_npu);
            n++;
        end
        if (!dut.single_npu_q)
            fail(65);
        start = cpu_cycles;
        n = 0;
        while (!reset_mismatch && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!reset_mismatch)
            fail(66);
        if ((cpu_cycles - start) > 3)
            fail(67);
        checks++;
    endtask

    task automatic measure_tdetect_cpu_single(input int limit);
        int start;
        int n;
        start = cpu_cycles;
        n = 0;
        while (!reset_mismatch && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!reset_mismatch)
            fail(68);
        if ((cpu_cycles - start) > 3)
            fail(69);
        checks++;
    endtask

    task automatic wait_array_accept(input int limit);
        int n;
        n = 0;
        while (array_accept_count == 0 && n < limit) begin
            @(posedge clk_npu);
            n++;
        end
        if (array_accept_count == 0)
            fail(50);
    endtask

    task automatic wait_ready_drop_and_fault(input int limit);
        int n;
        n = 0;
        while (!fault && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!fault)
            fail(51);
        @(posedge clk_cpu);
        if (ready)
            fail(52);
        checks += 2;
    endtask

    task automatic wait_mismatch(input int limit);
        int n;
        n = 0;
        while (!reset_mismatch && n < limit) begin
            @(posedge clk_cpu);
            n++;
        end
        if (!reset_mismatch)
            fail(53);
        checks++;
    endtask

    task automatic wait_peer_halt(input int limit);
        int n;
        n = 0;
        while (!dut.peer_halt_q && n < limit) begin
            @(posedge clk_npu);
            n++;
        end
        if (!dut.peer_halt_q)
            fail(54);
        if (n > 3)
            fail(55);
        checks += 2;
    endtask

    task automatic global_recover(input int expect_session);
        @(negedge clk_cpu);
        rst_global_n = 1'b0;
        rst_cpu_n = 1'b0;
        rst_npu_n = 1'b0;
        repeat (3) @(posedge clk_cpu);
        if (ready || fault || reset_mismatch || result_valid)
            fail(60);
        @(negedge clk_cpu);
        rst_global_n = 1'b1;
        @(negedge clk_cpu);
        rst_cpu_n = 1'b1;
        repeat (2) @(posedge clk_npu);
        @(negedge clk_npu);
        rst_npu_n = 1'b1;
        wait_ready(4000);
        if (session_epoch !== expect_session[3:0])
            fail(61);
        if (fault || reset_mismatch)
            fail(62);
        checks += 2;
    endtask

    initial begin
        done = 1'b0;
        checks = 0;
        expected_tasks = 0;
        consumed_tasks = 0;
        beat_idx = 0;
        cpu_cycles = 0;
        npu_cycles = 0;
        bp_seen = 0;
        cfull_seen = 0;
        cmd_push_count = 0;
        cmd_accept_count = 0;
        array_accept_count = 0;
        res_write_count = 0;
        ack_count = 0;
        cmd_pop_count = 0;
        cmd_push = 1'b0;
        cmd_snapshot = '0;
        result_ack = 1'b0;
        inj_cpu_fault = 1'b0;
        inj_cpu_code = 4'd0;
        inj_npu_fault = 1'b0;
        inj_npu_code = 4'd0;
        inj_suppress_c12 = 1'b0;
        inj_suppress_c14 = 1'b0;

        boot(MODE == 3 ? 1'b0 : 1'b1);

        case (MODE)
            0: begin
                run_pipeline(3, 0);
            end
            1: begin
                run_pipeline(3, 200);
                if (!bp_seen || !cfull_seen)
                    fail(70);
            end
            2: begin
                run_pipeline(3, 0);
                if (!bp_seen)
                    fail(71);
            end
            3: begin
                run_pipeline(2, 0);
            end
            4: begin
                push_task(0);
                wait_array_accept(500);
                @(negedge clk_cpu);
                rst_global_n = 1'b0;
                rst_cpu_n = 1'b0;
                rst_npu_n = 1'b0;
                repeat (2) @(posedge clk_cpu);
                if (ready || result_valid || fault || reset_mismatch)
                    fail(72);
                @(negedge clk_cpu);
                rst_global_n = 1'b1;
                @(negedge clk_cpu);
                rst_cpu_n = 1'b1;
                wait_session(2, 500);
                @(negedge clk_npu);
                rst_npu_n = 1'b1;
                wait_ready(4000);
                if (reset_mismatch || fault)
                    fail(73);
                clear_scoreboard();
                run_pipeline(1, 0);
                // S30: consume the first event, then reset again while NPU
                // is still in reset.
                @(negedge clk_cpu);
                rst_global_n = 1'b0;
                rst_cpu_n = 1'b0;
                rst_npu_n = 1'b0;
                @(negedge clk_cpu);
                rst_global_n = 1'b1;
                @(negedge clk_cpu);
                rst_cpu_n = 1'b1;
                wait_session(3, 500);
                @(negedge clk_cpu);
                rst_global_n = 1'b0;
                rst_cpu_n = 1'b0;
                @(negedge clk_cpu);
                rst_global_n = 1'b1;
                @(negedge clk_cpu);
                rst_cpu_n = 1'b1;
                @(negedge clk_npu);
                rst_npu_n = 1'b1;
                wait_ready(4000);
                if (session_epoch !== 4'd4)
                    fail(74);
                clear_scoreboard();
                run_pipeline(1, 0);
                checks += 3;
            end
            5: begin
                push_task(0);
                wait_array_accept(500);
                @(negedge clk_cpu);
                rst_cpu_n = 1'b0;
                measure_thalt(20);
                repeat (2) @(posedge clk_cpu);
                @(negedge clk_cpu);
                rst_cpu_n = 1'b1;
                wait_mismatch(10);
                if (!fault)
                    fail(80);
                wait_peer_halt(10);
                checks += 2;
                global_recover(2);
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            6: begin
                push_task(0);
                wait_array_accept(500);
                @(negedge clk_cpu);
                inj_cpu_fault = 1'b1;
                inj_cpu_code = 4'd6;
                measure_thalt(20);
                @(negedge clk_cpu);
                inj_cpu_fault = 1'b0;
                wait_ready_drop_and_fault(10);
                if (fault_code !== 4'd6)
                    fail(81);
                wait_peer_halt(10);
                checks += 2;
                global_recover(2);
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            7: begin
                push_task(0);
                wait_array_accept(500);
                @(negedge clk_npu);
                inj_npu_fault = 1'b1;
                inj_npu_code = 4'd4;
                measure_tdetect_c12(1'b0, 20);
                @(negedge clk_npu);
                inj_npu_fault = 1'b0;
                wait_ready_drop_and_fault(10);
                if (fault_code !== 4'd4)
                    fail(82);
                if (dut.single_npu_q)
                    fail(83);
                checks += 2;
                global_recover(2);
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            8: begin
                push_task(0);
                wait_array_accept(500);
                inj_suppress_c12 = 1'b1;
                @(negedge clk_npu);
                rst_npu_n = 1'b0;
                measure_tdetect_c14(20);
                repeat (2) @(posedge clk_npu);
                @(negedge clk_npu);
                rst_npu_n = 1'b1;
                wait_mismatch(10);
                if (!fault)
                    fail(84);
                checks += 2;
                global_recover(2);
                inj_suppress_c12 = 1'b0;
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            9: begin
                push_task(0);
                wait_array_accept(500);
                inj_suppress_c14 = 1'b1;
                @(negedge clk_npu);
                rst_npu_n = 1'b0;
                repeat (2) @(posedge clk_npu);
                @(negedge clk_npu);
                rst_npu_n = 1'b1;
                measure_tdetect_c12(1'b1, 20);
                wait_mismatch(10);
                if (!fault)
                    fail(85);
                checks += 2;
                global_recover(2);
                inj_suppress_c14 = 1'b0;
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            10: begin
                push_task(0);
                wait_array_accept(500);
                @(negedge clk_cpu);
                inj_cpu_fault = 1'b1;
                inj_cpu_code = 4'd6;
                measure_thalt(20);
                @(negedge clk_cpu);
                inj_cpu_fault = 1'b0;
                wait_ready_drop_and_fault(10);
                @(negedge clk_cpu);
                rst_cpu_n = 1'b0;
                measure_tdetect_cpu_single(20);
                repeat (2) @(posedge clk_cpu);
                @(negedge clk_cpu);
                rst_cpu_n = 1'b1;
                wait_mismatch(10);
                if (!dut.single_cpu_q)
                    fail(86);
                checks += 2;
                global_recover(2);
                clear_scoreboard();
                run_pipeline(1, 0);
            end
            default: fail(90);
        endcase

        if (fault || reset_mismatch)
            fail(91);
        $display("CDC_CASE_PASS case=%0d mode=%0d checks=%0d cmds=%0d beats=%0d bp=%0d cfull=%0d",
                 CASE_ID, MODE, checks, cmd_accept_count,
                 ack_count, bp_seen, cfull_seen);
        checks_out = checks;
        done = 1'b1;
    end

endmodule

module tb_npu_cdc_bridge;
    localparam int WATCHDOG_NS = 4_000_000;

    logic done0, done1, done2, done3, done4, done5;
    logic done6, done7, done8, done9, done10, done11, done12;
    int checks0, checks1, checks2, checks3, checks4, checks5;
    int checks6, checks7, checks8, checks9, checks10, checks11, checks12;

    tb_npu_cdc_bridge_case #(.CASE_ID(0), .MODE(0), .W_HALF_NS(5), .R_HALF_NS(5), .R_PHASE_NS(0)) c0 (.done(done0), .checks_out(checks0));
    tb_npu_cdc_bridge_case #(.CASE_ID(1), .MODE(1), .W_HALF_NS(1), .R_HALF_NS(20), .R_PHASE_NS(0)) c1 (.done(done1), .checks_out(checks1));
    tb_npu_cdc_bridge_case #(.CASE_ID(2), .MODE(2), .W_HALF_NS(20), .R_HALF_NS(1), .R_PHASE_NS(0)) c2 (.done(done2), .checks_out(checks2));
    tb_npu_cdc_bridge_case #(.CASE_ID(3), .MODE(3), .W_HALF_NS(3), .R_HALF_NS(2), .R_PHASE_NS(1)) c3 (.done(done3), .checks_out(checks3));
    tb_npu_cdc_bridge_case #(.CASE_ID(4), .MODE(4), .W_HALF_NS(5), .R_HALF_NS(7), .R_PHASE_NS(2)) c4 (.done(done4), .checks_out(checks4));
    tb_npu_cdc_bridge_case #(.CASE_ID(5), .MODE(5), .W_HALF_NS(5), .R_HALF_NS(5), .R_PHASE_NS(1)) c5 (.done(done5), .checks_out(checks5));
    tb_npu_cdc_bridge_case #(.CASE_ID(6), .MODE(6), .W_HALF_NS(5), .R_HALF_NS(6), .R_PHASE_NS(2)) c6 (.done(done6), .checks_out(checks6));
    tb_npu_cdc_bridge_case #(.CASE_ID(7), .MODE(7), .W_HALF_NS(5), .R_HALF_NS(5), .R_PHASE_NS(2)) c7 (.done(done7), .checks_out(checks7));
    tb_npu_cdc_bridge_case #(.CASE_ID(8), .MODE(8), .W_HALF_NS(5), .R_HALF_NS(5), .R_PHASE_NS(1)) c8 (.done(done8), .checks_out(checks8));
    tb_npu_cdc_bridge_case #(.CASE_ID(9), .MODE(9), .W_HALF_NS(5), .R_HALF_NS(5), .R_PHASE_NS(2)) c9 (.done(done9), .checks_out(checks9));
    tb_npu_cdc_bridge_case #(.CASE_ID(10), .MODE(10), .W_HALF_NS(5), .R_HALF_NS(6), .R_PHASE_NS(1)) c10 (.done(done10), .checks_out(checks10));
    tb_npu_cdc_bridge_case #(.CASE_ID(11), .MODE(5), .W_HALF_NS(1), .R_HALF_NS(100), .R_PHASE_NS(0)) c11 (.done(done11), .checks_out(checks11));
    tb_npu_cdc_bridge_case #(.CASE_ID(12), .MODE(9), .W_HALF_NS(100), .R_HALF_NS(1), .R_PHASE_NS(0)) c12 (.done(done12), .checks_out(checks12));

    initial begin
        $dumpfile("npu_cdc_bridge.vcd");
        $dumpvars(0, tb_npu_cdc_bridge);
    end

    initial begin : watchdog
        #(WATCHDOG_NS);
        $display("CDC_SIM_FAIL reason=watchdog");
        $fatal(1, "watchdog timeout");
    end

    initial begin
        wait (done0 === 1'b1);
        wait (done1 === 1'b1);
        wait (done2 === 1'b1);
        wait (done3 === 1'b1);
        wait (done4 === 1'b1);
        wait (done5 === 1'b1);
        wait (done6 === 1'b1);
        wait (done7 === 1'b1);
        wait (done8 === 1'b1);
        wait (done9 === 1'b1);
        wait (done10 === 1'b1);
        wait (done11 === 1'b1);
        wait (done12 === 1'b1);
        $display("CDC_SIM_DONE checks=%0d cases=13",
                 checks0 + checks1 + checks2 + checks3 + checks4 + checks5 +
                 checks6 + checks7 + checks8 + checks9 + checks10 +
                 checks11 + checks12);
        $finish;
    end
endmodule
