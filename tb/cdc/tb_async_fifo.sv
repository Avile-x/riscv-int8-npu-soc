`timescale 1ns/1ps

module tb_async_fifo_case #(
    parameter int ADDR_W = 2,
    parameter int DATA_W = 8,
    parameter int W_HALF_NS = 5,
    parameter int R_HALF_NS = 8,
    parameter int R_PHASE_NS = 1,
    parameter int CASE_ID = 0,
    parameter int EXPECT_SAME_EDGE = 0
) (
    output logic done,
    output int checks_out
);
    localparam int DEPTH = 1 << ADDR_W;

    logic wclk;
    logic rclk;
    logic wrst_n;
    logic rrst_n;
    logic winc;
    logic rinc;
    logic [DATA_W-1:0] wdata;
    logic [DATA_W-1:0] rdata;
    logic wfull;
    logic wovf;
    logic rempty;
    logic rundf;

    byte q[$];
    int checks;
    int overlap_accepts;
    int same_edge_accepts;
    logic debug_accepts;
    time w_accept_times[$];
    time r_accept_times[$];
    logic [ADDR_W:0] wgray_prev;
    logic [ADDR_W:0] rgray_prev;

    always @(posedge wclk) begin
        if (wrst_n && dut.wfire) begin
            w_accept_times.push_back($time);
            if (debug_accepts)
                $display("ASYNC_FIFO_DEBUG case=%0d w_accept t=%0t", CASE_ID, $time);
        end
    end

    always @(posedge rclk) begin
        if (rrst_n && dut.rfire) begin
            r_accept_times.push_back($time);
            if (debug_accepts)
                $display("ASYNC_FIFO_DEBUG case=%0d r_accept t=%0t", CASE_ID, $time);
        end
    end

    task automatic compute_same_edge;
        int i;
        int j;
        same_edge_accepts = 0;
        for (i = 0; i < w_accept_times.size(); i++)
            for (j = 0; j < r_accept_times.size(); j++)
                if (w_accept_times[i] == r_accept_times[j])
                    same_edge_accepts++;
    endtask

    always @(posedge wclk) begin
        int changed;
        changed = 0;
        for (int i = 0; i <= ADDR_W; i++)
            changed += (dut.wgray_q[i] ^ wgray_prev[i]);
        if (wrst_n && (changed > 1)) begin
            $display("ASYNC_FIFO_FAIL case=%0d code=9 reason=wgray_multibit", CASE_ID);
            $fatal(1, "write Gray pointer changed more than one bit");
        end
        wgray_prev <= dut.wgray_q;
    end

    always @(posedge rclk) begin
        int changed;
        changed = 0;
        for (int i = 0; i <= ADDR_W; i++)
            changed += (dut.rgray_q[i] ^ rgray_prev[i]);
        if (rrst_n && (changed > 1)) begin
            $display("ASYNC_FIFO_FAIL case=%0d code=9 reason=rgray_multibit", CASE_ID);
            $fatal(1, "read Gray pointer changed more than one bit");
        end
        rgray_prev <= dut.rgray_q;
    end

    async_fifo #(
        .DATA_W(DATA_W),
        .ADDR_W(ADDR_W)
    ) dut (
        .wclk_i  (wclk),
        .wrst_ni (wrst_n),
        .winc_i  (winc),
        .wdata_i (wdata),
        .wfull_o (wfull),
        .wovf_o  (wovf),
        .rclk_i  (rclk),
        .rrst_ni (rrst_n),
        .rinc_i  (rinc),
        .rdata_o (rdata),
        .rempty_o(rempty),
        .rundf_o (rundf)
    );

    initial begin
        wclk = 1'b0;
        forever #(W_HALF_NS) wclk = ~wclk;
    end

    initial begin
        rclk = 1'b0;
        #(R_PHASE_NS);
        forever #(R_HALF_NS) rclk = ~rclk;
    end

    task automatic fail(input int code);
        $display("ASYNC_FIFO_FAIL case=%0d code=%0d", CASE_ID, code);
        $fatal(1, "async fifo case failure");
    endtask

    task automatic wait_full;
        int guard;
        guard = 0;
        while ((wfull !== 1'b1) && (guard < 400)) begin
            @(posedge wclk);
            #1;
            guard++;
        end
        if (wfull !== 1'b1)
            fail(4);
        checks++;
    endtask

    task automatic wait_not_full;
        int guard;
        guard = 0;
        while ((wfull !== 1'b0) && (guard < 400)) begin
            @(posedge wclk);
            #1;
            guard++;
        end
        if (wfull !== 1'b0)
            fail(4);
        checks++;
    endtask

    task automatic wait_not_empty;
        int guard;
        guard = 0;
        while ((rempty !== 1'b0) && (guard < 400)) begin
            @(posedge rclk);
            #1;
            guard++;
        end
        if (rempty !== 1'b0)
            fail(4);
        checks++;
    endtask

    task automatic wait_empty;
        int guard;
        guard = 0;
        while ((rempty !== 1'b1) && (guard < 400)) begin
            @(posedge rclk);
            #1;
            guard++;
        end
        if (rempty !== 1'b1)
            fail(4);
        checks++;
    endtask

    task automatic reset_all;
        wrst_n = 1'b0;
        rrst_n = 1'b0;
        winc = 1'b0;
        rinc = 1'b0;
        wdata = '0;
        q.delete();
        repeat (4) @(posedge wclk);
        repeat (4) @(posedge rclk);
        @(negedge wclk);
        wrst_n = 1'b1;
        @(negedge rclk);
        rrst_n = 1'b1;
        repeat (4) @(posedge wclk);
        repeat (4) @(posedge rclk);
        if ((wfull !== 1'b0) || (wovf !== 1'b0) ||
            (rempty !== 1'b1) || (rundf !== 1'b0))
            fail(1);
        checks += 4;
    endtask

    task automatic write_byte(input logic [DATA_W-1:0] value);
        @(negedge wclk);
        if (wfull !== 1'b0) begin
            $display("ASYNC_FIFO_DEBUG case=%0d write_full wfull=%b wfull_next=%b wovf=%b q=%0d value=%0h wbin=%0d rbin=%0d rgray_sync=%b wgray=%b wgray_next=%b",
                     CASE_ID, wfull, dut.wfull_next, wovf, q.size(), value,
                     dut.wbin_q, dut.rbin_q, dut.rgray_sync2_q, dut.wgray_q,
                     dut.wgray_next);
            fail(2);
        end
        winc = 1'b1;
        wdata = value;
        @(posedge wclk);
        #1;
        q.push_back(value);
        checks++;
        @(negedge wclk);
        winc = 1'b0;
        wdata = '0;
    endtask

    task automatic read_byte(input logic [DATA_W-1:0] expected);
        int guard;
        logic [ADDR_W:0] rbin_before;
        guard = 0;
        while ((rempty !== 1'b0) && (guard < 400)) begin
            @(posedge rclk);
            #1;
            guard++;
        end
        if (rempty !== 1'b0)
            fail(4);
        @(negedge rclk);
        if (rempty !== 1'b0)
            fail(4);
        rbin_before = dut.rbin_q;
        rinc = 1'b1;
        @(posedge rclk);
        if (!dut.rfire)
            fail(10);
        if (rdata !== expected)
            $display("ASYNC_FIFO_DEBUG case=%0d read_mismatch expected=%0h rdata=%0h rbin=%0d rempty=%b q0=%0h",
                     CASE_ID, expected, rdata, dut.rbin_q, rempty,
                     (q.size() > 0) ? q[0] : 8'hxx);
        if (rdata !== expected)
            fail(3);
        #1;
        if (dut.rbin_q !== (rbin_before + 1'b1))
            fail(10);
        if (q.size() == 0)
            fail(6);
        void'(q.pop_front());
        checks++;
        @(negedge rclk);
        rinc = 1'b0;
    endtask

    task automatic write_illegal;
        logic [ADDR_W:0] wbin_before;
        logic [ADDR_W:0] wgray_before;
        @(negedge wclk);
        if (wfull !== 1'b1)
            fail(5);
        wbin_before = dut.wbin_q;
        wgray_before = dut.wgray_q;
        winc = 1'b1;
        wdata = 8'hEE;
        @(posedge wclk);
        #1;
        if (wovf !== 1'b1)
            fail(5);
        if ((dut.wbin_q !== wbin_before) || (dut.wgray_q !== wgray_before))
            fail(5);
        checks++;
        @(negedge wclk);
        winc = 1'b0;
        wdata = '0;
    endtask

    task automatic read_illegal;
        logic [ADDR_W:0] rbin_before;
        logic [ADDR_W:0] rgray_before;
        @(negedge rclk);
        if (rempty !== 1'b1)
            fail(5);
        rbin_before = dut.rbin_q;
        rgray_before = dut.rgray_q;
        rinc = 1'b1;
        @(posedge rclk);
        #1;
        if (rundf !== 1'b1)
            fail(5);
        if ((dut.rbin_q !== rbin_before) || (dut.rgray_q !== rgray_before))
            fail(5);
        checks++;
        @(negedge rclk);
        rinc = 1'b0;
    endtask

    task automatic fill_fifo;
        for (int i = 0; i < DEPTH; i++)
            write_byte(8'h10 + i);
        wait_full();
    endtask

    task automatic drain_fifo;
        while (q.size() != 0)
            read_byte(q[0]);
        wait_empty();
    endtask

    initial begin
        done = 1'b0;
        checks = 0;
        wrst_n = 1'b0;
        rrst_n = 1'b0;
        winc = 1'b0;
        rinc = 1'b0;
        wdata = '0;
        debug_accepts = 1'b0;

        // 1. 初始复位与基本满/空
        reset_all();
        fill_fifo();
        write_illegal();
        drain_fifo();

        // 2. 满 FIFO 远端读撤销 full
        reset_all();
        fill_fifo();
        read_byte(8'h10);
        wait_not_full();
        write_byte(8'h20);
        while (q.size() != 0)
            read_byte(q[0]);
        wait_empty();

        // 3. 空 FIFO 远端写撤销 empty
        reset_all();
        read_illegal();
        write_byte(8'h30);
        wait_not_empty();
        read_byte(8'h30);
        wait_empty();

        // 4. 回绕与连续写读
        reset_all();
        for (int i = 0; i < DEPTH * 3; i++) begin
            if (q.size() == DEPTH) begin
                read_byte(q[0]);
                wait_not_full();
            end
            write_byte(i[7:0]);
        end
        while (q.size() != 0)
            read_byte(q[0]);
        wait_empty();

        // 5. 长背压后恢复
        reset_all();
        fill_fifo();
        repeat (20) @(posedge rclk);
        if (wfull !== 1'b1)
            fail(2);
        if (rdata !== q[0])
            fail(3);
        checks += 2;
        drain_fifo();

        // 6. 同时读写：预填 DEPTH-1，两个请求同时拉高，覆盖两种快慢方向
        reset_all();
        for (int i = 0; i < DEPTH - 1; i++)
            write_byte(8'h40 + i);
        wait_not_empty();
        overlap_accepts = 0;
        debug_accepts = 1'b1;
        w_accept_times.delete();
        r_accept_times.delete();
        @(negedge rclk);
        #1;
        winc = 1'b1;
        wdata = 8'hA0;
        rinc = 1'b1;
        fork
            begin
                @(posedge wclk);
                if (!dut.wfire)
                    fail(10);
                if (winc && rinc)
                    overlap_accepts++;
                q.push_back(8'hA0);
                @(negedge wclk);
                winc = 1'b0;
                wdata = '0;
            end
            begin
                @(posedge rclk);
                if (!dut.rfire)
                    fail(10);
                if (winc && rinc)
                    overlap_accepts++;
                if (rdata !== q[0])
                    $display("ASYNC_FIFO_DEBUG case=%0d overlap_read_mismatch rdata=%0h q0=%0h rbin=%0d rempty=%b wbin=%0d wfull=%b",
                             CASE_ID, rdata, (q.size() > 0) ? q[0] : 8'hxx,
                             dut.rbin_q, rempty, dut.wbin_q, wfull);
                if (rdata !== q[0])
                    fail(3);
                if (q.size() == 0)
                    fail(6);
                void'(q.pop_front());
                @(negedge rclk);
                rinc = 1'b0;
            end
        join
        debug_accepts = 1'b0;
        compute_same_edge();
        if (overlap_accepts == 0)
            fail(11);
        if (EXPECT_SAME_EDGE) begin
            if (same_edge_accepts == 0)
                fail(12);
        end else begin
            if (same_edge_accepts != 0) begin
                $display("ASYNC_FIFO_DEBUG case=%0d same_edge=%0d",
                         CASE_ID, same_edge_accepts);
                foreach (w_accept_times[i])
                    $display("ASYNC_FIFO_DEBUG case=%0d w_time[%0d]=%0t",
                             CASE_ID, i, w_accept_times[i]);
                foreach (r_accept_times[i])
                    $display("ASYNC_FIFO_DEBUG case=%0d r_time[%0d]=%0t",
                             CASE_ID, i, r_accept_times[i]);
                fail(13);
            end
        end
        checks += 2;
        while (q.size() != 0)
            read_byte(q[0]);
        wait_empty();

        // 7. 独立写复位/读复位只检查本域初值
        reset_all();
        write_byte(8'h11);
        wait_not_empty();
        @(negedge wclk);
        wrst_n = 1'b0;
        repeat (2) @(posedge wclk);
        @(negedge wclk);
        wrst_n = 1'b1;
        repeat (4) @(posedge wclk);
        if ((wfull !== 1'b0) || (wovf !== 1'b0))
            fail(1);
        checks += 2;
        @(negedge rclk);
        rrst_n = 1'b0;
        repeat (2) @(posedge rclk);
        @(negedge rclk);
        rrst_n = 1'b1;
        repeat (4) @(posedge rclk);
        if ((rempty !== 1'b1) || (rundf !== 1'b0))
            fail(1);
        checks += 2;
        q.delete();

        // 8. 结束前恢复全局复位，确认无残留诊断
        reset_all();
        if (wovf !== 1'b0 || rundf !== 1'b0 || wfull !== 1'b0 || rempty !== 1'b1)
            fail(8);
        checks += 4;

        $display("ASYNC_FIFO_CASE_PASS case=%0d depth=%0d checks=%0d overlap=%0d same_edge=%0d expect_same_edge=%0d",
                 CASE_ID, DEPTH, checks, overlap_accepts, same_edge_accepts,
                 EXPECT_SAME_EDGE);
        checks_out = checks;
        done = 1'b1;
    end
endmodule

module tb_async_fifo;
    localparam int WATCHDOG_NS = 2_000_000;

    logic done_d2;
    logic done_d4;
    logic done_d8;
    int checks_d2;
    int checks_d4;
    int checks_d8;

    tb_async_fifo_case #(
        .ADDR_W(1),
        .DATA_W(8),
        .W_HALF_NS(5),
        .R_HALF_NS(7),
        .R_PHASE_NS(1),
        .CASE_ID(2)
    ) case_d2 (
        .done(done_d2),
        .checks_out(checks_d2)
    );

    tb_async_fifo_case #(
        .ADDR_W(2),
        .DATA_W(8),
        .W_HALF_NS(9),
        .R_HALF_NS(5),
        .R_PHASE_NS(3),
        .CASE_ID(4)
    ) case_d4 (
        .done(done_d4),
        .checks_out(checks_d4)
    );

    tb_async_fifo_case #(
        .ADDR_W(3),
        .DATA_W(8),
        .W_HALF_NS(5),
        .R_HALF_NS(5),
        .R_PHASE_NS(0),
        .CASE_ID(8),
        .EXPECT_SAME_EDGE(1)
    ) case_d8 (
        .done(done_d8),
        .checks_out(checks_d8)
    );

    initial begin
        $dumpfile("async_fifo.vcd");
        $dumpvars(0, tb_async_fifo);
    end

    initial begin : watchdog
        #(WATCHDOG_NS);
        $display("ASYNC_FIFO_FAIL reason=watchdog");
        $fatal(1, "watchdog timeout");
    end

    initial begin
        wait (done_d2 === 1'b1);
        wait (done_d4 === 1'b1);
        wait (done_d8 === 1'b1);
        if ((checks_d2 <= 0) || (checks_d4 <= 0) || (checks_d8 <= 0)) begin
            $display("ASYNC_FIFO_FAIL reason=empty_checks");
            $fatal(1, "empty checks");
        end
        $display("ASYNC_FIFO_SIM_DONE checks=%0d depth2=%0d depth4=%0d depth8=%0d",
                 checks_d2 + checks_d4 + checks_d8,
                 checks_d2, checks_d4, checks_d8);
        $finish;
    end
endmodule
