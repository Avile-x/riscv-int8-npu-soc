`timescale 1ns/1ps

module tb_npu_mmio_v3;
    logic clk;
    logic rst_n;
    logic req;
    logic we;
    logic [3:0] be;
    logic [31:0] addr;
    logic [31:0] wdata;
    logic rvalid;
    logic err;
    logic [31:0] rdata;

    logic cmd_push;
    logic [287:0] cmd_snapshot;
    logic cmd_full;
    logic cmd_busy;
    logic ready;
    logic fault;
    logic [3:0] fault_code;
    logic reset_mismatch;
    logic [3:0] epoch;
    logic result_valid;
    logic [68:0] result_beat;
    logic result_ack;
    logic result_fifo_full;

    int checks;

    always #5 clk = ~clk;

    npu_mmio_v3 dut (
        .clk_i(clk), .rst_ni(rst_n),
        .req_i(req), .we_i(we), .be_i(be), .addr_i(addr), .wdata_i(wdata),
        .rvalid_o(rvalid), .err_o(err), .rdata_o(rdata),
        .cmd_push_o(cmd_push), .cmd_snapshot_o(cmd_snapshot),
        .cmd_full_i(cmd_full), .cmd_busy_i(cmd_busy),
        .ready_i(ready), .fault_i(fault), .fault_code_i(fault_code),
        .reset_mismatch_i(reset_mismatch), .reset_epoch_i(epoch),
        .result_valid_i(result_valid), .result_beat_i(result_beat),
        .result_ack_o(result_ack),
        .result_fifo_full_i(result_fifo_full)
    );

    task automatic fail(input int code);
        $display("NPU_MMIO_V3_FAIL code=%0d", code);
        $fatal(1, "mmio v3 unit failure");
    endtask

    task automatic bus_write(input logic [31:0] a, input logic [31:0] d,
                             output logic saw_push, output logic saw_ack,
                             output logic saw_err);
        @(negedge clk);
        req = 1'b1; we = 1'b1; be = 4'hF; addr = a; wdata = d;
        #1;
        saw_push = cmd_push;
        saw_ack = result_ack;
        @(posedge clk);
        #1;
        saw_err = err;
        if (!rvalid) fail(1);
        @(negedge clk);
        req = 1'b0; we = 1'b0;
    endtask

    task automatic bus_read(input logic [31:0] a,
                            output logic [31:0] d,
                            output logic saw_err);
        @(negedge clk);
        req = 1'b1; we = 1'b0; be = 4'hF; addr = a; wdata = 32'd0;
        #1;
        @(posedge clk);
        #1;
        saw_err = err;
        d = rdata;
        if (!rvalid) fail(2);
        @(negedge clk);
        req = 1'b0;
    endtask

    logic [31:0] value;
    logic e;
    logic push;
    logic ack;

    initial begin
        clk = 1'b0;
        rst_n = 1'b0;
        req = 1'b0;
        we = 1'b0;
        be = 4'h0;
        addr = 32'd0;
        wdata = 32'd0;
        cmd_full = 1'b0;
        cmd_busy = 1'b0;
        ready = 1'b1;
        fault = 1'b0;
        fault_code = 4'd0;
        reset_mismatch = 1'b0;
        epoch = 4'd1;
        result_valid = 1'b0;
        result_beat = 69'd0;
        result_fifo_full = 1'b0;
        checks = 0;

        repeat (3) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        bus_read(32'h0004_0040, value, e);
        if (e || value !== 32'h0003_0001) fail(10);
        checks++;
        bus_read(32'h0004_0000, value, e);
        if (e || value !== 32'h3155_504E) fail(11);
        checks++;
        bus_read(32'h0004_0048, value, e);
        if (e || value !== 32'h0000_0001) fail(12);
        checks++;
        bus_read(32'h0004_0044, value, e);
        if (e || value !== 32'h0000_0000) fail(13);
        checks++;

        // Staging and a successful COMMIT. The snapshot is valid on the
        // COMMIT cycle; the MMIO must pulse cmd_push exactly then.
        bus_write(32'h0004_000C, 32'h1122_3344, push, ack, e);
        if (e || push || ack) fail(20);
        bus_write(32'h0004_0010, 32'h0302_0100, push, ack, e);
        bus_write(32'h0004_0020, 32'h0706_0504, push, ack, e);
        if (e || push || ack) fail(21);
        bus_write(32'h0004_0008, 32'd1, push, ack, e);
        if (e || !push || ack) fail(22);
        if (cmd_snapshot[287:256] !== 32'h1122_3344) fail(23);
        if (cmd_snapshot[255:128] !== {96'd0, 32'h0302_0100}) fail(24);
        if (cmd_snapshot[127:0] !== {96'd0, 32'h0706_0504}) fail(25);
        checks += 4;

        // COMMIT rejected by full / not-ready / fault / mismatch.
        cmd_full = 1'b1;
        bus_write(32'h0004_0008, 32'd1, push, ack, e);
        if (!e || push) fail(30);
        checks++;
        cmd_full = 1'b0;
        ready = 1'b0;
        bus_write(32'h0004_0008, 32'd1, push, ack, e);
        if (!e || push) fail(31);
        checks++;
        ready = 1'b1;
        fault = 1'b1; fault_code = 4'd4;
        bus_write(32'h0004_0008, 32'd1, push, ack, e);
        if (!e || push) fail(32);
        checks++;
        bus_read(32'h0004_0044, value, e);
        if (e || value !== 32'h0000_0009) fail(33);
        checks++;
        fault = 1'b0; fault_code = 4'd0;
        reset_mismatch = 1'b1;
        bus_write(32'h0004_0008, 32'd1, push, ack, e);
        if (!e || push) fail(34);
        checks++;
        reset_mismatch = 1'b0;

        // RO writes and unmapped/unaligned accesses.
        bus_write(32'h0004_0004, 32'd1, push, ack, e);
        if (!e || push || ack) fail(40);
        checks++;
        bus_write(32'h0004_0040, 32'd1, push, ack, e);
        if (!e) fail(41);
        checks++;
        bus_write(32'h0004_0100, 32'd1, push, ack, e);
        if (!e) fail(42);
        checks++;
        bus_read(32'h0004_0041, value, e);
        if (!e) fail(43);
        checks++;

        // Result reads and ACK validity.
        bus_read(32'h0004_0030, value, e);
        if (!e) fail(50);
        checks++;
        result_valid = 1'b1;
        result_beat = {32'hA1B2_C3D4, 4'd5, 1'b0, 32'hFFFF_FFFB};
        bus_read(32'h0004_0030, value, e);
        if (e || value !== 32'hA1B2_C3D4) fail(51);
        checks++;
        bus_read(32'h0004_0034, value, e);
        if (e || value !== 32'h0000_0005) fail(52);
        checks++;
        bus_read(32'h0004_0038, value, e);
        if (e || value !== 32'hFFFF_FFFB) fail(53);
        checks++;
        bus_write(32'h0004_003C, 32'd1, push, ack, e);
        if (e || !ack || push) fail(54);
        checks++;
        result_valid = 1'b0;
        bus_write(32'h0004_003C, 32'd1, push, ack, e);
        if (!e || ack) fail(55);
        checks++;

        $display("NPU_MMIO_V3_PASS checks=%0d", checks);
        $finish;
    end

    initial begin : watchdog
        #100000;
        $display("NPU_MMIO_V3_FAIL reason=watchdog");
        $fatal(1, "watchdog");
    end
endmodule
