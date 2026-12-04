`timescale 1ns/1ps

// V3 MMIO adapter. Keeps the V2 register map and adds VERSION/FAULT/EPOCH
// plus the V3 STATUS bits. Commands are pushed into the bridge with the
// 288-bit staging snapshot valid on the COMMIT edge; results are read from
// the bridge hold slot and consumed by ACK.
module npu_mmio_v3 (
    input  logic        clk_i,
    input  logic        rst_ni,
    input  logic        req_i,
    input  logic        we_i,
    input  logic [3:0]  be_i,
    input  logic [31:0] addr_i,
    input  logic [31:0] wdata_i,
    output logic        rvalid_o,
    output logic        err_o,
    output logic [31:0] rdata_o,

    output logic        cmd_push_o,
    output logic [287:0] cmd_snapshot_o,
    input  logic        cmd_full_i,
    input  logic        cmd_busy_i,
    input  logic        ready_i,
    input  logic        fault_i,
    input  logic [3:0]  fault_code_i,
    input  logic        reset_mismatch_i,
    input  logic [3:0]  reset_epoch_i,

    input  logic        result_valid_i,
    input  logic [68:0] result_beat_i,
    output logic        result_ack_o,
    input  logic        result_fifo_full_i
);

    localparam logic [31:0] NPU_BASE     = 32'h0004_0000;
    localparam logic [31:0] NPU_MASK     = 32'hFFFF_FC00;
    localparam logic [31:0] NPU_ID_VALUE = 32'h3155_504E;
    localparam logic [31:0] NPU_VERSION_VALUE = 32'h0003_0001;

    localparam logic [9:0] OFF_ID          = 10'h000;
    localparam logic [9:0] OFF_STATUS      = 10'h004;
    localparam logic [9:0] OFF_COMMIT      = 10'h008;
    localparam logic [9:0] OFF_TASK_ID     = 10'h00C;
    localparam logic [9:0] OFF_A0          = 10'h010;
    localparam logic [9:0] OFF_A1          = 10'h014;
    localparam logic [9:0] OFF_A2          = 10'h018;
    localparam logic [9:0] OFF_A3          = 10'h01C;
    localparam logic [9:0] OFF_B0          = 10'h020;
    localparam logic [9:0] OFF_B1          = 10'h024;
    localparam logic [9:0] OFF_B2          = 10'h028;
    localparam logic [9:0] OFF_B3          = 10'h02C;
    localparam logic [9:0] OFF_RESULT_ID   = 10'h030;
    localparam logic [9:0] OFF_RESULT_META = 10'h034;
    localparam logic [9:0] OFF_RESULT_VALUE= 10'h038;
    localparam logic [9:0] OFF_RESULT_ACK  = 10'h03C;
    localparam logic [9:0] OFF_VERSION     = 10'h040;
    localparam logic [9:0] OFF_FAULT       = 10'h044;
    localparam logic [9:0] OFF_EPOCH       = 10'h048;

    logic [31:0] task_id_stage;
    logic [31:0] a_stage [0:3];
    logic [31:0] b_stage [0:3];

    logic        rvalid_q;
    logic        err_q;
    logic [31:0] rdata_q;

    logic        in_window;
    logic        aligned;
    logic        full_be;
    logic [9:0]  offset;

    logic        sel_id;
    logic        sel_status;
    logic        sel_commit;
    logic        sel_task_id;
    logic [3:0]  sel_a;
    logic [3:0]  sel_b;
    logic        sel_result_id;
    logic        sel_result_meta;
    logic        sel_result_value;
    logic        sel_result_ack;
    logic        sel_version;
    logic        sel_fault;
    logic        sel_epoch;

    logic        read_ok;
    logic        write_ok;
    logic        commit_ok;
    logic        ack_ok;
    logic [31:0] read_data;
    logic [31:0] status_word;

    assign in_window = ((addr_i & NPU_MASK) == NPU_BASE);
    assign aligned   = (addr_i[1:0] == 2'b00);
    assign full_be   = (be_i == 4'b1111);
    assign offset    = addr_i[9:0];

    assign cmd_snapshot_o = {task_id_stage,
                             a_stage[3], a_stage[2], a_stage[1], a_stage[0],
                             b_stage[3], b_stage[2], b_stage[1], b_stage[0]};

    always_comb begin
        sel_id          = 1'b0;
        sel_status      = 1'b0;
        sel_commit      = 1'b0;
        sel_task_id     = 1'b0;
        sel_a           = 4'b0000;
        sel_b           = 4'b0000;
        sel_result_id   = 1'b0;
        sel_result_meta = 1'b0;
        sel_result_value= 1'b0;
        sel_result_ack  = 1'b0;
        sel_version     = 1'b0;
        sel_fault       = 1'b0;
        sel_epoch       = 1'b0;
        unique case (offset)
            OFF_ID:          sel_id          = 1'b1;
            OFF_STATUS:      sel_status      = 1'b1;
            OFF_COMMIT:      sel_commit      = 1'b1;
            OFF_TASK_ID:     sel_task_id     = 1'b1;
            OFF_A0:          sel_a[0]        = 1'b1;
            OFF_A1:          sel_a[1]        = 1'b1;
            OFF_A2:          sel_a[2]        = 1'b1;
            OFF_A3:          sel_a[3]        = 1'b1;
            OFF_B0:          sel_b[0]        = 1'b1;
            OFF_B1:          sel_b[1]        = 1'b1;
            OFF_B2:          sel_b[2]        = 1'b1;
            OFF_B3:          sel_b[3]        = 1'b1;
            OFF_RESULT_ID:   sel_result_id   = 1'b1;
            OFF_RESULT_META: sel_result_meta = 1'b1;
            OFF_RESULT_VALUE:sel_result_value= 1'b1;
            OFF_RESULT_ACK:  sel_result_ack  = 1'b1;
            OFF_VERSION:     sel_version     = 1'b1;
            OFF_FAULT:       sel_fault       = 1'b1;
            OFF_EPOCH:       sel_epoch       = 1'b1;
            default: ;
        endcase
    end

    always_comb begin
        status_word = 32'd0;
        status_word[0]  = cmd_busy_i;
        status_word[1]  = result_valid_i;
        status_word[5:2] = result_valid_i ? result_beat_i[36:33] : 4'd0;
        status_word[6]  = result_valid_i ? result_beat_i[32] : 1'b0;
        status_word[7]  = cmd_full_i;
        status_word[8]  = result_fifo_full_i;
        status_word[9]  = fault_i;
        status_word[10] = reset_mismatch_i;
        status_word[11] = ready_i;
    end

    always_comb begin
        read_data = 32'd0;
        if (sel_id)
            read_data = NPU_ID_VALUE;
        else if (sel_status)
            read_data = status_word;
        else if (sel_task_id)
            read_data = task_id_stage;
        else if (sel_a[0])
            read_data = a_stage[0];
        else if (sel_a[1])
            read_data = a_stage[1];
        else if (sel_a[2])
            read_data = a_stage[2];
        else if (sel_a[3])
            read_data = a_stage[3];
        else if (sel_b[0])
            read_data = b_stage[0];
        else if (sel_b[1])
            read_data = b_stage[1];
        else if (sel_b[2])
            read_data = b_stage[2];
        else if (sel_b[3])
            read_data = b_stage[3];
        else if (sel_result_id)
            read_data = result_beat_i[68:37];
        else if (sel_result_meta)
            read_data = {27'd0, result_beat_i[32], result_beat_i[36:33]};
        else if (sel_result_value)
            read_data = result_beat_i[31:0];
        else if (sel_version)
            read_data = NPU_VERSION_VALUE;
        else if (sel_fault)
            read_data = {27'd0, fault_code_i, fault_i};
        else if (sel_epoch)
            read_data = {24'd0, 4'd0, reset_epoch_i};
    end

    assign commit_ok = rst_ni && req_i && we_i && in_window && aligned &&
                       full_be && sel_commit && (wdata_i == 32'd1) &&
                       ready_i && !fault_i && !reset_mismatch_i &&
                       !cmd_full_i;
    assign ack_ok = rst_ni && req_i && we_i && in_window && aligned &&
                    full_be && sel_result_ack && (wdata_i == 32'd1) &&
                    result_valid_i && ready_i && !fault_i &&
                    !reset_mismatch_i;
    assign cmd_push_o    = commit_ok;
    assign result_ack_o  = ack_ok;

    always_comb begin
        read_ok = rst_ni && req_i && !we_i && in_window && aligned && full_be &&
                  (sel_id || sel_status || sel_task_id || (|sel_a) || (|sel_b) ||
                   sel_result_id || sel_result_meta || sel_result_value ||
                   sel_version || sel_fault || sel_epoch);
        if (sel_result_id || sel_result_meta || sel_result_value)
            read_ok = read_ok && result_valid_i && ready_i && !fault_i &&
                      !reset_mismatch_i;

        write_ok = rst_ni && req_i && we_i && in_window && aligned && full_be;
        if (sel_commit)
            write_ok = write_ok && (wdata_i == 32'd1) && ready_i &&
                       !fault_i && !reset_mismatch_i && !cmd_full_i;
        else if (sel_result_ack)
            write_ok = write_ok && (wdata_i == 32'd1) && result_valid_i &&
                       ready_i && !fault_i && !reset_mismatch_i;
        else
            write_ok = write_ok && (sel_task_id || (|sel_a) || (|sel_b));
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            task_id_stage <= 32'd0;
            for (int i = 0; i < 4; i++) begin
                a_stage[i] <= 32'd0;
                b_stage[i] <= 32'd0;
            end
            rvalid_q <= 1'b0;
            err_q    <= 1'b0;
            rdata_q  <= 32'd0;
        end else begin
            rvalid_q <= 1'b0;
            err_q    <= 1'b0;
            rdata_q  <= 32'd0;

            if (req_i) begin
                rvalid_q <= 1'b1;
                if (read_ok) begin
                    rdata_q <= read_data;
                end else if (write_ok) begin
                    rdata_q <= 32'd0;
                end else begin
                    err_q   <= 1'b1;
                    rdata_q <= 32'd0;
                end
            end

            if (write_ok) begin
                if (sel_task_id)
                    task_id_stage <= wdata_i;
                else if (sel_a[0])
                    a_stage[0] <= wdata_i;
                else if (sel_a[1])
                    a_stage[1] <= wdata_i;
                else if (sel_a[2])
                    a_stage[2] <= wdata_i;
                else if (sel_a[3])
                    a_stage[3] <= wdata_i;
                else if (sel_b[0])
                    b_stage[0] <= wdata_i;
                else if (sel_b[1])
                    b_stage[1] <= wdata_i;
                else if (sel_b[2])
                    b_stage[2] <= wdata_i;
                else if (sel_b[3])
                    b_stage[3] <= wdata_i;
            end
        end
    end

    assign rvalid_o = rvalid_q;
    assign err_o    = err_q;
    assign rdata_o  = rdata_q;

endmodule
