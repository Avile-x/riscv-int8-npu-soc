`timescale 1ns/1ps
`include "npu_types.sv"

module npu_mmio (
    input  logic       clk_i,
    input  logic       rst_ni,
    input  logic       req_i,
    input  logic       we_i,
    input  logic [3:0] be_i,
    input  logic [31:0] addr_i,
    input  logic [31:0] wdata_i,
    output logic       rvalid_o,
    output logic       err_o,
    output logic [31:0] rdata_o,
    output logic       cmd_valid_o,
    input  logic       cmd_ready_i,
    output npu_cmd_t   cmd_o,
    input  logic       result_valid_i,
    output logic       result_ready_o,
    input  npu_result_t result_i
);

    localparam logic [31:0] NPU_BASE     = 32'h0004_0000;
    localparam logic [31:0] NPU_MASK     = 32'hFFFF_FC00;
    localparam logic [31:0] NPU_ID_VALUE = 32'h3155_504E;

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

    npu_mmio_state_t state;

    logic [31:0] task_id_stage;
    logic [31:0] a_stage [0:3];
    logic [31:0] b_stage [0:3];

    logic [31:0] task_id_snap;
    logic [31:0] a_snap [0:3];
    logic [31:0] b_snap [0:3];

    npu_result_t result_q;

    // Packed-vector mirrors of npu_result_t. Yosys 0.52 cannot elaborate
    // struct member selects, so every field access goes through constant
    // slices of these mirrors. The layout is locked by the frozen
    // npu_result_t definition in npu_types.sv (MSB..LSB):
    //   {task_id[31:0], index[3:0], last, value[31:0]}
    localparam int unsigned RES_TASK_ID_HI = 68;
    localparam int unsigned RES_TASK_ID_LO = 37;
    localparam int unsigned RES_INDEX_HI   = 36;
    localparam int unsigned RES_INDEX_LO   = 33;
    localparam int unsigned RES_LAST_BIT   = 32;
    localparam int unsigned RES_VALUE_HI   = 31;
    localparam int unsigned RES_VALUE_LO   = 0;

    logic [RES_TASK_ID_HI:0] result_q_vec;

    assign result_q_vec = result_q;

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

    logic        read_ok;
    logic        write_ok;
    logic [31:0] read_data;
    logic [31:0] status_word;

    assign in_window = ((addr_i & NPU_MASK) == NPU_BASE);
    assign aligned   = (addr_i[1:0] == 2'b00);
    assign full_be   = (be_i == 4'b1111);
    assign offset    = addr_i[9:0];

    assign cmd_valid_o    = (state == NPU_MMIO_ISSUE);
    assign result_ready_o = (state == NPU_MMIO_COMPUTE);

    always_comb begin
        cmd_o = npu_cmd_t'({task_id_snap,
                            a_snap[3], a_snap[2], a_snap[1], a_snap[0],
                            b_snap[3], b_snap[2], b_snap[1], b_snap[0]});
    end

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
            default: ;
        endcase
    end

    always_comb begin
        status_word = {
            25'd0,
            (state == NPU_MMIO_RESULT) ? result_q_vec[RES_LAST_BIT] : 1'b0,
            (state == NPU_MMIO_RESULT) ? result_q_vec[RES_INDEX_HI:RES_INDEX_LO]
                                       : 4'd0,
            (state == NPU_MMIO_RESULT),
            (state != NPU_MMIO_IDLE)
        };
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
            read_data = result_q_vec[RES_TASK_ID_HI:RES_TASK_ID_LO];
        else if (sel_result_meta)
            read_data = {27'd0, result_q_vec[RES_LAST_BIT],
                         result_q_vec[RES_INDEX_HI:RES_INDEX_LO]};
        else if (sel_result_value)
            read_data = result_q_vec[RES_VALUE_HI:RES_VALUE_LO];
    end

    always_comb begin
        read_ok = rst_ni && req_i && !we_i && in_window && aligned && full_be &&
                  (sel_id || sel_status || sel_task_id || (|sel_a) || (|sel_b) ||
                   sel_result_id || sel_result_meta || sel_result_value);
        if (sel_result_id || sel_result_meta || sel_result_value)
            read_ok = read_ok && (state == NPU_MMIO_RESULT);

        write_ok = rst_ni && req_i && we_i && in_window && aligned && full_be;
        if (sel_commit)
            write_ok = write_ok && (wdata_i == 32'd1) && (state == NPU_MMIO_IDLE);
        else if (sel_result_ack)
            write_ok = write_ok && (wdata_i == 32'd1) && (state == NPU_MMIO_RESULT);
        else
            write_ok = write_ok &&
                       (sel_task_id || (|sel_a) || (|sel_b));
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni) begin
            state         <= NPU_MMIO_IDLE;
            task_id_stage <= 32'd0;
            for (int i = 0; i < 4; i++) begin
                a_stage[i] <= 32'd0;
                b_stage[i] <= 32'd0;
                a_snap[i]  <= 32'd0;
                b_snap[i]  <= 32'd0;
            end
            task_id_snap  <= 32'd0;
            result_q      <= '0;
            rvalid_q      <= 1'b0;
            err_q         <= 1'b0;
            rdata_q       <= 32'd0;
        end else begin
            rvalid_q <= 1'b0;
            err_q    <= 1'b0;
            rdata_q  <= 32'd0;

            if (req_i) begin
                rvalid_q <= 1'b1;
                if (read_ok) begin
                    err_q   <= 1'b0;
                    rdata_q <= read_data;
                end else if (write_ok) begin
                    err_q   <= 1'b0;
                    rdata_q <= 32'd0;
                end else begin
                    err_q   <= 1'b1;
                    rdata_q <= 32'd0;
                end
            end

            if (write_ok) begin
                if (sel_task_id) begin
                    task_id_stage <= wdata_i;
                end else if (sel_a[0]) begin
                    a_stage[0] <= wdata_i;
                end else if (sel_a[1]) begin
                    a_stage[1] <= wdata_i;
                end else if (sel_a[2]) begin
                    a_stage[2] <= wdata_i;
                end else if (sel_a[3]) begin
                    a_stage[3] <= wdata_i;
                end else if (sel_b[0]) begin
                    b_stage[0] <= wdata_i;
                end else if (sel_b[1]) begin
                    b_stage[1] <= wdata_i;
                end else if (sel_b[2]) begin
                    b_stage[2] <= wdata_i;
                end else if (sel_b[3]) begin
                    b_stage[3] <= wdata_i;
                end else if (sel_commit) begin
                    task_id_snap <= task_id_stage;
                    a_snap[0]    <= a_stage[0];
                    a_snap[1]    <= a_stage[1];
                    a_snap[2]    <= a_stage[2];
                    a_snap[3]    <= a_stage[3];
                    b_snap[0]    <= b_stage[0];
                    b_snap[1]    <= b_stage[1];
                    b_snap[2]    <= b_stage[2];
                    b_snap[3]    <= b_stage[3];
                    state        <= NPU_MMIO_ISSUE;
                end else if (sel_result_ack) begin
                    if (result_q_vec[RES_LAST_BIT])
                        state <= NPU_MMIO_IDLE;
                    else
                        state <= NPU_MMIO_COMPUTE;
                end
            end

            if (state == NPU_MMIO_ISSUE && cmd_ready_i)
                state <= NPU_MMIO_COMPUTE;

            if (state == NPU_MMIO_COMPUTE && result_valid_i && result_ready_o) begin
                result_q <= result_i;
                state    <= NPU_MMIO_RESULT;
            end
        end
    end

    assign rvalid_o = rvalid_q;
    assign err_o    = err_q;
    assign rdata_o  = rdata_q;

`ifndef SYNTHESIS
    always_ff @(posedge clk_i) begin
        if (rst_ni) begin
            if (state !== NPU_MMIO_IDLE && state !== NPU_MMIO_ISSUE &&
                state !== NPU_MMIO_COMPUTE && state !== NPU_MMIO_RESULT) begin
                $fatal(1, "NPU_MMIO_ASSERT_FAIL reason=state_encoding");
            end
        end
    end
`endif

endmodule
