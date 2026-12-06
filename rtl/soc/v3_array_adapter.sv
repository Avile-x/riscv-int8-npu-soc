`timescale 1ns/1ps
`include "npu_types.sv"

// Unpack the two 128-bit operands for the V1 array and pack the 512-bit result.
module v3_array_adapter (
    input  logic         clk,
    input  logic         rst,
    input  logic         req_valid,
    output logic         req_ready,
    input  logic [127:0] req_a,
    input  logic [127:0] req_b,
    output logic         rsp_valid,
    input  logic         rsp_ready,
    output logic [511:0] rsp_c
);
    matrix8_t  a_matrix;
    matrix8_t  b_matrix;
    matrix32_t c_matrix;

    always_comb begin
        for (int r = 0; r < 4; r++) begin
            for (int c = 0; c < 4; c++) begin
                a_matrix[r][c] = req_a[8*(4*r+c) +: 8];
                b_matrix[r][c] = req_b[8*(4*r+c) +: 8];
                rsp_c[32*(4*r+c) +: 32] = c_matrix[r][c];
            end
        end
    end

    systolic_array_4x4 u_array (
        .clk      (clk),
        .rst      (rst),
        .req_valid(req_valid),
        .req_ready(req_ready),
        .req_a    (a_matrix),
        .req_b    (b_matrix),
        .rsp_valid(rsp_valid),
        .rsp_ready(rsp_ready),
        .rsp_c    (c_matrix)
    );
endmodule
