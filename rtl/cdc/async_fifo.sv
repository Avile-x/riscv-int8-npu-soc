`timescale 1ns/1ps

module async_fifo #(
    parameter int DATA_W = 8,
    parameter int ADDR_W = 2
) (
    input  logic              wclk_i,
    input  logic              wrst_ni,
    input  logic              winc_i,
    input  logic [DATA_W-1:0] wdata_i,
    output logic              wfull_o,
    output logic              wovf_o,
    input  logic              rclk_i,
    input  logic              rrst_ni,
    input  logic              rinc_i,
    output logic [DATA_W-1:0] rdata_o,
    output logic              rempty_o,
    output logic              rundf_o
);
    localparam int DEPTH = 1 << ADDR_W;
    localparam int PTR_W = ADDR_W + 1;

    logic [DATA_W-1:0] mem [0:DEPTH-1];

    logic [PTR_W-1:0] wbin_q;
    logic [PTR_W-1:0] wgray_q;
    logic [PTR_W-1:0] rbin_q;
    logic [PTR_W-1:0] rgray_q;

    (* async_reg = "true" *) logic [PTR_W-1:0] wgray_sync1_q;
    (* async_reg = "true" *) logic [PTR_W-1:0] wgray_sync2_q;
    (* async_reg = "true" *) logic [PTR_W-1:0] rgray_sync1_q;
    (* async_reg = "true" *) logic [PTR_W-1:0] rgray_sync2_q;

    logic wfire;
    logic rfire;
    logic [PTR_W-1:0] wbin_next;
    logic [PTR_W-1:0] wgray_next;
    logic [PTR_W-1:0] rbin_next;
    logic [PTR_W-1:0] rgray_next;
    logic wfull_next;
    logic rempty_next;

    function automatic [PTR_W-1:0] bin2gray(input [PTR_W-1:0] bin);
        bin2gray = bin ^ (bin >> 1);
    endfunction

    assign wfire = winc_i && !wfull_o;
    assign rfire = rinc_i && !rempty_o;

    assign wbin_next  = wbin_q + {{(PTR_W-1){1'b0}}, wfire};
    assign wgray_next = bin2gray(wbin_next);
    assign rbin_next  = rbin_q + {{(PTR_W-1){1'b0}}, rfire};
    assign rgray_next = bin2gray(rbin_next);

    generate
        if (ADDR_W == 1) begin : g_full_depth2
            assign wfull_next = (wgray_next == ~rgray_sync2_q);
        end else begin : g_full_generic
            assign wfull_next = (wgray_next ==
                {~rgray_sync2_q[PTR_W-1:PTR_W-2],
                 rgray_sync2_q[PTR_W-3:0]});
        end
    endgenerate

    assign rempty_next = (rgray_next == wgray_sync2_q);
    assign rdata_o = mem[rbin_q[ADDR_W-1:0]];

    always_ff @(posedge wclk_i or negedge wrst_ni) begin
        if (!wrst_ni) begin
            wbin_q  <= '0;
            wgray_q <= '0;
            wfull_o <= 1'b0;
            wovf_o  <= 1'b0;
        end else begin
            if (wfire)
                mem[wbin_q[ADDR_W-1:0]] <= wdata_i;
            wbin_q  <= wbin_next;
            wgray_q <= wgray_next;
            wfull_o <= wfull_next;
            if (winc_i && wfull_o)
                wovf_o <= 1'b1;
        end
    end

    always_ff @(posedge rclk_i or negedge rrst_ni) begin
        if (!rrst_ni) begin
            rbin_q   <= '0;
            rgray_q  <= '0;
            rempty_o <= 1'b1;
            rundf_o  <= 1'b0;
        end else begin
            rbin_q   <= rbin_next;
            rgray_q  <= rgray_next;
            rempty_o <= rempty_next;
            if (rinc_i && rempty_o)
                rundf_o <= 1'b1;
        end
    end

    always_ff @(posedge rclk_i or negedge rrst_ni) begin
        if (!rrst_ni) begin
            wgray_sync1_q <= '0;
            wgray_sync2_q <= '0;
        end else begin
            wgray_sync1_q <= wgray_q;
            wgray_sync2_q <= wgray_sync1_q;
        end
    end

    always_ff @(posedge wclk_i or negedge wrst_ni) begin
        if (!wrst_ni) begin
            rgray_sync1_q <= '0;
            rgray_sync2_q <= '0;
        end else begin
            rgray_sync1_q <= rgray_q;
            rgray_sync2_q <= rgray_sync1_q;
        end
    end
endmodule
