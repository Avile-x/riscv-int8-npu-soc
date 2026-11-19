// V2-T02-B unit-level TB for npu_mmio (v2-mmio-spec.md §13.1).
//
// Components:
//   - bus BFM: one request per cycle, variable gaps, continuous streams
//   - independent reference scoreboard: staging/snapshot/state/held beat and
//     the exact next-cycle response, re-derived from the spec (not from the
//     DUT source); every cycle is compared against DUT outputs
//   - producer (result) BFM: 16 beats with idle gaps, stall/backpressure,
//     plus protocol-violation injections (+inj_*); violations are detected
//     by the independent producer checker, not by the MMIO
//   - four-state X/Z input injections (+inj_x_*/+inj_z_*) for the Icarus
//     sim4 runs; any unknown on a valid input is a hard failure
//   - +inject_watchdog: bounded-run negative test (runner timeout, exit 2)
//
// Pass markers are printed only after every directed and randomized phase
// completes; any fatal exits nonzero without a pass marker.
//
// SPDX-License-Identifier: MIT

`timescale 1ns/1ps
`include "npu_types.sv"

module tb_npu_mmio;

    // ---------------------------------------------------------------- DUT
    logic       clk_i   = 1'b0;
    logic       rst_ni  = 1'b0;
    logic       req_i   = 1'b0;
    logic       we_i    = 1'b0;
    logic [3:0] be_i    = 4'b0000;
    logic [31:0] addr_i = 32'd0;
    logic [31:0] wdata_i = 32'd0;
    logic       rvalid_o;
    logic       err_o;
    logic [31:0] rdata_o;
    logic       cmd_valid_o;
    logic       cmd_ready_i = 1'b0;
    npu_cmd_t   cmd_o;
    logic       result_valid_i;
    logic       result_ready_o;
    npu_result_t result_i;

    // input overrides: the TB drives raw values; injection overrides (X/Z)
    // replace them for one cycle under the four-state runs.
    logic       rst_ni_eff;
    logic       req_eff;
    logic       we_eff;
    logic [3:0] be_eff;
    logic [31:0] addr_eff;
    logic [31:0] wdata_eff;
    logic       cmd_ready_eff;
    logic       result_valid_eff;
    npu_result_t result_eff;

    npu_mmio dut (
        .clk_i          (clk_i),
        .rst_ni         (rst_ni_eff),
        .req_i          (req_eff),
        .we_i           (we_eff),
        .be_i           (be_eff),
        .addr_i         (addr_eff),
        .wdata_i        (wdata_eff),
        .rvalid_o       (rvalid_o),
        .err_o          (err_o),
        .rdata_o        (rdata_o),
        .cmd_valid_o    (cmd_valid_o),
        .cmd_ready_i    (cmd_ready_eff),
        .cmd_o          (cmd_o),
        .result_valid_i (result_valid_eff),
        .result_ready_o (result_ready_o),
        .result_i       (result_eff)
    );

    // ------------------------------------------------- input overrides
    logic       rst_ovr      = 1'b0;
    logic       req_ovr      = 1'b0;
    logic       we_ovr       = 1'b0;
    logic       be_ovr       = 1'b0;
    logic       addr_ovr     = 1'b0;
    logic       wdata_ovr    = 1'b0;
    logic       cmd_ready_ovr= 1'b0;
    logic       rvalid_ovr   = 1'b0; // result_valid
    logic       result_ovr   = 1'b0; // result fields
    logic       rst_ovr_v;
    logic       req_ovr_v;
    logic       we_ovr_v;
    logic [3:0] be_ovr_v;
    logic [31:0] addr_ovr_v;
    logic [31:0] wdata_ovr_v;
    logic       cmd_ready_ovr_v;
    logic       rvalid_ovr_v;
    npu_result_t result_ovr_v;

    assign rst_ni_eff        = rst_ovr        ? rst_ovr_v        : rst_ni;
    assign req_eff           = req_ovr        ? req_ovr_v        : req_i;
    assign we_eff            = we_ovr         ? we_ovr_v         : we_i;
    assign be_eff            = be_ovr         ? be_ovr_v         : be_i;
    assign addr_eff          = addr_ovr       ? addr_ovr_v       : addr_i;
    assign wdata_eff         = wdata_ovr      ? wdata_ovr_v      : wdata_i;
    assign cmd_ready_eff     = cmd_ready_ovr  ? cmd_ready_ovr_v  : cmd_ready_i;
    assign result_valid_eff  = rvalid_ovr     ? rvalid_ovr_v     : result_valid_i;
    assign result_eff        = result_ovr     ? result_ovr_v     : result_i;

    // ------------------------------------------------------------- clock
    always #5 clk_i = ~clk_i;

    // ---------------------------------------------------- pass counters
    integer transactions = 0;
    integer checks        = 0;
    integer illegal_cases = 0;
    integer reset_cases   = 0;
    integer random_cases  = 0;
    integer backpressure_cases = 0;
    integer staging_cases = 0;
    integer continuous_cases = 0;
    integer cycle_count   = 0;

    // ------------------------------------------------------ fail helper
    task automatic fail(input string reason);
        $display("MMIO_ASSERT_FAIL reason=%s cycle=%0d", reason, cycle_count);
        $fatal(1, "MMIO_ASSERT_FAIL reason=%s", reason);
    endtask

    // ============================================================
    // Reference scoreboard (independent model, typed from the spec)
    // ============================================================
    logic [31:0] m_task_id_stage;
    logic [31:0] m_a_stage [0:3];
    logic [31:0] m_b_stage [0:3];
    logic [31:0] m_task_id_snap;
    logic [31:0] m_a_snap [0:3];
    logic [31:0] m_b_snap [0:3];
    npu_mmio_state_t m_state;
    npu_result_t m_result_q;

    logic [31:0] exp_rvalid_q;
    logic [31:0] exp_err_q;
    logic [31:0] exp_rdata_q;
    logic [32:0] exp_q [$];   // {err, rdata}

    // --- combinational decode (spec §3.2/§4.1/§5.1) ---
    logic        m_in_window;
    logic        m_aligned;
    logic        m_full_be;
    logic [9:0]  m_offset;
    logic        m_sel_id, m_sel_status, m_sel_commit, m_sel_task_id;
    logic [3:0]  m_sel_a, m_sel_b;
    logic        m_sel_result_id, m_sel_result_meta, m_sel_result_value, m_sel_result_ack;
    logic [31:0] m_read_data;
    logic [31:0] m_status_word;
    logic        m_read_ok;
    logic        m_write_ok;

    assign m_in_window = ((addr_eff & 32'hFFFF_FC00) == 32'h0004_0000);
    assign m_aligned   = (addr_eff[1:0] == 2'b00);
    assign m_full_be   = (be_eff == 4'b1111);
    assign m_offset    = addr_eff[9:0];

    always_comb begin
        m_sel_id           = 1'b0;
        m_sel_status       = 1'b0;
        m_sel_commit       = 1'b0;
        m_sel_task_id      = 1'b0;
        m_sel_a            = 4'b0000;
        m_sel_b            = 4'b0000;
        m_sel_result_id    = 1'b0;
        m_sel_result_meta  = 1'b0;
        m_sel_result_value = 1'b0;
        m_sel_result_ack   = 1'b0;
        case (m_offset)
            10'h000: m_sel_id           = 1'b1;
            10'h004: m_sel_status       = 1'b1;
            10'h008: m_sel_commit       = 1'b1;
            10'h00C: m_sel_task_id      = 1'b1;
            10'h010: m_sel_a[0]         = 1'b1;
            10'h014: m_sel_a[1]         = 1'b1;
            10'h018: m_sel_a[2]         = 1'b1;
            10'h01C: m_sel_a[3]         = 1'b1;
            10'h020: m_sel_b[0]         = 1'b1;
            10'h024: m_sel_b[1]         = 1'b1;
            10'h028: m_sel_b[2]         = 1'b1;
            10'h02C: m_sel_b[3]         = 1'b1;
            10'h030: m_sel_result_id    = 1'b1;
            10'h034: m_sel_result_meta  = 1'b1;
            10'h038: m_sel_result_value = 1'b1;
            10'h03C: m_sel_result_ack   = 1'b1;
            default: ;
        endcase
    end

    always_comb begin
        m_status_word = {
            25'd0,
            (m_state == NPU_MMIO_RESULT) ? m_result_q.last : 1'b0,
            (m_state == NPU_MMIO_RESULT) ? m_result_q.index : 4'd0,
            (m_state == NPU_MMIO_RESULT),
            (m_state != NPU_MMIO_IDLE)
        };
    end

    always_comb begin
        m_read_data = 32'd0;
        if (m_sel_id)
            m_read_data = 32'h3155_504E;
        else if (m_sel_status)
            m_read_data = m_status_word;
        else if (m_sel_task_id)
            m_read_data = m_task_id_stage;
        else if (m_sel_a[0])
            m_read_data = m_a_stage[0];
        else if (m_sel_a[1])
            m_read_data = m_a_stage[1];
        else if (m_sel_a[2])
            m_read_data = m_a_stage[2];
        else if (m_sel_a[3])
            m_read_data = m_a_stage[3];
        else if (m_sel_b[0])
            m_read_data = m_b_stage[0];
        else if (m_sel_b[1])
            m_read_data = m_b_stage[1];
        else if (m_sel_b[2])
            m_read_data = m_b_stage[2];
        else if (m_sel_b[3])
            m_read_data = m_b_stage[3];
        else if (m_sel_result_id)
            m_read_data = m_result_q.task_id;
        else if (m_sel_result_meta)
            m_read_data = {27'd0, m_result_q.last, m_result_q.index};
        else if (m_sel_result_value)
            m_read_data = m_result_q.value;
    end

    always_comb begin
        m_read_ok = rst_ni_eff && req_eff && !we_eff && m_in_window &&
                    m_aligned && m_full_be &&
                    (m_sel_id || m_sel_status || m_sel_task_id ||
                     (|m_sel_a) || (|m_sel_b) ||
                     m_sel_result_id || m_sel_result_meta ||
                     m_sel_result_value);
        if (m_sel_result_id || m_sel_result_meta || m_sel_result_value)
            m_read_ok = m_read_ok && (m_state == NPU_MMIO_RESULT);

        m_write_ok = rst_ni_eff && req_eff && we_eff && m_in_window &&
                     m_aligned && m_full_be;
        if (m_sel_commit)
            m_write_ok = m_write_ok && (wdata_eff == 32'd1) &&
                         (m_state == NPU_MMIO_IDLE);
        else if (m_sel_result_ack)
            m_write_ok = m_write_ok && (wdata_eff == 32'd1) &&
                         (m_state == NPU_MMIO_RESULT);
        else
            m_write_ok = m_write_ok &&
                         (m_sel_task_id || (|m_sel_a) || (|m_sel_b));
    end

    // --- model update at each edge (mirrors spec §5-§7, typed here) ---
    always_ff @(posedge clk_i) begin
        if (!rst_ni_eff) begin
            m_state        <= NPU_MMIO_IDLE;
            m_task_id_stage<= 32'd0;
            for (int i = 0; i < 4; i++) begin
                m_a_stage[i] <= 32'd0;
                m_b_stage[i] <= 32'd0;
                m_a_snap[i]  <= 32'd0;
                m_b_snap[i]  <= 32'd0;
            end
            m_task_id_snap <= 32'd0;
            m_result_q     <= '0;
            exp_q.delete();
        end else begin
            if (req_eff) begin
                if (m_read_ok)
                    exp_q.push_back({1'b0, m_read_data});
                else if (m_write_ok)
                    exp_q.push_back({1'b0, 32'd0});
                else
                    exp_q.push_back({1'b1, 32'd0});
            end

            if (m_write_ok) begin
                if (m_sel_task_id) begin
                    m_task_id_stage <= wdata_eff;
                end else if (m_sel_a[0]) begin
                    m_a_stage[0] <= wdata_eff;
                end else if (m_sel_a[1]) begin
                    m_a_stage[1] <= wdata_eff;
                end else if (m_sel_a[2]) begin
                    m_a_stage[2] <= wdata_eff;
                end else if (m_sel_a[3]) begin
                    m_a_stage[3] <= wdata_eff;
                end else if (m_sel_b[0]) begin
                    m_b_stage[0] <= wdata_eff;
                end else if (m_sel_b[1]) begin
                    m_b_stage[1] <= wdata_eff;
                end else if (m_sel_b[2]) begin
                    m_b_stage[2] <= wdata_eff;
                end else if (m_sel_b[3]) begin
                    m_b_stage[3] <= wdata_eff;
                end else if (m_sel_commit) begin
                    m_task_id_snap <= m_task_id_stage;
                    m_a_snap[0]    <= m_a_stage[0];
                    m_a_snap[1]    <= m_a_stage[1];
                    m_a_snap[2]    <= m_a_stage[2];
                    m_a_snap[3]    <= m_a_stage[3];
                    m_b_snap[0]    <= m_b_stage[0];
                    m_b_snap[1]    <= m_b_stage[1];
                    m_b_snap[2]    <= m_b_stage[2];
                    m_b_snap[3]    <= m_b_stage[3];
                    m_state        <= NPU_MMIO_ISSUE;
                end else if (m_sel_result_ack) begin
                    if (m_result_q.last)
                        m_state <= NPU_MMIO_IDLE;
                    else
                        m_state <= NPU_MMIO_COMPUTE;
                end
            end

            if (m_state == NPU_MMIO_ISSUE && cmd_ready_eff)
                m_state <= NPU_MMIO_COMPUTE;

            if (m_state == NPU_MMIO_COMPUTE && result_valid_eff) begin
                m_result_q <= result_eff;
                m_state    <= NPU_MMIO_RESULT;
            end
        end
    end

    // ============================================================
    // Producer (result) BFM: 16 compliant beats, idle gaps, stalls,
    // plus violation injections (detected by the independent checker)
    // ============================================================
    logic        bfm_active = 1'b0;
    logic [3:0]  bfm_idx    = 4'd0;
    logic [31:0] bfm_id     = 32'd0;
    logic        bfm_hold   = 1'b0; // stall: keep current beat, present next only when cleared
    logic [5:0]  bfm_gap_cnt = 6'd0;
    logic [5:0]  bfm_gap_sel = 6'd0; // idle cycles between beats (test-configurable)
    logic        bfm_gap_run = 1'b0;
    logic [2:0]  jitter_cnt  = 3'd0;
    logic        inj_early_last, inj_bad_index, inj_dup_beat, inj_id_mismatch,
                 inj_valid_jitter;

    initial begin
        bfm_gap_sel = 6'd0;
        inj_early_last  = $test$plusargs("inj_early_last");
        inj_bad_index   = $test$plusargs("inj_bad_index");
        inj_dup_beat    = $test$plusargs("inj_dup_beat");
        inj_id_mismatch = $test$plusargs("inj_id_mismatch");
        inj_valid_jitter= $test$plusargs("inj_valid_jitter");
    end

    always_ff @(posedge clk_i) begin
        if (!rst_ni_eff) begin
            bfm_active <= 1'b0;
            bfm_idx    <= 4'd0;
            bfm_id     <= 32'd0;
            bfm_hold   <= 1'b0;
            bfm_gap_cnt<= 6'd0;
            bfm_gap_run<= 1'b0;
            jitter_cnt <= 3'd0;
        end else begin
            if (cmd_valid_o && cmd_ready_eff) begin
                bfm_active <= 1'b1;
                bfm_idx    <= 4'd0;
                bfm_id     <= cmd_o.task_id;
                bfm_gap_run<= 1'b1;
                bfm_gap_cnt<= bfm_gap_sel;
            end
            if (bfm_active && result_valid_eff && result_ready_o) begin
                if (bfm_idx == 4'd15) begin
                    bfm_active <= 1'b0;
                    bfm_idx    <= 4'd0;
                end else begin
                    if (inj_dup_beat && (bfm_idx == 4'd7)) begin
                        bfm_idx <= bfm_idx;   /* repeat index 7 */
                    end else if (inj_bad_index && (bfm_idx == 4'd3)) begin
                        bfm_idx <= 4'd5;      /* skip index 4 */
                    end else begin
                        bfm_idx <= bfm_idx + 4'd1;
                    end
                    bfm_gap_run <= 1'b1;
                    bfm_gap_cnt <= bfm_gap_sel;
                end
            end
            if (bfm_gap_run) begin
                if (bfm_gap_cnt != 6'd0)
                    bfm_gap_cnt <= bfm_gap_cnt - 6'd1;
                else
                    bfm_gap_run <= 1'b0;
            end
            if (inj_valid_jitter && bfm_active && (bfm_idx == 4'd4) &&
                !result_ready_o) begin
                jitter_cnt <= jitter_cnt + 3'd1;
            end else begin
                jitter_cnt <= 3'd0;
            end
        end
    end

    task automatic bfm_set_gap(input [5:0] gap);
        @(negedge clk_i);
        bfm_gap_sel = gap;
        @(posedge clk_i);
    endtask

    task automatic bfm_stall();
        @(negedge clk_i);
        bfm_hold = 1'b1;
        @(posedge clk_i);
    endtask

    task automatic bfm_resume();
        @(negedge clk_i);
        bfm_hold = 1'b0;
        @(posedge clk_i);
    endtask

    logic [31:0] bfm_value;
    logic [31:0] bfm_id_drv;
    assign bfm_id_drv = (inj_id_mismatch && (bfm_idx == 4'd2)) ?
                        (bfm_id ^ 32'h0000_0001) : bfm_id;
    assign bfm_value  = bfm_id_drv ^ ({28'd0, bfm_idx} * 32'd2654435769);

    assign result_valid_i = bfm_active && !bfm_hold &&
                            !(bfm_gap_run && (bfm_gap_cnt != 6'd0)) &&
                            !(inj_valid_jitter && (jitter_cnt == 3'd2));
    assign result_i.task_id = bfm_id_drv;
    assign result_i.index   = bfm_idx;
    assign result_i.last    = inj_early_last ? (bfm_idx == 4'd5) :
                                               (bfm_idx == 4'd15);
    assign result_i.value   = bfm_value;

    // ============================================================
    // Independent producer protocol checker (spec §6.5): catches BFM
    // violations that the MMIO deliberately does not check.
    // ============================================================
    logic        pc_active     = 1'b0;
    logic [3:0]  pc_expect_idx = 4'd0;
    logic [31:0] pc_expect_id  = 32'd0;
    logic        pc_valid_prev = 1'b0;
    logic        pc_ready_prev = 1'b0;
    npu_result_t pc_result_prev;

    always_ff @(posedge clk_i) begin
        if (!rst_ni_eff) begin
            pc_active      <= 1'b0;
            pc_expect_idx  <= 4'd0;
            pc_expect_id   <= 32'd0;
            pc_valid_prev  <= 1'b0;
            pc_ready_prev  <= 1'b0;
        end else begin
            if (cmd_valid_o && cmd_ready_eff) begin
                pc_active     <= 1'b1;
                pc_expect_idx <= 4'd0;
                pc_expect_id  <= cmd_o.task_id;
            end
            if (pc_active && result_valid_eff && result_ready_o) begin
                if (result_eff.task_id !== pc_expect_id)
                    $fatal(1, "MMIO_ASSERT_FAIL reason=producer_id_mismatch");
                if (result_eff.index !== pc_expect_idx) begin
                    if (result_eff.index < pc_expect_idx)
                        $fatal(1, "MMIO_ASSERT_FAIL reason=producer_dup_beat");
                    else
                        $fatal(1, "MMIO_ASSERT_FAIL reason=producer_bad_index");
                end
                if (result_eff.last !== (pc_expect_idx == 4'd15))
                    $fatal(1, "MMIO_ASSERT_FAIL reason=producer_last_mismatch");
                if (pc_expect_idx == 4'd15)
                    pc_active <= 1'b0;
                else
                    pc_expect_idx <= pc_expect_idx + 4'd1;
            end
            if (pc_valid_prev && !pc_ready_prev && !result_valid_eff)
                $fatal(1, "MMIO_ASSERT_FAIL reason=producer_valid_drop");
            if (pc_valid_prev && !pc_ready_prev &&
                result_valid_eff && !result_ready_o) begin
                if (result_eff !== pc_result_prev)
                    $fatal(1, "MMIO_ASSERT_FAIL reason=producer_instability");
            end
            pc_valid_prev <= result_valid_eff;
            pc_ready_prev <= result_ready_o;
            pc_result_prev<= result_eff;
        end
    end

    // ============================================================
    // Four-state input checking: any unknown on an active input fails.
    // result_i fields are only required to be known while valid (spec
    // §6.5: "正常未有效载荷不要求有意义值").
    // ============================================================
    always_ff @(posedge clk_i) begin
        if ((^rst_ni_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_rst_n",
                   (rst_ni_eff === 1'bz) ? "z" : "x");
        if ((^req_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_req",
                   (req_eff === 1'bz) ? "z" : "x");
        if ((^we_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_we",
                   (we_eff === 1'bz) ? "z" : "x");
        if ((^be_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_be",
                   (be_eff === 4'bzzzz) ? "z" : "x");
        if ((^addr_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_addr",
                   (addr_eff === 32'hZZZZ_ZZZZ) ? "z" : "x");
        if ((^wdata_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_wdata",
                   (wdata_eff === 32'hZZZZ_ZZZZ) ? "z" : "x");
        if ((^cmd_ready_eff) === 1'bx)
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_cmd_ready",
                   (cmd_ready_eff === 1'bz) ? "z" : "x");
        if ((^result_valid_eff) === 1'bx) begin
            $fatal(1, "MMIO_ASSERT_FAIL reason=%s_result_valid",
                   (result_valid_eff === 1'bz) ? "z" : "x");
        end
        if (result_valid_eff === 1'b1) begin
            if ((^result_eff.task_id) === 1'bx)
                $fatal(1, "MMIO_ASSERT_FAIL reason=%s_result",
                       (result_eff.task_id === 32'hZZZZ_ZZZZ) ? "z" : "x");
            if ((^result_eff.index) === 1'bx)
                $fatal(1, "MMIO_ASSERT_FAIL reason=%s_result",
                       (result_eff.index === 4'bzzzz) ? "z" : "x");
            if ((^result_eff.last) === 1'bx)
                $fatal(1, "MMIO_ASSERT_FAIL reason=%s_result",
                       (result_eff.last === 1'bz) ? "z" : "x");
            if ((^result_eff.value) === 1'bx)
                $fatal(1, "MMIO_ASSERT_FAIL reason=%s_result",
                       (result_eff.value === 32'hZZZZ_ZZZZ) ? "z" : "x");
        end
    end

    // ============================================================
    // Output checker: per-cycle comparison of DUT vs the scoreboard,
    // including continuous request/response interleaving.
    // ============================================================
    logic cmd_valid_o_prev;
    npu_cmd_t cmd_o_prev;
    logic req_prev_cycle;

    always @(negedge clk_i) begin
        #1;
        if (rst_ni_eff) begin
            if (rvalid_o) begin
                if (exp_q.size() == 0)
                    fail("unexpected_rvalid");
                begin
                    logic [32:0] exp;
                    exp = exp_q.pop_front();
                    if (err_o !== exp[32])
                        fail("err_mismatch");
                    if (rdata_o !== exp[31:0])
                        fail("rdata_mismatch");
                    transactions = transactions + 1;
                    checks = checks + 1;
                end
            end else begin
                if (exp_q.size() != 0)
                    fail("missing_response");
            end
            if (cmd_valid_o !== (m_state == NPU_MMIO_ISSUE))
                fail("cmd_valid_mismatch");
            if (result_ready_o !== (m_state == NPU_MMIO_COMPUTE))
                fail("result_ready_mismatch");
            if (cmd_o !== {m_task_id_snap, m_a_snap[3], m_a_snap[2],
                           m_a_snap[1], m_a_snap[0],
                           m_b_snap[3], m_b_snap[2],
                           m_b_snap[1], m_b_snap[0]})
                fail("cmd_mismatch");
            if (cmd_valid_o && cmd_valid_o_prev && (cmd_o !== cmd_o_prev))
                fail("cmd_unstable");
        end
        cmd_valid_o_prev = cmd_valid_o;
        cmd_o_prev       = cmd_o;
        req_prev_cycle   = req_eff;
        cycle_count      = cycle_count + 1;
    end

    // ============================================================
    // Bus BFM tasks
    // ============================================================
    task automatic bus_idle(input int n);
        for (int i = 0; i < n; i++) @(posedge clk_i);
    endtask

    task automatic bus_write(input [31:0] addr, input [31:0] data,
                             input [3:0] be = 4'b1111);
        @(negedge clk_i);
        req_i   = 1'b1;
        we_i    = 1'b1;
        be_i    = be;
        addr_i  = addr;
        wdata_i = data;
        @(posedge clk_i);
        #1;
        req_i = 1'b0;
        we_i  = 1'b0;
    endtask

    task automatic bus_read(input [31:0] addr, output logic [31:0] data,
                            output logic err, input [3:0] be = 4'b1111);
        @(negedge clk_i);
        req_i   = 1'b1;
        we_i    = 1'b0;
        be_i    = be;
        addr_i  = addr;
        wdata_i = 32'd0;
        @(posedge clk_i);
        #1;
        req_i = 1'b0;
        we_i  = 1'b0;
        // response is visible in the next cycle
        @(negedge clk_i);
        #1;
        data = rdata_o;
        err  = err_o;
    endtask

    // Expect helper: wait one cycle for the response of the request issued
    // during the previous cycle, then check (for raw request streams).
    task automatic check_raw_response(input logic [31:0] exp_data,
                                      input logic exp_err);
        @(negedge clk_i);
        #1;
        if (!rvalid_o)            fail("raw_missing_response");
        if (err_o !== exp_err)    fail("raw_err_mismatch");
        if (rdata_o !== exp_data) fail("raw_rdata_mismatch");
        checks      = checks + 1;
        transactions = transactions + 1;
    endtask

    // ------------------------------------------------------------ test
    task automatic t_reset();
        @(negedge clk_i);
        rst_ni = 1'b0;
        @(posedge clk_i);
        @(posedge clk_i);
        @(posedge clk_i);
        @(negedge clk_i);
        rst_ni = 1'b1;
        @(posedge clk_i);
        @(negedge clk_i);
    endtask

    task automatic t_check_id();
        logic [31:0] data;
        logic        err;
        bus_read(32'h0004_0000, data, err);
        if (err !== 1'b0)          fail("id_read_err");
        if (data !== 32'h3155_504E) fail("id_value");
        checks = checks + 1;
    endtask

    task automatic t_check_status(input logic [31:0] exp_status);
        logic [31:0] data;
        logic        err;
        bus_read(32'h0004_0004, data, err);
        if (err !== 1'b0)  fail("status_read_err");
        if (data !== exp_status)
            fail("status_value");
        checks = checks + 1;
    endtask

    // Submit a full task: 9 staging writes + COMMIT. cmd_ready is held low
    // from before COMMIT until ready_delay idle cycles after the COMMIT
    // response, so the ISSUE handshake is deterministically delayed.
    task automatic t_submit(input [31:0] id, input logic [127:0] pa,
                            input logic [127:0] pb, input int ready_delay);
        logic [31:0] data;
        logic        err;
        bus_write(32'h0004_000C, id);
        bus_idle(0);
        for (int i = 0; i < 4; i++) begin
            bus_write(32'h0004_0010 + 32'(i * 4), pa[32*i +: 32]);
            bus_idle(0);
        end
        for (int i = 0; i < 4; i++) begin
            bus_write(32'h0004_0020 + 32'(i * 4), pb[32*i +: 32]);
            bus_idle(0);
        end
        cmd_ready_i = 1'b0;   // block the ISSUE handshake
        // COMMIT: response arrives next cycle
        bus_write(32'h0004_0008, 32'h1);
        // verify COMMIT response while cmd_valid is held
        check_raw_response(32'd0, 1'b0);
        for (int i = 0; i < ready_delay; i++) @(posedge clk_i);
        @(negedge clk_i);
        cmd_ready_i = 1'b1;
        @(posedge clk_i);
        @(negedge clk_i);
    endtask

    // Read/ACK one beat and compare against expected fields. First waits
    // (bounded) until the MMIO reports RESULT_VALID, covering producer gaps.
    task automatic t_beat(input logic [31:0] exp_id,
                          input logic [3:0] exp_idx,
                          input logic exp_last,
                          input logic [31:0] exp_value);
        logic [31:0] data, data2, value;
        logic        err;
        integer      k;
        for (k = 0; k < 64; k++) begin
            bus_read(32'h0004_0004, data, err);
            if (err !== 1'b0) fail("beat_wait_err");
            if (data[1]) begin
                data = 32'd0;
                break;
            end
        end
        if (k == 64) fail("beat_wait_timeout");
        bus_read(32'h0004_0004, data, err);
        if (err !== 1'b0) fail("beat_status_err");
        if (data !== {25'd0, exp_last, exp_idx, 1'b1, 1'b1})
            fail("beat_status_value");
        checks = checks + 1;
        bus_read(32'h0004_0030, data, err);
        if (err !== 1'b0) fail("beat_id_err");
        if (data !== exp_id) fail("beat_id_value");
        checks = checks + 1;
        bus_read(32'h0004_0034, data, err);
        if (err !== 1'b0) fail("beat_meta_err");
        if (data !== {27'd0, exp_last, exp_idx}) fail("beat_meta_value");
        checks = checks + 1;
        bus_read(32'h0004_0038, value, err);
        if (err !== 1'b0) fail("beat_value_err");
        if (value !== exp_value) fail("beat_value_data");
        checks = checks + 1;
        // duplicate reads are non-destructive (§9.6)
        bus_read(32'h0004_0038, data2, err);
        if (err !== 1'b0) fail("beat_value2_err");
        if (data2 !== value) fail("beat_value2_data");
        checks = checks + 1;
        // ACK
        bus_write(32'h0004_003C, 32'h1);
        check_raw_response(32'd0, 1'b0);
    endtask

    // Full task: submit, drain 16 beats, verify final IDLE state.
    task automatic t_full_task(input [31:0] id, input logic [127:0] pa,
                               input logic [127:0] pb, input int ready_delay,
                               input int gap);
        logic [31:0] value;
        logic [3:0]  idx;
        logic        last;
        bfm_set_gap(6'(gap));
        t_submit(id, pa, pb, ready_delay);
        for (int i = 0; i < 16; i++) begin
            idx  = i[3:0];
            last = (i == 15);
            value = id ^ ({28'd0, idx} * 32'd2654435769);
            t_beat(id, idx, last, value);
        end
        // IDLE after final ACK
        t_check_status(32'd0);
        bfm_set_gap(6'd0);
    endtask

    // Illegal access with side-effect verification: staging must be intact.
    task automatic t_illegal_read(input [31:0] addr, input [3:0] be = 4'b1111);
        logic [31:0] data;
        logic        err;
        bus_read(addr, data, err, be);
        if (err !== 1'b1) fail("illegal_read_not_err");
        if (data !== 32'd0) fail("illegal_read_data");
        checks = checks + 1;
        illegal_cases = illegal_cases + 1;
    endtask

    task automatic t_illegal_write(input [31:0] addr, input [31:0] data = 32'd0,
                                   input [3:0] be = 4'b1111);
        logic [31:0] rd;
        logic        err;
        bus_write(addr, data, be);
        check_raw_response(32'd0, 1'b1);
        illegal_cases = illegal_cases + 1;
    endtask

    // ============================================================
    // Injection scheduling (four-state runs)
    // ============================================================
    localparam int INJECT_CYCLE = 40;
    logic [3:0] inj_sel;
    logic       inj_armed;

    initial begin
        inj_sel  = 4'd0;
        inj_armed = 1'b0;
        if ($test$plusargs("inj_x_req"))        {inj_armed, inj_sel} = {1'b1, 4'd1};
        if ($test$plusargs("inj_x_we"))         {inj_armed, inj_sel} = {1'b1, 4'd2};
        if ($test$plusargs("inj_x_be"))         {inj_armed, inj_sel} = {1'b1, 4'd3};
        if ($test$plusargs("inj_x_addr"))       {inj_armed, inj_sel} = {1'b1, 4'd4};
        if ($test$plusargs("inj_x_wdata"))      {inj_armed, inj_sel} = {1'b1, 4'd5};
        if ($test$plusargs("inj_x_rst_n"))      {inj_armed, inj_sel} = {1'b1, 4'd6};
        if ($test$plusargs("inj_x_cmd_ready"))  {inj_armed, inj_sel} = {1'b1, 4'd7};
        if ($test$plusargs("inj_x_rvalid"))     {inj_armed, inj_sel} = {1'b1, 4'd8};
        if ($test$plusargs("inj_x_rfields"))    {inj_armed, inj_sel} = {1'b1, 4'd9};
        if ($test$plusargs("inj_z_be"))         {inj_armed, inj_sel} = {1'b1, 4'd10};
        if ($test$plusargs("inj_z_addr"))       {inj_armed, inj_sel} = {1'b1, 4'd11};
        if ($test$plusargs("inj_z_rfields"))    {inj_armed, inj_sel} = {1'b1, 4'd12};
    end

    always_ff @(posedge clk_i) begin
        if (inj_armed && (cycle_count == INJECT_CYCLE)) begin
`ifndef VERILATOR
            case (inj_sel)
                4'd1:  begin req_ovr <= 1'b1; req_ovr_v <= 1'bx; end
                4'd2:  begin we_ovr <= 1'b1; we_ovr_v <= 1'bx; end
                4'd3:  begin be_ovr <= 1'b1; be_ovr_v <= 4'bxxxx; end
                4'd4:  begin addr_ovr <= 1'b1; addr_ovr_v <= 32'hXXXX_XXXX; end
                4'd5:  begin wdata_ovr <= 1'b1; wdata_ovr_v <= 32'hXXXX_XXXX; end
                4'd6:  begin rst_ovr <= 1'b1; rst_ovr_v <= 1'bx; end
                4'd7:  begin cmd_ready_ovr <= 1'b1; cmd_ready_ovr_v <= 1'bx; end
                4'd8:  begin rvalid_ovr <= 1'b1; rvalid_ovr_v <= 1'bx; end
                4'd9:  begin
                    rvalid_ovr <= 1'b1;
                    rvalid_ovr_v <= 1'b1;
                    result_ovr <= 1'b1;
                    result_ovr_v.task_id <= 32'hXXXX_XXXX;
                    result_ovr_v.index   <= 4'bxxxx;
                    result_ovr_v.last    <= 1'bx;
                    result_ovr_v.value   <= 32'hXXXX_XXXX;
                end
                4'd10: begin be_ovr <= 1'b1; be_ovr_v <= 4'bzzzz; end
                4'd11: begin addr_ovr <= 1'b1; addr_ovr_v <= 32'hZZZZ_ZZZZ; end
                4'd12: begin
                    rvalid_ovr <= 1'b1;
                    rvalid_ovr_v <= 1'b1;
                    result_ovr <= 1'b1;
                    result_ovr_v.task_id <= 32'hZZZZ_ZZZZ;
                    result_ovr_v.index   <= 4'bzzzz;
                    result_ovr_v.last    <= 1'bz;
                    result_ovr_v.value   <= 32'hZZZZ_ZZZZ;
                end
                default: ;
            endcase
`endif
        end
        if (cycle_count == INJECT_CYCLE + 1) begin
            req_ovr       <= 1'b0;
            we_ovr        <= 1'b0;
            be_ovr        <= 1'b0;
            addr_ovr      <= 1'b0;
            wdata_ovr     <= 1'b0;
            rst_ovr       <= 1'b0;
            cmd_ready_ovr <= 1'b0;
            rvalid_ovr    <= 1'b0;
            result_ovr    <= 1'b0;
        end
    end

    // ============================================================
    // Main test sequence
    // ============================================================
    logic [31:0] va [0:3];
    logic [31:0] vb [0:3];
    logic [31:0] data, data2;
    logic        err;
    integer      i, j;
    logic [31:0] lfsr;

    initial begin
        cmd_ready_i = 1'b1;

        if ($test$plusargs("inject_watchdog")) begin
            forever @(posedge clk_i);
        end

        // ---------------- reset and post-reset ID check
        t_reset();
        t_check_id();
        t_check_status(32'd0);

        // ---------------- §9.8/§5.3: read-empty and illegal accesses in IDLE
        t_illegal_read(32'h0004_0030);   // RESULT_ID, no result
        t_illegal_read(32'h0004_0034);   // RESULT_META
        t_illegal_read(32'h0004_0038);   // RESULT_VALUE
        t_illegal_read(32'h0004_0008);   // WO read
        t_illegal_read(32'h0004_003C);   // WO read
        t_illegal_read(32'h0004_0040);   // unmapped
        t_illegal_read(32'h0004_03FC);   // unmapped
        t_illegal_read(32'h0004_0400);   // out of window (forced)
        t_illegal_read(32'h0004_0006);   // misaligned
        t_illegal_read(32'h0004_0038, 4'b0011);  // halfword read
        t_illegal_read(32'h0004_0038, 4'b0001);  // byte read
        t_illegal_write(32'h0004_0000, 32'hDEAD_BEEF);  // RO write
        t_illegal_write(32'h0004_0004, 32'h1);          // RO write
        t_illegal_write(32'h0004_0010, 32'h5A, 4'b0001);// byte write staging
        t_illegal_write(32'h0004_0010, 32'h5A, 4'b0011);// half write staging
        t_illegal_write(32'h0004_0008, 32'h0);          // COMMIT wdata=0
        t_illegal_write(32'h0004_0008, 32'h2);          // COMMIT wdata=2
        t_illegal_write(32'h0004_003C, 32'h1);          // ACK in IDLE
        t_illegal_write(32'h0004_003C, 32'h2);          // ACK wdata=2
        t_illegal_write(32'h0004_0040, 32'h1);          // unmapped write
        t_illegal_write(32'h0004_03FC, 32'h1);          // unmapped write
        t_illegal_write(32'h0004_0400, 32'h1);          // out of window

        // staging must be untouched by all of the above
        bus_read(32'h0004_000C, data, err);
        if (err !== 1'b0 || data !== 32'd0) fail("staging_polluted_id");
        checks = checks + 1;
        for (i = 0; i < 4; i++) begin
            bus_read(32'h0004_0010 + 32'(i * 4), data, err);
            if (err !== 1'b0 || data !== 32'd0) fail("staging_polluted_a");
            checks = checks + 1;
            bus_read(32'h0004_0020 + 32'(i * 4), data, err);
            if (err !== 1'b0 || data !== 32'd0) fail("staging_polluted_b");
            checks = checks + 1;
        end

        // ---------------- continuous illegal stream (§9.10)
        begin
            // Drive 4 back-to-back illegal reads; every response must
            // correspond to the previous cycle's request. Responses start
            // one cycle after the first request, so each check runs while
            // the next request is already being driven.
            for (i = 0; i < 4; i++) begin
                @(negedge clk_i);
                if (i != 0) begin
                    #1;
                    if (!rvalid_o) fail("stream_missing_response");
                    if (err_o !== 1'b1) fail("stream_err");
                    checks        = checks + 1;
                    transactions  = transactions + 1;
                    illegal_cases = illegal_cases + 1;
                    continuous_cases = continuous_cases + 1;
                end
                req_i  = 1'b1;
                we_i   = 1'b0;
                be_i   = 4'b1111;
                addr_i = 32'h0004_0040;
                @(posedge clk_i);
                #1;
            end
            req_i = 1'b0;
            we_i  = 1'b0;
            @(negedge clk_i);
            #1;
            if (!rvalid_o) fail("stream_missing_response");
            if (err_o !== 1'b1) fail("stream_err");
            checks        = checks + 1;
            transactions  = transactions + 1;
            illegal_cases = illegal_cases + 1;
            continuous_cases = continuous_cases + 1;
        end

        // ---------------- §9.1/§9.2/§9.3: first full task, delayed
        // cmd_ready handshake
        for (i = 0; i < 4; i++) begin
            va[i] = 32'hA0B1C2D3 ^ (32'(i) * 32'h0001_0101);
            vb[i] = 32'h10203040 ^ (32'(i) * 32'h0101_0001);
        end
        t_full_task(32'h1111_1111, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 3, 0);

        // ---------------- §9.4-A: pre-commit staging rewrite
        bus_write(32'h0004_000C, 32'hAAAA_AAAA);
        bus_write(32'h0004_0010, 32'hBBBB_BBBB);
        bus_write(32'h0004_000C, 32'h2222_2222);   // overwrite before COMMIT
        // snapshot must take 0x22222222
        t_full_task(32'h2222_2222, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0, 0);

        // ---------------- §9.4-B: post-commit staging rewrite
        begin
            bfm_set_gap(6'd2);
            t_submit(32'h3333_3333, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            // rewrite staging during COMPUTE/ISSUE
            bus_write(32'h0004_000C, 32'h4444_4444);
            bus_write(32'h0004_0010, 32'hCAFE_CAFE);
            bus_read(32'h0004_000C, data, err);
            if (err !== 1'b0 || data !== 32'h4444_4444) fail("stage_rewrite_id");
            checks = checks + 1;
            bus_read(32'h0004_0010, data, err);
            if (err !== 1'b0 || data !== 32'hCAFE_CAFE) fail("stage_rewrite_a0");
            checks = checks + 1;
            // beats still belong to the committed snapshot 0x33333333
            for (i = 0; i < 16; i++) begin
                logic [3:0] idx;
                logic       last;
                logic [31:0] value;
                idx  = i[3:0];
                last = (i == 15);
                value = 32'h3333_3333 ^ ({28'd0, idx} * 32'd2654435769);
                t_beat(32'h3333_3333, idx, last, value);
            end
            t_check_status(32'd0);
            staging_cases = staging_cases + 2;
            bfm_set_gap(6'd0);
        end

        // ---------------- §9.5: busy COMMIT is rejected
        begin
            bfm_set_gap(6'd1);
            t_submit(32'h5555_5555, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            t_illegal_write(32'h0004_0008, 32'h1);   // busy COMMIT
            t_illegal_write(32'h0004_0008, 32'h2);   // busy COMMIT bad operand
            // BUSY must stay 1 while the task is in flight
            bus_read(32'h0004_0004, data, err);
            if (err !== 1'b0 || !data[0]) fail("busy_status");
            checks = checks + 1;
            for (i = 0; i < 16; i++) begin
                logic [3:0] idx;
                logic       last;
                logic [31:0] value;
                idx  = i[3:0];
                last = (i == 15);
                value = 32'h5555_5555 ^ ({28'd0, idx} * 32'd2654435769);
                t_beat(32'h5555_5555, idx, last, value);
            end
            t_check_status(32'd0);
            bfm_set_gap(6'd0);
        end

        // ---------------- §9.7: result backpressure
        begin
            bfm_set_gap(6'd0);
            t_submit(32'h6666_6666, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            // beat 0 arrives; hold it for 40 idle cycles
            for (i = 0; i < 16; i++) begin
                logic [3:0] idx;
                logic       last;
                logic [31:0] value;
                idx  = i[3:0];
                last = (i == 15);
                value = 32'h6666_6666 ^ ({28'd0, idx} * 32'd2654435769);
                if (i == 5) begin
                    // verify beat 5 held, then stall without ACK
                    bus_read(32'h0004_0030, data, err);
                    if (err !== 1'b0 || data !== 32'h6666_6666) fail("bp_id");
                    checks = checks + 1;
                    bus_idle(40);
                    bus_read(32'h0004_0004, data, err);
                    if (err !== 1'b0 ||
                        data !== {25'd0, 1'b0, 4'd5, 1'b1, 1'b1})
                        fail("bp_status");
                    checks = checks + 1;
                    bus_read(32'h0004_0038, data2, err);
                    if (err !== 1'b0 || data2 !== value) fail("bp_value");
                    checks = checks + 1;
                    backpressure_cases = backpressure_cases + 1;
                end
                t_beat(32'h6666_6666, idx, last, value);
            end
            t_check_status(32'd0);
        end

        // ---------------- §9.8: read-empty while COMPUTE has no beat,
        // illegal ACK, then normal resume
        begin
            bfm_set_gap(6'd8);
            t_submit(32'h7777_7777, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            // COMPUTE with result_ready=1 and no beat yet
            bus_idle(1);
            t_illegal_read(32'h0004_0038);
            t_illegal_write(32'h0004_003C, 32'h1);   // empty ACK
            t_illegal_write(32'h0004_003C, 32'h0);
            for (i = 0; i < 16; i++) begin
                logic [3:0] idx;
                logic       last;
                logic [31:0] value;
                idx  = i[3:0];
                last = (i == 15);
                value = 32'h7777_7777 ^ ({28'd0, idx} * 32'd2654435769);
                t_beat(32'h7777_7777, idx, last, value);
            end
            t_check_status(32'd0);
            bfm_set_gap(6'd0);
        end

        // ---------------- §9.9-A: reset at the COMMIT edge
        begin
            bus_write(32'h0004_000C, 32'h8888_8888);
            // COMMIT issued while rst_ni drops on the same edge
            @(negedge clk_i);
            req_i   = 1'b1;
            we_i    = 1'b1;
            be_i    = 4'b1111;
            addr_i  = 32'h0004_0008;
            wdata_i = 32'h1;
            rst_ni  = 1'b0;
            @(posedge clk_i);
            #1;
            req_i = 1'b0;
            we_i  = 1'b0;
            bus_idle(1);
            @(negedge clk_i);
            rst_ni = 1'b1;
            @(posedge clk_i);
            @(negedge clk_i);
            // no COMMIT response was produced; MMIO IDLE with cleared state
            if (rvalid_o !== 1'b0) fail("reset_edge_rvalid");
            t_check_id();
            t_check_status(32'd0);
            bus_read(32'h0004_000C, data, err);
            if (err !== 1'b0 || data !== 32'd0) fail("reset_edge_staging");
            checks = checks + 1;
            reset_cases = reset_cases + 1;
        end

        // ---------------- §9.9-B: reset during COMPUTE
        begin
            bfm_set_gap(6'd1);
            t_submit(32'h9999_9999, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            bus_idle(3);   // a beat or two may have been accepted
            @(negedge clk_i);
            rst_ni = 1'b0;
            @(posedge clk_i);
            @(posedge clk_i);
            @(posedge clk_i);
            @(negedge clk_i);
            rst_ni = 1'b1;
            @(posedge clk_i);
            @(negedge clk_i);
            t_check_id();
            t_check_status(32'd0);
            bus_read(32'h0004_000C, data, err);
            if (err !== 1'b0 || data !== 32'd0) fail("reset_compute_staging");
            checks = checks + 1;
            // results are gone: reads must error
            t_illegal_read(32'h0004_0030);
            // fresh complete task afterwards
            t_full_task(32'hAAAA_AAAA, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0, 0);
            reset_cases = reset_cases + 1;
            bfm_set_gap(6'd0);
        end

        // ---------------- §9.9-C: reset while a beat is held (RESULT)
        begin
            t_submit(32'hBBBB_BBBB, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            // wait until the first beat is held
            bus_idle(2);
            bus_read(32'h0004_0004, data, err);
            if (err !== 1'b0 ||
                data !== {25'd0, 1'b0, 4'd0, 1'b1, 1'b1})
                fail("reset_result_pre");
            checks = checks + 1;
            @(negedge clk_i);
            rst_ni = 1'b0;
            @(posedge clk_i);
            @(posedge clk_i);
            @(posedge clk_i);
            @(negedge clk_i);
            rst_ni = 1'b1;
            @(posedge clk_i);
            @(negedge clk_i);
            t_check_id();
            t_check_status(32'd0);
            t_illegal_read(32'h0004_0038);
            t_illegal_write(32'h0004_003C, 32'h1);
            t_full_task(32'hCCCC_CCCC, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0, 0);
            reset_cases = reset_cases + 1;
        end

        // ---------------- randomized traffic with an in-flight task
        begin
            lfsr = 32'h6A09_E667;
            // start a task with a small gap so beats overlap random ops
            bfm_set_gap(6'd1);
            t_submit(32'hDDDD_DDDD, {va[3], va[2], va[1], va[0]}, {vb[3], vb[2], vb[1], vb[0]}, 0);
            bfm_set_gap(6'd0);
            for (i = 0; i < 200; i++) begin
                integer r;
                logic [31:0] ra;
                logic [31:0] rd;
                // LFSR advance
                lfsr = {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
                r = lfsr % 7;
                bus_idle(lfsr[3:0] % 4);
                case (r)
                    0: begin
                        ra = 32'h0004_000C + 32'((lfsr % 10) * 4);
                        rd = lfsr ^ 32'h1234_5678;
                        bus_write(ra, rd);
                    end
                    1: begin
                        ra = 32'h0004_0000 + 32'((lfsr % 8) * 4);
                        bus_read(ra, data, err);
                        checks = checks + 1;
                    end
                    2: begin
                        // COMMIT is illegal in every state: busy uses wdata=1,
                        // IDLE uses the wrong operand
                        if (m_state == NPU_MMIO_IDLE)
                            t_illegal_write(32'h0004_0008, 32'h2);
                        else
                            t_illegal_write(32'h0004_0008, 32'h1);
                    end
                    3: t_illegal_read(32'h0004_0040 + 32'((lfsr % 4) * 4));
                    4: begin
                        bus_read(32'h0004_0004, data, err);
                        checks = checks + 1;
                    end
                    5: begin
                        // ACK is illegal in every state: without a held beat
                        // uses wdata=1, with one uses the wrong operand
                        if (m_state == NPU_MMIO_RESULT)
                            t_illegal_write(32'h0004_003C, 32'h0);
                        else
                            t_illegal_write(32'h0004_003C, 32'h1);
                    end
                    default: bus_idle(2);
                endcase
                random_cases = random_cases + 1;
            end
            // drain whatever remains of the task with beats
            for (i = 0; i < 16; i++) begin
                logic [3:0] idx;
                logic       last;
                logic [31:0] value;
                idx  = i[3:0];
                last = (i == 15);
                value = 32'hDDDD_DDDD ^ ({28'd0, idx} * 32'd2654435769);
                t_beat(32'hDDDD_DDDD, idx, last, value);
            end
            t_check_status(32'd0);
        end

        // ---------------- continuous legal stream
        begin
            for (i = 0; i < 8; i++) begin
                @(negedge clk_i);
                if (i != 0) begin
                    #1;
                    if (!rvalid_o) fail("cont_missing_response");
                    if (err_o !== 1'b0) fail("cont_err");
                    if (rdata_o !== 32'd0) fail("cont_rdata");
                    checks        = checks + 1;
                    transactions  = transactions + 1;
                    continuous_cases = continuous_cases + 1;
                end
                req_i   = 1'b1;
                we_i    = 1'b1;
                be_i    = 4'b1111;
                addr_i  = 32'h0004_0010;
                wdata_i = 32'hDEAD_0000 + 32'(i);
                @(posedge clk_i);
                #1;
            end
            req_i = 1'b0;
            we_i  = 1'b0;
            @(negedge clk_i);
            #1;
            if (!rvalid_o) fail("cont_missing_response");
            if (err_o !== 1'b0) fail("cont_err");
            if (rdata_o !== 32'd0) fail("cont_rdata");
            checks        = checks + 1;
            transactions  = transactions + 1;
            continuous_cases = continuous_cases + 1;
            bus_read(32'h0004_0010, data, err);
            if (err !== 1'b0 || data !== 32'hDEAD_0007) fail("cont_staging");
            checks = checks + 1;
        end

        // ---------------- final IDLE check and summary
        t_check_id();
        t_check_status(32'd0);

        if (checks < transactions)
            fail("checks_transactions_mismatch");
        if (illegal_cases < 1)
            fail("no_illegal_cases");
        if (reset_cases != 3)
            fail("reset_case_count");
        if (random_cases < 100)
            fail("insufficient_random_cases");
        if (backpressure_cases < 1)
            fail("no_backpressure_cases");
        if (staging_cases < 1)
            fail("no_staging_cases");
        if (continuous_cases < 8)
            fail("insufficient_continuous_cases");

        $display("MMIO_SUMMARY transactions=%0d checks=%0d illegal_cases=%0d reset_cases=%0d random_cases=%0d backpressure_cases=%0d staging_cases=%0d continuous_cases=%0d",
                 transactions, checks, illegal_cases, reset_cases,
                 random_cases, backpressure_cases, staging_cases,
                 continuous_cases);
        $display("MMIO_UNIT_PASS checks=%0d", checks);
        $finish;
    end

    // --------------------------------------------------------- watchdog
    // Long enough that the check runner's wall-clock timeout always wins
    // over the simulator reaching this fallback fatal.
    initial begin
        #20_000_000_000;
        $display("MMIO_ASSERT_FAIL reason=watchdog");
        $fatal(1, "MMIO_ASSERT_FAIL reason=watchdog");
    end

endmodule
