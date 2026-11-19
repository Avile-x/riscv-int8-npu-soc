`ifndef NPU_TYPES_SV
`define NPU_TYPES_SV

typedef logic signed [7:0]  int8_t;
typedef logic signed [15:0] product_t;
typedef logic signed [31:0] int32_t;

typedef int8_t  matrix8_t  [0:3][0:3];
typedef int32_t matrix32_t [0:3][0:3];

typedef enum logic [2:0] {
    IDLE,
    LOAD_WEIGHTS,
    COMPUTE,
    DRAIN,
    HOLD_RESULT
} array_state_t;

typedef struct packed {
    logic [31:0]  task_id;
    logic [127:0] a_codes;
    logic [127:0] b_codes;
} npu_cmd_t;

typedef struct packed {
    logic [31:0]        task_id;
    logic [3:0]         index;
    logic               last;
    logic signed [31:0] value;
} npu_result_t;

typedef enum logic [1:0] {
    NPU_MMIO_IDLE    = 2'd0,
    NPU_MMIO_ISSUE   = 2'd1,
    NPU_MMIO_COMPUTE = 2'd2,
    NPU_MMIO_RESULT  = 2'd3
} npu_mmio_state_t;

`endif
