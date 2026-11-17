#!/usr/bin/env python3
"""Hand-checkable D-05 tiling/weight-direction/bias-once example.

Self-authored probe script under version control. Output stays in
artifacts/E-20261025-15/. Required mismatch counts are enforced; any deviation
exits non-zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from probe_common import (
    DEFAULT_ARTIFACT_DIR,
    ProbeFailure,
    check_environment,
    compare_required,
    load_json,
    require_equal,
)

X = [
    [1, 2, 3, 4, 5, 6, 7, 8],
    [-1, 0, 1, -2, 2, -3, 3, -4],
    [5, -5, 4, -4, 3, -3, 2, -2],
    [0, 1, 0, 1, 0, 1, 0, 1],
]
W_OUT_IN = [
    [1, 0, -1, 2, 0, -2, 1, 1],
    [-1, 1, 0, 0, 1, -1, 2, -2],
    [2, -1, 1, -2, 0, 1, -1, 0],
    [0, 2, -2, 1, -1, 0, 1, -1],
    [1, 1, 1, 1, -1, -1, -1, -1],
    [0, 1, 0, 1, 0, 1, 0, 1],
    [-1, 0, 1, 0, -1, 0, 1, 0],
    [2, 0, -2, 0, 2, 0, -2, 0],
]
BIAS = [10, -20, 30, -40, 5, -5, 0, 7]
Z_X = -1
Z_W = 1
K = 8
P = 4
N = 8
TILE = 4
K_TILES = 2
M_TILES = 1
N_TILES = 2

VERIFY_FIELDS = (
    ("parameters",),
    ("input_x",),
    ("weight_out_in",),
    ("bias",),
    ("job_partial_raw",),
    ("raw_merged",),
    ("weight_sums",),
    ("row_sums",),
    ("correction",),
    ("corrected",),
    ("biased_once",),
    ("biased_per_tile",),
    ("direct",),
    ("checks",),
    ("hand_derivation_output_0_0",),
)


def build_result() -> dict:
    weight_kn = [[W_OUT_IN[n][k] for n in range(N)] for k in range(K)]
    raw_partials = {}
    job_ids = []
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            for k_tile in range(K_TILES):
                job_id = (m_tile * N_TILES + n_tile) * K_TILES + k_tile
                job_ids.append(job_id)
                partial = [[0] * TILE for _ in range(TILE)]
                for r in range(TILE):
                    for c in range(TILE):
                        for kk in range(TILE):
                            k = k_tile * TILE + kk
                            partial[r][c] += (
                                X[m_tile * TILE + r][k]
                                * weight_kn[k][n_tile * TILE + c]
                            )
                raw_partials[job_id] = partial
    require_equal(sorted(job_ids), list(range(4)), "job_id_coverage")

    raw_merged = [[0] * N for _ in range(P)]
    for m_tile in range(M_TILES):
        for n_tile in range(N_TILES):
            for k_tile in range(K_TILES):
                job_id = (m_tile * N_TILES + n_tile) * K_TILES + k_tile
                for r in range(TILE):
                    for c in range(TILE):
                        raw_merged[m_tile * TILE + r][
                            n_tile * TILE + c
                        ] += raw_partials[job_id][r][c]

    weight_sums = [sum(weight_kn[k][n] for k in range(K)) for n in range(N)]
    row_sums = [sum(X[p]) for p in range(P)]
    correction = [
        -Z_X * weight_sums[n] - Z_W * row_sums[p] + K * Z_X * Z_W
        for p in range(P)
        for n in range(N)
    ]
    corrected = [
        [raw_merged[p][n] + correction[p * N + n] for n in range(N)]
        for p in range(P)
    ]
    biased_once = [
        [corrected[p][n] + BIAS[n] for n in range(N)] for p in range(P)
    ]
    biased_per_tile = [
        [corrected[p][n] + K_TILES * BIAS[n] for n in range(N)]
        for p in range(P)
    ]
    direct = [
        [
            sum(
                (X[p][k] - Z_X) * (W_OUT_IN[n][k] - Z_W) for k in range(K)
            )
            + BIAS[n]
            for n in range(N)
        ]
        for p in range(P)
    ]
    raw_transposed = [
        [sum(X[p][k] * W_OUT_IN[k][n] for k in range(K)) for n in range(N)]
        for p in range(P)
    ]

    once_mismatch = sum(
        1
        for p in range(P)
        for n in range(N)
        if biased_once[p][n] != direct[p][n]
    )
    per_tile_mismatch = sum(
        1
        for p in range(P)
        for n in range(N)
        if biased_per_tile[p][n] != direct[p][n]
    )
    transposed_mismatch = sum(
        1
        for p in range(P)
        for n in range(N)
        if raw_transposed[p][n] != raw_merged[p][n]
    )

    require_equal(once_mismatch, 0, "once_mismatch")
    require_equal(per_tile_mismatch, 28, "per_tile_mismatch")
    require_equal(transposed_mismatch, 30, "transposed_mismatch")

    hand_raw = 1 * 1 + 0 * 2 + (-1) * 3 + 2 * 4 + 0 * 5 + (-2) * 6 + 1 * 7 + 1 * 8
    hand_weight_sum = 1 + 0 - 1 + 2 + 0 - 2 + 1 + 1
    hand_row_sum = 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8
    hand_correction = (
        hand_weight_sum - hand_row_sum + K * Z_X * Z_W
    )
    hand_final = hand_raw + hand_correction + BIAS[0]
    require_equal(hand_raw, 9, "hand_raw")
    require_equal(hand_correction, -42, "hand_correction")
    require_equal(hand_final, -23, "hand_final")
    require_equal(direct[0][0], -23, "direct_0_0")
    require_equal(biased_once[0][0], -23, "biased_once_0_0")

    return {
        "probe_script": "scripts/probe_independent_example.py",
        "purpose": (
            "independent hand-checkable tiling/weight-direction/"
            "K-accumulation/bias-once example"
        ),
        "parameters": {
            "P": P,
            "N": N,
            "K": K,
            "tile": TILE,
            "m_tiles": M_TILES,
            "n_tiles": N_TILES,
            "k_tiles": K_TILES,
            "jobs": M_TILES * N_TILES * K_TILES,
            "z_x": Z_X,
            "z_w": Z_W,
        },
        "input_x": X,
        "weight_out_in": W_OUT_IN,
        "weight_kn": weight_kn,
        "bias": BIAS,
        "job_partial_raw": {str(key): value for key, value in raw_partials.items()},
        "raw_merged": raw_merged,
        "weight_sums": weight_sums,
        "row_sums": row_sums,
        "correction": [correction[p * N : (p + 1) * N] for p in range(P)],
        "corrected": corrected,
        "biased_once": biased_once,
        "biased_per_tile": biased_per_tile,
        "direct": direct,
        "checks": {
            "once_mismatch": once_mismatch,
            "per_tile_mismatch": per_tile_mismatch,
            "transposed_mismatch": transposed_mismatch,
        },
        "hand_derivation_output_0_0": {
            "raw": hand_raw,
            "weight_sum": hand_weight_sum,
            "row_sum": hand_row_sum,
            "correction": hand_correction,
            "bias": BIAS[0],
            "final": hand_final,
        },
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "independent_example.json",
    )
    parser.add_argument(
        "--verify-result",
        type=Path,
        help="compare a stored JSON result against a fresh run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        check_environment(())
        result = build_result()
        if args.verify_result is not None:
            stored = load_json(args.verify_result)
            compare_required(stored, result, VERIFY_FIELDS)
            print(f"INDEPENDENT_VERIFY_OK path={args.verify_result}")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(f"INDEPENDENT_OK output={args.output}")
        print(
            "MISMATCH once={} per_tile={} transposed={}".format(
                result["checks"]["once_mismatch"],
                result["checks"]["per_tile_mismatch"],
                result["checks"]["transposed_mismatch"],
            )
        )
        print(f"HAND_0_0 final={result['hand_derivation_output_0_0']['final']}")
        return 0
    except ProbeFailure as exc:
        print(f"INDEPENDENT_FAIL reason={exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
