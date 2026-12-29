"""gauge_seq: Non-Abelian SO(3) Parallel Transport Inside Unmodified Attention and Linear Recurrence."""

from .linear_gauge import GaugeGDNLayer, GaugeGDNState, run_deltaproduct2_fla, run_unmodified_gdn
from .quat_ops import (
    apply_ko_omega,
    apply_so2_graded,
    deltaproduct2_recurrence,
    effective_rank_3d,
    gated_deltanet_recurrence,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_cayley2x2,
    quat_conj,
    quat_exp,
    quat_mul,
    quat_normalize,
    quat_to_rotmat,
    smooth_norm_clamp,
)
from .softmax_gauge import GaugeRoPECache, GaugeRoPELayer
from .triton_quat import HAS_TRITON, fast_quat_act_so3, fast_quat_act_so3_pair, fast_quat_exp_scan

__all__ = [
    "HAS_TRITON",
    "GaugeGDNLayer",
    "GaugeGDNState",
    "GaugeRoPECache",
    "GaugeRoPELayer",
    "apply_ko_omega",
    "apply_so2_graded",
    "deltaproduct2_recurrence",
    "effective_rank_3d",
    "fast_quat_act_so3",
    "fast_quat_act_so3_pair",
    "fast_quat_exp_scan",
    "gated_deltanet_recurrence",
    "parallel_quat_scan",
    "quat_act_so3",
    "quat_cayley2",
    "quat_cayley2x2",
    "quat_conj",
    "quat_exp",
    "quat_mul",
    "quat_normalize",
    "quat_to_rotmat",
    "run_deltaproduct2_fla",
    "run_unmodified_gdn",
    "smooth_norm_clamp",
]
