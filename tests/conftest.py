import os

import jaxlib

# XLA CPU's YNNPACK reduce fusion returns wrong values when two fused row
# reductions apply the same int8 constant to an int8 input (>= ~4096 rows;
# jaxlib 0.10.2 to 0.12.1; fixed by XNNPACK 15a4d4a4619f, expected in 0.12.2).
# Boards are int8, so CPU test runs turn it off.  XLA aborts on flags it does
# not know, so other versions are left alone.
# Must be set before the CPU backend initializes.
FIRST_AFFECTED, FIRST_FIXED = (0, 10, 2), (0, 12, 2)
if FIRST_AFFECTED <= tuple(int(x) for x in jaxlib.__version__.split(".")[:3]) < FIRST_FIXED:
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_cpu_experimental_ynn_fusion_type=-LIBRARY_FUSION_TYPE_REDUCE").strip()
