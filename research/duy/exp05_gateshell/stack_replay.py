from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter

import gs_common
import common.env as cenv
from common.scoring import behaviour

import gates_audit


MODULES = "gates,g2_read_paging_drop,g2_create_optdrop,g3_0_phone_digits"


if __name__ == "__main__":
    main()
