# MODIFIED FILE. Origin: polixir/OfflineRL, commit ea1a446, offlinerl/utils/net/common.py,
# Apache-2.0 (LICENSE in this directory). Changed here: excerpt -- only `miniblock` and the imports
# are kept, the rest of the upstream file is removed (see PATCHES.md).
import torch
from torch import nn
from typing import Any, Dict, List, Tuple, Union, Callable, Optional, Sequence


def miniblock(
    inp: int,
    oup: int,
    norm_layer: Optional[Callable[[int], nn.modules.Module]],
    relu=True
) -> List[nn.modules.Module]:
    """Construct a miniblock with given input/output-size and norm layer."""
    ret: List[nn.modules.Module] = [nn.Linear(inp, oup)]
    if norm_layer is not None:
        ret += [norm_layer(oup)]
    if relu:
        ret += [nn.ReLU(inplace=True)]
    else:
        ret += [nn.Tanh()]
    return ret
