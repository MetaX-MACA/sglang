"""Bind the two source launches that prepare full, unmapped history.
There is no reuse of inputs or metadata. P11 retains the integrity copy
and event, replay under hooks, device, stream and alignment checks.
"""

from .pd_kwarm31 import plan, make, clone
from .pd_kjoint31 import Group, Binding
from .pd_leadchecked31 import ahead, _dispatch
from .pd_kv431 import _both, paired
from .pd_kzone31 import machine, choose

positions = Group(Binding(_dispatch, 12))
gather = Group(Binding(_both, 9))
bound = clone(make, ahead=clone(ahead, _dispatch=positions))
decoded = clone(paired, _both=gather)
read = clone(plan, make=lambda pair, read: read)(1, 1)
index = bound(paired, read)
tiles = make(decoded, read)
both = bound(decoded, read)
# Include the full-row assembly and use the original panel if all row
# widths are covered by 256 scheduled keys per row.
hot = choose(0, machine, lambda _, r: bound(decoded, r))
base = choose(0, machine, make)
