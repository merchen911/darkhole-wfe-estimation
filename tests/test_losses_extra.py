import sys, torch
sys.path.insert(0, ".")
from ulbench.registry import LOSS_REGISTRY, load_plugins
load_plugins()

ch = LOSS_REGISTRY.create("charbonnier", {"charbonnier_eps": 1e-3})
hu = LOSS_REGISTRY.create("huber", {"huber_delta": 1.0})

a = torch.zeros(4, 1, 8, 8); b = torch.zeros(4, 1, 8, 8)
assert float(ch(a, b)) <= 1.1e-3, "charbonnier at equality should be ~eps"
assert float(hu(a, b)) == 0.0, "huber at equality should be 0"

# large residual: charbonnier -> ~|r|, huber -> ~delta*(|r|-0.5*delta)
a2 = torch.full((2, 1, 4, 4), 10.0); b2 = torch.zeros(2, 1, 4, 4)
assert abs(float(ch(a2, b2)) - 10.0) < 1e-2, "charbonnier large-residual ~ |r|"
assert abs(float(hu(a2, b2)) - (1.0 * (10.0 - 0.5))) < 1e-3, "huber large-residual"
print("OK")
