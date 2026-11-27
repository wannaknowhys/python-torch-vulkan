import torch
print("torch.register_privateuse1_backend", hasattr(torch, "register_privateuse1_backend"))
print("torch._C names", [x for x in dir(torch._C) if "privateuse" in x.lower()])
print("torch._C._get_privateuse1_backend_name", torch._C._get_privateuse1_backend_name())
try:
    print("torch.get_device_module privateuseone?", torch.get_device_module("privateuseone"))
except Exception as e:
    print("get_device_module privateuseone err", type(e).__name__, e)
try:
    print("torch.empty device=privateuseone", torch.empty(2, device="privateuseone"))
except Exception as e:
    print("empty privateuseone err", type(e).__name__, str(e)[:200])
