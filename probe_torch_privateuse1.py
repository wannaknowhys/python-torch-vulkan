import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
print("cuda_device_count", torch.cuda.device_count())
print("custom_op", hasattr(torch.library, "custom_op"))
print("register_autograd", hasattr(torch.library, "register_autograd"))
print("register_fake", hasattr(torch.library, "register_fake"))
for name in ["_register_privateuse1_backend", "_get_privateuse1_backend_name", "_set_privateuse1_backend_name"]:
    print(name, hasattr(torch._C, name))
print("privateuse1_in_dir_library", [x for x in dir(torch.library) if "private" in x.lower() or "custom" in x.lower()])
print("has_cpp_extension", end=" ")
try:
    import torch.utils.cpp_extension as ce
    print(True, ce.__name__)
except Exception as e:
    print(False, e)
# minimal custom_op + autograd, no model, CPU tensors only
@torch.library.custom_op("probe_vk::add_one", mutates_args=())
def add_one(x: torch.Tensor) -> torch.Tensor:
    return x + 1
@add_one.register_fake
def _fake(x):
    return torch.empty_like(x)
def _setup(ctx, inputs, output):
    pass
def _backward(ctx, grad_out):
    return grad_out
torch.library.register_autograd("probe_vk::add_one", _backward, setup_context=_setup)
x = torch.randn(3, requires_grad=True)
y = torch.ops.probe_vk.add_one(x)
y.sum().backward()
print("custom_op_forward_ok", y.tolist())
print("custom_op_backward_ok", x.grad.tolist())
print("device_types", torch._C._get_privateuse1_backend_name() if hasattr(torch._C, "_get_privateuse1_backend_name") else "no-getter")
