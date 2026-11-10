import torch

print(torch.__version__)
print(torch.cuda.get_arch_list())
print(torch.randn(1, device="cuda"))
