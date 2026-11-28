import torch, time
print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("arch list", torch.cuda.get_arch_list())
a = torch.randn(4096, 4096, device="cuda"); b = a @ a; torch.cuda.synchronize(); print("matmul fp32 ok", float(b.abs().mean()))
with torch.autocast("cuda", dtype=torch.bfloat16):
    c = a @ a; torch.cuda.synchronize(); print("matmul bf16 ok", c.dtype)
x = torch.randn(2, 3, 256, 256, device="cuda"); conv = torch.nn.Conv2d(3, 16, 3).cuda(); y = conv(x); torch.cuda.synchronize(); print("cudnn conv ok", y.shape)
q = torch.randn(1, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
o = torch.nn.functional.scaled_dot_product_attention(q, q, q); torch.cuda.synchronize(); print("sdpa bf16 ok", o.shape)
try:
  import triton, triton.language as tl
  @triton.jit
  def add(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
      pid = tl.program_id(0); offs = pid * BLOCK + tl.arange(0, BLOCK); m = offs < n
      tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1, mask=m)
  xs = torch.arange(1000, device="cuda", dtype=torch.float32); ys = torch.empty_like(xs)
  add[(4,)](xs, ys, 1000, BLOCK=256); torch.cuda.synchronize(); print("triton ok", bool((ys == xs + 1).all()))
except Exception as e:
  print("triton FAILED (no C compiler in container; SAM 3.1 inference with fill_hole_area=0 does not call triton):", repr(e)[:200])
print("max mem MB", torch.cuda.max_memory_allocated() / 1e6)
