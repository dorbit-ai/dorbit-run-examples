import time, json, pathlib, torch
assert torch.cuda.device_count()==1
device='cuda:0'
torch.manual_seed(7)
model=torch.nn.Sequential(torch.nn.Linear(128,256),torch.nn.Tanh(),torch.nn.Linear(256,16)).to(device)
opt=torch.optim.SGD(model.parameters(),lr=0.001)
x=torch.randn((1024,128),device=device)
y=torch.randn((1024,16),device=device)
n=0
start=time.monotonic()
while True:
 opt.zero_grad()
 loss=(model(x)-y).square().mean()
 loss.backward()
 opt.step()
 n+=1
 if n%100==0:
  torch.cuda.synchronize()
  if time.monotonic()-start>=65:break
assert torch.isfinite(loss)
pathlib.Path('check.json').write_text(json.dumps(dict(count=torch.cuda.device_count(),gpu=torch.cuda.get_device_name(),updates=n,loss=loss.item(),duration=time.monotonic()-start)))
