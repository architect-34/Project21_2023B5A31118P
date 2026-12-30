"""Debug: run a single benchmark config as subprocess and show stderr."""
import subprocess
import sys
import os
import json
import textwrap

project_dir = os.path.dirname(os.path.abspath(__file__))

code = textwrap.dedent(f"""\
    import gc, json, sys, time, torch, torch.nn as nn
    sys.path.insert(0, r"{project_dir}")
    from fgsf.models import FGSFNet

    bs, iters = 8, 5
    model = FGSFNet(
        num_classes=2, freq_bands='high+low', sym_mode='off',
        mode='freq_only', grad_ckpt=False,
    ).cuda().to(memory_format=torch.channels_last)
    model.train()

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler()
    optimizer.zero_grad(set_to_none=True)

    for i in range(iters):
        x = torch.randn(bs, 3, 224, 224, device='cuda').to(memory_format=torch.channels_last)
        y = torch.randint(0, 2, (bs,), device='cuda')
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, aux = model(x, labels=y)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    peak = torch.cuda.max_memory_allocated() / 1024**3
    ips = iters * bs / 1.0
    print(json.dumps(dict(ips=round(ips, 1), peak_gb=round(peak, 2), bs=bs, params_m=1.3)))
""")

env = os.environ.copy()
env['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

r = subprocess.run(
    [sys.executable, '-I', '-c', code],
    capture_output=True, text=True, timeout=120, env=env,
)
print(f'RETURNCODE: {r.returncode}')
print(f'STDOUT: {r.stdout[:3000]}')
print(f'STDERR: {r.stderr[:3000]}')
