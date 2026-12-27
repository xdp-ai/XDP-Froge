#!/usr/bin/env python3
"""Image classification fine-tuning (timm + PyTorch). Model and classes come from arguments and the data.

  python3 image/train_vision.py --model <timm_name> --data <ImageFolder dir> --out runs/vision
  torchrun --nproc_per_node=2 image/train_vision.py --model <timm_name> --data <dir>   (multi-GPU)
  python3 image/train_vision.py --model <timm_name> --synthetic --steps 5            (smoke test only)
"""
import argparse, json, os, time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def setup():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        return rank, True
    return 0, False


def build_data(args, size):
    if args.synthetic:
        ds = TensorDataset(torch.randn(args.synthetic_n, 3, size, size), torch.randint(0, args.synthetic_classes, (args.synthetic_n,)))
        return ds, args.synthetic_classes
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = datasets.ImageFolder(args.data, transform=tf)
    return ds, len(ds.classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="any timm model name")
    ap.add_argument("--data", default="", help="ImageFolder directory (one subfolder per class)")
    ap.add_argument("--synthetic", action="store_true", help="random tensors, for smoke tests only")
    ap.add_argument("--synthetic-n", type=int, default=64)
    ap.add_argument("--synthetic-classes", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=0, help="if > 0, stop after this many optimizer steps")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--compile", action="store_true", help="torch.compile (may fail on older torch/GPU)")
    ap.add_argument("--out", default="runs/vision")
    a = ap.parse_args()
    if not a.synthetic and not a.data:
        raise SystemExit("give --data <ImageFolder dir> or --synthetic")

    import timm
    rank, distributed = setup()
    main_proc = rank == 0
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    cc = torch.cuda.get_device_capability(rank)[0] if device.type == "cuda" else 0
    amp_dtype = torch.bfloat16 if cc >= 8 else torch.float16
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16

    probe = timm.create_model(a.model, pretrained=False, num_classes=1)
    size = probe.pretrained_cfg.get("input_size", (3, 224, 224))[-1]
    ds, n_classes = build_data(a, size)
    model = timm.create_model(a.model, pretrained=not a.synthetic, num_classes=n_classes).to(device)
    if a.compile:
        model = torch.compile(model)
    if distributed:
        model = DDP(model, device_ids=[rank])
    sampler = DistributedSampler(ds) if distributed else None
    loader = DataLoader(ds, batch_size=a.batch, sampler=sampler, shuffle=sampler is None,
                        num_workers=min(8, os.cpu_count() or 1), pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    total = a.steps or a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total))
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    out = Path(a.out)
    if main_proc:
        out.mkdir(parents=True, exist_ok=True)
    tele = out / "telemetry.jsonl"
    step, t0 = 0, time.time()
    model.train()
    for epoch in range(a.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        for images, targets in loader:
            images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                loss = crit(model(images), targets)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if main_proc:
                with open(tele, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"type": "vision_step", "step": step, "loss": float(loss.item()),
                                        "lr": opt.param_groups[0]["lr"], "grad_norm": gn,
                                        "dtype": str(amp_dtype).split(".")[-1], "epoch": epoch}) + "\n")
            if a.steps and step >= a.steps:
                break
        if main_proc and (epoch + 1) % 10 == 0:
            torch.save({"epoch": epoch, "model": (model.module if distributed else model).state_dict()},
                       out / f"checkpoint_epoch_{epoch + 1}.pt")
        if a.steps and step >= a.steps:
            break
    if main_proc:
        summary = {"model": a.model, "classes": n_classes, "image_size": size, "steps": step,
                   "devices": dist.get_world_size() if distributed else 1, "seconds": round(time.time() - t0, 1)}
        (out / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary))
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
