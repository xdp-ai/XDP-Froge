#!/usr/bin/env python3
"""dry_run.py: validates the pipeline on synthetic checkpoints only (no downloads, no GPU, no model names).

Layouts differ on purpose: 'std' uses separate q/k/v/o and gate/up/down projections; 'fused' uses
qkv_proj and gate_up_proj. Profiles are built in memory with a local placeholder repo id.
  python3 pipeline/dry_run.py
"""
import json, struct, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import brain_runner, auto_expand, auto_tune, chat_format, data_prep, expand_model, hf_input, hw, make_profile, merge_lora, model_io, model_profile, registry_meta, resolve_profile  # noqa

LAYOUTS = {
    "std": {"model_type": "synthetic-std",
            "mods": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]},
    "fused": {"model_type": "synthetic-fused",
              "mods": ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]},
}
HIDDEN, LAYERS, RANK = 8, 2, 16
LOCAL_REPO = "local/synthetic-model"


def write_st(path, tensors):
    header, blob = {}, b""
    for name, dtype, shape, data in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(blob), len(blob) + len(data)]}
        blob += data
    h = json.dumps(header).encode("utf-8")
    h += b" " * ((8 - len(h) % 8) % 8)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + blob)


def base_tensors(spec, extra=None):
    one = b"\x00\x3c" * (HIDDEN * HIDDEN)
    ts = [("model.embed_tokens.weight", "F16", [16, HIDDEN], b"\x00\x3c" * (16 * HIDDEN))]
    for i in range(LAYERS):
        for m in spec["mods"]:
            ts.append((f"model.layers.{i}.{m}.weight", "F16", [HIDDEN, HIDDEN], one))
        ts.append((f"model.layers.{i}.input_layernorm.weight", "F16", [HIDDEN], b"\x00\x3c" * HIDDEN))
    return ts + (extra or [])


def make_base(d, spec, sharded=False, tied=False, extra=None):
    cfg = {"model_type": spec["model_type"], "num_hidden_layers": LAYERS, "hidden_size": HIDDEN,
           "vocab_size": 16, "tie_word_embeddings": tied}
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    ts = base_tensors(spec, extra)
    if not sharded:
        write_st(d / "model.safetensors", ts)
        return
    half = len(ts) // 2
    weight_map = {}
    for n, part in (("model-00001-of-00002.safetensors", ts[:half]), ("model-00002-of-00002.safetensors", ts[half:])):
        write_st(d / n, part)
        for name, *_ in part:
            weight_map[name] = n
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}), encoding="utf-8")


def make_adapter(path, spec, rank=RANK, wrong_shape=False):
    ts = []
    for i in range(LAYERS):
        for m in spec["mods"]:
            cols = HIDDEN + (1 if wrong_shape else 0)
            ts.append((f"base_model.model.model.layers.{i}.{m}.lora_A.weight", "F16", [rank, cols],
                       b"\x00\x00" * (rank * cols)))
            ts.append((f"base_model.model.model.layers.{i}.{m}.lora_B.weight", "F16", [HIDDEN, rank],
                       b"\x00\x00" * (HIDDEN * rank)))
    write_st(path, ts)
    return path


def expect_raise(exc, fn):
    try:
        fn()
    except exc:
        return True
    raise AssertionError(f"expected {exc.__name__}")


def run_layout(name, spec, tmp):
    prof = make_profile.build_profile(LOCAL_REPO, "fp16", "sdpa", lora_r=RANK, lora_alpha=32)
    ppath = make_profile.write_profile(prof, tmp / name / "profile.json")
    prof = model_profile.load_profile(ppath)
    base = tmp / name / "base"
    make_base(base, spec)
    desc = model_profile.describe(base)
    tensors = model_io.all_tensors(base)
    targets = model_profile.resolve_lora_targets(prof, tensors)
    assert targets == sorted(m.split(".")[-1] for m in spec["mods"]), targets

    plan = expand_model.expand(base, tmp / name / "plan", add=1, dry_run=True)
    assert plan["layers_after"] == LAYERS + 1 and plan["zeroed_per_new_layer"] >= 1
    real = expand_model.expand(base, tmp / name / "expanded", add=1)
    hdr, b0 = model_io.read_header(Path(real["out"]) / "model.safetensors")
    s, e = hdr[f"model.layers.{LAYERS}.{spec['mods'][-1]}.weight"]["data_offsets"]
    assert (Path(real["out"]) / "model.safetensors").read_bytes()[b0 + s:b0 + e] == bytes(e - s)
    assert json.loads((Path(real["out"]) / "config.json").read_text())["num_hidden_layers"] == LAYERS + 1

    adapter = make_adapter(tmp / name / "adapter.safetensors", spec)
    ad = model_io.read_header(adapter)[0]
    mp = merge_lora.plan_merge(tensors, ad, prof["lora_alpha"], prof["lora_r"], False, LAYERS)
    assert mp["targets"] == LAYERS * len(spec["mods"]) and mp["scale"] == 32 / RANK
    rs = merge_lora.plan_merge(tensors, ad, 32, RANK, True, LAYERS)
    assert abs(rs["scale"] - 32 / (RANK ** 0.5)) < 1e-9, "rsLoRA scale is alpha/sqrt(r)"
    expect_raise(merge_lora.MergeError, lambda: merge_lora.plan_merge(
        tensors, model_io.read_header(make_adapter(tmp / name / "bad.safetensors", spec, wrong_shape=True))[0],
        32, RANK))
    expect_raise(merge_lora.MergeError, lambda: merge_lora.plan_merge(tensors, ad, 32, RANK, False, LAYERS + 5))

    sharded = tmp / name / "sharded"
    make_base(sharded, spec, sharded=True)
    sp = expand_model.expand(sharded, tmp / name / "sharded_out", add=1)
    idx = json.loads((Path(sp["out"]) / "model.safetensors.index.json").read_text())
    assert f"model.layers.{LAYERS}.{spec['mods'][0]}.weight" in idx["weight_map"]

    chat = chat_format.render(None, [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    assert "user: hi" in chat and "assistant: hello" in chat

    latest = tmp / name / "runs" / "latest.json"
    lineage = registry_meta.build_lineage(prof, real["out"], LAYERS, [str(adapter)], None, accepted=False,
                                          stage=f"{name}-dry")
    registry_meta.validate_lineage(lineage, prof)
    expect_raise(RuntimeError, lambda: registry_meta.update_latest(latest, lineage))
    assert not latest.exists()
    expect_raise(ValueError, lambda: registry_meta.validate_lineage(dict(lineage, model_name="other"), prof))
    return {"layout": name, "model_type": desc["model_type"], "layers": desc["layers"], "lora_targets": targets,
            "expansion_plan": plan, "sharded_expansion": "ok", "merge_targets": mp["targets"],
            "latest_untouched": True}


def hard_cases(tmp):
    spec = LAYOUTS["std"]
    tied = tmp / "tied"
    make_base(tied, spec, tied=True)
    assert expand_model.expand(tied, tmp / "tied_out", add=1, dry_run=True)["tied_embeddings"] is True
    cases = {
        "moe": [("model.layers.0.mlp.experts.0.w.weight", "F16", [HIDDEN, HIDDEN], b"\x00" * (HIDDEN * HIDDEN * 2))],
        "quantized": [("model.layers.0.mlp.up_proj.qweight", "I32", [HIDDEN, 2], b"\x00" * 64)],
        "latent_attention": [("model.layers.0.self_attn.q_a_proj.weight", "F16", [HIDDEN, HIDDEN],
                              b"\x00" * (HIDDEN * HIDDEN * 2))],
    }
    for label, extra in cases.items():
        d = tmp / label
        make_base(d, spec, extra=extra)
        expect_raise(expand_model.UnsupportedLayout, lambda d=d: expand_model.expand(d, tmp / f"{label}_out", dry_run=True))
    qb = tmp / "qbase"
    make_base(qb, spec)
    qt = model_io.all_tensors(qb)
    qt_bad = {k: dict(v, dtype="I8") if k.endswith("q_proj.weight") else v for k, v in qt.items()}
    ad = model_io.read_header(make_adapter(tmp / "qa.safetensors", spec))[0]
    expect_raise(merge_lora.MergeError, lambda: merge_lora.plan_merge(qt_bad, ad, 32, RANK))

    ok = tmp / "profile_ok.json"
    make_profile.write_profile(make_profile.build_profile("acme-lab/demo-model", "fp16", "sdpa"), ok)
    exp = resolve_profile.exports(ok)
    assert exp["BASE_REPO"] == "acme-lab/demo-model" and exp["DTYPE"] == "f16" and exp["LR"] == 1e-4
    placeholder = tmp / "profile_placeholder.json"
    make_profile.write_profile(make_profile.build_profile("REPLACE/me", "fp16", "sdpa"), placeholder)
    expect_raise(SystemExit, lambda: resolve_profile.exports(placeholder))
    bad_dtype = tmp / "profile_bad.json"
    make_profile.write_profile(dict(make_profile.build_profile("a/b", "fp16", "sdpa"), dtype="int8"), bad_dtype)
    expect_raise(ValueError, lambda: model_profile.load_profile(bad_dtype))

    assert hf_input.parse_repo("https://huggingface.co/acme-lab/demo-model") == "acme-lab/demo-model"
    assert hf_input.parse_repo("acme-lab/demo-model/") == "acme-lab/demo-model"
    assert hf_input.parse_repo("https://huggingface.co/acme-lab/demo-model/tree/main") == "acme-lab/demo-model"
    expect_raise(ValueError, lambda: hf_input.parse_repo("not a repo"))

    assert hw.choose_dtype(False) == "fp32" and hw.choose_dtype(True, 7) == "fp16" and hw.choose_dtype(True, 8) == "bf16"
    assert hw.choose_attn(True) == "sdpa" and hw.choose_attn(False) == "eager"
    return {"tied_embeddings": "ok", "moe_rejected": True, "quantized_rejected": True,
            "latent_attention_rejected": True, "quantized_merge_rejected": True, "profile_exports": "ok",
            "placeholder_refused": True, "bad_dtype_refused": True, "repo_input_parsed": True, "hardware_choice": "ok"}


def auto_checks(tmp):
    big = 20_000_000_000
    assert auto_expand.decide(10_000_000, 24, 896, 24, True)["add"] == 0, "below minimum tokens: no growth"
    assert auto_expand.decide(big, 24, 896, 24, False)["add"] == 0, "unsupported layout: no growth"
    grown = auto_expand.decide(big, 24, 896, 24, True)
    assert grown["add"] == 4 and grown["inputs"]["tokens_per_param"] > 80, grown
    tight = auto_expand.decide(big, 24, 896, 2.2, True)
    assert tight["add"] == 1, f"vram-bounded growth expected 1, got {tight['add']}"
    assert auto_expand.decide(big, 24, 896, 24, True) == auto_expand.decide(big, 24, 896, 24, True), "deterministic"
    assert data_prep.normalize_record({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})[0] == "messages"
    assert data_prep.normalize_record({"prompt": "q", "response": "a"})[0] == "messages"
    assert data_prep.normalize_record({"text": "x"}) == ("text", "x")
    expect_raise(ValueError, lambda: data_prep.normalize_record({"question": "q"}))
    shard = tmp / "shard.bin"
    shard.write_bytes(bytes(4 * 1000))
    assert data_prep.count_tokens(shard)[0] == 1000
    rows = tmp / "rows.jsonl"
    rows.write_text("".join(json.dumps({"prompt": str(i), "response": "r"}) + "\n" for i in range(100)), encoding="utf-8")
    tr, va = data_prep.split_jsonl(rows, tmp / "split", val_fraction=0.1)
    assert len(data_prep.read_rows(tr)) + len(data_prep.read_rows(va)) == 100
    assert auto_tune.choose_seq_len(8, 256) == 256 and auto_tune.choose_seq_len(16, 1024) == 512
    assert auto_tune.choose_grad_accum(256) == 32 and auto_tune.choose_steps(10_000_000, 256, 32) == 1220
    base = tmp / "lb_base"
    make_base(base, LAYOUTS["std"])
    real = expand_model.expand(base, tmp / "lb_out", add=1)
    prof = model_profile.load_profile(make_profile.write_profile(
        make_profile.build_profile(LOCAL_REPO, "fp16", "sdpa"), tmp / "lb_profile.json"))
    layers_before = model_io.read_config(base)["num_hidden_layers"]
    lin = registry_meta.build_lineage(prof, real["out"], layers_before, ["adapter"], None, False, "lb")
    assert lin["layers_before"] == LAYERS, f"lineage must record the pre-expansion count, got {lin['layers_before']}"
    assert lin["layers_after"] == LAYERS + 1 and lin["model_type"] == LAYOUTS["std"]["model_type"]
    assert layers_before == LAYERS, "LAYERS_BEFORE must come from the original config"
    return {"auto_expand": "ok", "data_layouts": "ok", "auto_tune": "ok", "layers_before_lineage": "ok"}


def brain_checks(tmp):
    arch = {"layers": 24, "hidden": 896}
    t4 = {"gpus": [{"index": 0, "name": "gpu-a", "cc": 7, "free_gb": 14.0, "total_gb": 15.0}], "cpu_cores": 4}
    t4_tight = {"gpus": [{"index": 0, "name": "gpu-a", "cc": 7, "free_gb": 1.0, "total_gb": 15.0}], "cpu_cores": 4}
    ampere = {"gpus": [{"index": 0, "name": "gpu-b", "cc": 8, "free_gb": 60.0, "total_gb": 80.0}], "cpu_cores": 16}
    cpu = {"gpus": [], "cpu_cores": 2}
    p_t4 = brain_runner.choose_plan(t4, arch, 5_000_000, has_bnb=True)
    assert p_t4["dtype"] == "fp16" and p_t4["device"] == "cuda" and p_t4["sequential_eval"] is False, "14 GB holds both models"
    assert brain_runner.choose_plan(t4_tight, arch, 5_000_000)["sequential_eval"] is True, "1 GB free forces sequential eval"
    assert p_t4["optimizer"] == "adamw_torch" and p_t4["lora_r"] == 16, "roomy VRAM keeps torch AdamW and r=16"
    p_tight = brain_runner.choose_plan(t4_tight, arch, 5_000_000, has_bnb=True)
    assert p_tight["optimizer"] == "paged_adamw_8bit" and p_tight["lora_r"] == 8, "tight VRAM + bitsandbytes -> 8-bit, r=8"
    p_tight_nobnb = brain_runner.choose_plan(t4_tight, arch, 5_000_000, has_bnb=False)
    assert p_tight_nobnb["optimizer"] == "adamw_torch", "no bitsandbytes -> torch AdamW even when tight"
    p_amp = brain_runner.choose_plan(ampere, arch, 5_000_000, has_bnb=True)
    assert p_amp["dtype"] == "bf16" and p_amp["sequential_eval"] is False and p_amp["lora_r"] == 16
    p_cpu = brain_runner.choose_plan(cpu, arch, 5_000_000)
    assert p_cpu["dtype"] == "fp32" and p_cpu["device"] == "cpu" and p_cpu["sequential_eval"] is True
    p_ov = brain_runner.choose_plan(ampere, arch, 5_000_000, overrides={"lora_r": 4, "steps": None})
    assert p_ov["lora_r"] == 4 and p_ov["steps"] != None, "explicit overrides win; None means automatic"
    hw = brain_runner.profile_hardware()
    assert {"gpus", "cpu_cores", "disk_free_gb", "source"} <= set(hw)
    log = brain_runner.Log(tmp / "brain_log")
    log.stage("dry check"); log.info("plain logger works")
    assert (tmp / "brain_log" / "telemetry.jsonl").exists()
    return {"plan_t4": "ok", "plan_ampere": "ok", "plan_cpu": "ok", "overrides": "ok", "hardware_probe": "ok", "logger": "ok"}


def hardening_checks(tmp):
    arch = {"layers": 24, "hidden": 896}
    gpu = {"gpus": [{"index": 0, "name": "gpu-a", "cc": 7, "free_gb": 1.0, "total_gb": 15.0}], "cpu_cores": 4}
    p = brain_runner.choose_plan(gpu, arch, 5_000_000, overrides={"lora_r": 4})
    assert p["lora_r"] == 4 and p["lora_alpha"] == 8, "alpha must follow the final r after overrides"
    p2 = brain_runner.choose_plan(gpu, arch, 5_000_000, overrides={"lora_r": 4, "lora_alpha": 99})
    assert p2["lora_alpha"] == 99 and "lora_alpha" in p2["overrides"], "explicit alpha is respected"
    p_auto = brain_runner.choose_plan(gpu, arch, 5_000_000)
    assert p_auto["lora_r"] == 8 and p_auto["lora_alpha"] == 16 and p_auto["overrides"] == []
    smi = ("gpu-a, 15360, 14000, 7.5\n"
           "gpu-b, [N/A], [N/A], 8.0\n"
           "NVIDIA A100 MIG 1g.10gb, 10240, 9000, 8.0\n"
           "gpu-c, 16384, 15000, [N/A]\n")
    warnings = []
    rows = brain_runner.parse_nvidia_smi(smi, warnings.append)
    assert [r["name"] for r in rows] == ["gpu-a", "NVIDIA A100 MIG 1g.10gb", "gpu-c"], rows
    assert rows[0]["cc"] == 7 and rows[2]["cc"] == 0 and rows[1]["cc"] == 8
    assert any("N/A" in w or "without memory" in w for w in warnings) and any("non-numeric" in w for w in warnings)
    room = brain_runner.generation_room_ok(4.0, 24, 896, 0.46, 512)
    assert room["ok"] is True and room["kv_gb"] < 0.2
    assert brain_runner.generation_room_ok(0.5, 24, 896, 0.46, 512)["ok"] is False
    adapter_bad = {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {"dtype": "I8", "shape": [4, 8]},
                   "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {"dtype": "F16", "shape": [8, 4]}}
    base_m = {"model.layers.0.self_attn.q_proj.weight": {"dtype": "F16", "shape": [8, 8]}}
    expect_raise(merge_lora.MergeError, lambda: merge_lora.plan_merge(base_m, adapter_bad, 8, 4))
    return {"alpha_follows_r": "ok", "alpha_override": "ok", "nvidia_smi_parse": "ok",
            "live_room_check": "ok", "adapter_dtype_reject": "ok"}


def api_checks(tmp):
    import inspect
    sig = inspect.signature(brain_runner.brainrunner)
    assert {"hf_repo_input", "hf_repo_output", "datasets"} <= set(sig.parameters), sig
    folder = tmp / "ds"
    folder.mkdir()
    (folder / "a.jsonl").write_text(json.dumps({"prompt": "q", "response": "a"}) + "\n" + "not json\n", encoding="utf-8")
    (folder / "b.jsonl").write_text(json.dumps({"prompt": "q", "response": "a"}) + "\n" + json.dumps({"bogus": 1}) + "\n", encoding="utf-8")
    m = brain_runner.prepare_datasets([folder], tmp / "merged.jsonl")
    assert m["rows"] == 1 and m["skipped"] == 2 and m["files"] == 2, m
    expect_raise(FileNotFoundError, lambda: brain_runner.prepare_datasets(tmp / "missing.jsonl", tmp / "x.jsonl"))
    return {"api_signature": "ok", "dataset_merge_dedupe": "ok", "invalid_rows_skipped": "ok"}


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        layouts = [run_layout(n, s, tmp) for n, s in LAYOUTS.items()]
        extra = {**hard_cases(tmp), **auto_checks(tmp), **brain_checks(tmp), **hardening_checks(tmp), **api_checks(tmp)}
    print(json.dumps({"layouts": layouts, "hard_cases": extra}, ensure_ascii=False, indent=2))
    print("DRY-RUN PASSED:", len(layouts), "layouts +", len(extra), "hard-case groups")


if __name__ == "__main__":
    main()
