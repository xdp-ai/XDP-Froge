use std::path::PathBuf;
use xdp_logging::{eprintln, println};

fn flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|x| x == key).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn parse_lm_cfg(args: &[String]) -> Result<llm_core::train::LmTrainConfig, String> {
    let mut cfg = llm_core::train::LmTrainConfig::default();
    if let Some(v) = flag(args, "--train-shard") {
        cfg.train_shard = PathBuf::from(v);
    }
    if let Some(v) = flag(args, "--val-shard") {
        cfg.val_shard = Some(PathBuf::from(v));
    }
    if let Some(v) = flag(args, "--out") {
        cfg.out_dir = PathBuf::from(v);
    }
    if let Some(v) = flag(args, "--steps") {
        cfg.steps = v.parse().map_err(|_| "bad --steps".to_string())?;
    }
    if let Some(v) = flag(args, "--batch") {
        cfg.batch_size = v.parse().map_err(|_| "bad --batch".to_string())?;
    }
    if let Some(v) = flag(args, "--seq-len") {
        cfg.seq_len = v.parse().map_err(|_| "bad --seq-len".to_string())?;
    }
    if let Some(v) = flag(args, "--lr") {
        cfg.peak_lr = v.parse().map_err(|_| "bad --lr".to_string())?;
    }
    if let Some(v) = flag(args, "--min-lr") {
        cfg.min_lr = v.parse().map_err(|_| "bad --min-lr".to_string())?;
    }
    if let Some(v) = flag(args, "--warmup") {
        cfg.warmup_steps = v.parse().map_err(|_| "bad --warmup".to_string())?;
    }
    if let Some(v) = flag(args, "--log-every") {
        cfg.log_every = v.parse().map_err(|_| "bad --log-every".to_string())?;
    }
    if let Some(v) = flag(args, "--save-every") {
        cfg.save_every = v.parse().map_err(|_| "bad --save-every".to_string())?;
    }
    if let Some(v) = flag(args, "--seed") {
        cfg.seed = v.parse().map_err(|_| "bad --seed".to_string())?;
    }
    if let Some(v) = flag(args, "--device") {
        cfg.device = v.to_string();
    }
    cfg.resume = args.iter().any(|x| x == "--resume");
    Ok(cfg)
}

fn parse_qwen_cfg(args: &[String]) -> Result<llm_core::qwen::QwenTrainConfig, String> {
    let mut cfg = llm_core::qwen::QwenTrainConfig::default();
    if let Some(v) = flag(args, "--model-dir") {
        cfg.model_dir = PathBuf::from(v);
    }
    if let Some(v) = flag(args, "--shards").or_else(|| flag(args, "--train-shard")) {
        cfg.train_shard = PathBuf::from(v);
    }
    if let Some(v) = flag(args, "--val-shard") {
        cfg.val_shard = Some(PathBuf::from(v));
    }
    if let Some(v) = flag(args, "--out") {
        cfg.out_dir = PathBuf::from(v);
    }
    if let Some(v) = flag(args, "--steps") {
        cfg.steps = v.parse().map_err(|_| "bad --steps".to_string())?;
    }
    if let Some(v) = flag(args, "--batch") {
        cfg.batch_size = v.parse().map_err(|_| "bad --batch".to_string())?;
    }
    if let Some(v) = flag(args, "--seq-len") {
        cfg.seq_len = v.parse().map_err(|_| "bad --seq-len".to_string())?;
    }
    if let Some(v) = flag(args, "--lr") {
        cfg.peak_lr = v.parse().map_err(|_| "bad --lr".to_string())?;
    }
    if let Some(v) = flag(args, "--min-lr") {
        cfg.min_lr = v.parse().map_err(|_| "bad --min-lr".to_string())?;
    }
    if let Some(v) = flag(args, "--warmup") {
        cfg.warmup_steps = v.parse().map_err(|_| "bad --warmup".to_string())?;
    }
    if let Some(v) = flag(args, "--lora-r") {
        cfg.lora_r = v.parse().map_err(|_| "bad --lora-r".to_string())?;
    }
    if let Some(v) = flag(args, "--lora-alpha") {
        cfg.lora_alpha = v.parse().map_err(|_| "bad --lora-alpha".to_string())?;
    }
    if let Some(v) = flag(args, "--log-every") {
        cfg.log_every = v.parse().map_err(|_| "bad --log-every".to_string())?;
    }
    if let Some(v) = flag(args, "--save-every") {
        cfg.save_every = v.parse().map_err(|_| "bad --save-every".to_string())?;
    }
    if let Some(v) = flag(args, "--seed") {
        cfg.seed = v.parse().map_err(|_| "bad --seed".to_string())?;
    }
    if let Some(v) = flag(args, "--device") {
        cfg.device = v.to_string();
    }
    if let Some(v) = flag(args, "--hf-repo") {
        cfg.hf_repo = Some(v.to_string());
    }
    if let Some(v) = flag(args, "--dtype") {
        cfg.dtype = v.to_string();
    }
    if let Some(v) = flag(args, "--grad-clip") {
        cfg.grad_clip = v.parse().map_err(|_| "bad --grad-clip".to_string())?;
    }
    if let Some(v) = flag(args, "--val-batches") {
        cfg.val_batches = v.parse().map_err(|_| "bad --val-batches".to_string())?;
    }
    if let Some(v) = flag(args, "--max-skips") {
        cfg.max_skips = v.parse().map_err(|_| "bad --max-skips".to_string())?;
    }
    if let Some(v) = flag(args, "--loss-scale-init") {
        cfg.init_loss_scale = v.parse().map_err(|_| "bad --loss-scale-init".to_string())?;
    }
    if let Some(v) = flag(args, "--min-loss-scale") {
        cfg.min_loss_scale = v.parse().map_err(|_| "bad --min-loss-scale".to_string())?;
    }
    if let Some(v) = flag(args, "--patience") {
        cfg.patience = v.parse().map_err(|_| "bad --patience".to_string())?;
    }
    if let Some(v) = flag(args, "--brain-every") {
        cfg.brain_every = v.parse().map_err(|_| "bad --brain-every".to_string())?;
    }
    if let Some(v) = flag(args, "--brain-bottleneck") {
        cfg.brain_bottleneck = v.parse().map_err(|_| "bad --brain-bottleneck".to_string())?;
    }
    cfg.resume = args.iter().any(|x| x == "--resume");
    Ok(cfg)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("gate") {
        match trainer::gate(&args[1..]) {
            Ok(json) => println!("{json}"),
            Err(json) => {
                println!("{json}");
                std::process::exit(4);
            }
        }
        return;
    }
    if args.first().map(String::as_str) == Some("qwen-train") {
        let cfg = match parse_qwen_cfg(&args[1..]) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ttb-train qwen-train: {e}");
                std::process::exit(2);
            }
        };
        if let Err(e) = llm_core::qwen::run_qwen_train(&cfg) {
            eprintln!("ttb-train qwen-train: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.first().map(String::as_str) == Some("lm-train") {
        let cfg = match parse_lm_cfg(&args[1..]) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ttb-train lm-train: {e}");
                std::process::exit(2);
            }
        };
        if let Err(e) = llm_core::train::run_lm_train(&cfg) {
            eprintln!("ttb-train lm-train: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Err(e) = trainer::run(&args) {
        eprintln!("ttb-train: {e}");
        std::process::exit(if e.starts_with("RSS_CAP") { 3 } else { 1 });
    }
}
