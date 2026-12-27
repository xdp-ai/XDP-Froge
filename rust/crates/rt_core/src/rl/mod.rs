//! Automated Reinforcement Learning (GRPO) with point-based `RewardEngine`.

pub mod grpo;
pub mod reward;

pub use grpo::{compute_advantages, grpo_surrogate_loss};
pub use reward::{RewardBreakdown, RewardConfig, RewardEngine};
