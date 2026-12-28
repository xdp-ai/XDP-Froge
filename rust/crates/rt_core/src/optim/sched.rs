//! Learning rate schedulers.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CosineScheduler {
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineScheduler {
    pub fn new(peak_lr: f64, min_lr: f64, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            peak_lr,
            min_lr,
            warmup_steps,
            total_steps: total_steps.max(1),
        }
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if step < self.warmup_steps && self.warmup_steps > 0 {
            return self.peak_lr * (step as f64 + 1.0) / self.warmup_steps as f64;
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let progress = (step - self.warmup_steps) as f64
            / (self.total_steps.saturating_sub(self.warmup_steps)).max(1) as f64;
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_lr + (self.peak_lr - self.min_lr) * cosine
    }
}

/// Mathematically grounded adaptive LR controller using:
/// - Linear warmup
/// - Exponential Moving Average (EMA) of loss to filter mini-batch noise
/// - Best-EMA tracking with patience/cooldown decay (plateau response)
/// - Loss-spike damping when `loss > spike_ratio * ema_loss`
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AdaptiveScheduler {
    pub cur_lr: f64,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub ema_beta: f64,
    pub decay_factor: f64,
    pub patience: usize,
    pub cooldown: usize,
    pub spike_ratio: f64,
    pub ema_loss: Option<f64>,
    pub best_ema: f64,
    bad_steps: usize,
    cooldown_left: usize,
}

impl AdaptiveScheduler {
    pub fn new(peak_lr: f64, min_lr: f64, warmup_steps: usize) -> Self {
        Self {
            cur_lr: peak_lr,
            peak_lr,
            min_lr,
            warmup_steps: warmup_steps.max(1),
            ema_beta: 0.98,
            decay_factor: 0.7,
            patience: 50,
            cooldown: 25,
            spike_ratio: 2.0,
            ema_loss: None,
            best_ema: f64::INFINITY,
            bad_steps: 0,
            cooldown_left: 0,
        }
    }

    /// Returns the learning rate to use before step `step` (0-indexed).
    pub fn lr_for_step(&self, step: usize) -> f64 {
        if step < self.warmup_steps {
            return self.peak_lr * (step as f64 + 1.0) / self.warmup_steps as f64;
        }
        self.cur_lr.clamp(self.min_lr, self.peak_lr)
    }

    /// Updates internal EMA/plateau state after observing a finite `loss`.
    /// Returns `(new_lr, ema_loss, action)` where `action` is `"warmup"`, `"ok"`, `"plateau_decay"`, or `"spike_damp"`.
    pub fn observe(&mut self, step: usize, loss: f64) -> (f64, f64, &'static str) {
        let ema = match self.ema_loss {
            None => loss,
            Some(prev) => self.ema_beta * prev + (1.0 - self.ema_beta) * loss,
        };
        self.ema_loss = Some(ema);

        if step < self.warmup_steps {
            if ema < self.best_ema {
                self.best_ema = ema;
            }
            return (self.lr_for_step(step), ema, "warmup");
        }

        // Loss-spike protection (relative to smoothed EMA).
        if ema > 0.0 && loss > self.spike_ratio * ema {
            self.cur_lr = (self.cur_lr * 0.85).max(self.min_lr);
            self.cooldown_left = self.cooldown;
            self.bad_steps = 0;
            return (self.cur_lr, ema, "spike_damp");
        }

        if self.cooldown_left > 0 {
            self.cooldown_left -= 1;
            return (self.cur_lr, ema, "ok");
        }

        // Require a small relative improvement (1e-4) to reset patience.
        if ema < self.best_ema * (1.0 - 1e-4) {
            self.best_ema = ema;
            self.bad_steps = 0;
            return (self.cur_lr, ema, "ok");
        }

        self.bad_steps += 1;
        if self.bad_steps >= self.patience {
            let next = (self.cur_lr * self.decay_factor).max(self.min_lr);
            if next < self.cur_lr {
                self.cur_lr = next;
                self.bad_steps = 0;
                self.cooldown_left = self.cooldown;
                return (self.cur_lr, ema, "plateau_decay");
            }
            self.bad_steps = 0;
        }
        (self.cur_lr, ema, "ok")
    }
}

#[cfg(test)]
mod tests {
    use super::AdaptiveScheduler;

    #[test]
    fn adaptive_scheduler_state_round_trips_all_controller_fields() {
        let mut scheduler = AdaptiveScheduler::new(1e-3, 1e-5, 2);
        scheduler.observe(0, 2.0);
        scheduler.observe(1, 2.1);
        let value = serde_json::to_value(&scheduler).unwrap();
        let restored: AdaptiveScheduler = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(value, serde_json::to_value(restored).unwrap());
    }
}
