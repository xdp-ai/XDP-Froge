//! Dynamic FP16 loss scaler (Tesla T4 SM 7.5 safe).

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GradScaler {
    pub scale: f64,
    pub min_scale: f64,
    pub max_scale: f64,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: usize,
    good_steps: usize,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self {
            scale: 1024.0,
            min_scale: 1.0,
            max_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 200,
            good_steps: 0,
        }
    }
}

impl GradScaler {
    pub fn inv_scale(&self) -> f64 {
        if self.scale > 0.0 {
            1.0 / self.scale
        } else {
            1.0
        }
    }

    pub fn update(&mut self, found_inf: bool) {
        if found_inf {
            self.scale = (self.scale * self.backoff_factor).max(self.min_scale);
            self.good_steps = 0;
        } else {
            self.good_steps += 1;
            if self.good_steps >= self.growth_interval {
                self.scale = (self.scale * self.growth_factor).min(self.max_scale);
                self.good_steps = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::GradScaler;

    #[test]
    fn scaler_state_round_trips_growth_counter() {
        let mut scaler = GradScaler::default();
        scaler.update(false);
        scaler.update(true);
        let value = serde_json::to_value(&scaler).unwrap();
        let restored: GradScaler = serde_json::from_value(value.clone()).unwrap();
        assert_eq!(value, serde_json::to_value(restored).unwrap());
    }
}
