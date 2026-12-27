//! Point-based automatic reward engine (format, accuracy/match, length & repetition penalty).

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewardConfig {
    pub w_format: f32,
    pub w_accuracy: f32,
    pub w_length: f32,
    pub min_chars: usize,
    pub max_chars: usize,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            w_format: 0.2,
            w_accuracy: 1.0,
            w_length: 0.3,
            min_chars: 12,
            max_chars: 4000,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RewardBreakdown {
    pub format_score: f32,
    pub accuracy_score: f32,
    pub length_score: f32,
    pub total_reward: f32,
}

pub struct RewardEngine {
    pub cfg: RewardConfig,
}

impl RewardEngine {
    pub fn new(cfg: RewardConfig) -> Self {
        Self { cfg }
    }

    pub fn score(&self, response: &str, expected: Option<&str>) -> RewardBreakdown {
        let trimmed = response.trim();
        let format_score = self.score_format(trimmed);
        let accuracy_score = match expected {
            Some(exp) if !exp.trim().is_empty() => self.score_accuracy(trimmed, exp.trim()),
            _ => 0.0,
        };
        let length_score = self.score_length_and_repetition(trimmed);

        let total_reward = self.cfg.w_format * format_score
            + self.cfg.w_accuracy * accuracy_score
            + self.cfg.w_length * length_score;

        RewardBreakdown {
            format_score,
            accuracy_score,
            length_score,
            total_reward,
        }
    }

    fn score_format(&self, text: &str) -> f32 {
        if text.is_empty() {
            return -1.0;
        }
        let mut s = 0.0f32;
        if text.contains('\n') || text.contains('.') || text.contains(':') {
            s += 0.5;
        }
        if text.contains("```") || text.contains("<think>") || text.contains("1.") {
            s += 0.5;
        }
        s.min(1.0)
    }

    fn tokenize_words(text: &str) -> Vec<String> {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(|w| w.to_lowercase())
            .collect()
    }

    fn score_accuracy(&self, response: &str, expected: &str) -> f32 {
        let r_tokens = Self::tokenize_words(response);
        let e_tokens = Self::tokenize_words(expected);
        if e_tokens.is_empty() || r_tokens.is_empty() {
            return 0.0;
        }
        // Exact token-sequence match on word boundaries (handles Arabic & avoids "4" matching "14"/"40").
        if r_tokens == e_tokens {
            return 1.0;
        }
        if e_tokens.len() <= r_tokens.len()
            && r_tokens.windows(e_tokens.len()).any(|w| w == e_tokens.as_slice())
        {
            return 1.0;
        }
        // True F1 token overlap score.
        let r_set: HashSet<&str> = r_tokens.iter().map(String::as_str).collect();
        let e_set: HashSet<&str> = e_tokens.iter().map(String::as_str).collect();
        let hits = e_set.intersection(&r_set).count() as f32;
        if hits == 0.0 {
            return 0.0;
        }
        let precision = hits / r_set.len() as f32;
        let recall = hits / e_set.len() as f32;
        2.0 * precision * recall / (precision + recall)
    }

    fn score_length_and_repetition(&self, text: &str) -> f32 {
        let len = text.chars().count();
        if len == 0 {
            return -1.0;
        }
        let mut score = 0.0f32;
        if len < self.cfg.min_chars {
            score -= 0.5;
        } else if len > self.cfg.max_chars {
            score -= 0.3;
        } else {
            score += 0.5;
        }

        let words: Vec<&str> = text.split_whitespace().collect();
        if words.len() >= 8 {
            let unique: HashSet<&str> = words.iter().copied().collect();
            let ratio = unique.len() as f32 / words.len() as f32;
            if ratio < 0.35 {
                score -= 0.8;
            } else {
                score += 0.5;
            }
        }
        score.clamp(-1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accuracy_word_boundaries_and_f1() {
        let engine = RewardEngine::new(RewardConfig::default());
        // "4" must not match "14" or "40".
        assert_eq!(engine.score("الجواب 14", Some("4")).accuracy_score, 0.0);
        assert_eq!(engine.score("value=40.", Some("4")).accuracy_score, 0.0);
        // Word boundary match with punctuation and Arabic.
        assert_eq!(engine.score("الجواب: 4.", Some("4")).accuracy_score, 1.0);
        assert_eq!(engine.score("الأمن السيبراني!", Some("الأمن السيبراني")).accuracy_score, 1.0);
        // True F1: expected={a,b}, response={a,c,d} -> hits=1, P=1/3, R=1/2, F1=0.4.
        let f1 = engine.score("a c d", Some("a b")).accuracy_score;
        assert!((f1 - 0.4).abs() < 1e-5, "expected F1=0.4, got {f1}");
    }

    #[test]
    fn length_counts_chars_not_bytes() {
        let cfg = RewardConfig {
            min_chars: 10,
            max_chars: 100,
            ..Default::default()
        };
        let engine = RewardEngine::new(cfg);
        // 6 Arabic chars = 12 UTF-8 bytes; must be penalized as < min_chars (10).
        let s = engine.score("مرحبا!", None).length_score;
        assert!(s < 0.0, "expected negative length score for 6 chars, got {s}");
    }
}
