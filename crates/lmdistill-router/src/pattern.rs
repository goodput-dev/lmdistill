use crate::router::{RoutingDecision, RoutingPattern};
use lmdistill_core::RoutingStrategy;

/// Pattern-based routing logic (fast path)
impl super::router::SemanticRouter {
    /// Try to route based on pattern matching (fast path)
    pub(crate) fn pattern_route(&self, prompt: &str) -> Option<RoutingDecision> {
        let patterns = self.patterns.read();

        for pattern in patterns.iter() {
            if pattern.regex.is_match(prompt) {
                tracing::debug!(
                    "Pattern match: '{}' -> model: {}",
                    pattern.name,
                    pattern.model
                );

                return Some(RoutingDecision {
                    model: pattern.model.clone(),
                    strategy: RoutingStrategy::Pattern,
                    confidence: Some(1.0), // Pattern matches are 100% confident
                    cluster_id: Some(pattern.name.clone()),
                });
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use regex::Regex;
    use parking_lot::RwLock;

    #[test]
    fn test_pattern_matching() {
        let patterns = vec![
            RoutingPattern {
                name: "sentiment".to_string(),
                regex: Regex::new(r"(?i)sentiment|classify").unwrap(),
                model: "gpt-4o-mini-sentiment".to_string(),
            },
            RoutingPattern {
                name: "translation".to_string(),
                regex: Regex::new(r"(?i)translate").unwrap(),
                model: "gpt-4o-mini-translate".to_string(),
            },
        ];

        // Test sentiment match
        let prompt1 = "Classify the sentiment of this text";
        assert!(patterns[0].regex.is_match(prompt1));

        // Test translation match
        let prompt2 = "Translate this to Spanish";
        assert!(patterns[1].regex.is_match(prompt2));

        // Test no match
        let prompt3 = "Write me a poem";
        assert!(!patterns[0].regex.is_match(prompt3));
        assert!(!patterns[1].regex.is_match(prompt3));
    }
}
