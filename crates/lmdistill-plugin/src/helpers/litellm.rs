use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// LiteLLM pricing integration helper
/// Provides cost calculations for various LLM providers and models
#[derive(Debug, Clone)]
pub struct LiteLLMPricing {
    pricing_data: HashMap<String, ModelPricing>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPricing {
    pub input_cost_per_token: f64,
    pub output_cost_per_token: f64,
    pub currency: String,
}

impl LiteLLMPricing {
    /// Create new pricing helper with default pricing data
    pub fn new() -> Self {
        let mut pricing_data = HashMap::new();

        // OpenAI pricing (as of October 2025)
        pricing_data.insert(
            "gpt-4o".to_string(),
            ModelPricing {
                input_cost_per_token: 5.00 / 1_000_000.0,
                output_cost_per_token: 15.00 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        pricing_data.insert(
            "gpt-4o-mini".to_string(),
            ModelPricing {
                input_cost_per_token: 0.30 / 1_000_000.0,
                output_cost_per_token: 1.20 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        pricing_data.insert(
            "gpt-4-turbo".to_string(),
            ModelPricing {
                input_cost_per_token: 10.00 / 1_000_000.0,
                output_cost_per_token: 30.00 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        pricing_data.insert(
            "gpt-3.5-turbo".to_string(),
            ModelPricing {
                input_cost_per_token: 0.50 / 1_000_000.0,
                output_cost_per_token: 1.50 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        // Anthropic pricing
        pricing_data.insert(
            "claude-3-5-sonnet-20241022".to_string(),
            ModelPricing {
                input_cost_per_token: 3.00 / 1_000_000.0,
                output_cost_per_token: 15.00 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        pricing_data.insert(
            "claude-3-haiku-20240307".to_string(),
            ModelPricing {
                input_cost_per_token: 0.25 / 1_000_000.0,
                output_cost_per_token: 1.25 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        Self { pricing_data }
    }

    /// Calculate cost for a request
    pub fn calculate_cost(
        &self,
        model: &str,
        input_tokens: u32,
        output_tokens: u32,
    ) -> Result<f64> {
        let pricing = self
            .pricing_data
            .get(model)
            .ok_or_else(|| anyhow::anyhow!("Pricing not found for model: {}", model))?;

        let input_cost = (input_tokens as f64) * pricing.input_cost_per_token;
        let output_cost = (output_tokens as f64) * pricing.output_cost_per_token;

        Ok(input_cost + output_cost)
    }

    /// Calculate cost savings from routing
    pub fn calculate_savings(
        &self,
        original_model: &str,
        routed_model: &str,
        input_tokens: u32,
        output_tokens: u32,
    ) -> Result<f64> {
        let original_cost = self.calculate_cost(original_model, input_tokens, output_tokens)?;
        let routed_cost = self.calculate_cost(routed_model, input_tokens, output_tokens)?;

        Ok(original_cost - routed_cost)
    }

    /// Get pricing for a model
    pub fn get_pricing(&self, model: &str) -> Option<&ModelPricing> {
        self.pricing_data.get(model)
    }

    /// Add custom pricing for a model
    pub fn add_pricing(&mut self, model: String, pricing: ModelPricing) {
        self.pricing_data.insert(model, pricing);
    }

    /// Compare costs between models for a given token count
    pub fn compare_models(
        &self,
        models: &[&str],
        input_tokens: u32,
        output_tokens: u32,
    ) -> Vec<(String, f64)> {
        let mut comparisons = Vec::new();

        for model in models {
            if let Ok(cost) = self.calculate_cost(model, input_tokens, output_tokens) {
                comparisons.push((model.to_string(), cost));
            }
        }

        comparisons.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        comparisons
    }

    /// Get the cheapest model from a list
    pub fn get_cheapest_model(
        &self,
        models: &[&str],
        input_tokens: u32,
        output_tokens: u32,
    ) -> Option<String> {
        self.compare_models(models, input_tokens, output_tokens)
            .first()
            .map(|(model, _)| model.clone())
    }
}

impl Default for LiteLLMPricing {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pricing_calculation() {
        let pricing = LiteLLMPricing::new();

        // gpt-4o-mini: $0.30 / 1M input, $1.20 / 1M output
        let cost = pricing.calculate_cost("gpt-4o-mini", 1000, 500).unwrap();

        // Expected: (1000 * 0.30/1M) + (500 * 1.20/1M) = 0.0003 + 0.0006 = 0.0009
        assert!((cost - 0.0009).abs() < 0.00001);
    }

    #[test]
    fn test_savings_calculation() {
        let pricing = LiteLLMPricing::new();

        // Routing from gpt-4o to gpt-4o-mini
        let savings = pricing
            .calculate_savings("gpt-4o", "gpt-4o-mini", 1000, 1000)
            .unwrap();

        // gpt-4o: (1000 * 5.00/1M) + (1000 * 15.00/1M) = 0.005 + 0.015 = 0.020
        // gpt-4o-mini: (1000 * 0.30/1M) + (1000 * 1.20/1M) = 0.0003 + 0.0012 = 0.0015
        // Savings: 0.020 - 0.0015 = 0.0185
        assert!((savings - 0.0185).abs() < 0.0001);
    }

    #[test]
    fn test_model_comparison() {
        let pricing = LiteLLMPricing::new();

        let models = vec!["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"];
        let comparisons = pricing.compare_models(&models, 1000, 1000);

        // Should be sorted by cost (cheapest first)
        assert_eq!(comparisons.len(), 3);
        assert_eq!(comparisons[0].0, "gpt-4o-mini"); // Cheapest
        assert_eq!(comparisons[2].0, "gpt-4o"); // Most expensive
    }

    #[test]
    fn test_get_cheapest_model() {
        let pricing = LiteLLMPricing::new();

        let models = vec!["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"];
        let cheapest = pricing.get_cheapest_model(&models, 1000, 1000).unwrap();

        assert_eq!(cheapest, "gpt-4o-mini");
    }

    #[test]
    fn test_custom_pricing() {
        let mut pricing = LiteLLMPricing::new();

        pricing.add_pricing(
            "custom-model".to_string(),
            ModelPricing {
                input_cost_per_token: 1.00 / 1_000_000.0,
                output_cost_per_token: 2.00 / 1_000_000.0,
                currency: "USD".to_string(),
            },
        );

        let cost = pricing.calculate_cost("custom-model", 1000, 1000).unwrap();
        assert!((cost - 0.003).abs() < 0.00001);
    }

    #[test]
    fn test_unknown_model() {
        let pricing = LiteLLMPricing::new();

        let result = pricing.calculate_cost("unknown-model", 1000, 1000);
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .to_string()
            .contains("Pricing not found"));
    }
}
