use anyhow::{Context, Result};
use chrono::Utc;
use lmdistill_core::{
    ChatMessage, ChatRequest, ChatResponse, JudgeVerdict, MessageContent, RequestId, VerdictOutcome,
};
use serde::{Deserialize, Serialize};
use std::env;

/// LLM-as-Judge worker for quality validation
/// Compares teacher and student outputs during A/B testing
pub struct JudgeWorker {
    judge_model: String,
    pass_threshold: f32,
    api_key: Option<String>,
    base_url: String,
    client: reqwest::Client,
}

#[derive(Debug, Serialize, Deserialize)]
struct JudgmentResult {
    correctness_score: f32,
    completeness_score: f32,
    format_score: f32,
    reasoning: String,
}

impl JudgeWorker {
    pub fn new(judge_model: String) -> Self {
        let api_key = env::var("OPENAI_API_KEY").ok();

        if api_key.is_none() {
            tracing::warn!(
                "OPENAI_API_KEY not set, LLM-as-Judge will use fallback similarity method"
            );
        }

        Self {
            judge_model,
            pass_threshold: 0.8,
            api_key,
            base_url: "https://api.openai.com/v1".to_string(),
            client: reqwest::Client::new(),
        }
    }

    pub fn with_api_key(mut self, api_key: String) -> Self {
        self.api_key = Some(api_key);
        self
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = base_url;
        self
    }

    /// Evaluate a teacher-student pair
    pub async fn evaluate(
        &self,
        request_id: &RequestId,
        teacher_output: &str,
        student_output: &str,
        prompt: &str,
    ) -> Result<JudgeVerdict> {
        tracing::debug!("Evaluating request: {}", request_id.0);

        // Try LLM-based evaluation if API key is available
        let (correctness_score, completeness_score, format_score, reasoning) =
            if self.api_key.is_some() {
                match self
                    .llm_evaluate(teacher_output, student_output, prompt)
                    .await
                {
                    Ok(result) => {
                        tracing::debug!("LLM evaluation successful for {}", request_id.0);
                        (
                            result.correctness_score,
                            result.completeness_score,
                            result.format_score,
                            result.reasoning,
                        )
                    }
                    Err(e) => {
                        tracing::warn!(
                            "LLM evaluation failed for {}, falling back to similarity: {}",
                            request_id.0,
                            e
                        );
                        self.fallback_evaluate(teacher_output, student_output)
                    }
                }
            } else {
                tracing::debug!(
                    "Using fallback evaluation for {} (no API key)",
                    request_id.0
                );
                self.fallback_evaluate(teacher_output, student_output)
            };

        let overall_score = (correctness_score + completeness_score + format_score) / 3.0;
        let verdict = if overall_score >= self.pass_threshold {
            VerdictOutcome::Pass
        } else {
            VerdictOutcome::Fail
        };

        tracing::debug!(
            "Judge verdict for {}: {:?} (score: {:.2})",
            request_id.0,
            verdict,
            overall_score
        );

        Ok(JudgeVerdict {
            request_id: request_id.clone(),
            correctness_score,
            completeness_score,
            format_score,
            overall_score,
            verdict,
            reasoning,
            judged_at: Utc::now(),
        })
    }

    /// Perform LLM-based evaluation
    async fn llm_evaluate(
        &self,
        teacher_output: &str,
        student_output: &str,
        prompt: &str,
    ) -> Result<JudgmentResult> {
        let judge_prompt = self.build_judge_prompt(teacher_output, student_output, prompt);

        let request = ChatRequest {
            model: self.judge_model.clone(),
            messages: vec![
                ChatMessage {
                    role: "system".to_string(),
                    content: MessageContent::Text("You are an expert evaluator comparing two AI model outputs. Respond ONLY with valid JSON.".to_string()),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                },
                ChatMessage {
                    role: "user".to_string(),
                    content: MessageContent::Text(judge_prompt),
                    name: None,
                    tool_calls: None,
                    tool_call_id: None,
                }
            ],
            temperature: Some(0.3),
            max_tokens: Some(500),
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            stop: None,
            stream: None,
            stream_options: None,
            user: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
            response_format: None,
            seed: None,
            logprobs: None,
            top_logprobs: None,
            n: None,
            logit_bias: None,
        };

        // Make API call
        let response = self
            .call_openai_api(request)
            .await
            .context("Failed to call OpenAI API")?;

        // Parse response
        let content = response
            .choices
            .first()
            .map(|c| c.message.content_text())
            .ok_or_else(|| anyhow::anyhow!("No response content from LLM"))?;

        // Try to parse JSON response
        self.parse_judgment(&content)
    }

    /// Build the judge evaluation prompt
    fn build_judge_prompt(
        &self,
        teacher_output: &str,
        student_output: &str,
        prompt: &str,
    ) -> String {
        format!(
            r#"Evaluate the quality of Response B (student model) compared to Response A (teacher model) for the given prompt.

**User Prompt:**
{}

**Response A (Teacher/Reference):**
{}

**Response B (Student/Candidate):**
{}

Evaluate Response B on these criteria (scale 0.0 to 1.0):
1. **Correctness**: Is Response B factually accurate and semantically equivalent to Response A?
2. **Completeness**: Does Response B cover all key information from Response A?
3. **Format**: Does Response B follow the same format/structure as Response A?

Respond with ONLY this JSON format (no markdown, no explanation):
{{
  "correctness_score": 0.0-1.0,
  "completeness_score": 0.0-1.0,
  "format_score": 0.0-1.0,
  "reasoning": "brief explanation"
}}"#,
            prompt.chars().take(500).collect::<String>(),
            teacher_output.chars().take(1000).collect::<String>(),
            student_output.chars().take(1000).collect::<String>()
        )
    }

    /// Parse the LLM's judgment response
    fn parse_judgment(&self, content: &str) -> Result<JudgmentResult> {
        // Try to extract JSON from the response (might be wrapped in markdown code blocks)
        let json_str = if content.contains("```json") {
            content
                .split("```json")
                .nth(1)
                .and_then(|s| s.split("```").next())
                .unwrap_or(content)
        } else if content.contains("```") {
            content.split("```").nth(1).unwrap_or(content)
        } else {
            content
        };

        let result: JudgmentResult =
            serde_json::from_str(json_str.trim()).context("Failed to parse judgment JSON")?;

        // Validate scores are in range
        if result.correctness_score < 0.0
            || result.correctness_score > 1.0
            || result.completeness_score < 0.0
            || result.completeness_score > 1.0
            || result.format_score < 0.0
            || result.format_score > 1.0
        {
            return Err(anyhow::anyhow!("Scores out of valid range [0.0, 1.0]"));
        }

        Ok(result)
    }

    /// Call OpenAI API
    async fn call_openai_api(&self, request: ChatRequest) -> Result<ChatResponse> {
        let api_key = self
            .api_key
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("API key not configured"))?;

        let url = format!("{}/chat/completions", self.base_url);

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .context("Failed to send request")?;

        if !response.status().is_success() {
            let status = response.status();
            let error_text = response.text().await.unwrap_or_default();
            return Err(anyhow::anyhow!(
                "API request failed with status {}: {}",
                status,
                error_text
            ));
        }

        let chat_response: ChatResponse = response
            .json()
            .await
            .context("Failed to parse API response")?;

        Ok(chat_response)
    }

    /// Fallback evaluation using simple heuristics
    fn fallback_evaluate(
        &self,
        teacher_output: &str,
        student_output: &str,
    ) -> (f32, f32, f32, String) {
        let similarity = self.compute_similarity(teacher_output, student_output);

        let correctness_score = similarity;
        let completeness_score = if student_output.len() >= teacher_output.len() * 8 / 10 {
            0.9
        } else {
            0.7
        };
        let format_score = 0.95;

        let reasoning = format!(
            "Fallback evaluation: similarity={:.2}, length_ratio={:.2}",
            similarity,
            student_output.len() as f32 / teacher_output.len().max(1) as f32
        );

        (
            correctness_score,
            completeness_score,
            format_score,
            reasoning,
        )
    }

    /// Compute similarity between two texts using multiple metrics
    fn compute_similarity(&self, text1: &str, text2: &str) -> f32 {
        if text1.is_empty() && text2.is_empty() {
            return 1.0;
        }
        if text1.is_empty() || text2.is_empty() {
            return 0.0;
        }

        // Combine multiple similarity metrics for better accuracy

        // 1. Length ratio (weight: 0.2)
        let len1 = text1.len() as f32;
        let len2 = text2.len() as f32;
        let length_ratio = len1.min(len2) / len1.max(len2);

        // 2. Word overlap (Jaccard-like, weight: 0.4)
        let words1: std::collections::HashSet<&str> = text1
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect();
        let words2: std::collections::HashSet<&str> = text2
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect();

        let intersection = words1.intersection(&words2).count() as f32;
        let union = words1.union(&words2).count() as f32;
        let word_overlap = if union > 0.0 {
            intersection / union
        } else {
            0.0
        };

        // 3. Bigram overlap (weight: 0.3)
        fn get_bigrams(text: &str) -> std::collections::HashSet<String> {
            let chars: Vec<char> = text.to_lowercase().chars().collect();
            if chars.len() < 2 {
                return std::collections::HashSet::new();
            }
            chars
                .windows(2)
                .map(|w| w.iter().collect::<String>())
                .collect()
        }

        let bigrams1 = get_bigrams(text1);
        let bigrams2 = get_bigrams(text2);
        let bigram_intersection = bigrams1.intersection(&bigrams2).count() as f32;
        let bigram_union = bigrams1.union(&bigrams2).count() as f32;
        let bigram_overlap = if bigram_union > 0.0 {
            bigram_intersection / bigram_union
        } else {
            0.0
        };

        // 4. Exact prefix/suffix match bonus (weight: 0.1)
        let prefix_len = text1
            .chars()
            .zip(text2.chars())
            .take_while(|(a, b)| a == b)
            .count();
        let min_len = text1.len().min(text2.len());
        let prefix_match = if min_len > 0 {
            prefix_len as f32 / min_len as f32
        } else {
            0.0
        };

        // Weighted combination
        let similarity =
            0.2 * length_ratio + 0.4 * word_overlap + 0.3 * bigram_overlap + 0.1 * prefix_match;

        similarity.clamp(0.0, 1.0)
    }

    /// Process a batch of judge jobs
    pub async fn process_batch(&self, jobs: Vec<JudgeJob>) -> Result<Vec<JudgeVerdict>> {
        tracing::info!("Processing {} judge jobs...", jobs.len());

        let mut verdicts = Vec::new();
        for job in jobs {
            match self
                .evaluate(
                    &job.request_id,
                    &job.teacher_output,
                    &job.student_output,
                    &job.prompt,
                )
                .await
            {
                Ok(verdict) => verdicts.push(verdict),
                Err(e) => {
                    tracing::error!("Failed to judge request {}: {}", job.request_id.0, e);
                }
            }
        }

        tracing::info!("Completed {} judgments", verdicts.len());
        Ok(verdicts)
    }
}

/// Judge job structure
#[derive(Debug, Clone)]
pub struct JudgeJob {
    pub request_id: RequestId,
    pub teacher_output: String,
    pub student_output: String,
    pub prompt: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn test_judge_similar_outputs() {
        let judge = JudgeWorker::new("gpt-4o-mini".to_string());
        let request_id = RequestId::new();

        let verdict = judge
            .evaluate(
                &request_id,
                "This is a positive sentiment.",
                "This is a positive sentiment.",
                "Classify sentiment",
            )
            .await
            .unwrap();

        assert_eq!(verdict.verdict, VerdictOutcome::Pass);
        assert!(verdict.overall_score >= 0.8);
    }

    #[tokio::test]
    async fn test_judge_different_outputs() {
        let judge = JudgeWorker::new("gpt-4o-mini".to_string());
        let request_id = RequestId::new();

        let verdict = judge
            .evaluate(
                &request_id,
                "This is a very long detailed response with lots of information.",
                "Short.",
                "Explain something",
            )
            .await
            .unwrap();

        // Might fail due to length difference
        assert!(verdict.overall_score < 1.0);
    }
}
