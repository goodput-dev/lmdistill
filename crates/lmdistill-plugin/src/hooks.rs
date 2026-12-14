use serde::{Deserialize, Serialize};

/// Hook types supported by the plugin system
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HookType {
    /// Before routing decision
    PreRoute,
    /// After upstream response
    PostRoute,
    /// Model switch advisor run
    ModelSwitchPolicy,
    /// Before persisting judge verdict
    JudgeOverride,
    /// Synthetic data generation
    SyntheticGenerator,
    /// Synthetic data validation
    SyntheticGuard,
    /// PII sanitization override
    SanitizeOverride,
}

impl HookType {
    /// Every hook type, in declaration order.
    pub const ALL: [HookType; 7] = [
        Self::PreRoute,
        Self::PostRoute,
        Self::ModelSwitchPolicy,
        Self::JudgeOverride,
        Self::SyntheticGenerator,
        Self::SyntheticGuard,
        Self::SanitizeOverride,
    ];

    /// Parse a hook name such as `pre_route`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|h| h.as_str() == name)
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::PreRoute => "pre_route",
            Self::PostRoute => "post_route",
            Self::ModelSwitchPolicy => "model_switch_policy",
            Self::JudgeOverride => "judge_override",
            Self::SyntheticGenerator => "synthetic_generator",
            Self::SyntheticGuard => "synthetic_guard",
            Self::SanitizeOverride => "sanitize_override",
        }
    }

    pub fn is_sync(&self) -> bool {
        matches!(self, Self::PreRoute | Self::SanitizeOverride)
    }

    pub fn timeout_ms(&self) -> u64 {
        if self.is_sync() {
            10 // 10ms for sync hooks
        } else {
            250 // 250ms for async hooks
        }
    }
}

/// Hook execution result
#[derive(Debug, Clone)]
pub enum HookResult {
    /// Hook executed successfully with a value
    Success(rhai::Dynamic),
    /// Hook execution timed out
    Timeout,
    /// Hook execution failed
    Error(String),
    /// No hook registered for this type
    NoHook,
}

impl HookResult {
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Success(_))
    }

    pub fn unwrap_or_default(self) -> rhai::Dynamic {
        match self {
            Self::Success(v) => v,
            _ => rhai::Dynamic::UNIT,
        }
    }
}
