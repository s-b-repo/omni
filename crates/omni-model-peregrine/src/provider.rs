//! Named OpenAI-compatible providers sharing the certified HTTP transport.
//! Model availability and tool support belong to the selected deployment.

use std::sync::{Arc, Mutex};

use omni_core::Error;
use omni_model::{ChatReply, ChatRequest, Model};
use serde_json::{Value, json};

use crate::{Config, Peregrine, WireRequest, build_request};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    Peregrine,
    Nvidia,
    Openai,
    Deepseek,
    Groq,
    Openrouter,
    Ollama,
    Custom,
}

impl Provider {
    pub const ALL: [Self; 8] = [Self::Peregrine, Self::Nvidia, Self::Openai,
        Self::Deepseek, Self::Groq, Self::Openrouter, Self::Ollama, Self::Custom];

    pub fn parse(name: &str) -> Result<Self, Error> {
        Self::ALL.into_iter().find(|provider| provider.as_str() == name.to_ascii_lowercase())
            .ok_or_else(|| Error::Format(format!("unknown provider {name:?}; see `omni providers`")))
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Peregrine => "peregrine", Self::Nvidia => "nvidia", Self::Openai => "openai",
            Self::Deepseek => "deepseek", Self::Groq => "groq", Self::Openrouter => "openrouter",
            Self::Ollama => "ollama", Self::Custom => "custom",
        }
    }

    #[must_use]
    pub fn base_url(self) -> &'static str {
        match self {
            Self::Peregrine => "http://127.0.0.1:8080",
            Self::Nvidia => "https://integrate.api.nvidia.com/v1",
            Self::Openai => "https://api.openai.com/v1",
            Self::Deepseek => "https://api.deepseek.com/v1",
            Self::Groq => "https://api.groq.com/openai/v1",
            Self::Openrouter => "https://openrouter.ai/api/v1",
            Self::Ollama => "http://127.0.0.1:11434/v1",
            Self::Custom => "",
        }
    }

    #[must_use]
    pub fn key_env(self) -> Option<&'static str> {
        match self {
            Self::Nvidia => Some("NVIDIA_API_KEY"), Self::Openai => Some("OPENAI_API_KEY"),
            Self::Deepseek => Some("DEEPSEEK_API_KEY"), Self::Groq => Some("GROQ_API_KEY"),
            Self::Openrouter => Some("OPENROUTER_API_KEY"),
            Self::Peregrine | Self::Ollama | Self::Custom => None,
        }
    }
}

/// Accept a service root, an API prefix, or an exact completion endpoint.
/// Credentials in URLs, redirects, and cleartext remote endpoints are refused.
pub fn endpoint(base: &str) -> Result<String, Error> {
    let mut url = match url::Url::parse(base.trim()) {
        Ok(url) => url,
        Err(error) => return Err(Error::Format(format!("parsing the provider URL: {error}"))),
    };
    let loopback = matches!(url.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"));
    if !(url.scheme() == "https" || url.scheme() == "http" && loopback)
        || !url.username().is_empty() || url.password().is_some()
        || url.query().is_some() || url.fragment().is_some() || url.host_str().is_none()
    {
        return Err(Error::Format("provider URL needs HTTPS (HTTP is allowed on loopback), without credentials, query or fragment".into()));
    }
    let path = url.path().trim_end_matches('/');
    let path = if path.ends_with("/chat/completions") {
        path.to_string()
    } else if path.is_empty() {
        "/v1/chat/completions".into()
    } else {
        format!("{path}/chat/completions")
    };
    url.set_path(&path);
    Ok(url.to_string())
}

/// External providers receive only the common chat dialect. Peregrine keeps
/// its own priority and top-k extension. Reasoning continuation data survives.
pub fn provider_request(provider: Provider, cfg: &Config, req: &ChatRequest<'_>) -> Result<WireRequest, Error> {
    if req.model.is_none_or(|model| model.trim().is_empty()) {
        return Err(Error::Format("select a model with --model; provider model catalogs change independently".into()));
    }
    if !req.temperature.is_finite() || !req.top_p.is_finite() || req.max_tokens == 0 {
        return Err(Error::Format("sampling parameters must be finite and max_tokens positive".into()));
    }
    let mut wire = build_request(cfg, req)?;
    wire.url = endpoint(&cfg.base_url)?;
    let mut body: Value = serde_json::from_str(&wire.body)?;
    if provider != Provider::Peregrine {
        body.as_object_mut().ok_or_else(|| Error::Format("request is not an object".into()))?.remove("top_k");
        wire.headers.retain(|(name, _)| name != "x-peregrine-priority");
        if let Some(messages) = body["messages"].as_array_mut() {
            for message in messages {
                // Groq explicitly refuses messages[].name; correlation uses IDs.
                if let Some(object) = message.as_object_mut() {
                    object.remove("name");
                }
            }
        }
        if req.tools.is_empty() {
            body.as_object_mut().ok_or_else(|| Error::Format("request is not an object".into()))?.remove("tool_choice");
        }
    }
    if provider == Provider::Openai {
        body.as_object_mut().ok_or_else(|| Error::Format("request is not an object".into()))?.remove("max_tokens");
        body["max_completion_tokens"] = json!(req.max_tokens);
        // These families reject sampling controls instead of ignoring them.
        if req.model.is_some_and(|model| model.starts_with("gpt-5") || model.starts_with("o1") || model.starts_with("o3") || model.starts_with("o4")) {
            let object = body.as_object_mut().ok_or_else(|| Error::Format("request is not an object".into()))?;
            object.remove("temperature");
            object.remove("top_p");
        }
    }
    wire.body = serde_json::to_string(&body)?;
    Ok(wire)
}

/// How many recent workspace files a [`DomainHint`] carries.
const HINT_FILES: usize = 4;

/// What a [`DomainHint`] holds: an explicit Nina expert domain
/// (`coding/rust`, `auto`) and the workspace files the request is about.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HintState {
    pub domain: Option<String>,
    /// Most recent first.
    pub files: Vec<String>,
}

/// A Nina expert-selection hint carried on Peregrine requests as the
/// `domain` and `domain_files` extension fields. A server serving a module
/// store (`peregrine-serve --nina-modules`) routes on them; any other
/// OpenAI-compatible server ignores unknown fields. Cloneable and shared, so
/// the terminal can record the file the agent is working on while the
/// session owns the model.
#[derive(Debug, Clone, Default)]
pub struct DomainHint(Arc<Mutex<HintState>>);

impl DomainHint {
    #[must_use]
    pub fn new(domain: Option<String>) -> Self {
        Self(Arc::new(Mutex::new(HintState { domain, files: Vec::new() })))
    }

    /// Record the workspace file a tool call touched (most recent first,
    /// deduplicated, at most four).
    ///
    /// # Errors
    ///
    /// [`Error::Format`] if another holder panicked while updating the hint.
    pub fn set_file(&self, path: &str) -> Result<(), Error> {
        let path = path.trim();
        if path.is_empty() || path.len() > 512 || path.chars().any(char::is_control) {
            return Ok(());
        }
        let mut state = self.0.lock().map_err(|_| Error::Format("the domain hint lock is poisoned".into()))?;
        state.files.retain(|file| file != path);
        state.files.insert(0, path.to_string());
        state.files.truncate(HINT_FILES);
        Ok(())
    }

    /// A copy of the current hint.
    ///
    /// # Errors
    ///
    /// [`Error::Format`] if the lock is poisoned.
    pub fn state(&self) -> Result<HintState, Error> {
        self.0.lock().map(|state| state.clone()).map_err(|_| Error::Format("the domain hint lock is poisoned".into()))
    }
}

/// Add a hint's `domain` and `domain_files` extension fields to a prepared
/// request body. An empty hint leaves the request byte-identical.
///
/// # Errors
///
/// [`Error::Format`] if the body is not a JSON object.
pub fn with_nina_hint(wire: &mut WireRequest, hint: &HintState) -> Result<(), Error> {
    if hint.domain.is_none() && hint.files.is_empty() {
        return Ok(());
    }
    let mut body: Value = serde_json::from_str(&wire.body)?;
    let object = body.as_object_mut().ok_or_else(|| Error::Format("request is not an object".into()))?;
    if let Some(domain) = &hint.domain {
        object.insert("domain".into(), json!(domain));
    }
    if !hint.files.is_empty() {
        object.insert("domain_files".into(), json!(hint.files));
    }
    wire.body = serde_json::to_string(&body)?;
    Ok(())
}

/// A Peregrine request for a Nina module store: the model id
/// (`nina/auto`, `nina/coding/rust`) plus the optional `domain` and
/// `domain_files` extension fields.
///
/// # Errors
///
/// Whatever [`provider_request`] or [`with_nina_hint`] raises.
pub fn nina_request(cfg: &Config, req: &ChatRequest<'_>, hint: &HintState) -> Result<WireRequest, Error> {
    let mut wire = provider_request(Provider::Peregrine, cfg, req)?;
    with_nina_hint(&mut wire, hint)?;
    Ok(wire)
}

/// A completed-turn client. No provider is contacted during construction and
/// failures never cause a silent provider switch or automatic paid retry.
pub struct Compatible {
    transport: Peregrine,
    config: Config,
    provider: Provider,
    model: String,
    name: String,
    hint: Option<DomainHint>,
}

impl Compatible {
    pub fn new(provider: Provider, config: Config, model: String) -> Result<Self, Error> {
        if model.trim().is_empty() {
            return Err(Error::Format("a provider needs a non-empty model name".into()));
        }
        let endpoint = endpoint(&config.base_url)?;
        let name = format!("{}:{model}@{endpoint}", provider.as_str());
        let transport = Peregrine::new(config.clone())?;
        Ok(Self { transport, config, provider, model, name, hint: None })
    }

    /// Send a [`DomainHint`] with every request (Peregrine only; other
    /// providers never receive the extension fields).
    #[must_use]
    pub fn with_domain_hint(mut self, hint: DomainHint) -> Self {
        self.hint = Some(hint);
        self
    }
}

impl Model for Compatible {
    fn chat(&mut self, req: &ChatRequest<'_>) -> Result<ChatReply, Error> {
        let mut request = req.clone();
        request.model = Some(&self.model);
        let mut wire = provider_request(self.provider, &self.config, &request)?;
        if let (Provider::Peregrine, Some(hint)) = (self.provider, &self.hint) {
            with_nina_hint(&mut wire, &hint.state()?)?;
        }
        self.transport.send(&wire)
    }

    fn name(&self) -> &str { &self.name }

    fn deterministic_at_zero(&self) -> bool { self.provider == Provider::Peregrine }
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_model::{Message, ToolCall, ToolSpec};

    #[test]
    fn endpoints_preserve_prefixes_and_refuse_credential_leaks() -> Result<(), Error> {
        for (base, expected) in [
            (" https://integrate.api.nvidia.com/v1/ ", "https://integrate.api.nvidia.com/v1/chat/completions"),
            ("https://api.groq.com/openai/v1", "https://api.groq.com/openai/v1/chat/completions"),
            ("https://host.test/api/v1/chat/completions", "https://host.test/api/v1/chat/completions"),
            ("http://127.0.0.1:8080", "http://127.0.0.1:8080/v1/chat/completions"),
        ] { assert_eq!(endpoint(base)?, expected); }
        let user_info = include_str!("../tests/fixtures/url-user-info.txt").trim();
        for bad in ["http://remote.test/v1", user_info, "https://host.test/v1?key=x", "file:///tmp/x"] {
            assert!(endpoint(bad).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn nvidia_and_groq_keep_tools_and_reasoning_without_local_extensions() -> Result<(), Error> {
        let reply = crate::parse_reply(r#"{"choices":[{"finish_reason":"tool_calls","message":{"content":null,"reasoning_content":"provider continuation","tool_calls":[{"id":"c1","function":{"name":"read_file","arguments":"{\"path\":\"a.rs\"}"}}]}}]}"#)?;
        let messages = [reply.message, Message::tool("c1", "read_file", "data")];
        let tools = [ToolSpec::new("read_file", "Read", json!({"type":"object"}))?];
        for provider in [Provider::Nvidia, Provider::Groq, Provider::Deepseek, Provider::Openrouter] {
            let req = ChatRequest { model: Some("chosen-model"), tools: &tools, top_k: 5, ..ChatRequest::new(&messages) };
            let config = Config { base_url: provider.base_url().into(), priority: Some("high"), ..Config::default() };
            let wire = provider_request(provider, &config, &req)?;
            let body: Value = serde_json::from_str(&wire.body)?;
            assert_eq!(body["messages"][0]["reasoning_content"], "provider continuation");
            assert_eq!(body["messages"][1]["tool_call_id"], "c1");
            assert!(body["messages"][1].get("name").is_none());
            assert_eq!(body["tools"][0]["function"]["name"], "read_file");
            assert!(body.get("top_k").is_none());
            assert!(!wire.headers.iter().any(|(name, _)| name == "x-peregrine-priority"));
            assert!(!Compatible::new(provider, config, "chosen-model".into())?.deterministic_at_zero());
        }
        let call = ToolCall::new("c1", "read_file", json!({"path":"a.rs"}))?;
        assert_eq!(messages[0].tool_calls(), &[call]);
        Ok(())
    }

    #[test]
    fn nina_hints_ride_as_extension_fields_only_when_set() -> Result<(), Error> {
        let messages = [Message::user("fix it")];
        let req = ChatRequest { model: Some("nina/auto"), ..ChatRequest::new(&messages) };
        let plain = provider_request(Provider::Peregrine, &Config::default(), &req)?;
        let empty = nina_request(&Config::default(), &req, &HintState::default())?;
        assert_eq!(plain, empty, "an empty hint is byte-identical");
        let hint = DomainHint::new(Some("coding/rust".into()));
        for file in ["src/a.rs", "src/b.rs", "src/a.rs", "x\ny", "c", "d", "e"] {
            hint.set_file(file)?;
        }
        let state = hint.state()?;
        assert_eq!(state.files, ["e", "d", "c", "src/a.rs"]);
        let wire = nina_request(&Config::default(), &req, &state)?;
        let body: Value = serde_json::from_str(&wire.body)?;
        assert_eq!(body["model"], "nina/auto");
        assert_eq!(body["domain"], "coding/rust");
        assert_eq!(body["domain_files"][0], "e");
        Ok(())
    }

    #[test]
    fn openai_reasoning_requests_use_completion_budget() -> Result<(), Error> {
        let messages = [Message::user("review")];
        let request = ChatRequest { model: Some("gpt-5"), ..ChatRequest::new(&messages) };
        let wire = provider_request(Provider::Openai, &Config { base_url: Provider::Openai.base_url().into(), ..Config::default() }, &request)?;
        let body: Value = serde_json::from_str(&wire.body)?;
        assert_eq!(body["max_completion_tokens"], request.max_tokens);
        assert!(body.get("max_tokens").is_none());
        assert!(body.get("temperature").is_none());
        assert!(body.get("tool_choice").is_none());
        Ok(())
    }
}
