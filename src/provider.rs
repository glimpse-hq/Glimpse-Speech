use std::{error::Error as StdError, fmt, sync::Arc, time::Instant};

use anyhow::anyhow;

use crate::Transcription;
use crate::service::{SpeechService, TranscribeRequest};

#[cfg(feature = "remote")]
use crate::service::AudioInput;

#[cfg(feature = "remote")]
use reqwest::Client;

#[cfg(feature = "remote")]
use crate::remote::{RemoteEngine, RemoteError, RemoteRequestParams};

#[cfg(feature = "remote")]
pub use crate::remote::RemoteConfig;

#[derive(Debug)]
pub enum TranscribeError {
    Local(anyhow::Error),
    #[cfg(feature = "remote")]
    Remote(RemoteError),
}

impl fmt::Display for TranscribeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local(error) => write!(f, "{error}"),
            #[cfg(feature = "remote")]
            Self::Remote(error) => write!(f, "{error}"),
        }
    }
}

impl StdError for TranscribeError {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Local(error) => Some(error.as_ref()),
            #[cfg(feature = "remote")]
            Self::Remote(error) => Some(error),
        }
    }
}

#[cfg(feature = "remote")]
pub fn remote_config(
    endpoint: impl Into<String>,
    api_key: impl Into<String>,
    model: Option<String>,
) -> RemoteConfig {
    RemoteConfig {
        endpoint: endpoint.into(),
        api_key: api_key.into(),
        model: model.filter(|value| !value.trim().is_empty()),
    }
}

pub enum SpeechProvider {
    Local(Arc<SpeechService>),
    #[cfg(feature = "remote")]
    Remote(RemoteUpstream),
}

#[cfg(feature = "remote")]
pub struct RemoteUpstream {
    engine: RemoteEngine,
    default_model: Option<String>,
    /// Takes over when the endpoint is unavailable.
    local: Arc<SpeechService>,
}

#[cfg(feature = "remote")]
pub fn build_remote_provider(
    client: Client,
    config: RemoteConfig,
    local: Arc<SpeechService>,
) -> SpeechProvider {
    let default_model = config
        .model
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    SpeechProvider::Remote(RemoteUpstream {
        engine: RemoteEngine::new(client, config),
        default_model,
        local,
    })
}

async fn transcribe_locally(
    service: &Arc<SpeechService>,
    request: TranscribeRequest,
    deadline: Option<Instant>,
) -> Result<Transcription, TranscribeError> {
    let service = Arc::clone(service);
    tokio::task::spawn_blocking(move || service.transcribe_before(request, deadline))
        .await
        .map_err(|err| TranscribeError::Local(anyhow!("transcription task failed: {err}")))?
        .map_err(TranscribeError::Local)
}

impl SpeechProvider {
    pub async fn transcribe(
        &self,
        request: TranscribeRequest,
    ) -> Result<Transcription, TranscribeError> {
        self.transcribe_before(request, None).await
    }

    /// Like [`transcribe`](Self::transcribe), but a local transcription still
    /// waiting for the engine at `deadline` gives up instead of starting; see
    /// [`SpeechService::transcribe_before`].
    pub async fn transcribe_before(
        &self,
        request: TranscribeRequest,
        deadline: Option<Instant>,
    ) -> Result<Transcription, TranscribeError> {
        match self {
            Self::Local(service) => transcribe_locally(service, request, deadline).await,
            #[cfg(feature = "remote")]
            Self::Remote(upstream) => upstream.transcribe(request, deadline).await,
        }
    }

    pub async fn remote_model_ids(&self) -> Option<Result<Vec<String>, TranscribeError>> {
        match self {
            Self::Local(_) => None,
            #[cfg(feature = "remote")]
            Self::Remote(upstream) => Some(upstream.remote_model_ids().await),
        }
    }
}

#[cfg(feature = "remote")]
impl RemoteUpstream {
    async fn remote_model_ids(&self) -> Result<Vec<String>, TranscribeError> {
        if let Some(model) = &self.default_model {
            return Ok(vec![model.clone()]);
        }
        self.engine
            .list_models()
            .await
            .map_err(TranscribeError::Remote)
    }

    async fn transcribe(
        &self,
        request: TranscribeRequest,
        deadline: Option<Instant>,
    ) -> Result<Transcription, TranscribeError> {
        let AudioInput::WavPath(audio_path) = &request.audio else {
            return match self.local_request(request) {
                Some(request) => transcribe_locally(&self.local, request, deadline).await,
                None => Err(TranscribeError::Local(anyhow!(
                    "No local transcription model is installed for fallback"
                ))),
            };
        };

        let model = self
            .default_model
            .as_deref()
            .unwrap_or(request.model_id.as_str());

        let result = self
            .engine
            .transcribe_file(
                audio_path,
                RemoteRequestParams {
                    model,
                    language: request.language.as_deref(),
                    dictionary: &request.dictionary,
                    prompt: request.prompt.as_deref(),
                    timestamps: request.timestamps,
                    timestamp_granularity: request.timestamp_granularity,
                },
            )
            .await;

        let err = match result {
            Ok(response) => {
                return Ok(Transcription {
                    model_id: format!("remote:{}", response.model_id),
                    language: response.language.or(request.language),
                    ..response
                });
            }
            Err(err) => err,
        };
        if !err.should_fallback() {
            return Err(TranscribeError::Remote(err));
        }
        let Some(request) = self.local_request(request) else {
            return Err(TranscribeError::Remote(err));
        };
        tracing::warn!(
            "Remote speech temporarily unavailable, falling back to local: {}",
            err.user_message()
        );
        transcribe_locally(&self.local, request, deadline)
            .await
            .map_err(|local| {
                tracing::warn!("Local fallback failed: {local:?}");
                TranscribeError::Remote(err)
            })
    }

    /// `request` for the local engine, when its model is installed.
    fn local_request(&self, mut request: TranscribeRequest) -> Option<TranscribeRequest> {
        request.model_id = self.local.resolve(&request.model_id).ok()?.id;
        Some(request)
    }
}
