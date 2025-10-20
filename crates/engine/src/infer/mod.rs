use crate::{error::EngineError, model::spec::ModelSpec, options::GenOptions};

pub mod llama;

#[async_trait::async_trait]
pub trait InferenceEngine {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>, EngineError>;
}

#[async_trait::async_trait]
pub trait LoadedModel {
    async fn generate(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<String, EngineError>;
}
