use std::{
    num::NonZeroU32,
    sync::{Arc, Mutex},
};

use llama_cpp_2::{
    context::{LlamaContext, params::LlamaContextParams},
    llama_backend,
    model::{LlamaModel, params::LlamaModelParams},
};
use snafu::ResultExt;

use crate::{
    error::{EngineError, LlamaContextSnafu, LlamaCppSnafu, ModelLoadSnafu},
    infer::{InferenceEngine, LoadedModel},
    model::spec::ModelSpec,
    options::GenOptions,
};

pub struct LlamaEngine {
    backend: LlamaBackend,
}

pub struct LlamaLoaded {
    backend: LlamaBackend,
    model: Arc<LlamaModel>,                 // readonly model
    ctx: Arc<Mutex<LlamaContext<'static>>>, // mutable context
}

unsafe impl Sync for LlamaLoaded {}

#[derive(Clone, Copy, Debug)]
pub enum LlamaBackend {
    Cpu,
    Cuda,
    Vulkan,
    OpenCL,
}

impl LlamaBackend {
    pub fn gpu_layers(&self) -> u32 {
        999
    }
}

impl LlamaEngine {
    pub fn new(backend: LlamaBackend) -> Self {
        LlamaEngine { backend }
    }

    pub fn backend(&self) -> LlamaBackend {
        self.backend
    }
}

#[async_trait::async_trait]
impl InferenceEngine for LlamaEngine {
    async fn load(&self, spec: &ModelSpec) -> Result<Box<dyn LoadedModel>, EngineError> {
        tracing::info!("load model {spec:?} for llama engine");

        let backend = llama_backend::LlamaBackend::init().context(LlamaCppSnafu {
            stage: "init-backend",
        })?;

        let n_gpu_layers = self.backend.gpu_layers();
        tracing::info!(
            "using {} GPU layers for backend {:?}",
            n_gpu_layers,
            self.backend
        );

        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);

        let model = LlamaModel::load_from_file(&backend, &spec.base_path, &model_params).context(
            ModelLoadSnafu {
                stage: "load-model",
            },
        )?;

        let ctx_params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(spec.ctx_len as u32))
            .with_n_batch(2048)
            .with_n_ubatch(512);

        let llama_context = model
            .new_context(&backend, ctx_params)
            .context(LlamaContextSnafu {
                stage: "new-context",
            })?;

        let llama_context: LlamaContext<'static> = unsafe { std::mem::transmute(llama_context) };

        Ok(Box::new(LlamaLoaded {
            backend: self.backend,
            model: Arc::new(model),
            ctx: Arc::new(Mutex::new(llama_context)),
        }))
    }
}

#[async_trait::async_trait]
impl LoadedModel for LlamaLoaded {
    async fn generate(
        &self,
        prompt: &str,
        opts: GenOptions,
        on_token: Option<Box<dyn FnMut(String) + Send>>,
    ) -> Result<String, EngineError> {
        Ok("Not implemented yet".to_string())
    }
}
