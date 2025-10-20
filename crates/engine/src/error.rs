use snafu::Snafu;

#[derive(Debug, Snafu)]
#[snafu(visibility(pub))]
pub enum EngineError {
    #[snafu(display("Inference Engine llama cpp error on stage `{}`, {}", stage, source))]
    LlamaCpp {
        source: llama_cpp_2::LLamaCppError,
        stage: String,
    },
    #[snafu(display("Inference Engine Load model error on stage `{}`, {}", stage, source))]
    ModelLoad {
        source: llama_cpp_2::LlamaModelLoadError,
        stage: String,
    },
    #[snafu(display(
        "Inference Engine Llama context error on stage `{}`, {}",
        stage,
        source
    ))]
    LlamaContext {
        source: llama_cpp_2::LlamaContextLoadError,
        stage: String,
    },
}
