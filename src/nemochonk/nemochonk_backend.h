#pragma once
// Serving backend adapter (`vx::serve::Backend`) wrapping `vx::nemochonk::Engine` + `vx::spec::Sampler`.
// Enables `vx serve`, `vx chat`, OpenAI / Anthropic / Ollama APIs, SSE streaming, logprobs,
// grammar constraints, and slot snapshots for NemoChonk GGUFs with zero changes to Qwen4 paths.
#include <map>
#include <memory>
#include <string>

#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "serve/backend.h"

namespace vx::nemochonk {

std::unique_ptr<serve::Backend> make_nemochonk_backend(
    const gguf::ModelFiles& mf,
    const model::ModelBinding& mb,
    const std::map<std::string, std::string>& opt,
    std::string& notes);

}  // namespace vx::nemochonk
