#pragma once
// Anthropic Messages API-compatible HTTP endpoints implemented as a translation layer over serve::Api:
//   POST /v1/messages              : Anthropic messages / system / tools / tool_choice / thinking / image -> OpenAI
//                                    chat body; replies as Anthropic JSON message or typed SSE events
//                                    (message_start, content_block_start/delta/stop, message_delta, message_stop).
//   POST /v1/messages/count_tokens : Exact rendered prompt token count -> {"input_tokens": N}.
// Streaming defaults to false (matching Anthropic Messages API spec).
#include <functional>
#include <memory>
#include <string>

#include "serve/openai.h"

namespace vx::serve {

struct AnthropicResult {
  HttpReply reply;                                          // non-streaming reply, or an error
  std::shared_ptr<EventQueue> stream;                       // OpenAI SSE payloads of the underlying request
  std::function<std::string(const std::string&)> sse_chunk; // OpenAI payload -> 0..N formatted SSE blocks ("event: ...\ndata: ...\n\n")
  uint64_t request = 0;                                     // scheduler request id
};

AnthropicResult anthropic_messages(Api& api, const std::string& body, const std::string& model_id,
                                   std::function<bool()> is_closed = {});
HttpReply anthropic_count_tokens(const Api& api, const std::string& body, const std::string& model_id);

}  // namespace vx::serve
