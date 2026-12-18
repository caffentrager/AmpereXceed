#pragma once
// OpenAI-compatible serving API, decoupled from the HTTP transport so endpoints can be unit-tested without sockets:
//   POST /v1/chat/completions : messages -> chat template (minja) -> tokens; SSE streaming; reasoning_content split at
//                               </think>; tool calls in the Qwen3.8 template's XML form (<tool_call><function=...>
//                               <parameter=...>) parsed into OpenAI tool_calls; response_format json_object /
//                               json_schema and tool_choice "required" / a named function as grammars (GBNF)
//   POST /v1/completions      : raw prompt (text or token ids), no template
//   GET  /v1/models, /health, /v1/status (queue, cache, engine counters), POST /v1/cancel, /v1/sleep, /v1/wake,
//   POST /tokenize, /detokenize (extensions; the bench client sends exact token sequences)
// Extensions in the request body (ignored by other servers): top_k, min_p, repetition_penalty, dry_multiplier,
// priority, chat_template_kwargs {enable_thinking, reasoning_effort, preserve_thinking}, vx_draft (draft nodes),
// vx_reuse (conversation state reuse on / off).
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "serve/sched.h"

namespace vx::serve {

class Tokenizer;
class ChatTemplate;
class VocabTrie;

// Rejects JSON payloads that exceed nesting depth, per-object key count, total object keys, or total JSON node limits
// before ordered_json DOM construction (prevents O(n^2) ordered_map CPU amplification on wide shallow objects).
void check_json_nesting_depth(std::string_view s, int max_depth = 64);

struct ModelMeta {
  uint64_t size_bytes = 0;
  uint64_t vram_bytes = 0;
  int context_length = 0;
  int n_layer = 0;
  int n_embd = 0;
  int n_vocab = 0;
  std::string family = "qwen4exp";
  std::string parameter_size;
  std::string quantization_level;
  bool has_vision = false;
};

struct ApiConfig {
  std::string model_id = "qwen3.8-flash-next";
  ModelMeta model_meta;
  bool thinking_default = true;     // the template's own default (enable_thinking undefined = on)
  int default_max_tokens = -1;      // chat without max_tokens: until EOS or the context end
  int max_think_tokens = 0;         // default reasoning budget inside <think>...</think> (0 = unlimited)
  // sampling defaults when the request has none (OpenAI: temperature 1, top_p 1)
  float temperature = 1.f, top_p = 1.f, min_p = 0.f, repeat_penalty = 1.f, dry_multiplier = 0.f;
  float top_nsigma = 0.f, xtc_probability = 0.f, xtc_threshold = 0.1f;
  float relax_r = 0.f, relax_r_prose = -1.f;  // lossless (0) in default mode; 5-domain adaptive in --mode fast / --relax auto
  float relax_min_r = 0.30f;                  // gated floor unless server started with --opt-in relax
  bool relax_disabled = false;
  bool relax_domain = false;                  // true: 5-domain adaptive relaxed profile (prose/struct/code/json/think)
  int top_k = 0;
  bool reuse = true;                // conversation state reuse by default
  bool share_system_prompt = true;  // snapshot the system prompt once for every request that starts with it
};

struct HttpReply {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
};

// The events of a streaming response, pulled by the HTTP thread: SSE "data:" payloads, then end.
class EventQueue {
 public:
  static constexpr size_t kDefaultMaxQueuedBytes = 4u * 1024u * 1024u;
  explicit EventQueue(size_t max_queued_bytes = kDefaultMaxQueuedBytes) : max_queued_bytes_(max_queued_bytes) {}
  void push(std::string ev);
  void close();
  // Waits up to timeout_ms; true with an event, false at the end (closed and drained) - `timed_out` tells a wait.
  bool pop(std::string& ev, int timeout_ms, bool& timed_out);
  void client_gone() { gone_.store(true, std::memory_order_release); }
  bool gone() const { return gone_.load(std::memory_order_acquire); }
  bool overflowed() const { return overflowed_.load(std::memory_order_acquire); }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::string> q_;
  size_t queued_bytes_ = 0;
  size_t max_queued_bytes_ = kDefaultMaxQueuedBytes;
  bool closed_ = false;
  std::atomic<bool> gone_{false};
  std::atomic<bool> overflowed_{false};
};

class Api {
 public:
  Api(Scheduler& s, const Tokenizer& tok, const ChatTemplate* tmpl, std::shared_ptr<const VocabTrie> trie, const ApiConfig& c);
  ~Api();

  struct Result {
    HttpReply reply;                       // the whole reply (non-streaming, or an error)
    std::shared_ptr<EventQueue> stream;    // set for streaming: pull SSE payloads ("[DONE]" last)
    uint64_t request = 0;                  // scheduler request id
    int64_t prompt_tokens = 0;             // tokenized prompt length
    std::shared_ptr<const std::atomic<int64_t>> reused_tokens;  // populated by Sink::on_admit() before first token
  };
  Result chat(const std::string& body, std::function<bool()> is_closed = {});
  Result completions(const std::string& body, std::function<bool()> is_closed = {});
  HttpReply health() const;
  HttpReply models() const;
  HttpReply model_by_id(const std::string& id) const;
  HttpReply status() const;
  HttpReply metrics() const;
  HttpReply tokenize(const std::string& body) const;
  HttpReply detokenize(const std::string& body) const;
  HttpReply cancel(const std::string& body);
  HttpReply sleep_wake(bool sleep);
  HttpReply lora_list() const;
  HttpReply lora_update(const std::string& body);

  // The prompt a chat body renders to (tests, vx chat --show-prompt) and exact input token count (/v1/messages/count_tokens).
  std::string render_chat(const std::string& body) const;
  int64_t count_chat_tokens(const std::string& body) const;
  std::string render_tool_gbnf(const std::string& tools_json, const std::string& only = "", bool parallel = true) const;
  const std::string& model_id() const;
  ModelMeta model_meta() const;
  bool sleeping() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vx::serve
