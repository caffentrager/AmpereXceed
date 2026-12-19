#include "serve/openai.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "core/error.h"
#include "serve/chat_template.h"
#include "serve/grammar.h"
#include "serve/tokenizer.h"
#include "spec/lang_guard.h"
#include "vision/image.h"
#include "vision/vision_model.h"

namespace vx::serve {

using json = nlohmann::ordered_json;

void check_json_nesting_depth(std::string_view s, int max_depth) {
  static constexpr size_t kMaxObjectKeys = 2048;
  static constexpr size_t kMaxTotalObjectKeys = 65536;
  static constexpr size_t kMaxTotalNodes = 524288;
  struct Frame {
    bool is_object = false;
    size_t keys = 0;
    bool expecting_elem = false;
  };
  std::vector<Frame> stack;
  stack.reserve(static_cast<size_t>(std::max(1, max_depth)));
  size_t total_object_keys = 0;
  size_t total_nodes = 0;
  bool in_str = false, esc = false;
  auto bump_node = [&]() {
    if (++total_nodes > kMaxTotalNodes)
      throw std::runtime_error("JSON node count exceeds maximum limit");
  };
  for (char c : s) {
    if (esc) { esc = false; continue; }
    if (c == '\\' && in_str) { esc = true; continue; }
    if (c == '"') {
      if (!in_str && !stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        bump_node();
        stack.back().expecting_elem = false;
      }
      in_str = !in_str;
      continue;
    }
    if (in_str) continue;
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
    if (c == '{' || c == '[') {
      if (!stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        stack.back().expecting_elem = false;
      }
      if (static_cast<int>(stack.size()) + 1 > max_depth)
        throw std::runtime_error("JSON nesting depth exceeds maximum limit (64)");
      bump_node();
      stack.push_back(Frame{c == '{', 0, c == '['});
    } else if (c == '}' || c == ']') {
      if (!stack.empty()) stack.pop_back();
    } else if (c == ':') {
      if (!stack.empty() && stack.back().is_object) {
        if (++stack.back().keys > kMaxObjectKeys)
          throw std::runtime_error("JSON object key count exceeds maximum limit (2048)");
        if (++total_object_keys > kMaxTotalObjectKeys)
          throw std::runtime_error("JSON total object key count exceeds maximum limit");
        bump_node();
      }
    } else if (c == ',') {
      if (!stack.empty() && !stack.back().is_object) {
        stack.back().expecting_elem = true;
      }
    } else {
      if (!stack.empty() && !stack.back().is_object && stack.back().expecting_elem) {
        bump_node();
        stack.back().expecting_elem = false;
      }
    }
  }
}

// ---- event queue ----------------------------------------------------------------------------------------------------
void EventQueue::push(std::string ev) {
  {
    std::lock_guard lk(mu_);
    if (closed_ || gone_.load(std::memory_order_acquire)) return;
    const size_t sz = ev.size();
    if (max_queued_bytes_ > 0 && ev != "[DONE]" &&
        (sz > max_queued_bytes_ || queued_bytes_ > max_queued_bytes_ - sz)) {
      // VX-11: slow SSE consumer exceeded per-request backlog cap; cancel only this request without blocking scheduler.
      overflowed_.store(true, std::memory_order_release);
      gone_.store(true, std::memory_order_release);
      closed_ = true;
      q_.clear();
      queued_bytes_ = 0;
      cv_.notify_all();
      return;
    }
    queued_bytes_ += sz;
    q_.push_back(std::move(ev));
  }
  cv_.notify_all();
}
void EventQueue::close() {
  {
    std::lock_guard lk(mu_);
    closed_ = true;
  }
  cv_.notify_all();
}
bool EventQueue::pop(std::string& ev, int timeout_ms, bool& timed_out) {
  std::unique_lock lk(mu_);
  timed_out = !cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !q_.empty() || closed_; });
  if (timed_out) return false;
  if (q_.empty()) return false;  // closed and drained
  ev = std::move(q_.front());
  q_.pop_front();
  queued_bytes_ = (queued_bytes_ >= ev.size()) ? (queued_bytes_ - ev.size()) : 0;
  return true;
}

namespace {

struct ApiError : std::runtime_error {
  int status;
  std::string type, param;
  ApiError(int s, const std::string& m, std::string t = "invalid_request_error", std::string p = {})
      : std::runtime_error(m), status(s), type(std::move(t)), param(std::move(p)) {}
};

json parse_json_bounded(std::string_view s, int max_depth = 64) {
  check_json_nesting_depth(s, max_depth);
  return json::parse(s.begin(), s.end());
}

// Every reply body is dumped with error_handler_t::replace: invalid UTF-8 in generated text (a byte-level token
// sequence the model left unfinished) becomes U+FFFD instead of failing the request.
HttpReply error_reply(int status, const std::string& msg, const std::string& type = "invalid_request_error", const std::string& param = {}) {
  json e = {{"error", {{"message", msg}, {"type", type}, {"param", param.empty() ? json(nullptr) : json(param)}, {"code", nullptr}}}};
  return HttpReply{status, "application/json", e.dump(-1, ' ', false, json::error_handler_t::replace)};
}

int64_t unix_now() {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string random_hex(size_t n) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char* hex = "0123456789abcdef";
  std::string s(n, '0');
  for (auto& c : s) c = hex[rng() & 15];
  return s;
}

uint64_t random_seed() {
  static thread_local std::mt19937_64 rng = [] {
    std::random_device rd;
    const uint64_t hi = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    const uint64_t lo = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
                        static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
    std::seed_seq seq{static_cast<uint32_t>(hi >> 32), static_cast<uint32_t>(hi),
                      static_cast<uint32_t>(lo >> 32), static_cast<uint32_t>(lo)};
    return std::mt19937_64(seq);
  }();
  return rng();
}

// Length of the longest proper prefix of `marker` that `s` ends with (text to hold back while it may grow into it).
size_t held_prefix(const std::string& s, const std::string& marker) {
  const size_t m = std::min(s.size(), marker.size() - 1);
  for (size_t k = m; k > 0; --k)
    if (s.compare(s.size() - k, k, marker, 0, k) == 0) return k;
  return 0;
}

std::string gbnf_literal(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '\0') throw ApiError(400, "grammar literal must not contain NUL bytes");
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default: o += c;
    }
  }
  return o + "\"";
}

// ---- generated text -> reasoning / content / tool calls ------------------------------------------------------------
struct ToolCall {
  std::string id, name, args;  // args = JSON text
};

enum class Part : uint8_t { Reasoning, Content };

// Splits the raw generated text: stop strings first (held back while they may still match), then reasoning up to
// </think> (or [/THINK] for Mistral v15), content, and tool call blocks (Qwen3.8/Qwen4 XML/JSON <tool_call> or
// Mistral v15 [TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json_args> with incremental argument streaming).
class Router {
 public:
  std::function<void(Part, const std::string&)> on_text;
  std::function<void(int, const std::string&, const std::string&)> on_tool_start;
  std::function<void(int, const std::string&)> on_tool_arg;
  std::function<void(const ToolCall&)> on_tool;

  Router(bool reasoning, bool allow_think_open, bool tools, std::vector<std::string> stops, json tool_defs,
         bool mistral_dialect = false, bool strict_tools = false, int32_t require_tool_token_id = -1,
         int32_t require_think_end_token_id = -1)
      : state_(reasoning ? State::Reasoning : (allow_think_open ? State::ThinkProbe : State::Content)),
        tools_(tools),
        mistral_dialect_(mistral_dialect),
        strict_tools_(strict_tools),
        require_tool_token_id_(require_tool_token_id),
        require_think_end_token_id_(require_think_end_token_id),
        stops_(std::move(stops)),
        defs_(std::move(tool_defs)) {}

  int32_t require_tool_token_id() const { return require_tool_token_id_; }
  int32_t require_think_end_token_id() const { return require_think_end_token_id_; }

  // Invoked when the exact reasoning-end control token (</think> or [/THINK]) arrives under a lazy strict tool grammar.
  bool feed_think_end_trigger() {
    if (stopped_) return false;
    if (!pend_.empty()) {
      route(pend_);
      pend_.clear();
    }
    if (state_ == State::Reasoning) {
      emit(Part::Reasoning, rb_);
      rb_.clear();
      state_ = State::ContentStart;
      require_think_end_token_id_ = -1;
      return true;
    }
    return feed(think_close_tag());
  }

  // Invoked when the single Mistral [TOOL_CALLS] control token ID arrives (matches lazy GBNF trigger token).
  bool feed_tool_trigger() {
    if (stopped_) return false;
    if (!pend_.empty()) {
      route(pend_);
      pend_.clear();
    }
    if (!tool_triggered_) {
      if (state_ == State::ThinkProbe || state_ == State::Content || state_ == State::ContentStart) {
        std::string before = (state_ == State::ThinkProbe) ? (think_ws_ + rb_) : rb_;
        think_ws_.clear();
        rb_.clear();
        while (!before.empty() &&
               (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) {
          before.pop_back();
        }
        emit(Part::Content, before);
        reset_tool_state();
        state_ = State::Tool;
        tool_triggered_ = true;
        return true;
      }
      if (state_ == State::Reasoning) {
        tool_triggered_ = true;
        return feed("[TOOL_CALLS]");
      }
      tool_triggered_ = true;
    }
    return feed("[TOOL_CALLS]");
  }

  // false = a stop string was reached (the text before it has been routed)
  bool feed(const std::string& s) {
    if (stopped_) return false;
    pend_ += s;
    size_t cut = std::string::npos;
    for (const auto& st : stops_)
      if (!st.empty()) cut = std::min(cut, pend_.find(st));
    if (cut != std::string::npos) {
      route(pend_.substr(0, cut));
      pend_.clear();
      stopped_ = true;
      return false;
    }
    size_t hold = 0;
    for (const auto& st : stops_)
      if (!st.empty()) hold = std::max(hold, held_prefix(pend_, st));
    route(pend_.substr(0, pend_.size() - hold));
    pend_.erase(0, pend_.size() - hold);
    return true;
  }

  bool stopped() const { return stopped_; }
  bool has_stops() const { return !stops_.empty(); }

  void flush() {
    route(pend_);
    pend_.clear();
    switch (state_) {
      case State::ThinkProbe:
        emit(Part::Content, think_ws_ + rb_);
        think_ws_.clear();
        break;
      case State::Reasoning:
        emit(Part::Reasoning, rb_);
        break;
      case State::Tool:
        flush_tool();
        break;
      default:
        emit(Part::Content, rb_);
        break;
    }
    rb_.clear();
  }

  int tool_calls() const { return n_tools_; }

 private:
  enum class State : uint8_t { ThinkProbe, Reasoning, ContentStart, Content, Tool };
  enum class ToolPhase : uint8_t {
    Header,
    ParamWait,
    ParamStringStream,
    ParamNonString,
    AfterFunc,
    Json,
    MistralHeader,
    MistralArgs,
  };

  const std::string& think_open_tag() const {
    static const std::string kQ = "<think>";
    static const std::string kM = "[THINK]";
    return mistral_dialect_ ? kM : kQ;
  }
  const std::string& think_close_tag() const {
    static const std::string kQ = "</think>";
    static const std::string kM = "[/THINK]";
    return mistral_dialect_ ? kM : kQ;
  }
  const std::string& tool_open_tag() const {
    static const std::string kQ = "<tool_call>";
    static const std::string kM = "[TOOL_CALLS]";
    return mistral_dialect_ ? kM : kQ;
  }

  static std::string trim_ws(std::string_view sv) {
    size_t b = 0, e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\n' || sv[b] == '\r')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\n' || sv[e - 1] == '\r')) --e;
    return std::string(sv.substr(b, e - b));
  }

  static std::string json_escape_inner(std::string_view sv) {
    if (sv.empty()) return {};
    const std::string dumped = json(std::string(sv)).dump(-1, ' ', false, json::error_handler_t::replace);
    return dumped.size() >= 2 ? dumped.substr(1, dumped.size() - 2) : std::string();
  }

  void emit(Part p, const std::string& s) {
    if (!s.empty() && on_text) on_text(p, s);
  }

  const json* find_tool_props(const std::string& name) const {
    if (!defs_.is_array()) return nullptr;
    for (const auto& t : defs_) {
      if (!t.is_object()) continue;
      const json& fn = t.contains("function") ? t["function"] : t;
      if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string()) continue;
      if (fn["name"].get<std::string>() == name && fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        return &fn["parameters"]["properties"];
      }
    }
    return nullptr;
  }

  void start_tool_call(const std::string& name, const std::string& custom_id = {}) {
    cur_tc_idx_ = n_tools_;
    cur_tc_ = ToolCall{};
    cur_tc_.id = custom_id.empty() ? ("call_" + random_hex(24)) : custom_id;
    cur_tc_.name = name;
    cur_props_ = find_tool_props(name);
    cur_param_idx_ = 0;
    tool_started_ = true;
    // Under strict_tools_, hold streaming tool_call deltas until finish_tool_call() verifies a complete call.
    if (!strict_tools_ && on_tool_start) on_tool_start(cur_tc_idx_, cur_tc_.id, cur_tc_.name);
  }

  void emit_tool_arg_delta(const std::string& s) {
    if (s.empty()) return;
    cur_tc_.args += s;
    if (!strict_tools_ && on_tool_arg) on_tool_arg(cur_tc_idx_, s);
  }

  void finish_tool_call() {
    if (strict_tools_) {
      bool valid_obj = false;
      try {
        valid_obj = parse_json_bounded(cur_tc_.args).is_object();
      } catch (const std::exception&) {
        valid_obj = false;
      }
      if (valid_obj) {
        if (on_tool_start) on_tool_start(cur_tc_idx_, cur_tc_.id, cur_tc_.name);
        if (!cur_tc_.args.empty() && on_tool_arg) on_tool_arg(cur_tc_idx_, cur_tc_.args);
        ++n_tools_;
        if (on_tool) on_tool(cur_tc_);
      } else if (mistral_dialect_) {
        emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + cur_tc_.args);
      }
    } else {
      ++n_tools_;
      if (on_tool) on_tool(cur_tc_);
    }
    tool_started_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
  }

  void reset_tool_state() {
    tool_phase_ = mistral_dialect_ ? ToolPhase::MistralHeader : ToolPhase::Header;
    tool_started_ = false;
    cur_tc_ = ToolCall{};
    cur_props_ = nullptr;
    cur_param_idx_ = 0;
    cur_param_name_.clear();
    cur_param_type_.clear();
    cur_strip_leading_nl_ = false;
    m_json_depth_ = 0;
    m_json_started_ = false;
    m_json_in_str_ = false;
    m_json_esc_ = false;
    m_raw_hdr_.clear();
  }

  void emit_non_string_value(std::string v) {
    if (!v.empty() && v.front() == '\n') v.erase(0, 1);
    if (!v.empty() && v.back() == '\n') v.pop_back();
    try {
      const json val = parse_json_bounded(v);
      emit_tool_arg_delta(val.dump(-1, ' ', false, json::error_handler_t::replace));
    } catch (const std::exception&) {
      emit_tool_arg_delta(json(v).dump(-1, ' ', false, json::error_handler_t::replace));
    }
  }

  static bool parse_json_call(const std::string& body, ToolCall& tc) {
    size_t b = 0, e = body.size();
    while (b < e && (body[b] == ' ' || body[b] == '\t' || body[b] == '\n' || body[b] == '\r')) ++b;
    while (e > b && (body[e - 1] == ' ' || body[e - 1] == '\t' || body[e - 1] == '\n' || body[e - 1] == '\r')) --e;
    if (b >= e || body[b] != '{') return false;
    try {
      const json j = parse_json_bounded(std::string_view(body.data() + b, e - b));
      if (!j.is_object()) return false;
      const json& fn = (j.contains("function") && j["function"].is_object()) ? j["function"] : j;
      if (!fn.contains("name") || !fn["name"].is_string()) return false;
      const std::string name = fn["name"].get<std::string>();
      if (name.empty()) return false;
      json args = json::object();
      if (fn.contains("arguments") && !fn["arguments"].is_null()) {
        if (fn["arguments"].is_object()) {
          args = fn["arguments"];
        } else if (fn["arguments"].is_string()) {
          const std::string s = fn["arguments"].get<std::string>();
          if (!s.empty()) {
            const json parsed = parse_json_bounded(s);
            if (!parsed.is_object()) return false;
            args = parsed;
          }
        } else {
          return false;
        }
      }
      tc.name = name;
      tc.args = args.dump(-1, ' ', false, json::error_handler_t::replace);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  }

  void flush_tool() {
    if (tool_phase_ == ToolPhase::MistralHeader) {
      emit(Part::Content, "[TOOL_CALLS]" + rb_);
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::MistralArgs) {
      if (tool_started_) {
        if (strict_tools_) {
          // Strict mode never finalizes an unclosed/truncated tool call into tool_calls; emit raw text as content.
          emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + cur_tc_.args + rb_);
        } else {
          if (!m_json_started_) {
            const std::string raw = trim_ws(rb_);
            emit_tool_arg_delta(raw.empty() ? "{}" : raw);
          } else if (!rb_.empty()) {
            emit_tool_arg_delta(rb_);
          }
          finish_tool_call();
        }
      }
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::Header) {
      emit(Part::Content, "<tool_call>" + rb_);
      reset_tool_state();
      return;
    }
    if (tool_phase_ == ToolPhase::Json) {
      ToolCall tc;
      if (parse_json_call(rb_, tc)) {
        start_tool_call(tc.name);
        emit_tool_arg_delta(tc.args);
        finish_tool_call();
      } else {
        emit(Part::Content, "<tool_call>" + rb_);
      }
      reset_tool_state();
      return;
    }
    if (tool_started_) {
      if (strict_tools_) {
        // Strict mode must not synthesize closing syntax for a truncated tool call.
        reset_tool_state();
        return;
      }
      if (tool_phase_ == ToolPhase::ParamStringStream) {
        if (cur_strip_leading_nl_ && !rb_.empty()) {
          if (rb_[0] == '\n') rb_.erase(0, 1);
          cur_strip_leading_nl_ = false;
        }
        if (!rb_.empty()) emit_tool_arg_delta(json_escape_inner(rb_));
        emit_tool_arg_delta("\"");
      } else if (tool_phase_ == ToolPhase::ParamNonString) {
        emit_non_string_value(rb_);
      }
      emit_tool_arg_delta("}");
      finish_tool_call();
    }
    reset_tool_state();
  }

  void route(const std::string& text) {
    rb_ += text;
    for (;;) {
      switch (state_) {
        case State::ThinkProbe: {
          size_t k = 0;
          while (k < rb_.size() && (rb_[k] == '\n' || rb_[k] == '\r' || rb_[k] == ' ' || rb_[k] == '\t')) ++k;
          if (k > 0) {
            think_ws_.append(rb_, 0, k);
            rb_.erase(0, k);
          }
          if (rb_.empty()) return;
          const std::string& open_think = think_open_tag();
          if (rb_.size() < open_think.size()) {
            if (open_think.compare(0, rb_.size(), rb_) == 0) return;  // wait for full <think> / [THINK]
            rb_.insert(0, think_ws_);
            think_ws_.clear();
            state_ = State::Content;
            continue;
          }
          if (rb_.compare(0, open_think.size(), open_think) == 0) {
            think_ws_.clear();
            rb_.erase(0, open_think.size());
            state_ = State::Reasoning;
            continue;
          }
          rb_.insert(0, think_ws_);
          think_ws_.clear();
          state_ = State::Content;
          continue;
        }
        case State::Reasoning: {
          if (require_think_end_token_id_ >= 0) {
            emit(Part::Reasoning, rb_);
            rb_.clear();
            return;
          }
          const std::string& end = think_close_tag();
          const size_t p = rb_.find(end);
          if (p != std::string::npos) {
            emit(Part::Reasoning, rb_.substr(0, p));
            rb_.erase(0, p + end.size());
            state_ = State::ContentStart;
            continue;
          }
          const size_t h = held_prefix(rb_, end);
          emit(Part::Reasoning, rb_.substr(0, rb_.size() - h));
          rb_.erase(0, rb_.size() - h);
          return;
        }
        case State::ContentStart: {
          size_t k = 0;
          while (k < rb_.size() && (rb_[k] == '\n' || rb_[k] == '\r' || rb_[k] == ' ')) ++k;
          rb_.erase(0, k);
          if (rb_.empty()) return;
          state_ = State::Content;
          continue;
        }
        case State::Content: {
          if (!tools_ || (require_tool_token_id_ >= 0 && !tool_triggered_)) {
            emit(Part::Content, rb_);
            rb_.clear();
            return;
          }
          const std::string& open = tool_open_tag();
          const size_t p = rb_.find(open);
          if (p != std::string::npos) {
            std::string before = rb_.substr(0, p);
            while (!before.empty() && (before.back() == '\n' || before.back() == ' ' || before.back() == '\t' || before.back() == '\r')) before.pop_back();
            emit(Part::Content, before);
            rb_.erase(0, p + open.size());
            reset_tool_state();
            state_ = State::Tool;
            continue;
          }
          size_t keep = rb_.size() - held_prefix(rb_, open);  // whitespace right before a call is not content
          while (keep > 0 && (rb_[keep - 1] == '\n' || rb_[keep - 1] == ' ' || rb_[keep - 1] == '\t' || rb_[keep - 1] == '\r')) --keep;
          emit(Part::Content, rb_.substr(0, keep));
          rb_.erase(0, keep);
          return;
        }
        case State::Tool: {
          static const std::string close_tc = "</tool_call>";
          switch (tool_phase_) {
            case ToolPhase::Header: {
              const size_t p_close = rb_.find(close_tc);
              const size_t p_fn = rb_.find("<function=");
              size_t nw = 0;
              while (nw < rb_.size() && (rb_[nw] == ' ' || rb_[nw] == '\t' || rb_[nw] == '\n' || rb_[nw] == '\r')) ++nw;
              if (nw < rb_.size() && rb_[nw] == '{' && (p_fn == std::string::npos || nw < p_fn)) {
                tool_phase_ = ToolPhase::Json;
                continue;
              }
              if (p_fn != std::string::npos && (p_close == std::string::npos || p_fn < p_close)) {
                const size_t fe = rb_.find('>', p_fn);
                if (fe == std::string::npos) return;
                if (p_close != std::string::npos && fe > p_close) {
                  emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                  rb_.erase(0, p_close + close_tc.size());
                  reset_tool_state();
                  state_ = State::ContentStart;
                  continue;
                }
                std::string name = rb_.substr(p_fn + 10, fe - p_fn - 10);
                while (!name.empty() && (name.back() == ' ' || name.back() == '\n' || name.back() == '\r' || name.back() == '\t')) name.pop_back();
                if (name.empty()) {
                  if (p_close != std::string::npos) {
                    emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                    rb_.erase(0, p_close + close_tc.size());
                    reset_tool_state();
                    state_ = State::ContentStart;
                    continue;
                  }
                  return;
                }
                rb_.erase(0, fe + 1);
                start_tool_call(name);
                emit_tool_arg_delta("{");
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              if (p_close != std::string::npos) {
                emit(Part::Content, "<tool_call>" + rb_.substr(0, p_close + close_tc.size()));
                rb_.erase(0, p_close + close_tc.size());
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::ParamWait: {
              const size_t p_param = rb_.find("<parameter=");
              const size_t p_fend = rb_.find("</function>");
              const size_t p_close = rb_.find(close_tc);
              if (p_param != std::string::npos &&
                  (p_fend == std::string::npos || p_param < p_fend) &&
                  (p_close == std::string::npos || p_param < p_close)) {
                const size_t pe = rb_.find('>', p_param);
                if (pe == std::string::npos) return;
                const bool crosses_end = (p_fend != std::string::npos && pe > p_fend) ||
                                         (p_close != std::string::npos && pe > p_close);
                const std::string cand_name = crosses_end ? std::string() : rb_.substr(p_param + 11, pe - p_param - 11);
                const bool bad_name = crosses_end || cand_name.empty() ||
                                      cand_name.find_first_of("\n\r<>") != std::string::npos;
                if (bad_name) {
                  if (p_fend != std::string::npos && (p_close == std::string::npos || p_fend < p_close)) {
                    rb_.erase(0, p_fend + 11);
                    tool_phase_ = ToolPhase::AfterFunc;
                    continue;
                  }
                  if (p_close != std::string::npos) {
                    rb_.erase(0, p_close + close_tc.size());
                    emit_tool_arg_delta("}");
                    finish_tool_call();
                    reset_tool_state();
                    state_ = State::ContentStart;
                    continue;
                  }
                  return;
                }
                cur_param_name_ = cand_name;
                rb_.erase(0, pe + 1);
                cur_param_type_.clear();
                if (cur_props_ && cur_props_->contains(cur_param_name_) &&
                    (*cur_props_)[cur_param_name_].contains("type") &&
                    (*cur_props_)[cur_param_name_]["type"].is_string()) {
                  cur_param_type_ = (*cur_props_)[cur_param_name_]["type"].get<std::string>();
                }
                std::string key_pfx = cur_param_idx_ > 0 ? "," : "";
                key_pfx += json(cur_param_name_).dump(-1, ' ', false, json::error_handler_t::replace);
                key_pfx += ":";
                ++cur_param_idx_;
                cur_strip_leading_nl_ = true;
                if (cur_param_type_.empty() || cur_param_type_ == "string") {
                  key_pfx += "\"";
                  emit_tool_arg_delta(key_pfx);
                  tool_phase_ = ToolPhase::ParamStringStream;
                } else {
                  emit_tool_arg_delta(key_pfx);
                  tool_phase_ = ToolPhase::ParamNonString;
                }
                continue;
              }
              if (p_fend != std::string::npos && (p_close == std::string::npos || p_fend < p_close)) {
                rb_.erase(0, p_fend + 11);
                tool_phase_ = ToolPhase::AfterFunc;
                continue;
              }
              if (p_close != std::string::npos) {
                rb_.erase(0, p_close + close_tc.size());
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::ParamStringStream: {
              if (cur_strip_leading_nl_ && !rb_.empty()) {
                if (rb_[0] == '\n') rb_.erase(0, 1);
                cur_strip_leading_nl_ = false;
              }
              if (rb_.empty()) return;
              static const std::string close_p = "</parameter>";
              static const std::string nl_close_p = "\n</parameter>";
              const size_t ve = rb_.find(close_p);
              if (ve != std::string::npos) {
                std::string chunk = rb_.substr(0, ve);
                if (!chunk.empty() && chunk.back() == '\n') chunk.pop_back();
                emit_tool_arg_delta(json_escape_inner(chunk));
                emit_tool_arg_delta("\"");
                rb_.erase(0, ve + close_p.size());
                tool_phase_ = ToolPhase::ParamWait;
                continue;
              }
              const size_t hold = std::max(held_prefix(rb_, nl_close_p), held_prefix(rb_, close_p));
              const size_t safe = rb_.size() - hold;
              if (safe > 0) {
                emit_tool_arg_delta(json_escape_inner(std::string_view(rb_.data(), safe)));
                rb_.erase(0, safe);
              }
              return;
            }
            case ToolPhase::ParamNonString: {
              static const std::string close_p = "</parameter>";
              const size_t ve = rb_.find(close_p);
              if (ve == std::string::npos) return;
              std::string v = rb_.substr(0, ve);
              rb_.erase(0, ve + close_p.size());
              emit_non_string_value(std::move(v));
              tool_phase_ = ToolPhase::ParamWait;
              continue;
            }
            case ToolPhase::AfterFunc: {
              size_t k = 0;
              while (k < rb_.size() && (rb_[k] == ' ' || rb_[k] == '\t' || rb_[k] == '\n' || rb_[k] == '\r')) ++k;
              if (k > 0) rb_.erase(0, k);
              if (rb_.empty()) return;
              if (rb_.size() >= close_tc.size() && rb_.compare(0, close_tc.size(), close_tc) == 0) {
                rb_.erase(0, close_tc.size());
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              if (close_tc.compare(0, std::min(rb_.size(), close_tc.size()), rb_, 0, std::min(rb_.size(), close_tc.size())) != 0) {
                emit_tool_arg_delta("}");
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
            case ToolPhase::Json: {
              const size_t p_close = rb_.find(close_tc);
              if (p_close == std::string::npos) return;
              const std::string body = rb_.substr(0, p_close);
              rb_.erase(0, p_close + close_tc.size());
              ToolCall tc;
              if (parse_json_call(body, tc)) {
                start_tool_call(tc.name);
                emit_tool_arg_delta(tc.args);
                finish_tool_call();
              } else {
                emit(Part::Content, "<tool_call>" + body + close_tc);
              }
              reset_tool_state();
              state_ = State::ContentStart;
              continue;
            }
            case ToolPhase::MistralHeader: {
              static const std::string tag_args = "[ARGS]";
              static const std::string tag_cid = "[CALL_ID]";
              static const std::string tag_tc = "[TOOL_CALLS]";
              const size_t p_args = rb_.find(tag_args);
              const size_t p_next = rb_.find(tag_tc);
              if (p_next != std::string::npos && (p_args == std::string::npos || p_next < p_args)) {
                emit(Part::Content, tag_tc + rb_.substr(0, p_next));
                rb_.erase(0, p_next + tag_tc.size());
                reset_tool_state();
                continue;
              }
              if (p_args == std::string::npos) return;
              const std::string_view hdr(rb_.data(), p_args);
              const size_t p_cid = hdr.find(tag_cid);
              std::string name;
              std::string call_id;
              if (p_cid != std::string_view::npos) {
                name = trim_ws(hdr.substr(0, p_cid));
                call_id = trim_ws(hdr.substr(p_cid + tag_cid.size()));
              } else {
                name = trim_ws(hdr);
              }
              if (name.empty()) {
                emit(Part::Content, tag_tc + rb_.substr(0, p_args + tag_args.size()));
                rb_.erase(0, p_args + tag_args.size());
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              m_raw_hdr_ = rb_.substr(0, p_args);
              rb_.erase(0, p_args + tag_args.size());
              start_tool_call(name, call_id);
              m_json_depth_ = 0;
              m_json_started_ = false;
              m_json_in_str_ = false;
              m_json_esc_ = false;
              tool_phase_ = ToolPhase::MistralArgs;
              continue;
            }
            case ToolPhase::MistralArgs: {
              if (!m_json_started_) {
                size_t k = 0;
                while (k < rb_.size() && (rb_[k] == ' ' || rb_[k] == '\t' || rb_[k] == '\n' || rb_[k] == '\r')) ++k;
                if (k > 0) rb_.erase(0, k);
                if (rb_.empty()) return;
                if (rb_[0] != '{') {
                  static const std::string tag_tc = "[TOOL_CALLS]";
                  const size_t p_next = rb_.find(tag_tc);
                  if (p_next != std::string::npos) {
                    if (strict_tools_) {
                      emit(Part::Content, "[TOOL_CALLS]" + m_raw_hdr_ + "[ARGS]" + rb_.substr(0, p_next));
                    } else {
                      const std::string raw = trim_ws(std::string_view(rb_.data(), p_next));
                      emit_tool_arg_delta(raw.empty() ? "{}" : raw);
                      finish_tool_call();
                    }
                    rb_.erase(0, p_next + tag_tc.size());
                    reset_tool_state();
                    continue;
                  }
                  return;
                }
                m_json_started_ = true;
                m_json_depth_ = 0;
                m_json_in_str_ = false;
                m_json_esc_ = false;
              }
              size_t pos = 0;
              bool closed = false;
              while (pos < rb_.size()) {
                const char ch = rb_[pos++];
                if (m_json_esc_) {
                  m_json_esc_ = false;
                  continue;
                }
                if (m_json_in_str_) {
                  if (ch == '\\') m_json_esc_ = true;
                  else if (ch == '"') m_json_in_str_ = false;
                  continue;
                }
                if (ch == '"') {
                  m_json_in_str_ = true;
                } else if (ch == '{') {
                  ++m_json_depth_;
                } else if (ch == '}') {
                  --m_json_depth_;
                  if (m_json_depth_ == 0) {
                    closed = true;
                    break;
                  }
                }
              }
              if (pos > 0) {
                emit_tool_arg_delta(rb_.substr(0, pos));
                rb_.erase(0, pos);
              }
              if (closed) {
                finish_tool_call();
                reset_tool_state();
                state_ = State::ContentStart;
                continue;
              }
              return;
            }
          }
          return;
        }
      }
    }
  }

  State state_;
  bool tools_;
  bool mistral_dialect_ = false;
  bool strict_tools_ = false;
  int32_t require_tool_token_id_ = -1;
  int32_t require_think_end_token_id_ = -1;
  bool tool_triggered_ = false;
  std::vector<std::string> stops_;
  json defs_;
  std::string pend_, rb_, think_ws_;
  ToolPhase tool_phase_ = ToolPhase::Header;
  bool tool_started_ = false;
  int cur_tc_idx_ = 0;
  ToolCall cur_tc_;
  const json* cur_props_ = nullptr;
  int cur_param_idx_ = 0;
  std::string cur_param_name_;
  std::string cur_param_type_;
  bool cur_strip_leading_nl_ = false;
  int m_json_depth_ = 0;
  bool m_json_started_ = false;
  bool m_json_in_str_ = false;
  bool m_json_esc_ = false;
  std::string m_raw_hdr_;
  int n_tools_ = 0;
  bool stopped_ = false;
};

// ---- one request's sink ---------------------------------------------------------------------------------------------
struct ApiSink final : Sink {
  const Tokenizer& tok;
  StreamDecoder dec;
  Router router;
  bool chat, stream, include_usage;
  std::string id, model;
  int64_t created;
  std::shared_ptr<EventQueue> q;
  std::shared_ptr<std::atomic<int64_t>> reused_tokens_shared = std::make_shared<std::atomic<int64_t>>(0);
  std::atomic<bool> cancel_flag{false};
  std::atomic<uint64_t> req_id{0};
  // optional OpenAI logprobs & completions echo state
  bool emit_logprobs = false;
  int top_logprobs = 0;
  std::string echo_prefix;
  std::vector<TokenLogprob> lp_buf;
  size_t lp_cursor = 0;
  json chat_lp_items = json::array();
  json pending_stream_lp = json::array();
  json comp_lp_tokens = json::array();
  json comp_lp_vals = json::array();
  json comp_lp_tops = json::array();
  json comp_lp_offs = json::array();
  size_t comp_text_offset = 0;
  // accumulated (non-streaming) and final state
  std::string content, reasoning;
  std::vector<ToolCall> calls;
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  Finish fin = Finish::None;
  Usage usage;
  std::string error;

  ApiSink(const Tokenizer& t, Router r, bool is_chat, bool is_stream, bool usage_chunk, std::string rid, std::string mdl,
          bool want_lp = false, int top_lp = 0, std::string echo_pfx = {})
      : tok(t), dec(t), router(std::move(r)), chat(is_chat), stream(is_stream), include_usage(usage_chunk), id(std::move(rid)),
        model(std::move(mdl)), created(unix_now()), emit_logprobs(want_lp), top_logprobs(top_lp), echo_prefix(std::move(echo_pfx)) {
    if (stream) q = std::make_shared<EventQueue>();
    router.on_text = [this](Part p, const std::string& s) { on_text(p, s); };
    if (stream) {
      router.on_tool_start = [this](int idx, const std::string& tid, const std::string& name) { on_tool_start(idx, tid, name); };
      router.on_tool_arg = [this](int idx, const std::string& arg_delta) { on_tool_arg(idx, arg_delta); };
    }
    router.on_tool = [this](const ToolCall& tc) { on_tool(tc); };
    if (!chat && !echo_prefix.empty()) {
      comp_text_offset = echo_prefix.size();
      if (stream) push_delta(json(echo_prefix), nullptr);
      else content = echo_prefix;
    }
    if (stream && chat) push_delta(json{{"role", "assistant"}, {"content", ""}}, nullptr);
  }

  json token_bytes_json(const std::string& s) const {
    json arr = json::array();
    for (unsigned char b : s) arr.push_back(static_cast<int>(b));
    return arr;
  }

  json format_chat_lp(const TokenLogprob& lp) const {
    const std::string tstr = tok.token_bytes(lp.token);
    json tops = json::array();
    for (const auto& [tid, v] : lp.top) {
      const std::string ts = tok.token_bytes(tid);
      tops.push_back({{"token", ts}, {"logprob", v}, {"bytes", token_bytes_json(ts)}});
    }
    return json{{"token", tstr}, {"logprob", lp.logprob}, {"bytes", token_bytes_json(tstr)}, {"top_logprobs", std::move(tops)}};
  }

  json format_comp_lp_single(const TokenLogprob& lp, size_t off) const {
    const std::string tstr = tok.token_bytes(lp.token);
    json top_obj = json::object();
    for (const auto& [tid, v] : lp.top) top_obj[tok.token_bytes(tid)] = v;
    return json{{"tokens", json::array({tstr})},
                {"token_logprobs", json::array({lp.logprob})},
                {"top_logprobs", json::array({std::move(top_obj)})},
                {"text_offset", json::array({off})}};
  }

  json chunk_base() const {
    return json{{"id", id}, {"object", chat ? "chat.completion.chunk" : "text_completion"}, {"created", created}, {"model", model}};
  }
  void push_delta(const json& delta, const json& finish, const json& lp_field = nullptr) {
    json c = chunk_base();
    if (chat) c["choices"] = json::array({json{{"index", 0}, {"delta", delta}, {"logprobs", lp_field}, {"finish_reason", finish}}});
    else c["choices"] = json::array({json{{"index", 0}, {"text", delta.is_string() ? delta : json("")}, {"logprobs", lp_field}, {"finish_reason", finish}}});
    q->push(c.dump(-1, ' ', false, json::error_handler_t::replace));
  }
  json drain_stream_lp() {
    if (!emit_logprobs || pending_stream_lp.empty()) return nullptr;
    if (chat) {
      json out = json{{"content", std::move(pending_stream_lp)}};
      pending_stream_lp = json::array();
      return out;
    }
    json toks = json::array(), vals = json::array(), tops = json::array(), offs = json::array();
    for (auto& item : pending_stream_lp) {
      for (auto& x : item["tokens"]) toks.push_back(std::move(x));
      for (auto& x : item["token_logprobs"]) vals.push_back(std::move(x));
      for (auto& x : item["top_logprobs"]) tops.push_back(std::move(x));
      for (auto& x : item["text_offset"]) offs.push_back(std::move(x));
    }
    pending_stream_lp = json::array();
    return json{{"tokens", std::move(toks)},
                {"token_logprobs", std::move(vals)},
                {"top_logprobs", std::move(tops)},
                {"text_offset", std::move(offs)}};
  }
  void on_text(Part p, const std::string& s) {
    if (stream) {
      const json lp_field = drain_stream_lp();
      if (!chat) push_delta(json(s), nullptr, lp_field);
      else push_delta(json{{p == Part::Reasoning ? "reasoning_content" : "content", s}}, nullptr, lp_field);
    } else {
      (p == Part::Reasoning ? reasoning : content) += s;
    }
  }
  void on_tool_start(int idx, const std::string& tid, const std::string& name) {
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"id", tid},
                                                {"type", "function"},
                                                {"function", {{"name", name}, {"arguments", ""}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool_arg(int idx, const std::string& arg_delta) {
    if (arg_delta.empty()) return;
    json d = {{"tool_calls", json::array({json{{"index", idx},
                                                {"function", {{"arguments", arg_delta}}}}})}};
    push_delta(d, nullptr);
  }
  void on_tool(const ToolCall& tc) {
    calls.push_back(tc);
  }

  void on_logprobs(const TokenLogprob* lp, size_t n) override {
    if (!emit_logprobs || !lp || n == 0) return;
    lp_buf.assign(lp, lp + n);
    lp_cursor = 0;
  }

  void on_admit(int prompt_tokens, int reused_tokens) override {
    (void)prompt_tokens;
    if (reused_tokens_shared) {
      reused_tokens_shared->store(static_cast<int64_t>(reused_tokens), std::memory_order_release);
    }
  }

  bool on_tokens(const int32_t* t, size_t n) override {
    for (size_t i = 0; i < n; ++i) {
      if (emit_logprobs && lp_cursor < lp_buf.size()) {
        const TokenLogprob& lp = lp_buf[lp_cursor++];
        if (chat) {
          json item = format_chat_lp(lp);
          if (stream) pending_stream_lp.push_back(std::move(item));
          else chat_lp_items.push_back(std::move(item));
        } else {
          const std::string tstr = tok.token_bytes(lp.token);
          if (stream) {
            pending_stream_lp.push_back(format_comp_lp_single(lp, comp_text_offset));
          } else {
            comp_lp_tokens.push_back(tstr);
            comp_lp_vals.push_back(lp.logprob);
            json top_obj = json::object();
            for (const auto& [tid, v] : lp.top) top_obj[tok.token_bytes(tid)] = v;
            comp_lp_tops.push_back(std::move(top_obj));
            comp_lp_offs.push_back(comp_text_offset);
          }
          comp_text_offset += tstr.size();
        }
      }
      const int32_t te_trig = router.require_think_end_token_id();
      const int32_t tc_trig = router.require_tool_token_id();
      if (te_trig >= 0 && t[i] == te_trig) {
        const std::string pre = dec.flush();
        if (!pre.empty() && !router.feed(pre)) return false;
        if (!router.feed_think_end_trigger()) return false;
      } else if (tc_trig >= 0 && t[i] == tc_trig) {
        const std::string pre = dec.flush();
        if (!pre.empty() && !router.feed(pre)) return false;
        if (!router.feed_tool_trigger()) return false;
      } else {
        const std::string chunk = dec.push(t[i]);
        if (!chunk.empty() && !router.feed(chunk)) return false;
      }
    }
    return !router.stopped();
  }
  bool cancelled() const override { return cancel_flag || (q && q->gone()); }
  bool supports_async_delivery() const override { return !router.has_stops(); }

  json usage_json() const {
    json u = {{"prompt_tokens", usage.prompt},
              {"completion_tokens", usage.completion},
              {"total_tokens", usage.prompt + usage.completion},
              {"prompt_tokens_details", {{"cached_tokens", usage.reused}}},
              {"completion_tokens_details", {{"reasoning_tokens", usage.reasoning}}}};
    const double gen_s = (usage.total_ms - usage.ttft_ms) / 1000.0;
    const uint64_t rid = usage.request_id ? usage.request_id : req_id.load(std::memory_order_relaxed);
    u["vx"] = {{"request", rid}, {"queue_ms", usage.queue_ms}, {"ttft_ms", usage.ttft_ms}, {"total_ms", usage.total_ms}, {"windows", usage.windows},
               {"reuse", usage.reuse_kind}, {"slot", usage.slot},
               {"decode_tok_s", usage.completion > 1 && gen_s > 0 ? (usage.completion - 1) / gen_s : 0.0}};
    return u;
  }
  std::string finish_reason() const {
    if (fin == Finish::Stop && !calls.empty()) return "tool_calls";
    return finish_name(fin);
  }

  void on_done(Finish f, const Usage& u, const std::string& err) override {
    if (f != Finish::Cancel && f != Finish::Error) {
      try {
        if (!router.stopped()) router.feed(dec.flush());
        router.flush();
      } catch (...) {
      }
    }
    std::lock_guard lk(mu);
    fin = f;
    usage = u;
    error = err;
    if (stream) {
      if (f == Finish::Error) {
        const int st_code = (u.error_status > 0) ? u.error_status : 500;
        const char* etype = (st_code >= 400 && st_code < 500) ? "invalid_request_error" : "server_error";
        std::string pub_err = err;
        if (st_code == 500) {
          std::fprintf(stderr, "api: stream internal error: %s\n", err.c_str());
          pub_err = "internal server error";
        }
        q->push(json{{"error", {{"message", pub_err}, {"type", etype}, {"param", nullptr}, {"code", nullptr}}}}.dump(-1, ' ', false, json::error_handler_t::replace));
      } else if (f != Finish::Cancel) {
        push_delta(chat ? json::object() : json(""), finish_reason(), drain_stream_lp());
        if (include_usage) {
          json c = chunk_base();
          c["choices"] = json::array();
          c["usage"] = usage_json();
          q->push(c.dump(-1, ' ', false, json::error_handler_t::replace));
        }
      }
      q->push("[DONE]");
      q->close();
    }
    done = true;
    cv.notify_all();
  }

  HttpReply wait_reply(Scheduler& sched, const std::function<bool()>& is_closed) {
    std::unique_lock lk(mu);
    bool cancel_sent = false;
    while (!done) {
      if (cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return done; })) break;
      if (!done && !cancel_sent && is_closed && is_closed()) {
        cancel_flag.store(true, std::memory_order_relaxed);
        cancel_sent = true;
        const uint64_t rid = req_id.load(std::memory_order_relaxed);
        lk.unlock();
        if (rid != 0) sched.cancel(rid);
        lk.lock();
      }
    }
    if (fin == Finish::Cancel) {
      if (usage.error_status >= 400) {
        const char* etype = (usage.error_status >= 500) ? "server_error" : "invalid_request_error";
        return error_reply(usage.error_status, error.empty() ? "request cancelled" : error, etype);
      }
      return error_reply(499, "client closed request", "invalid_request_error");
    }
    if (fin == Finish::Error) {
      int status = usage.error_status;
      if (status <= 0) {
        if (error.rfind("queue_full:", 0) == 0 || error.rfind("queue_timeout:", 0) == 0 || error.rfind("ram_guard:", 0) == 0)
          status = 503;
        else if (error.find("empty prompt") != std::string::npos || error.find("exceeds the context") != std::string::npos ||
                 error.find("sampler:") != std::string::npos || error.find("grammar:") != std::string::npos)
          status = 400;
        else
          status = 500;
      }
      const char* etype = (status >= 400 && status < 500) ? "invalid_request_error" : "server_error";
      if (status == 500) {
        std::fprintf(stderr, "api: request internal error: %s\n", error.c_str());
        return error_reply(500, "internal server error", etype);
      }
      return error_reply(status, error, etype);
    }
    json r = {{"id", id}, {"object", chat ? "chat.completion" : "text_completion"}, {"created", created}, {"model", model}};
    if (chat) {
      json msg = {{"role", "assistant"}, {"content", calls.empty() || !content.empty() ? json(content) : json(nullptr)}};
      if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
      if (!calls.empty()) {
        json tcs = json::array();
        for (const auto& c : calls) tcs.push_back({{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.args}}}});
        msg["tool_calls"] = tcs;
      }
      json lp_obj = emit_logprobs ? json{{"content", chat_lp_items}} : json(nullptr);
      r["choices"] = json::array({json{{"index", 0}, {"message", msg}, {"logprobs", std::move(lp_obj)}, {"finish_reason", finish_reason()}}});
    } else {
      json lp_obj = emit_logprobs
                        ? json{{"tokens", comp_lp_tokens},
                               {"token_logprobs", comp_lp_vals},
                               {"top_logprobs", comp_lp_tops},
                               {"text_offset", comp_lp_offs}}
                        : json(nullptr);
      r["choices"] = json::array({json{{"index", 0}, {"text", content}, {"logprobs", std::move(lp_obj)}, {"finish_reason", finish_reason()}}});
    }
    r["usage"] = usage_json();
    return HttpReply{200, "application/json", r.dump(-1, ' ', false, json::error_handler_t::replace)};
  }
};

std::vector<std::string> parse_stops(const json& j) {
  constexpr size_t kMaxStops = 16;
  constexpr size_t kMaxStopLen = 256;
  std::vector<std::string> out;
  if (!j.contains("stop") || j["stop"].is_null()) return out;
  const json& s = j["stop"];
  if (s.is_string()) out.push_back(s.get<std::string>());
  else if (s.is_array()) {
    if (s.size() > kMaxStops)
      throw ApiError(400, "stop array must contain at most 16 sequences", "invalid_request_error", "stop");
    for (const auto& x : s)
      if (x.is_string()) out.push_back(x.get<std::string>());
      else throw ApiError(400, "stop must be a string or an array of strings", "invalid_request_error", "stop");
  } else {
    throw ApiError(400, "stop must be a string or an array of strings", "invalid_request_error", "stop");
  }
  for (const auto& st : out) {
    if (st.size() > kMaxStopLen)
      throw ApiError(400, "each stop sequence must be at most 256 bytes", "invalid_request_error", "stop");
  }
  return out;
}

float num_float(const json& j, const char* key, float dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_number()) throw ApiError(400, std::format("{} must be a finite number", key), "invalid_request_error", key);
  const double v = j[key].get<double>();
  if (!std::isfinite(v) || v < -static_cast<double>(std::numeric_limits<float>::max()) ||
      v > static_cast<double>(std::numeric_limits<float>::max())) {
    throw ApiError(400, std::format("{} must be a finite number", key), "invalid_request_error", key);
  }
  return static_cast<float>(v);
}

int num_int(const json& j, const char* key, int dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_number_integer()) throw ApiError(400, std::format("{} must be an integer", key), "invalid_request_error", key);
  if (j[key].is_number_unsigned()) {
    const uint64_t u = j[key].get<uint64_t>();
    if (u > static_cast<uint64_t>(std::numeric_limits<int>::max()))
      throw ApiError(400, std::format("{} is out of integer range", key), "invalid_request_error", key);
    return static_cast<int>(u);
  }
  const int64_t v = j[key].get<int64_t>();
  if (v < static_cast<int64_t>(std::numeric_limits<int>::min()) || v > static_cast<int64_t>(std::numeric_limits<int>::max()))
    throw ApiError(400, std::format("{} is out of integer range", key), "invalid_request_error", key);
  return static_cast<int>(v);
}

bool bool_field(const json& j, const char* key, bool dflt) {
  if (!j.contains(key) || j[key].is_null()) return dflt;
  if (!j[key].is_boolean()) throw ApiError(400, std::format("{} must be a boolean", key), "invalid_request_error", key);
  return j[key].get<bool>();
}

bool is_gbnf_ident_char(char ch) {
  return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-';
}

// Namespace all defined GBNF rule identifiers in a self-contained grammar so multiple schemas
// can be combined without colliding (`root` -> `pfx`, other rule `r` -> `pfx + "-" + r`).
std::string prefix_gbnf_rules(const std::string& gbnf, const std::string& pfx) {
  std::unordered_set<std::string> defined;
  const size_t n = gbnf.size();
  auto skip_non_ident = [&](size_t& i) -> bool {
    const char c = gbnf[i];
    if (c == '#') {
      while (i < n && gbnf[i] != '\n') ++i;
      return true;
    }
    if (c == '"') {
      ++i;
      while (i < n) {
        if (gbnf[i] == '\\' && i + 1 < n) {
          i += 2;
        } else if (gbnf[i] == '"') {
          ++i;
          break;
        } else {
          ++i;
        }
      }
      return true;
    }
    if (c == '[') {
      ++i;
      while (i < n) {
        if (gbnf[i] == '\\' && i + 1 < n) {
          i += 2;
        } else if (gbnf[i] == ']') {
          ++i;
          break;
        } else {
          ++i;
        }
      }
      return true;
    }
    if (c == '{') {
      ++i;
      while (i < n && gbnf[i] != '}') ++i;
      if (i < n) ++i;
      return true;
    }
    if (c == '<') {
      ++i;
      while (i < n && gbnf[i] != '>') ++i;
      if (i < n) ++i;
      return true;
    }
    return false;
  };

  for (size_t i = 0; i < n;) {
    if (skip_non_ident(i)) continue;
    if (is_gbnf_ident_char(gbnf[i])) {
      const size_t start = i;
      while (i < n && is_gbnf_ident_char(gbnf[i])) ++i;
      size_t j = i;
      while (j < n && (gbnf[j] == ' ' || gbnf[j] == '\t')) ++j;
      if (j + 2 < n && gbnf[j] == ':' && gbnf[j + 1] == ':' && gbnf[j + 2] == '=') {
        defined.emplace(gbnf.data() + start, i - start);
        i = j + 3;
      }
      continue;
    }
    ++i;
  }

  std::string out;
  out.reserve(gbnf.size() + defined.size() * (pfx.size() + 2));
  for (size_t i = 0; i < n;) {
    const size_t raw_start = i;
    if (skip_non_ident(i)) {
      out.append(gbnf, raw_start, i - raw_start);
      continue;
    }
    if (is_gbnf_ident_char(gbnf[i])) {
      const size_t start = i;
      while (i < n && is_gbnf_ident_char(gbnf[i])) ++i;
      const std::string name(gbnf.data() + start, i - start);
      if (defined.count(name)) {
        if (name == "root") {
          out += pfx;
        } else {
          out += pfx;
          out += '-';
          out += name;
        }
      } else {
        out += name;
      }
      continue;
    }
    out += gbnf[i++];
  }
  if (!out.empty() && out.back() != '\n') out += '\n';
  return out;
}

json normalize_tool_param_schema(const json& params) {
  json schema = params;
  if (schema.is_object() && !schema.empty() &&
      !schema.contains("type") && !schema.contains("$ref") &&
      !schema.contains("oneOf") && !schema.contains("anyOf") &&
      !schema.contains("allOf") && !schema.contains("const") &&
      !schema.contains("enum")) {
    schema["type"] = "object";
  }
  return schema;
}

json validate_tools(const json& j) {
  if (!j.contains("tools") || j["tools"].is_null()) return json(nullptr);
  const json& ts = j["tools"];
  if (!ts.is_array()) throw ApiError(400, "tools must be an array", "invalid_request_error", "tools");
  for (const auto& t : ts) {
    if (!t.is_object()) throw ApiError(400, "each entry in tools must be an object", "invalid_request_error", "tools");
    if (!t.contains("type") || !t["type"].is_string() || t["type"].get<std::string>() != "function")
      throw ApiError(400, "each tool must have type == \"function\"", "invalid_request_error", "tools");
    if (!t.contains("function") || !t["function"].is_object())
      throw ApiError(400, "each tool must contain a function object", "invalid_request_error", "tools");
    const json& fn = t["function"];
    if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
      throw ApiError(400, "tool function.name must be a non-empty string", "invalid_request_error", "tools");
    if (fn.contains("description") && !fn["description"].is_null() && !fn["description"].is_string())
      throw ApiError(400, "tool function.description must be a string", "invalid_request_error", "tools");
    if (fn.contains("parameters") && !fn["parameters"].is_null() && !fn["parameters"].is_object() && !fn["parameters"].is_boolean())
      throw ApiError(400, "tool function.parameters must be a JSON Schema object or boolean", "invalid_request_error", "tools");
    if (fn.contains("strict") && !fn["strict"].is_null() && !fn["strict"].is_boolean())
      throw ApiError(400, "tool function.strict must be a boolean", "invalid_request_error", "tools");
    const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
    if (strict && fn.contains("parameters") && !fn["parameters"].is_null()) {
      const json& params = fn["parameters"];
      if (params.is_boolean()) {
        if (!params.get<bool>())
          throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", fn["name"].get<std::string>()),
                         "invalid_request_error", "tools");
      } else if (params.is_object() && !params.empty()) {
        try {
          (void)json_schema_to_gbnf(normalize_tool_param_schema(params).dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::format("tool '{}' strict parameters schema: {}", fn["name"].get<std::string>(), e.what()),
                         "invalid_request_error", "tools");
        }
      }
    }
  }
  return ts.empty() ? json(nullptr) : ts;
}

struct EscapeState {
  const Tokenizer& tok;
  std::string prefix;
  std::vector<std::string> orig;

  std::string escape_str(std::string_view sv) {
    const auto spans = tok.find_special_spans(sv);
    if (spans.empty()) return std::string(sv);
    std::string out;
    out.reserve(sv.size() + spans.size() * (prefix.size() + 6));
    size_t pos = 0;
    for (const auto& [a, b] : spans) {
      out.append(sv.substr(pos, a - pos));
      const size_t idx = orig.size();
      orig.emplace_back(sv.substr(a, b - a));
      out += prefix;
      out += std::to_string(idx);
      out += "__";
      pos = b;
    }
    out.append(sv.substr(pos));
    return out;
  }

  void escape_json(json& v) {
    if (v.is_string()) {
      v = escape_str(v.get_ref<const std::string&>());
    } else if (v.is_array()) {
      for (auto& el : v) escape_json(el);
    } else if (v.is_object()) {
      json next = json::object();
      for (auto& [k, val] : v.items()) {
        std::string ek = escape_str(k);
        escape_json(val);
        next[std::move(ek)] = std::move(val);
      }
      v = std::move(next);
    }
  }

  std::string unescape(std::string_view rendered, std::vector<std::pair<size_t, size_t>>& literal_spans) const {
    literal_spans.clear();
    if (orig.empty()) return std::string(rendered);
    std::string out;
    out.reserve(rendered.size());
    size_t pos = 0;
    while (pos < rendered.size()) {
      const size_t p = rendered.find(prefix, pos);
      if (p == std::string::npos) {
        out.append(rendered.substr(pos));
        break;
      }
      out.append(rendered.substr(pos, p - pos));
      const size_t num_start = p + prefix.size();
      const size_t end_mark = rendered.find("__", num_start);
      if (end_mark == std::string::npos) {
        out.append(rendered.substr(p));
        break;
      }
      size_t idx = 0;
      bool ok = end_mark > num_start;
      for (size_t k = num_start; k < end_mark; ++k) {
        const char ch = rendered[k];
        if (ch < '0' || ch > '9') {
          ok = false;
          break;
        }
        idx = idx * 10 + static_cast<size_t>(ch - '0');
        if (idx >= orig.size()) {
          ok = false;
          break;
        }
      }
      if (!ok) {
        out.append(rendered.substr(p, end_mark - p + 2));
        pos = end_mark + 2;
        continue;
      }
      const std::string& repl = orig[idx];
      const size_t span_begin = out.size();
      out += repl;
      literal_spans.emplace_back(span_begin, out.size());
      pos = end_mark + 2;
    }
    return out;
  }
};

}  // namespace

struct Api::Impl {
  Scheduler& s;
  const Tokenizer& tok;
  const ChatTemplate* tmpl;
  std::shared_ptr<const VocabTrie> trie;
  ApiConfig c;
  int32_t think_start = -1;
  int32_t think_end = -1;
  bool mistral_dialect = false;
  std::shared_ptr<const std::vector<uint8_t>> ws_tokens;

  int32_t active_vocab() const {
    const int32_t bv = s.backend().info().n_vocab;
    const int32_t tv = tok.n_vocab();
    return (bv > 0 && bv < tv) ? bv : tv;
  }

  void maybe_prepend_bos(std::vector<int32_t>& ids) const {
    const auto& vd = tok.data();
    if (vd.add_bos && vd.bos >= 0 && vd.bos < active_vocab()) {
      if (ids.empty() || ids.front() != vd.bos) {
        ids.insert(ids.begin(), vd.bos);
      }
    }
  }

  Impl(Scheduler& sc, const Tokenizer& t, const ChatTemplate* tp, std::shared_ptr<const VocabTrie> tr, const ApiConfig& cfg)
      : s(sc), tok(t), tmpl(tp), trie(std::move(tr)), c(cfg) {
    const int32_t nv = active_vocab();
    auto find_active = [&](std::string_view sv) -> int32_t {
      const int32_t tid = tok.find(sv);
      return (tid >= 0 && tid < nv) ? tid : -1;
    };
    const int32_t q_think_s = find_active("<think>");
    const int32_t q_think_e = find_active("</think>");
    const int32_t q_tool = find_active("<tool_call>");
    const int32_t m_think_s = find_active("[THINK]");
    const int32_t m_think_e = find_active("[/THINK]");
    const int32_t m_tool = find_active("[TOOL_CALLS]");
    mistral_dialect = (m_think_s >= 0 || m_tool >= 0) && q_think_s < 0 && q_tool < 0;
    think_start = (q_think_s >= 0) ? q_think_s : m_think_s;
    think_end = (q_think_e >= 0) ? q_think_e : m_think_e;
    auto ws = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(std::max<int32_t>(0, nv)), 0);
    for (int32_t id = 0; id < nv; ++id) {
      if (tok.is_special(id) || tok.type(id) == kTokUnused) continue;
      const std::string bytes = tok.token_bytes(id);
      if (bytes.empty()) continue;
      bool all_ws = true;
      for (unsigned char ch : bytes) {
        if (ch != ' ' && ch != '\t' && ch != '\n' && ch != '\r') {
          all_ws = false;
          break;
        }
      }
      if (all_ws) (*ws)[static_cast<size_t>(id)] = 1;
    }
    ws_tokens = std::move(ws);
  }

  // the common sampling and scheduling fields of both endpoints
  void common(const json& j, GenRequest& g, int default_max, bool* out_explicit_pos_relax = nullptr,
              bool is_chat = true) const {
    if (j.contains("n") && !j["n"].is_null() && num_int(j, "n", 1) != 1)
      throw ApiError(400, "only n = 1 is supported", "invalid_request_error", "n");
    bool want_lp = false;
    int top_lp = 0;
    if (j.contains("logprobs") && !j["logprobs"].is_null()) {
      const json& lp = j["logprobs"];
      if (lp.is_boolean()) {
        want_lp = lp.get<bool>();
      } else if (lp.is_number_integer()) {
        const int v = num_int(j, "logprobs", 0);
        if (v < 0 || v > 20)
          throw ApiError(400, "logprobs must be between 0 and 20", "invalid_request_error", "logprobs");
        want_lp = (v > 0) || !is_chat;
        top_lp = v;
      } else {
        throw ApiError(400, "logprobs must be a boolean or integer", "invalid_request_error", "logprobs");
      }
    }
    if (j.contains("top_logprobs") && !j["top_logprobs"].is_null()) {
      const int tlp = num_int(j, "top_logprobs", 0);
      if (tlp < 0 || tlp > 20)
        throw ApiError(400, "top_logprobs must be between 0 and 20", "invalid_request_error", "top_logprobs");
      if (tlp > 0 && !want_lp)
        throw ApiError(400, "top_logprobs requires logprobs=true", "invalid_request_error", "top_logprobs");
      if (want_lp) top_lp = std::max(top_lp, tlp);
    }
    g.want_top_logprobs = want_lp ? top_lp : -1;
    int mt = default_max;
    bool has_mt = false;
    const char* mt_key = "max_tokens";
    if (j.contains("max_completion_tokens") && !j["max_completion_tokens"].is_null()) {
      mt = num_int(j, "max_completion_tokens", mt);
      has_mt = true;
      mt_key = "max_completion_tokens";
    } else if (j.contains("max_tokens") && !j["max_tokens"].is_null()) {
      mt = num_int(j, "max_tokens", mt);
      has_mt = true;
    }
    if (has_mt && mt < 1) {
      throw ApiError(400, "max_tokens must be >= 1", "invalid_request_error", mt_key);
    }
    g.max_tokens = mt;
    auto& sc = g.sampler;
    sc.temperature = num_float(j, "temperature", c.temperature);
    sc.top_p = num_float(j, "top_p", c.top_p);
    sc.top_k = num_int(j, "top_k", c.top_k);
    sc.min_p = num_float(j, "min_p", c.min_p);
    sc.top_nsigma = (j.contains("top_nsigma") && !j["top_nsigma"].is_null())
                        ? num_float(j, "top_nsigma", c.top_nsigma)
                        : num_float(j, "top_n_sigma", c.top_nsigma);
    sc.xtc_probability = num_float(j, "xtc_probability", c.xtc_probability);
    sc.xtc_threshold = num_float(j, "xtc_threshold", c.xtc_threshold);
    sc.presence_penalty = num_float(j, "presence_penalty", 0.f);
    sc.frequency_penalty = num_float(j, "frequency_penalty", 0.f);
    sc.repeat_penalty = (j.contains("repetition_penalty") && !j["repetition_penalty"].is_null())
                            ? num_float(j, "repetition_penalty", c.repeat_penalty)
                            : num_float(j, "repeat_penalty", c.repeat_penalty);
    sc.penalty_last_n = (j.contains("penalty_last_n") && !j["penalty_last_n"].is_null())
                            ? num_int(j, "penalty_last_n", sc.penalty_last_n)
                            : num_int(j, "repeat_last_n", sc.penalty_last_n);
    sc.dry_multiplier = num_float(j, "dry_multiplier", c.dry_multiplier);
    sc.dry_base = num_float(j, "dry_base", sc.dry_base);
    sc.dry_allowed_length = num_int(j, "dry_allowed_length", sc.dry_allowed_length);
    sc.dry_last_n = (j.contains("dry_penalty_last_n") && !j["dry_penalty_last_n"].is_null())
                        ? num_int(j, "dry_penalty_last_n", sc.dry_last_n)
                        : num_int(j, "dry_last_n", sc.dry_last_n);
    if (sc.temperature < 0.f || sc.temperature > 1e6f)
      throw ApiError(400, "temperature must be >= 0", "invalid_request_error", "temperature");
    if (sc.temperature > 0.f && sc.temperature < 1e-5f) sc.temperature = 0.f;
    if (sc.top_p < 0.f || sc.top_p > 1.f)
      throw ApiError(400, "top_p must be in [0, 1]", "invalid_request_error", "top_p");
    if (sc.top_nsigma < 0.f)
      throw ApiError(400, "top_nsigma must be >= 0", "invalid_request_error", "top_nsigma");
    if (sc.xtc_probability < 0.f || sc.xtc_probability > 1.f)
      throw ApiError(400, "xtc_probability must be in [0, 1]", "invalid_request_error", "xtc_probability");
    if (sc.xtc_probability > 0.f && (sc.xtc_threshold <= 0.f || sc.xtc_threshold > 0.5f))
      throw ApiError(400, "xtc_threshold must be in (0, 0.5]", "invalid_request_error", "xtc_threshold");
    if (sc.top_p == 0.f) {
      sc.temperature = 0.f;
      sc.top_p = 1.f;
    }
    if (j.contains("logit_bias") && !j["logit_bias"].is_null()) {
      if (!j["logit_bias"].is_object())
        throw ApiError(400, "logit_bias must be a JSON object", "invalid_request_error", "logit_bias");
      sc.logit_bias.clear();
      std::unordered_map<int32_t, float> bias_map;
      bias_map.reserve(j["logit_bias"].size());
      for (const auto& [k, v] : j["logit_bias"].items()) {
        if (k.empty())
          throw ApiError(400, "logit_bias keys must be non-negative integer token ids", "invalid_request_error", "logit_bias");
        int64_t tid = 0;
        for (size_t idx = 0; idx < k.size(); ++idx) {
          const char ch = k[idx];
          if (ch < '0' || ch > '9')
            throw ApiError(400, "logit_bias keys must be non-negative integer token ids", "invalid_request_error", "logit_bias");
          tid = tid * 10 + (ch - '0');
          if (tid >= active_vocab())
            throw ApiError(400, "logit_bias token id is outside the vocabulary", "invalid_request_error", "logit_bias");
        }
        if (!v.is_number())
          throw ApiError(400, "logit_bias values must be numbers in [-100, 100]", "invalid_request_error", "logit_bias");
        const double bv = v.get<double>();
        if (!std::isfinite(bv) || bv < -100.0 || bv > 100.0)
          throw ApiError(400, "logit_bias values must be in [-100, 100]", "invalid_request_error", "logit_bias");
        const int32_t id32 = static_cast<int32_t>(tid);
        if (bv == 0.0) {
          bias_map.erase(id32);
        } else {
          bias_map[id32] = static_cast<float>(bv);
        }
      }
      sc.logit_bias.reserve(bias_map.size());
      for (const auto& kv : bias_map) sc.logit_bias.emplace_back(kv.first, kv.second);
      std::sort(sc.logit_bias.begin(), sc.logit_bias.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
    }
    if (sc.min_p < 0.f || sc.min_p > 1.f)
      throw ApiError(400, "min_p must be in [0, 1]", "invalid_request_error", "min_p");
    if (sc.top_k < -1)
      throw ApiError(400, "top_k must be >= -1", "invalid_request_error", "top_k");
    if (sc.top_k < 0) sc.top_k = 0;
    if (sc.repeat_penalty <= 0.f)
      throw ApiError(400, "repetition_penalty must be > 0", "invalid_request_error", "repetition_penalty");
    if (sc.penalty_last_n < -1)
      throw ApiError(400, "penalty_last_n must be >= -1", "invalid_request_error", "penalty_last_n");
    if (sc.presence_penalty < -2.f || sc.presence_penalty > 2.f)
      throw ApiError(400, "presence_penalty must be in [-2, 2]", "invalid_request_error", "presence_penalty");
    if (sc.frequency_penalty < -2.f || sc.frequency_penalty > 2.f)
      throw ApiError(400, "frequency_penalty must be in [-2, 2]", "invalid_request_error", "frequency_penalty");
    if (sc.dry_multiplier < 0.f)
      throw ApiError(400, "dry_multiplier must be >= 0", "invalid_request_error", "dry_multiplier");
    if (sc.dry_base <= 0.f || ((sc.dry_multiplier > 0.f || (j.contains("dry_base") && !j["dry_base"].is_null())) && sc.dry_base < 1.f))
      throw ApiError(400, "dry_base must be >= 1", "invalid_request_error", "dry_base");
    if (sc.dry_allowed_length < 0)
      throw ApiError(400, "dry_allowed_length must be >= 0", "invalid_request_error", "dry_allowed_length");
    if (sc.dry_last_n < -1)
      throw ApiError(400, "dry_penalty_last_n must be >= -1", "invalid_request_error", "dry_penalty_last_n");

    if (!j.contains("seed") || j["seed"].is_null()) {
      g.seed = random_seed();
    } else if (j["seed"].is_number_unsigned()) {
      g.seed = j["seed"].get<uint64_t>();
    } else if (j["seed"].is_number_integer()) {
      const int64_t sv = j["seed"].get<int64_t>();
      if (sv == -1) g.seed = random_seed();
      else if (sv < -1) throw ApiError(400, "seed must be >= 0 or -1", "invalid_request_error", "seed");
      else g.seed = static_cast<uint64_t>(sv);
    } else {
      throw ApiError(400, "seed must be an integer", "invalid_request_error", "seed");
    }
    sc.seed = g.seed;
    g.priority = num_int(j, "priority", 0);
    int vd = num_int(j, "vx_draft", -1);
    if (vd < -1) throw ApiError(400, "vx_draft must be >= -1", "invalid_request_error", "vx_draft");
    if (vd >= 0) vd = std::min(vd, std::max(0, s.backend().info().max_rows - 1));
    g.draft_nodes = vd;
    const bool has_vx_relax = j.contains("vx_relax") && !j["vx_relax"].is_null();
    const bool has_relax_r_alias = !has_vx_relax && j.contains("relax_r") && !j["relax_r"].is_null();
    const bool has_req_relax = has_vx_relax || has_relax_r_alias;
    const char* relax_key = has_vx_relax ? "vx_relax" : (has_relax_r_alias ? "relax_r" : "vx_relax");
    const bool has_vx_relax_prose = j.contains("vx_relax_prose") && !j["vx_relax_prose"].is_null();
    const bool has_relax_prose_alias = !has_vx_relax_prose && j.contains("relax_r_prose") && !j["relax_r_prose"].is_null();
    const bool has_req_relax_prose = has_vx_relax_prose || has_relax_prose_alias;
    const char* relax_prose_key = has_vx_relax_prose ? "vx_relax_prose" : (has_relax_prose_alias ? "relax_r_prose" : "vx_relax_prose");
    const bool req_relax_auto = has_req_relax && j[relax_key].is_string() && j[relax_key].get<std::string>() == "auto";
    const float req_relax = req_relax_auto ? 0.30f : (has_req_relax ? num_float(j, relax_key, c.relax_r) : c.relax_r);
    const float req_relax_prose = has_req_relax_prose
                                      ? num_float(j, relax_prose_key, c.relax_r_prose)
                                      : (req_relax_auto ? 0.10f : ((has_req_relax && req_relax == 0.f) ? 0.f : c.relax_r_prose));
    if (req_relax < 0.f || req_relax > 1.f)
      throw ApiError(400, "vx_relax must be in [0, 1]", "invalid_request_error", "vx_relax");
    if (has_req_relax_prose && (req_relax_prose < -1.f || req_relax_prose > 1.f))
      throw ApiError(400, "vx_relax_prose must be in [-1, 1]", "invalid_request_error", "vx_relax_prose");
    const bool explicit_pos_relax = (has_req_relax && req_relax > 0.f) || (has_req_relax_prose && req_relax_prose > 0.f);
    if (out_explicit_pos_relax) *out_explicit_pos_relax = explicit_pos_relax;
    const std::string& bmode = s.backend().info().mode;
    const bool exact_or_repro = s.reproducible() || (!bmode.empty() && bmode != "default" && bmode != "fast" && bmode != "mock");
    if (explicit_pos_relax) {
      if (c.relax_disabled)
        throw ApiError(400, "relaxed acceptance is disabled on this server (--no-relax / --disable relax / --relax 0)",
                       "invalid_request_error", "vx_relax");
      if (exact_or_repro)
        throw ApiError(400, "vx_relax is lossy and cannot be used in exact or reproducible mode", "invalid_request_error", "vx_relax");
      if (has_req_relax && req_relax > 0.f && req_relax < c.relax_min_r)
        throw ApiError(400, "vx_relax below 0.30 requires server --opt-in relax", "invalid_request_error", "vx_relax");
      const float min_prose = c.relax_min_r > 0.f ? 0.10f : 0.f;
      if (has_req_relax_prose && req_relax_prose > 0.f && req_relax_prose < min_prose)
        throw ApiError(400, "vx_relax_prose below 0.10 requires server --opt-in relax", "invalid_request_error", "vx_relax_prose");
      if (!sc.greedy() || sc.grammar || sc.repeat_penalty != 1.f || sc.presence_penalty != 0.f ||
          sc.frequency_penalty != 0.f || sc.dry_multiplier > 0.f || !sc.logit_bias.empty()) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)", "invalid_request_error", "vx_relax");
      }
    }
    if (!c.relax_disabled && !exact_or_repro && sc.greedy() && !sc.grammar && sc.repeat_penalty == 1.f &&
        sc.presence_penalty == 0.f && sc.frequency_penalty == 0.f && sc.dry_multiplier <= 0.f && sc.logit_bias.empty() &&
        (req_relax > 0.f || req_relax_prose > 0.f)) {
      sc.relax_r = req_relax;
      sc.relax_r_prose = (req_relax_prose >= 0.f) ? req_relax_prose : req_relax;
      sc.relax_domain = req_relax_auto || (!has_req_relax && c.relax_domain);
    }
    g.reuse = bool_field(j, "vx_reuse", c.reuse);
    if (j.contains("vx_ko_en_penalty") && !j["vx_ko_en_penalty"].is_null()) {
      const json& kp = j["vx_ko_en_penalty"];
      if (kp.is_boolean()) {
        g.ko_en_penalty_override = kp.get<bool>() ? spec::kDefaultKoEnPenalty : 0.f;
        g.ko_en_penalty_force = false;
      } else if (kp.is_number()) {
        const double v = kp.get<double>();
        if (!std::isfinite(v) || v < 0.0 || v > 10.0)
          throw ApiError(400, "vx_ko_en_penalty must be in [0, 10]", "invalid_request_error", "vx_ko_en_penalty");
        g.ko_en_penalty_override = static_cast<float>(v);
        g.ko_en_penalty_force = false;
      } else if (kp.is_string()) {
        const std::string raw_s = kp.get<std::string>();
        if (raw_s.empty())
          throw ApiError(400, "vx_ko_en_penalty string must not be empty", "invalid_request_error", "vx_ko_en_penalty");
        spec::KoEnPenaltyConfig parsed;
        try {
          parsed = spec::parse_ko_en_penalty_opt(raw_s, /*auto_default_on=*/false);
        } catch (const std::exception& e) {
          throw ApiError(400, e.what(), "invalid_request_error", "vx_ko_en_penalty");
        }
        g.ko_en_penalty_override = parsed.enabled ? parsed.penalty : 0.f;
        g.ko_en_penalty_force = parsed.force;
      } else {
        throw ApiError(400, "vx_ko_en_penalty must be a boolean, number in [0, 10], or string (off|auto|force|force:<val>)",
                       "invalid_request_error", "vx_ko_en_penalty");
      }
    }
    if (j.contains("vx_ko_en_penalty_force") && !j["vx_ko_en_penalty_force"].is_null()) {
      if (!j["vx_ko_en_penalty_force"].is_boolean())
        throw ApiError(400, "vx_ko_en_penalty_force must be a boolean", "invalid_request_error", "vx_ko_en_penalty_force");
      const bool f = j["vx_ko_en_penalty_force"].get<bool>();
      if (f && g.ko_en_penalty_override < 0.f) {
        g.ko_en_penalty_override = spec::kDefaultKoEnPenalty;
      }
      g.ko_en_penalty_force = f && (g.ko_en_penalty_override > 0.f);
    }
    if ((g.ko_en_penalty_override > 0.f || g.ko_en_penalty_force) && !s.backend().info().supports_ko_en_penalty) {
      throw ApiError(400, "vx_ko_en_penalty is not supported by the active backend architecture",
                     "invalid_request_error", "vx_ko_en_penalty");
    }
    g.repeat_stop = num_int(j, "repeat_stop", -1);
    if (g.repeat_stop < -1) throw ApiError(400, "repeat_stop must be >= -1", "invalid_request_error", "repeat_stop");
    int think_budget = num_int(j, "reasoning_budget_tokens", num_int(j, "max_thinking_tokens", c.max_think_tokens));
    if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null()) {
      if (!j["chat_template_kwargs"].is_object())
        throw ApiError(400, "chat_template_kwargs must be an object", "invalid_request_error", "chat_template_kwargs");
      const json& kw = j["chat_template_kwargs"];
      think_budget = num_int(kw, "reasoning_budget_tokens", num_int(kw, "thinking_budget", think_budget));
    }
    if (think_budget < -1)
      throw ApiError(400, "reasoning_budget_tokens must be >= -1", "invalid_request_error", "reasoning_budget_tokens");
    g.max_think_tokens = think_budget;
  }

  std::shared_ptr<const spec::Grammar> grammar(const std::string& gbnf, const std::string& root, bool lazy,
                                               bool allow_leading_ws = true,
                                               const char* param = "response_format",
                                               int32_t trigger_override = -2) const {
    GrammarSpec gs;
    if (allow_leading_ws) {
      gs.gbnf = gbnf + "\nvxroot ::= ([ \\t\\n] ([ \\t\\n] ([ \\t\\n])?)?)? " + root + "\n";
      gs.root = "vxroot";
    } else {
      gs.gbnf = gbnf;
      gs.root = root;
    }
    gs.trigger = (trigger_override != -2) ? trigger_override : (lazy ? think_end : -1);
    gs.end_tokens = s.backend().info().eos;
    try {
      return make_grammar(gs, trie);
    } catch (const RequestError&) {
      throw;
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("grammar: ") + e.what(), "invalid_request_error", param);
    }
  }

  static bool has_strict_tool(const json& tools, const std::string& only = {}) {
    if (!tools.is_array()) return false;
    for (const auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      if (!fn.is_object()) continue;
      if (!only.empty() && fn.value("name", std::string()) != only) continue;
      if (fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>()) {
        return true;
      }
    }
    return false;
  }

  // The Qwen3.8/Qwen4 template's call form as a grammar: per declared function its own parameter names (required
  // parameters enforced in schema order, optional parameters freely allowed) and values typed by its JSON schema
  // (integer / number / boolean / string enum exact; other strings and objects as multi-line free text allowing
  // HTML/JSX/XML/C++ '<' lines and excluding only the exact '</parameter>' closing tag line).
  std::string tool_gbnf(const json& tools, const std::string& only, bool parallel, bool after_trigger = false) const {
    if (mistral_dialect) {
      std::string g, alts, schema_rules;
      bool need_generic_obj = false;
      int n_fn = 0;
      for (const auto& t : tools) {
        const json& fn = t.contains("function") ? t["function"] : t;
        const std::string name = fn.value("name", std::string());
        if (name.empty() || (!only.empty() && name != only)) continue;
        const bool strict = fn.contains("strict") && fn["strict"].is_boolean() && fn["strict"].get<bool>();
        std::string args_rule = "vxjobj";
        if (fn.contains("parameters") && !fn["parameters"].is_null()) {
          const json& params = fn["parameters"];
          if (params.is_boolean()) {
            if (!params.get<bool>()) {
              throw ApiError(400, std::format("tool '{}' parameters schema is false (unsatisfiable)", name),
                             "invalid_request_error", "tools");
            }
          } else if (params.is_object() && !params.empty()) {
            const std::string pfx = std::format("vxtool-args-{}", n_fn);
            try {
              const std::string sub = json_schema_to_gbnf(normalize_tool_param_schema(params).dump());
              schema_rules += prefix_gbnf_rules(sub, pfx);
              args_rule = pfx;
            } catch (const std::exception& e) {
              if (strict) {
                throw ApiError(400, std::format("tool '{}' strict parameters schema: {}", name, e.what()),
                               "invalid_request_error", "tools");
              }
            }
          }
        }
        if (args_rule == "vxjobj") need_generic_obj = true;
        const std::string rf = std::format("vxf{}", n_fn);
        g += rf + " ::= " + gbnf_literal(name) + " (\"[CALL_ID]\" vxcallid)? \"[ARGS]\" " + args_rule + "\n";
        alts += (alts.empty() ? "" : " | ") + rf;
        ++n_fn;
      }
      if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
      if (after_trigger) {
        g += parallel ? ("root ::= (" + alts + ") (vxws vxcall)*\n") : ("root ::= (" + alts + ")\n");
      } else {
        g += parallel ? "root ::= vxcall (vxws vxcall)*\n" : "root ::= vxcall\n";
      }
      g += "vxcall ::= \"[TOOL_CALLS]\" (" + alts + ")\n";
      g += "vxcallid ::= [A-Za-z0-9_-]{1,64}\n";
      g += "vxws ::= [ \\t\\n]{0,4}\n";
      if (!schema_rules.empty()) g += schema_rules;
      if (need_generic_obj) {
        g += R"(vxjobj ::= "{" vxws (vxjpair (vxws "," vxws vxjpair)*)? vxws "}"
vxjpair ::= vxjstr vxws ":" vxws vxjval
vxjarr ::= "[" vxws (vxjval (vxws "," vxws vxjval)*)? vxws "]"
vxjval ::= vxjobj | vxjarr | vxjstr | vxjnum | "true" | "false" | "null"
vxjstr ::= "\"" ([^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
vxjnum ::= "-"? ("0" | [1-9] [0-9]{0,15}) ("." [0-9]{1,16})? ([eE] [+-]? [0-9]{1,4})?
)";
      }
      return g;
    }
    std::string g, alts;
    int n_fn = 0;
    for (const auto& t : tools) {
      const json& fn = t.contains("function") ? t["function"] : t;
      const std::string name = fn.value("name", std::string());
      if (name.empty() || (!only.empty() && name != only)) continue;
      const std::string rf = std::format("vxf{}", n_fn), ropt = std::format("vxo{}", n_fn);
      std::unordered_map<std::string, bool> required_set;
      std::vector<std::string> required_order;
      if (fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("required") && fn["parameters"]["required"].is_array()) {
        for (const auto& rq : fn["parameters"]["required"]) {
          if (rq.is_string()) {
            const std::string rname = rq.get<std::string>();
            if (!rname.empty() && !required_set.count(rname)) {
              required_set[rname] = true;
              required_order.push_back(rname);
            }
          }
        }
      }
      auto param_expr = [](const std::string& pname, const json* ps) -> std::string {
        std::string val = "vxtext";
        if (ps && ps->is_object()) {
          const std::string type = ps->contains("type") && (*ps)["type"].is_string() ? (*ps)["type"].get<std::string>() : "";
          if (ps->contains("enum") && (*ps)["enum"].is_array() && !(*ps)["enum"].empty()) {
            val.clear();
            for (const auto& e : (*ps)["enum"])
              val += (val.empty() ? "(" : " | ") + gbnf_literal(e.is_string() ? e.get<std::string>() : e.dump());
            val += ")";
          } else if (type == "integer") {
            val = "vxint";
          } else if (type == "number") {
            val = "vxnum";
          } else if (type == "boolean") {
            val = "(\"true\" | \"false\")";
          }
        }
        return std::string("\"<parameter=\" ") + gbnf_literal(pname) + " \">\\n\" " + val + " \"\\n</parameter>\\n\"";
      };
      std::vector<std::string> req_rules;
      std::string opt_alts;
      int n_opt = 0;
      std::unordered_map<std::string, bool> seen_props;
      if (fn.contains("parameters") && fn["parameters"].is_object() &&
          fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
        for (const auto& [pname, ps] : fn["parameters"]["properties"].items()) {
          seen_props[pname] = true;
          const std::string expr = param_expr(pname, &ps);
          if (required_set.count(pname)) {
            const std::string rr = std::format("vxr{}-{}", n_fn, req_rules.size());
            g += rr + " ::= " + expr + "\n";
            req_rules.push_back(rr);
          } else {
            opt_alts += (opt_alts.empty() ? "" : " | ") + expr;
            ++n_opt;
          }
        }
      }
      for (const auto& rname : required_order) {
        if (!seen_props.count(rname)) {
          const std::string rr = std::format("vxr{}-{}", n_fn, req_rules.size());
          g += rr + " ::= " + param_expr(rname, nullptr) + "\n";
          req_rules.push_back(rr);
        }
      }
      if (n_opt > 0) g += ropt + " ::= " + opt_alts + "\n";
      std::string body_expr;
      if (req_rules.empty()) {
        if (n_opt > 0) body_expr = std::format("{}{{0,{}}} ", ropt, n_opt);
      } else {
        const std::string opt_slot =
            n_opt > 0 ? (n_opt == 1 ? (ropt + "? ") : std::format("{}{{0,{}}} ", ropt, n_opt)) : std::string();
        if (n_opt > 0) body_expr += opt_slot;
        for (const auto& rr : req_rules) {
          body_expr += rr + " ";
          if (n_opt > 0) body_expr += opt_slot;
        }
      }
      g += rf + " ::= " + gbnf_literal(name) + " \">\\n\" " + body_expr + "\"</function>\\n</tool_call>\"\n";
      alts += (alts.empty() ? "" : " | ") + rf;
      ++n_fn;
    }
    if (n_fn == 0) throw ApiError(400, "tool_choice names no declared function", "invalid_request_error", "tool_choice");
    g += parallel ? "root ::= vxcall (\"\\n\" vxcall)*\n" : "root ::= vxcall\n";
    g += "vxcall ::= \"<tool_call>\\n<function=\" (" + alts + ")\n";
    g += "vxint ::= \"-\"? [0-9] [0-9]{0,15}\n";
    g += "vxnum ::= \"-\"? [0-9] [0-9]{0,15} (\".\" [0-9]{1,16})?\n";
    g += "vxtext ::= vxline (\"\\n\" vxline)*\n";
    g += "vxline ::= ([^<\\n] [^\\n]* | \"<\" vxlt?)?\n";
    g += "vxlt ::= [^/\\n] [^\\n]* | \"/\" ([^p\\n] [^\\n]* | \"p\" ([^a\\n] [^\\n]* | \"a\" ([^r\\n] [^\\n]* | \"r\" ([^a\\n] [^\\n]* | \"a\" ([^m\\n] [^\\n]* | \"m\" ([^e\\n] [^\\n]* | \"e\" ([^t\\n] [^\\n]* | \"t\" ([^e\\n] [^\\n]* | \"e\" ([^r\\n] [^\\n]* | \"r\" ([^>\\n] [^\\n]* | \">\" [^\\n]+)?)?)?)?)?)?)?)?)?)?\n";
    return g;
  }

  json chat_kwargs(const json& j) const {
    if (j.contains("chat_template_kwargs") && !j["chat_template_kwargs"].is_null() && !j["chat_template_kwargs"].is_object())
      throw ApiError(400, "chat_template_kwargs must be an object", "invalid_request_error", "chat_template_kwargs");
    json kw = j.contains("chat_template_kwargs") && j["chat_template_kwargs"].is_object() ? j["chat_template_kwargs"] : json::object();
    for (const char* reserved : {"messages", "tools", "add_generation_prompt", "bos_token", "eos_token", "strftime_now"}) {
      if (kw.contains(reserved)) {
        throw ApiError(400, std::format("chat_template_kwargs cannot override reserved variable '{}'", reserved),
                       "invalid_request_error", "chat_template_kwargs");
      }
    }
    if (j.contains("enable_thinking") && !j["enable_thinking"].is_null()) {
      const bool et = bool_field(j, "enable_thinking", true);
      if (!kw.contains("enable_thinking")) kw["enable_thinking"] = et;
    }
    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null() && !kw["enable_thinking"].is_boolean())
      throw ApiError(400, "enable_thinking must be a boolean", "invalid_request_error", "enable_thinking");
    if (j.contains("reasoning_effort") && !j["reasoning_effort"].is_null()) {
      if (!j["reasoning_effort"].is_string())
        throw ApiError(400, "reasoning_effort must be a string", "invalid_request_error", "reasoning_effort");
      if (!kw.contains("reasoning_effort")) {
        std::string e = j["reasoning_effort"].get<std::string>();
        if (e == "minimal") e = "low";
        kw["reasoning_effort"] = e;
      }
    }
    if (!kw.contains("enable_thinking") && !c.thinking_default) kw["enable_thinking"] = false;
    return kw;
  }

  std::string render(const json& j, bool& reasoning_start, int* shared_tokens, std::vector<int32_t>* tokens,
                     std::vector<vision::VisionSpan>* vision_spans = nullptr) const {
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    if (!tmpl) throw ApiError(500, "the model has no chat template", "server_error");
    if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty())
      throw ApiError(400, "messages must be a non-empty array", "invalid_request_error", "messages");
    const json tools = validate_tools(j);
    const json kw = chat_kwargs(j);
    json msgs = j["messages"];

    // Collect multimodal image parts and assign unique per-image sentinel markers guaranteed absent from inputs.
    std::vector<std::vector<uint8_t>> raw_images;
    std::string img_pfx;
    const std::string pre_dump = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
    do {
      img_pfx = "__VXIMG_" + random_hex(16) + "_";
    } while (pre_dump.find(img_pfx) != std::string::npos || tmpl->source().find(img_pfx) != std::string::npos);

    for (auto& m : msgs) {
      if (!m.is_object()) throw ApiError(400, "each message must be an object", "invalid_request_error", "messages");
      if (!m.contains("role") || !m["role"].is_string() || m["role"].get<std::string>().empty())
        throw ApiError(400, "each message must have a non-empty string role", "invalid_request_error", "messages");
      const std::string& role = m["role"].get_ref<const std::string&>();
      for (char ch : role) {
        if (static_cast<unsigned char>(ch) < 0x20 || ch == '<' || ch == '>' || ch == '[' || ch == ']')
          throw ApiError(400, "invalid message role", "invalid_request_error", "messages");
      }
      if (!m.contains("content") || m["content"].is_null()) {
        m["content"] = "";
      } else if (m["content"].is_string()) {
        // keep string content
      } else if (m["content"].is_array()) {
        std::string flat;
        for (const auto& part : m["content"]) {
          if (!part.is_object() || !part.contains("type") || !part["type"].is_string())
            throw ApiError(400, "message content part must be an object with a string type", "invalid_request_error", "messages");
          const std::string ptype = part["type"].get<std::string>();
          if (ptype == "text" || ptype == "input_text") {
            if (!part.contains("text") || !part["text"].is_string())
              throw ApiError(400, "text content part must have a string text field", "invalid_request_error", "messages");
            flat += part["text"].get<std::string>();
          } else if (ptype == "image_url" || ptype == "input_image") {
            std::string url;
            if (part.contains("image_url") && part["image_url"].is_object() &&
                part["image_url"].contains("url") && part["image_url"]["url"].is_string()) {
              url = part["image_url"]["url"].get<std::string>();
            } else if (part.contains("image_url") && part["image_url"].is_string()) {
              url = part["image_url"].get<std::string>();
            } else if (part.contains("url") && part["url"].is_string()) {
              url = part["url"].get<std::string>();
            } else {
              throw ApiError(400, "image_url content part must contain image_url.url string", "invalid_request_error", "messages");
            }
            if (!s.backend().vision_encoder()) {
              throw ApiError(400, "vision model (mmproj) is not loaded; start server with --mmproj <file.gguf>",
                             "invalid_request_error", "messages");
            }
            std::vector<uint8_t> raw_bytes;
            try {
              raw_bytes = vision::decode_data_uri_or_base64(url);
            } catch (const std::exception& e) {
              throw ApiError(400, e.what(), "invalid_request_error", "messages");
            }
            const size_t img_idx = raw_images.size();
            raw_images.push_back(std::move(raw_bytes));
            flat += img_pfx + std::to_string(img_idx) + "__";
          } else {
            throw ApiError(400, "unsupported content part type '" + ptype + "'", "invalid_request_error", "messages");
          }
        }
        m["content"] = std::move(flat);
      } else {
        throw ApiError(400, "message content must be a string, array of content parts, or null", "invalid_request_error", "messages");
      }
      if (m.contains("reasoning_content") && !m["reasoning_content"].is_null() && !m["reasoning_content"].is_string())
        throw ApiError(400, "message reasoning_content must be a string", "invalid_request_error", "messages");
      if (m.contains("name") && !m["name"].is_null() && !m["name"].is_string())
        throw ApiError(400, "message name must be a string", "invalid_request_error", "messages");
      if (m.contains("tool_call_id") && !m["tool_call_id"].is_null() && !m["tool_call_id"].is_string())
        throw ApiError(400, "message tool_call_id must be a string", "invalid_request_error", "messages");
      // OpenAI clients send tool-call arguments as JSON text; the template wants an object
      if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
        if (!m["tool_calls"].is_array())
          throw ApiError(400, "message tool_calls must be an array", "invalid_request_error", "messages");
        for (auto& tc : m["tool_calls"]) {
          if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object())
            throw ApiError(400, "each tool_call must contain a function object", "invalid_request_error", "messages");
          auto& fn = tc["function"];
          if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty())
            throw ApiError(400, "tool_call function.name must be a non-empty string", "invalid_request_error", "messages");
          if (fn.contains("arguments") && fn["arguments"].is_string()) {
            try {
              fn["arguments"] = parse_json_bounded(fn["arguments"].get<std::string>());
            } catch (const std::exception&) {
              throw ApiError(400, "tool call arguments are not valid JSON", "invalid_request_error", "messages");
            }
          }
          if (fn.contains("arguments") && !fn["arguments"].is_null() && !fn["arguments"].is_object())
            throw ApiError(400, "tool call arguments must decode to a JSON object", "invalid_request_error", "messages");
        }
      }
    }

    const std::string raw_dump = msgs.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string tools_dump = tools.is_null() ? std::string() : tools.dump(-1, ' ', false, json::error_handler_t::replace);
    const std::string kw_dump = kw.is_null() ? std::string() : kw.dump(-1, ' ', false, json::error_handler_t::replace);
    std::string pfx;
    do {
      pfx = "__VXS_" + random_hex(16) + "_";
    } while (raw_dump.find(pfx) != std::string::npos || tools_dump.find(pfx) != std::string::npos ||
             kw_dump.find(pfx) != std::string::npos || tmpl->source().find(pfx) != std::string::npos);

    EscapeState esc{tok, pfx, {}};
    for (auto& m : msgs) {
      for (auto it = m.begin(); it != m.end(); ++it) {
        if (it.key() == "role") continue;
        esc.escape_json(it.value());
      }
    }

    json tools_esc = tools;
    if (!tools_esc.is_null()) esc.escape_json(tools_esc);
    json kw_esc = kw;
    if (!kw_esc.is_null()) esc.escape_json(kw_esc);
    std::string rendered_raw;
    try {
      rendered_raw = tmpl->render(msgs, tools_esc, true, kw_esc);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("chat template: ") + e.what(), "invalid_request_error", "messages");
    }
    // Inspect only the final assistant generation prompt suffix for an unclosed template-prefilled <think>/[THINK],
    // so earlier turns never cause a false positive.
    size_t tail_pos = std::string::npos;
    for (const std::string_view marker : {"<|im_start|>", "<|start_header_id|>", "[/INST]", "[/TOOL_RESULTS]"}) {
      const size_t p = rendered_raw.rfind(marker);
      if (p != std::string::npos && (tail_pos == std::string::npos || p > tail_pos)) tail_pos = p;
    }
    const std::string_view tail = (tail_pos != std::string::npos)
        ? std::string_view(rendered_raw).substr(tail_pos)
        : std::string_view(rendered_raw);
    const std::string_view open_tag = mistral_dialect ? "[THINK]" : "<think>";
    const std::string_view close_tag = mistral_dialect ? "[/THINK]" : "</think>";
    const size_t o = tail.rfind(open_tag), cl = tail.rfind(close_tag);
    reasoning_start = o != std::string_view::npos && (cl == std::string_view::npos || cl < o);
    std::vector<std::pair<size_t, size_t>> literal_spans;
    std::string text = esc.unescape(rendered_raw, literal_spans);
    if (tokens) {
      if (raw_images.empty()) {
        *tokens = tok.encode_with_literal_spans(text, true, literal_spans);
        maybe_prepend_bos(*tokens);
      } else {
        const auto enc = s.backend().vision_encoder();
        if (!enc) {
          throw ApiError(400, "vision model (mmproj) is not loaded; start server with --mmproj <file.gguf>",
                         "invalid_request_error", "messages");
        }
        const int32_t max_v = active_vocab();
        int32_t vis_start = tok.find("<|vision_start|>");
        int32_t vis_end = tok.find("<|vision_end|>");
        int32_t img_pad = tok.find("<|image_pad|>");
        if (vis_start < 0 && max_v > 248053) vis_start = 248053;
        if (vis_end < 0 && max_v > 248054) vis_end = 248054;
        if (img_pad < 0 && max_v > 248056) img_pad = 248056;
        if (vis_start < 0 || vis_end < 0 || img_pad < 0 ||
            vis_start >= max_v || vis_end >= max_v || img_pad >= max_v) {
          throw ApiError(400, "model tokenizer does not define Qwen4 vision special tokens (<|vision_start|>/<|image_pad|>/<|vision_end|>)",
                         "invalid_request_error", "messages");
        }

        // Encode all images first so bad images fail before touching scheduler slots.
        std::vector<vision::VisionSpan> enc_spans;
        enc_spans.reserve(raw_images.size());
        const int vis_dev = s.backend().info().vision_device;
        for (const auto& bytes : raw_images) {
          try {
            enc_spans.push_back(enc->encode_bytes(bytes.data(), bytes.size(), -1, vis_dev));
          } catch (const std::exception& e) {
            throw ApiError(400, e.what(), "invalid_request_error", "messages");
          }
        }

        tokens->clear();
        if (vision_spans) vision_spans->clear();

        auto encode_slice = [&](size_t seg_beg, size_t seg_end) {
          if (seg_beg >= seg_end) return;
          std::vector<std::pair<size_t, size_t>> sub_lit;
          for (const auto& [lb, le] : literal_spans) {
            if (le <= seg_beg || lb >= seg_end) continue;
            sub_lit.emplace_back(std::max(lb, seg_beg) - seg_beg, std::min(le, seg_end) - seg_beg);
          }
          const auto part_toks = tok.encode_with_literal_spans(text.substr(seg_beg, seg_end - seg_beg), true, sub_lit);
          tokens->insert(tokens->end(), part_toks.begin(), part_toks.end());
        };

        size_t pos = 0;
        while (pos < text.size()) {
          const size_t hit = text.find(img_pfx, pos);
          if (hit == std::string::npos) {
            encode_slice(pos, text.size());
            break;
          }
          encode_slice(pos, hit);
          const size_t idx_beg = hit + img_pfx.size();
          const size_t idx_end = text.find("__", idx_beg);
          if (idx_end == std::string::npos) {
            encode_slice(hit, text.size());
            break;
          }
          const size_t img_idx = static_cast<size_t>(std::stoull(text.substr(idx_beg, idx_end - idx_beg)));
          if (img_idx >= enc_spans.size()) {
            throw ApiError(500, "internal vision placeholder index error", "server_error");
          }
          tokens->push_back(vis_start);
          vision::VisionSpan sp = enc_spans[img_idx];
          sp.token_offset = static_cast<int32_t>(tokens->size());
          tokens->insert(tokens->end(), static_cast<size_t>(sp.n_tokens), img_pad);
          tokens->push_back(vis_end);
          if (vision_spans) vision_spans->push_back(std::move(sp));
          pos = idx_end + 2;
        }
        const size_t before_bos = tokens->size();
        maybe_prepend_bos(*tokens);
        if (vision_spans && tokens->size() > before_bos) {
          const int32_t shift = static_cast<int32_t>(tokens->size() - before_bos);
          for (auto& sp : *vision_spans) sp.token_offset += shift;
        }
      }
    }
    if (shared_tokens && tokens) {
      *shared_tokens = 0;
      if (c.share_system_prompt) {
        json sys = json::array();
        for (const auto& m : msgs) {
          const std::string role = m["role"].get<std::string>();
          if (role != "system" && role != "developer") break;
          sys.push_back(m);
        }
        if (sys.empty()) sys.push_back(json{{"role", "system"}, {"content", ""}});
        try {
          const std::string pre_raw = tmpl->render(sys, tools_esc, false, kw_esc);
          std::vector<std::pair<size_t, size_t>> pre_spans;
          const std::string pre = esc.unescape(pre_raw, pre_spans);
          if (!pre.empty() && pre.size() < text.size() && text.compare(0, pre.size(), pre) == 0 &&
              pre.find(img_pfx) == std::string::npos) {
            auto pt = tok.encode_with_literal_spans(pre, true, pre_spans);
            maybe_prepend_bos(pt);
            size_t cap_vis = tokens->size();
            if (vision_spans) {
              for (const auto& sp : *vision_spans)
                if (sp.token_offset >= 0) cap_vis = std::min(cap_vis, static_cast<size_t>(sp.token_offset));
            }
            if (pt.size() < cap_vis && std::equal(pt.begin(), pt.end(), tokens->begin()))
              *shared_tokens = static_cast<int>(pt.size());
          }
        } catch (const std::exception&) {
        }
      }
    }
    return text;
  }

  Result submit(GenRequest g, std::shared_ptr<ApiSink> sink, bool stream, const std::function<bool()>& is_closed) {
    const int64_t prompt_toks = static_cast<int64_t>(g.prompt.size());
    g.sink = sink;
    Result r;
    r.prompt_tokens = prompt_toks;
    r.reused_tokens = sink->reused_tokens_shared;
    r.request = s.submit(std::move(g));
    sink->req_id.store(r.request, std::memory_order_relaxed);
    if (stream && r.request == 0 && sink->done && (sink->fin == Finish::Error || sink->fin == Finish::Cancel)) {
      r.reply = sink->wait_reply(s, {});
      return r;
    }
    if (stream) r.stream = sink->q;
    else r.reply = sink->wait_reply(s, is_closed);
    return r;
  }

  Result chat(const std::string& body, const std::function<bool()>& is_closed) {
    json j;
    try {
      j = parse_json_bounded(body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    const bool stream = bool_field(j, "stream", false);
    bool usage_chunk = false;
    if (j.contains("stream_options") && !j["stream_options"].is_null()) {
      if (!j["stream_options"].is_object())
        throw ApiError(400, "stream_options must be an object", "invalid_request_error", "stream_options");
      usage_chunk = stream && bool_field(j["stream_options"], "include_usage", false);
    }
    GenRequest g;
    bool explicit_pos_relax = false;
    common(j, g, c.default_max_tokens, &explicit_pos_relax, true);
    bool reasoning = false;
    int shared = 0;
    render(j, reasoning, &shared, &g.prompt, &g.vision_spans);
    const int32_t max_v = active_vocab();
    for (int32_t tid : g.prompt) {
      if (tid < 0 || tid >= max_v)
        throw ApiError(400, std::format("prompt token id {} is outside active vocabulary ({})", tid, max_v),
                       "invalid_request_error", "messages");
    }
    const json kw = chat_kwargs(j);
    const bool thinking_enabled =
        (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) ? kw["enable_thinking"].get<bool>() : c.thinking_default;
    g.shared_prefix = g.reuse ? shared : 0;
    g.start_in_think = reasoning;
    g.think_start_id = think_start;
    g.think_end_id = think_end;
    g.ws_tokens = ws_tokens;
    const json tools = validate_tools(j);
    std::string choice = "auto", only;
    if (j.contains("tool_choice") && !j["tool_choice"].is_null()) {
      const json& tc = j["tool_choice"];
      if (tc.is_string()) {
        choice = tc.get<std::string>();
      } else if (tc.is_object() && tc.contains("function")) {
        if (!tc["function"].is_object() || !tc["function"].contains("name") || !tc["function"]["name"].is_string() ||
            tc["function"]["name"].get<std::string>().empty())
          throw ApiError(400, "tool_choice.function.name must be a non-empty string", "invalid_request_error", "tool_choice");
        choice = "function";
        only = tc["function"]["name"].get<std::string>();
      } else {
        throw ApiError(400, "tool_choice must be auto, none, required or a function", "invalid_request_error", "tool_choice");
      }
      if (choice != "auto" && choice != "none" && choice != "required" && choice != "function")
        throw ApiError(400, "tool_choice must be auto, none, required or a function", "invalid_request_error", "tool_choice");
      if ((choice == "required" || choice == "function") && tools.is_null())
        throw ApiError(400, "tool_choice needs tools", "invalid_request_error", "tool_choice");
    }
    const bool parallel_tools = bool_field(j, "parallel_tool_calls", true);
    std::string gbnf;
    const char* gbnf_param = "response_format";
    int32_t gbnf_trigger = -2;  // -2 = default (reasoning ? think_end : -1)
    bool gbnf_allow_ws = true;
    if (choice == "required" || choice == "function") {
      gbnf = tool_gbnf(tools, only, parallel_tools);
      gbnf_param = "tools";
    } else if (choice == "auto" && !tools.is_null() && has_strict_tool(tools)) {
      if (!mistral_dialect) {
        throw ApiError(400,
                       "strict:true tool schema enforcement under tool_choice=auto is only supported for Mistral [TOOL_CALLS] dialect; use tool_choice=required or omit strict:true",
                       "invalid_request_error", "tools");
      }
      const int32_t tc_trig = tok.find("[TOOL_CALLS]");
      if (tc_trig < 0) {
        throw ApiError(400,
                       "strict:true tool schema enforcement under tool_choice=auto requires a single [TOOL_CALLS] control token",
                       "invalid_request_error", "tools");
      }
      gbnf = tool_gbnf(tools, "", parallel_tools, /*after_trigger=*/true);
      gbnf_param = "tools";
      gbnf_trigger = tc_trig;
      gbnf_allow_ws = false;
    }
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_object())
        throw ApiError(400, "response_format must be an object", "invalid_request_error", "response_format");
      const json& rf = j["response_format"];
      if (rf.contains("type") && !rf["type"].is_null() && !rf["type"].is_string())
        throw ApiError(400, "response_format.type must be a string", "invalid_request_error", "response_format");
      const std::string type = rf.contains("type") && rf["type"].is_string() ? rf["type"].get<std::string>() : std::string("text");
      std::string g2;
      if (type == "json_object") {
        g2 = json_object_gbnf();
      } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema"))
          throw ApiError(400, "response_format json_schema needs json_schema.schema", "invalid_request_error", "response_format");
        try {
          g2 = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::string("json_schema: ") + e.what(), "invalid_request_error", "response_format");
        }
      } else if (type != "text") {
        throw ApiError(400, "response_format.type must be text, json_object or json_schema", "invalid_request_error", "response_format");
      }
      if (!g2.empty() && !gbnf.empty())
        throw ApiError(400, "response_format and a forced or strict tool schema cannot be combined", "invalid_request_error", "response_format");
      if (!g2.empty()) {
        gbnf = g2;
        gbnf_param = "response_format";
      }
    }
    if (!gbnf.empty()) g.sampler.grammar = grammar(gbnf, "root", reasoning, gbnf_allow_ws, gbnf_param, gbnf_trigger);
    if (g.sampler.grammar != nullptr) {
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
      g.sampler.relax_domain = false;
    }
    // Only probe for model-emitted leading <think> when thinking is enabled and no non-lazy grammar constrains token 0.
    const bool gbnf_is_lazy = (gbnf_trigger >= 0) || (reasoning && think_end >= 0);
    const bool allow_think_open = !reasoning && thinking_enabled && (gbnf.empty() || gbnf_is_lazy);
    g.detect_think_start = allow_think_open;
    const bool tools_active = !tools.is_null() && choice != "none";
    const bool strict_tools_active =
        tools_active && has_strict_tool(tools, choice == "function" ? only : std::string());
    std::vector<std::string> stops = parse_stops(j);
    if (strict_tools_active && !stops.empty()) {
      throw ApiError(400, "stop sequences cannot be combined with strict:true tool schemas",
                     "invalid_request_error", "stop");
    }
    const int32_t require_tool_tok = (choice == "auto" && strict_tools_active && gbnf_trigger >= 0) ? gbnf_trigger : -1;
    const int32_t require_think_end_tok =
        ((choice == "required" || choice == "function") && strict_tools_active && reasoning && think_end >= 0)
            ? think_end
            : -1;
    g.has_tools = tools_active;
    Router router(reasoning, allow_think_open, tools_active, std::move(stops), tools, mistral_dialect,
                  strict_tools_active, require_tool_tok, require_think_end_tok);
    const bool want_lp = g.want_top_logprobs >= 0;
    auto sink = std::make_shared<ApiSink>(tok, std::move(router), true, stream, usage_chunk,
                                          "chatcmpl-" + random_hex(8), c.model_id, want_lp, std::max(0, g.want_top_logprobs));
    return submit(std::move(g), sink, stream, is_closed);
  }

  Result completions(const std::string& body, const std::function<bool()>& is_closed) {
    json j;
    try {
      j = parse_json_bounded(body);
    } catch (const std::exception& e) {
      throw ApiError(400, std::string("invalid JSON body: ") + e.what());
    }
    if (!j.is_object()) throw ApiError(400, "request body must be a JSON object");
    const bool stream = bool_field(j, "stream", false);
    bool usage_chunk = false;
    if (j.contains("stream_options") && !j["stream_options"].is_null()) {
      if (!j["stream_options"].is_object())
        throw ApiError(400, "stream_options must be an object", "invalid_request_error", "stream_options");
      usage_chunk = stream && bool_field(j["stream_options"], "include_usage", false);
    }
    GenRequest g;
    bool explicit_pos_relax = false;
    common(j, g, 16, &explicit_pos_relax, false);  // OpenAI's completions default
    if (!j.contains("prompt")) throw ApiError(400, "prompt is required", "invalid_request_error", "prompt");
    json p = j["prompt"];
    if (p.is_array() && p.size() == 1 && (p[0].is_string() || p[0].is_array())) p = p[0];
    const int32_t max_v = active_vocab();
    std::string prompt_text_for_echo;
    if (p.is_string()) {
      prompt_text_for_echo = p.get<std::string>();
      g.prompt = tok.encode(prompt_text_for_echo, true);
      if (!g.prompt.empty()) maybe_prepend_bos(g.prompt);
      for (int32_t tid : g.prompt) {
        if (tid < 0 || tid >= max_v)
          throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", tid, max_v),
                         "invalid_request_error", "prompt");
      }
    } else if (p.is_array()) {
      for (const auto& x : p) {
        if (!x.is_number_integer()) throw ApiError(400, "prompt must be a string, token ids, or one of them in an array", "invalid_request_error", "prompt");
        if (x.is_number_unsigned()) {
          const uint64_t u = x.get<uint64_t>();
          if (u >= static_cast<uint64_t>(max_v))
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", u, max_v), "invalid_request_error", "prompt");
          g.prompt.push_back(static_cast<int32_t>(u));
        } else {
          const int64_t v = x.get<int64_t>();
          if (v < 0 || v >= max_v)
            throw ApiError(400, std::format("token id {} is outside active vocabulary ({})", v, max_v), "invalid_request_error", "prompt");
          g.prompt.push_back(static_cast<int32_t>(v));
        }
      }
      prompt_text_for_echo = tok.decode(g.prompt);
    } else {
      throw ApiError(400, "prompt must be a string, token ids, or one of them in an array", "invalid_request_error", "prompt");
    }
    if (g.prompt.empty()) throw ApiError(400, "empty prompt", "invalid_request_error", "prompt");
    const bool echo_on = bool_field(j, "echo", false);
    if (j.contains("response_format") && !j["response_format"].is_null()) {
      if (!j["response_format"].is_object())
        throw ApiError(400, "response_format must be an object", "invalid_request_error", "response_format");
      const json& rf = j["response_format"];
      if (rf.contains("type") && !rf["type"].is_null() && !rf["type"].is_string())
        throw ApiError(400, "response_format.type must be a string", "invalid_request_error", "response_format");
      const std::string type = rf.contains("type") && rf["type"].is_string() ? rf["type"].get<std::string>() : std::string("text");
      if (type == "json_object") {
        g.sampler.grammar = grammar(json_object_gbnf(), "root", false);
      } else if (type == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object() || !rf["json_schema"].contains("schema"))
          throw ApiError(400, "response_format json_schema needs json_schema.schema", "invalid_request_error", "response_format");
        std::string g2;
        try {
          g2 = json_schema_to_gbnf(rf["json_schema"]["schema"].dump());
        } catch (const std::exception& e) {
          throw ApiError(400, std::string("json_schema: ") + e.what(), "invalid_request_error", "response_format");
        }
        g.sampler.grammar = grammar(g2, "root", false);
      } else if (type != "text") {
        throw ApiError(400, "response_format.type must be text, json_object or json_schema", "invalid_request_error", "response_format");
      }
    }
    if (j.contains("grammar") && !j["grammar"].is_null()) {
      if (!j["grammar"].is_string()) throw ApiError(400, "grammar must be a string", "invalid_request_error", "grammar");
      const std::string g_src = j["grammar"].get<std::string>();
      if (g_src.size() > 1024u * 1024u)
        throw ApiError(400, "grammar exceeds maximum size (1 MiB)", "invalid_request_error", "grammar");
      g.sampler.grammar = grammar(g_src, "root", false, false, "grammar");
    }
    if (g.sampler.grammar != nullptr) {
      if (explicit_pos_relax) {
        throw ApiError(400, "vx_relax requires unshaped greedy sampling (temperature 0, no grammar/penalties)",
                       "invalid_request_error", "vx_relax");
      }
      g.sampler.relax_r = 0.f;
      g.sampler.relax_r_prose = -1.f;
      g.sampler.relax_domain = false;
    }
    Router router(false, false, false, parse_stops(j), json(nullptr));
    const bool want_lp = g.want_top_logprobs >= 0;
    auto sink = std::make_shared<ApiSink>(tok, std::move(router), false, stream, usage_chunk,
                                          "cmpl-" + random_hex(8), c.model_id, want_lp, std::max(0, g.want_top_logprobs),
                                          echo_on ? std::move(prompt_text_for_echo) : std::string());
    return submit(std::move(g), sink, stream, is_closed);
  }
};

Api::Api(Scheduler& s, const Tokenizer& tok, const ChatTemplate* tmpl, std::shared_ptr<const VocabTrie> trie, const ApiConfig& c)
    : impl_(std::make_unique<Impl>(s, tok, tmpl, std::move(trie), c)) {}
Api::~Api() = default;

Api::Result Api::chat(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->chat(body, is_closed);
  } catch (const ApiError& e) {
    return Result{error_reply(e.status, e.what(), e.type, e.param), nullptr, 0, 0, nullptr};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: chat internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr};
  }
}

Api::Result Api::completions(const std::string& body, std::function<bool()> is_closed) {
  try {
    return impl_->completions(body, is_closed);
  } catch (const ApiError& e) {
    return Result{error_reply(e.status, e.what(), e.type, e.param), nullptr, 0, 0, nullptr};
  } catch (const json::exception& e) {
    return Result{error_reply(400, e.what(), "invalid_request_error"), nullptr, 0, 0, nullptr};
  } catch (const RequestError& e) {
    const char* etype = (e.http_status >= 400 && e.http_status < 500) ? "invalid_request_error" : "server_error";
    return Result{error_reply(e.http_status, e.what(), etype), nullptr, 0, 0, nullptr};
  } catch (const std::exception& e) {
    std::fprintf(stderr, "api: completions internal error: %s\n", e.what());
    return Result{error_reply(500, "internal server error", "server_error"), nullptr, 0, 0, nullptr};
  }
}

HttpReply Api::health() const {
  if (impl_->s.backend_faulted()) {
    return HttpReply{503, "application/json", R"({"status":"faulted"})"};
  }
  return HttpReply{200, "application/json", R"({"status":"ok"})"};
}

std::string Api::render_chat(const std::string& body) const {
  bool reasoning = false;
  return impl_->render(parse_json_bounded(body), reasoning, nullptr, nullptr);
}

int64_t Api::count_chat_tokens(const std::string& body) const {
  bool reasoning = false;
  std::vector<int32_t> toks;
  (void)impl_->render(parse_json_bounded(body), reasoning, nullptr, &toks, nullptr);
  return static_cast<int64_t>(toks.size());
}

std::string Api::render_tool_gbnf(const std::string& tools_json, const std::string& only, bool parallel) const {
  const json ts = parse_json_bounded(tools_json);
  return impl_->tool_gbnf(ts, only, parallel);
}

const std::string& Api::model_id() const { return impl_->c.model_id; }

ModelMeta Api::model_meta() const {
  ModelMeta m = impl_->c.model_meta;
  const BackendInfo& bi = impl_->s.backend().info();
  if (m.context_length <= 0) m.context_length = bi.max_context;
  if (m.n_vocab <= 0) m.n_vocab = impl_->active_vocab();
  return m;
}

bool Api::sleeping() const { return impl_->s.all_sleeping(); }

#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "cudaxceed"
#endif
HttpReply Api::models() const {
  json m = {{"object", "list"},
            {"data", json::array({json{{"id", impl_->c.model_id}, {"object", "model"}, {"created", unix_now()}, {"owned_by", CX_BRAND_SLUG}}})}};
  return HttpReply{200, "application/json", m.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::model_by_id(const std::string& id) const {
  if (id != impl_->c.model_id) {
    json e = {{"error",
               {{"message", std::format("The model '{}' does not exist", id)},
                {"type", "invalid_request_error"},
                {"param", "model"},
                {"code", "model_not_found"}}}};
    return HttpReply{404, "application/json", e.dump(-1, ' ', false, json::error_handler_t::replace)};
  }
  json m = {{"id", impl_->c.model_id}, {"object", "model"}, {"created", unix_now()}, {"owned_by", CX_BRAND_SLUG}};
  return HttpReply{200, "application/json", m.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::metrics() const {
  const SchedStats st = impl_->s.stats();
  const BackendStats bs = impl_->s.aggregate_backend_stats();
  const BackendInfo& bi = impl_->s.backend().info();
  const bool faulted = impl_->s.backend_faulted();
  const bool sleep = impl_->s.all_sleeping();
  std::string out;
  out.reserve(2048);
  auto fmt_float = [](double val) -> std::string {
    if (std::isnan(val)) return "NaN";
    if (std::isinf(val)) return val > 0 ? "+Inf" : "-Inf";
    return std::format("{:.6f}", val);
  };
  auto gauge_i = [&](const char* name, const char* help, int64_t val) {
    out += std::format("# HELP {} {}\n# TYPE {} gauge\n{} {}\n", name, help, name, name, val);
  };
  auto gauge_f = [&](const char* name, const char* help, double val) {
    out += std::format("# HELP {} {}\n# TYPE {} gauge\n{} {}\n", name, help, name, name, fmt_float(val));
  };
  auto counter_u = [&](const char* name, const char* help, uint64_t val) {
    out += std::format("# HELP {} {}\n# TYPE {} counter\n{} {}\n", name, help, name, name, val);
  };
  auto counter_f = [&](const char* name, const char* help, double val) {
    out += std::format("# HELP {} {}\n# TYPE {} counter\n{} {}\n", name, help, name, name, fmt_float(val));
  };
  gauge_i("vx_up", "1 if backend is healthy, 0 if faulted", faulted ? 0 : 1);
  gauge_i("vx_sleeping", "1 if backend is sleeping, 0 if awake", sleep ? 1 : 0);
  counter_u("vx_requests_submitted_total", "Total inference requests submitted", st.submitted);
  counter_u("vx_requests_finished_total", "Total inference requests finished", st.finished);
  counter_u("vx_requests_cancelled_total", "Total inference requests cancelled", st.cancelled);
  counter_u("vx_requests_errors_total", "Total inference requests failed with error", st.errors);
  gauge_i("vx_requests_active", "Currently active requests in scheduler", st.active);
  gauge_i("vx_requests_queued", "Currently queued requests waiting for a slot", st.queued);
  gauge_i("vx_slots_max", "Configured maximum concurrent request slots across all replicas",
          static_cast<int64_t>(bi.max_slots) * static_cast<int64_t>(impl_->s.n_replicas()));
  gauge_i("vx_slots_parked", "Finished conversation slots currently parked live", st.parked);
  gauge_i("vx_context_max_tokens", "Configured maximum context length per slot", bi.max_context);
  gauge_i("vx_snapshots_held", "Number of conversation/prefix snapshots held", st.snapshots_held);
  counter_u("vx_decode_windows_total", "Total decode windows executed", bs.windows);
  counter_u("vx_decode_rows_total", "Total decode rows executed across all windows", bs.decode_rows);
  counter_u("vx_prefill_tokens_total", "Total prompt tokens prefilled", bs.prefill_tokens);
  counter_u("vx_reused_tokens_total", "Total prompt tokens reused from prefix/parked cache", st.reused_tokens);
  counter_u("vx_reuse_hits_total", "Total prefix/parked cache hits", st.reuse_hits);
  counter_f("vx_decode_duration_seconds_total", "Cumulative decode execution time in seconds", bs.decode_ms / 1000.0);
  counter_f("vx_prefill_duration_seconds_total", "Cumulative prefill execution time in seconds", bs.prefill_ms / 1000.0);
  counter_u("vx_expert_misses_total", "Total routed-expert H2D cache misses", bs.misses);
  counter_u("vx_expert_miss_bytes_total", "Total routed-expert H2D miss bytes streamed", bs.miss_bytes);
  gauge_f("vx_est_window_seconds", "EWMA decode window duration in seconds", st.est_window_us / 1e6);
  gauge_f("vx_est_prefill_seconds_per_token", "EWMA prefill time per token in seconds", st.est_prefill_us_per_token / 1e6);
  // Prometheus scrapers discard non-200 bodies; always return 200 so vx_up 0 and fault counters are ingested.
  return HttpReply{200, "text/plain; version=0.0.4; charset=utf-8", std::move(out)};
}

HttpReply Api::status() const {
  const SchedStats st = impl_->s.stats();
  const BackendStats bs = impl_->s.aggregate_backend_stats();
  const BackendInfo& bi = impl_->s.backend().info();
  const bool faulted = impl_->s.backend_faulted();
  json j;
  j["faulted"] = faulted;
  if (faulted) j["fault_error"] = impl_->s.backend_fault_message();
  j["backend"] = {{"name", bi.name}, {"mode", bi.mode}, {"slots", bi.max_slots}, {"context", bi.max_context}, {"rows", bi.max_rows},
                  {"device_sampler", bi.device_sampler}, {"drafter", bi.drafter}, {"lossy", bi.lossy}, {"faulted", faulted}};
  j["scheduler"] = {{"submitted", st.submitted}, {"finished", st.finished}, {"cancelled", st.cancelled}, {"errors", st.errors},
                    {"queued", st.queued}, {"active", st.active}, {"parked", st.parked}, {"snapshots", st.snapshots_held},
                    {"windows", st.windows}, {"decode_rows", st.decode_rows}, {"prefill_calls", st.prefill_calls},
                    {"prefill_tokens", st.prefill_tokens}, {"reuse_hits", st.reuse_hits}, {"reused_tokens", st.reused_tokens},
                    {"parked_hits", st.parked_hits}, {"restores", st.restores}, {"snapshots_taken", st.snapshots},
                    {"est_prefill_us_per_token", st.est_prefill_us_per_token}, {"est_window_us", st.est_window_us},
                    {"lanes", impl_->s.backend().max_lanes()}, {"lane_windows", {st.lane_windows[0], st.lane_windows[1]}},
                    {"stagger_probes", st.stagger_probes},
                    {"stagger_mode_by_n", {st.stagger_mode[0], st.stagger_mode[1], st.stagger_mode[2], st.stagger_mode[3]}}};
  j["engine"] = {{"windows", bs.windows}, {"decode_rows", bs.decode_rows}, {"prefill_tokens", bs.prefill_tokens},
                 {"decode_ms", bs.decode_ms}, {"prefill_ms", bs.prefill_ms}, {"snapshots", bs.snapshots}, {"restores", bs.restores},
                 {"snapshot_ms", bs.snapshot_ms}, {"restore_ms", bs.restore_ms}, {"misses", bs.misses}, {"miss_bytes", bs.miss_bytes}};
  try {
    j["requests"] = json::parse(impl_->s.status_json());
  } catch (const std::exception&) {
  }
  try {
    j["engine_detail"] = json::parse(impl_->s.backend().status_json());
  } catch (const std::exception&) {
  }
  return HttpReply{faulted ? 503 : 200, "application/json", j.dump(-1, ' ', false, json::error_handler_t::replace)};
}

HttpReply Api::tokenize(const std::string& body) const {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object()) return error_reply(400, "request body must be a JSON object");
    std::string text;
    if (j.contains("content") && !j["content"].is_null()) {
      if (!j["content"].is_string()) return error_reply(400, "content must be a string");
      text = j["content"].get<std::string>();
    } else if (j.contains("text") && !j["text"].is_null()) {
      if (!j["text"].is_string()) return error_reply(400, "text must be a string");
      text = j["text"].get<std::string>();
    }
    const bool parse_sp = bool_field(j, "parse_special", true);
    const auto ids = impl_->tok.encode(text, parse_sp);
    return HttpReply{200, "application/json", json{{"tokens", ids}}.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::detokenize(const std::string& body) const {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object() || !j.contains("tokens") || !j["tokens"].is_array())
      return error_reply(400, "tokens must be an array of integers");
    std::vector<int32_t> ids;
    ids.reserve(j["tokens"].size());
    for (const auto& elem : j["tokens"]) {
      if (!elem.is_number_integer()) return error_reply(400, "tokens must be an array of integers");
      int64_t tid = -1;
      if (elem.is_number_unsigned()) {
        const uint64_t u = elem.get<uint64_t>();
        if (u >= static_cast<uint64_t>(impl_->tok.n_vocab()))
          return error_reply(400, std::format("token id {} is outside the vocabulary", u));
        tid = static_cast<int64_t>(u);
      } else {
        tid = elem.get<int64_t>();
        if (tid < 0 || tid >= static_cast<int64_t>(impl_->tok.n_vocab()))
          return error_reply(400, std::format("token id {} is outside the vocabulary", tid));
      }
      ids.push_back(static_cast<int32_t>(tid));
    }
    return HttpReply{200, "application/json", json{{"content", impl_->tok.decode(ids)}}.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::cancel(const std::string& body) {
  try {
    const json j = parse_json_bounded(body);
    if (!j.is_object() || !j.contains("request") || !j["request"].is_number_integer())
      return error_reply(400, "cancel needs {\"request\": <id from usage.vx or the status endpoint>}");
    if (j["request"].is_number_unsigned()) {
      impl_->s.cancel(j["request"].get<uint64_t>());
    } else {
      const int64_t id = j["request"].get<int64_t>();
      if (id < 0) return error_reply(400, "request id must be >= 0");
      impl_->s.cancel(static_cast<uint64_t>(id));
    }
    return HttpReply{200, "application/json", R"({"cancelled":true})"};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

HttpReply Api::sleep_wake(bool sleep) {
  if (sleep) impl_->s.request_sleep();
  else impl_->s.request_wake();
  return HttpReply{200, "application/json", sleep ? R"({"sleep":"requested"})" : R"({"wake":"requested"})"};
}

HttpReply Api::lora_list() const {
  return HttpReply{200, "application/json", impl_->s.lora_json()};
}

HttpReply Api::lora_update(const std::string& body) {
  try {
    const json j = body.empty() ? json::object() : parse_json_bounded(body);
    if (!j.is_object()) return error_reply(400, "body must be a JSON object");
    std::vector<std::pair<std::string, float>> updates;
    auto parse_one = [&](const json& item) -> std::string {
      if (!item.is_object() || !item.contains("scale") || !item["scale"].is_number())
        return "each LoRA update requires numeric 'scale'";
      const double sc = item["scale"].get<double>();
      if (!std::isfinite(sc) || sc < -16.0 || sc > 16.0) return "LoRA scale must be finite in [-16, 16]";
      std::string key;
      if (item.contains("name") && item["name"].is_string()) key = item["name"].get<std::string>();
      else if (item.contains("adapter") && item["adapter"].is_string()) key = item["adapter"].get<std::string>();
      else if (item.contains("index") && item["index"].is_number_integer()) key = std::to_string(item["index"].get<int64_t>());
      else return "each LoRA update requires 'name', 'adapter', or 'index'";
      updates.emplace_back(std::move(key), static_cast<float>(sc));
      return {};
    };
    if (j.contains("adapters")) {
      if (!j["adapters"].is_array()) return error_reply(400, "'adapters' must be an array");
      for (const auto& item : j["adapters"]) {
        const std::string e = parse_one(item);
        if (!e.empty()) return error_reply(400, e);
      }
    } else {
      const std::string e = parse_one(j);
      if (!e.empty()) return error_reply(400, e);
    }
    std::string bad_key;
    const LoraScaleStatus st = impl_->s.set_lora_scales_batch(updates, &bad_key);
    if (st == LoraScaleStatus::Busy) {
      return error_reply(409, "cannot change LoRA scale while active requests are in flight", "conflict_error");
    }
    if (st == LoraScaleStatus::Faulted) {
      return error_reply(503, impl_->s.backend_fault_message(), "server_error");
    }
    if (st == LoraScaleStatus::NotFound) {
      return error_reply(404, std::format("LoRA adapter '{}' not found", bad_key), "invalid_request_error");
    }
    json out = json::parse(impl_->s.lora_json());
    out["updated"] = static_cast<int>(updates.size());
    return HttpReply{200, "application/json", out.dump(-1, ' ', false, json::error_handler_t::replace)};
  } catch (const std::exception& e) {
    return error_reply(400, e.what());
  }
}

}  // namespace vx::serve
