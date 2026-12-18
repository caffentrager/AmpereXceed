#include "serve/anthropic.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <format>
#include <map>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace vx::serve {

using json = nlohmann::ordered_json;

namespace {

json parse_json_bounded(std::string_view s, int max_depth = 64) {
  check_json_nesting_depth(s, max_depth);
  return json::parse(s.begin(), s.end());
}

std::string dumps(const json& j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

const char* anthropic_error_type(int status) {
  if (status == 401) return "authentication_error";
  if (status == 403) return "permission_error";
  if (status == 404) return "not_found_error";
  if (status == 429) return "rate_limit_error";
  if (status == 503 || status == 529) return "overloaded_error";
  if (status >= 500) return "api_error";
  return "invalid_request_error";
}

HttpReply anthropic_err(int status, const std::string& msg) {
  json e = {{"type", "error"}, {"error", {{"type", anthropic_error_type(status)}, {"message", msg}}}};
  return HttpReply{status, "application/json", dumps(e)};
}

std::string next_msg_id() {
  static std::atomic<uint64_t> seq{1};
  const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  return std::format("msg_vx_{:x}_{}", static_cast<unsigned long long>(now & 0xFFFFFFFFull),
                     static_cast<unsigned long long>(n));
}

std::string sse_event(const char* name, const json& data) {
  std::string out;
  out.reserve(128);
  out.append("event: ");
  out.append(name);
  out.append("\ndata: ");
  out.append(dumps(data));
  out.append("\n\n");
  return out;
}

std::string map_stop_reason(const std::string& fr) {
  if (fr == "length") return "max_tokens";
  if (fr == "tool_calls") return "tool_use";
  if (fr == "stop") return "end_turn";
  return fr.empty() ? std::string("end_turn") : fr;
}

std::string extract_text_content(const json& content) {
  if (content.is_string()) return content.get<std::string>();
  if (content.is_null()) return {};
  if (!content.is_array()) throw std::runtime_error("content must be a string or array of content blocks");
  std::string out;
  for (const auto& blk : content) {
    if (!blk.is_object()) throw std::runtime_error("each content block must be an object");
    const std::string bt = blk.value("type", "");
    if (bt == "text") {
      if (!blk.contains("text") || !blk["text"].is_string())
        throw std::runtime_error("text content block must contain string field 'text'");
      if (!out.empty()) out.push_back('\n');
      out += blk["text"].get<std::string>();
    }
  }
  return out;
}

// Translate Anthropic /v1/messages request JSON into OpenAI /v1/chat/completions JSON body.
json build_openai_body(const json& j, const std::string& default_model, bool require_max_tokens,
                       std::string& out_model, bool& out_stream) {
  if (!j.is_object()) throw std::runtime_error("request body must be a JSON object");
  out_model = default_model;
  if (j.contains("model") && !j["model"].is_null()) {
    if (!j["model"].is_string() || j["model"].get<std::string>().empty())
      throw std::runtime_error("model must be a non-empty string");
    out_model = j["model"].get<std::string>();
  }

  out_stream = false;
  if (j.contains("stream") && !j["stream"].is_null()) {
    if (!j["stream"].is_boolean()) throw std::runtime_error("stream must be a boolean");
    out_stream = j["stream"].get<bool>();
  }

  json b = {{"model", out_model}, {"stream", out_stream}};
  if (out_stream) b["stream_options"] = {{"include_usage", true}};

  if (j.contains("max_tokens") && !j["max_tokens"].is_null()) {
    if (!j["max_tokens"].is_number_integer()) throw std::runtime_error("max_tokens must be an integer");
    const int64_t mt = j["max_tokens"].get<int64_t>();
    if (mt < 1) throw std::runtime_error("max_tokens must be >= 1");
    b["max_tokens"] = mt;
  } else if (require_max_tokens) {
    throw std::runtime_error("max_tokens is required");
  }

  json msgs = json::array();

  // Optional top-level `system` (string or array of {type:"text", text, cache_control?})
  if (j.contains("system") && !j["system"].is_null()) {
    const std::string sys_txt = extract_text_content(j["system"]);
    if (!sys_txt.empty()) {
      msgs.push_back({{"role", "system"}, {"content", sys_txt}});
    }
  }

  if (!j.contains("messages") || !j["messages"].is_array() || j["messages"].empty())
    throw std::runtime_error("messages must be a non-empty array");

  for (const auto& m : j["messages"]) {
    if (!m.is_object()) throw std::runtime_error("each message must be an object");
    if (!m.contains("role") || !m["role"].is_string()) throw std::runtime_error("message must have string role");
    const std::string role = m["role"].get<std::string>();
    if (role != "user" && role != "assistant")
      throw std::runtime_error("message role must be 'user' or 'assistant'");
    if (!m.contains("content")) throw std::runtime_error("message must contain content");
    const json& content = m["content"];

    if (content.is_string()) {
      msgs.push_back({{"role", role}, {"content", content.get<std::string>()}});
      continue;
    }
    if (!content.is_array()) {
      throw std::runtime_error("message content must be a string or array of content blocks");
    }

    if (role == "user") {
      json tool_msgs = json::array();
      json user_parts = json::array();
      std::string text_accum;
      bool has_images = false;
      for (const auto& blk : content) {
        if (!blk.is_object()) throw std::runtime_error("each content block must be an object");
        const std::string bt = blk.value("type", "");
        if (bt == "tool_result") {
          const std::string tid = blk.value("tool_use_id", "");
          if (tid.empty()) throw std::runtime_error("tool_result block requires non-empty tool_use_id");
          std::string res_txt;
          if (blk.contains("content") && !blk["content"].is_null()) {
            res_txt = extract_text_content(blk["content"]);
          }
          tool_msgs.push_back({{"role", "tool"}, {"tool_call_id", tid}, {"content", res_txt}});
        } else if (bt == "text") {
          if (!blk.contains("text") || !blk["text"].is_string())
            throw std::runtime_error("text block requires string field 'text'");
          const std::string t = blk["text"].get<std::string>();
          if (!text_accum.empty()) text_accum.push_back('\n');
          text_accum += t;
          user_parts.push_back({{"type", "text"}, {"text", t}});
        } else if (bt == "image") {
          if (!blk.contains("source") || !blk["source"].is_object())
            throw std::runtime_error("image block requires object field 'source'");
          const json& src = blk["source"];
          const std::string stype = src.value("type", "");
          std::string url;
          if (stype == "base64") {
            const std::string mt = src.value("media_type", "image/png");
            const std::string data = src.value("data", "");
            if (data.empty()) throw std::runtime_error("base64 image source requires non-empty data");
            url = "data:" + mt + ";base64," + data;
          } else if (stype == "url") {
            url = src.value("url", "");
            if (url.empty()) throw std::runtime_error("url image source requires non-empty url");
          } else {
            throw std::runtime_error("unsupported image source type '" + stype + "'");
          }
          has_images = true;
          user_parts.push_back({{"type", "image_url"}, {"image_url", {{"url", url}}}});
        } else if (bt == "document") {
          // Best-effort text extraction for plain-text document blocks
          if (blk.contains("source") && blk["source"].is_object() &&
              blk["source"].value("type", "") == "text" && blk["source"].contains("data") &&
              blk["source"]["data"].is_string()) {
            const std::string t = blk["source"]["data"].get<std::string>();
            if (!text_accum.empty()) text_accum.push_back('\n');
            text_accum += t;
            user_parts.push_back({{"type", "text"}, {"text", t}});
          }
        } else {
          throw std::runtime_error("unsupported user content block type '" + bt + "'");
        }
      }
      for (auto& tm : tool_msgs) msgs.push_back(std::move(tm));
      if (has_images) {
        msgs.push_back({{"role", "user"}, {"content", std::move(user_parts)}});
      } else if (!text_accum.empty() || tool_msgs.empty()) {
        msgs.push_back({{"role", "user"}, {"content", text_accum}});
      }
    } else {
      // role == "assistant"
      std::string text_accum;
      std::string think_accum;
      json tool_calls = json::array();
      for (const auto& blk : content) {
        if (!blk.is_object()) throw std::runtime_error("each content block must be an object");
        const std::string bt = blk.value("type", "");
        if (bt == "text") {
          if (blk.contains("text") && blk["text"].is_string()) text_accum += blk["text"].get<std::string>();
        } else if (bt == "thinking") {
          if (blk.contains("thinking") && blk["thinking"].is_string()) think_accum += blk["thinking"].get<std::string>();
        } else if (bt == "redacted_thinking") {
          // Ignore opaque redacted_thinking blocks cleanly
        } else if (bt == "tool_use") {
          const std::string id = blk.value("id", "");
          const std::string name = blk.value("name", "");
          if (name.empty()) throw std::runtime_error("tool_use block requires non-empty name");
          const json input = (blk.contains("input") && blk["input"].is_object()) ? blk["input"] : json::object();
          tool_calls.push_back({
              {"id", id.empty() ? ("toolu_" + std::to_string(tool_calls.size())) : id},
              {"type", "function"},
              {"function", {{"name", name}, {"arguments", dumps(input)}}},
          });
        } else {
          throw std::runtime_error("unsupported assistant content block type '" + bt + "'");
        }
      }
      json am = {{"role", "assistant"}, {"content", text_accum}};
      if (!think_accum.empty()) am["reasoning_content"] = think_accum;
      if (!tool_calls.empty()) am["tool_calls"] = std::move(tool_calls);
      msgs.push_back(std::move(am));
    }
  }
  b["messages"] = std::move(msgs);

  // Tools: Anthropic {name, description?, input_schema} -> OpenAI {type:"function", function:{name, description?, parameters}}
  if (j.contains("tools") && !j["tools"].is_null()) {
    if (!j["tools"].is_array()) throw std::runtime_error("tools must be an array");
    json otools = json::array();
    for (const auto& t : j["tools"]) {
      if (!t.is_object()) throw std::runtime_error("each tool must be an object");
      const std::string name = t.value("name", "");
      if (name.empty()) throw std::runtime_error("each tool must have a non-empty string name");
      json fn = {{"name", name}};
      if (t.contains("description") && t["description"].is_string()) fn["description"] = t["description"];
      if (t.contains("input_schema") && (t["input_schema"].is_object() || t["input_schema"].is_boolean())) {
        fn["parameters"] = t["input_schema"];
      } else {
        fn["parameters"] = json{{"type", "object"}, {"properties", json::object()}};
      }
      otools.push_back({{"type", "function"}, {"function", std::move(fn)}});
    }
    if (!otools.empty()) b["tools"] = std::move(otools);
  }

  // Tool choice: auto / none / any (-> required) / tool (-> function) + disable_parallel_tool_use
  if (j.contains("tool_choice") && !j["tool_choice"].is_null()) {
    if (!j["tool_choice"].is_object()) throw std::runtime_error("tool_choice must be an object");
    const json& tc = j["tool_choice"];
    const std::string tt = tc.value("type", "");
    if (tt == "auto") b["tool_choice"] = "auto";
    else if (tt == "none") b["tool_choice"] = "none";
    else if (tt == "any") b["tool_choice"] = "required";
    else if (tt == "tool") {
      const std::string fn = tc.value("name", "");
      if (fn.empty()) throw std::runtime_error("tool_choice type 'tool' requires non-empty name");
      b["tool_choice"] = {{"type", "function"}, {"function", {{"name", fn}}}};
    } else {
      throw std::runtime_error("tool_choice.type must be auto, none, any, or tool");
    }
    if (tc.contains("disable_parallel_tool_use") && tc["disable_parallel_tool_use"].is_boolean() &&
        tc["disable_parallel_tool_use"].get<bool>()) {
      b["parallel_tool_calls"] = false;
    }
  }

  // Thinking control: {type: "enabled", budget_tokens?: N} | {type: "disabled"} | {type: "adaptive"}
  if (j.contains("thinking") && !j["thinking"].is_null()) {
    if (!j["thinking"].is_object()) throw std::runtime_error("thinking must be an object");
    const json& th = j["thinking"];
    const std::string tt = th.value("type", "");
    if (tt == "disabled") {
      b["chat_template_kwargs"] = {{"enable_thinking", false}};
    } else if (tt == "enabled" || tt == "adaptive") {
      b["chat_template_kwargs"] = {{"enable_thinking", true}};
      if (th.contains("budget_tokens") && !th["budget_tokens"].is_null()) {
        if (!th["budget_tokens"].is_number_integer()) throw std::runtime_error("thinking.budget_tokens must be an integer");
        const int64_t bt = th["budget_tokens"].get<int64_t>();
        if (bt < 1) throw std::runtime_error("thinking.budget_tokens must be >= 1");
        b["reasoning_budget_tokens"] = bt;
      }
    } else {
      throw std::runtime_error("thinking.type must be enabled, disabled, or adaptive");
    }
  }

  if (j.contains("stop_sequences") && !j["stop_sequences"].is_null()) {
    if (!j["stop_sequences"].is_array()) throw std::runtime_error("stop_sequences must be an array of strings");
    b["stop"] = j["stop_sequences"];
  }

  for (const char* k : {"temperature", "top_p", "top_k", "min_p", "top_nsigma", "top_n_sigma",
                        "xtc_probability", "xtc_threshold", "seed", "vx_ko_en_penalty",
                        "vx_ko_en_penalty_force", "vx_draft", "vx_reuse"}) {
    if (j.contains(k) && !j[k].is_null()) b[k] = j[k];
  }

  return b;
}

HttpReply map_openai_error_to_anthropic(const HttpReply& r) {
  std::string msg = "request failed";
  try {
    const json ej = parse_json_bounded(r.body);
    if (ej.contains("error") && ej["error"].is_object()) msg = ej["error"].value("message", msg);
  } catch (...) {}
  return anthropic_err(r.status >= 400 ? r.status : 500, msg);
}

json parse_tool_input_obj(const std::string& args_str) {
  if (args_str.empty()) return json::object();
  try {
    json parsed = parse_json_bounded(args_str);
    if (parsed.is_object()) return parsed;
  } catch (...) {}
  return json{{"_raw", args_str}};
}

json make_anthropic_usage(int64_t total_in_tok, int64_t cached_tok, int64_t out_tok) {
  const int64_t safe_total = std::max<int64_t>(0, total_in_tok);
  const int64_t clamped_cached = std::clamp<int64_t>(cached_tok, 0, safe_total);
  const int64_t uncached_in = safe_total - clamped_cached;
  return json{
      {"input_tokens", uncached_in},
      {"output_tokens", std::max<int64_t>(0, out_tok)},
      {"cache_creation_input_tokens", 0},
      {"cache_read_input_tokens", clamped_cached},
  };
}

}  // namespace

AnthropicResult anthropic_messages(Api& api, const std::string& body, const std::string& model_id,
                                   std::function<bool()> is_closed) {
  std::string req_model;
  bool stream = false;
  json obody;
  try {
    obody = build_openai_body(parse_json_bounded(body), model_id, /*require_max_tokens=*/true, req_model, stream);
  } catch (const std::exception& e) {
    return AnthropicResult{anthropic_err(400, e.what()), nullptr, nullptr, 0};
  }

  Api::Result r = api.chat(dumps(obody), std::move(is_closed));
  if (!r.stream && r.reply.status != 200) {
    return AnthropicResult{map_openai_error_to_anthropic(r.reply), nullptr, nullptr, r.request};
  }

  const std::string msg_id = next_msg_id();

  if (!stream) {
    json oj;
    try {
      oj = parse_json_bounded(r.reply.body);
    } catch (const std::exception& e) {
      return AnthropicResult{anthropic_err(500, std::string("internal parse error: ") + e.what()), nullptr, nullptr, r.request};
    }
    json content = json::array();
    std::string stop_reason = "end_turn";
    if (oj.contains("choices") && oj["choices"].is_array() && !oj["choices"].empty()) {
      const json& ch = oj["choices"][0];
      stop_reason = map_stop_reason(ch.value("finish_reason", "stop"));
      if (ch.contains("message") && ch["message"].is_object()) {
        const json& msg = ch["message"];
        if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
          const std::string th = msg["reasoning_content"].get<std::string>();
          if (!th.empty()) content.push_back({{"type", "thinking"}, {"thinking", th}});
        }
        if (msg.contains("content") && msg["content"].is_string()) {
          const std::string txt = msg["content"].get<std::string>();
          if (!txt.empty()) content.push_back({{"type", "text"}, {"text", txt}});
        }
        if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
          for (const auto& tc : msg["tool_calls"]) {
            if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
            const json& fn = tc["function"];
            const std::string tid = tc.value("id", "");
            const std::string name = fn.value("name", "");
            const std::string args = fn.value("arguments", "");
            content.push_back({
                {"type", "tool_use"},
                {"id", tid.empty() ? ("toolu_" + std::to_string(content.size())) : tid},
                {"name", name},
                {"input", parse_tool_input_obj(args)},
            });
          }
        }
      }
    }
    if (content.empty()) content.push_back({{"type", "text"}, {"text", ""}});

    int64_t in_tok = 0, out_tok = 0, cached_tok = 0;
    if (oj.contains("usage") && oj["usage"].is_object()) {
      const json& u = oj["usage"];
      in_tok = u.value("prompt_tokens", int64_t{0});
      out_tok = u.value("completion_tokens", int64_t{0});
      if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object()) {
        cached_tok = u["prompt_tokens_details"].value("cached_tokens", int64_t{0});
      }
    }

    json resp = {
        {"id", msg_id},
        {"type", "message"},
        {"role", "assistant"},
        {"model", req_model},
        {"content", std::move(content)},
        {"stop_reason", stop_reason},
        {"stop_sequence", nullptr},
        {"usage", make_anthropic_usage(in_tok, cached_tok, out_tok)},
    };
    return AnthropicResult{HttpReply{200, "application/json", dumps(resp)}, nullptr, nullptr, r.request};
  }

  // Streaming SSE state machine
  struct StreamState {
    std::string msg_id;
    std::string model;
    bool started = false;
    bool finished = false;
    int cur_index = -1;
    // 0 = none, 1 = thinking, 2 = text, 3 = tool_use
    int cur_kind = 0;
    int cur_tool_slot = -1;
    std::map<int, int> tool_slot_to_block_idx;
    std::string stop_reason = "end_turn";
    int64_t in_tok = 0;
    int64_t out_tok = 0;
    int64_t cached_tok = 0;
    std::shared_ptr<const std::atomic<int64_t>> reused_tok_ptr;

    void ensure_started(std::string& out) {
      if (started) return;
      started = true;
      if (cached_tok == 0 && reused_tok_ptr) {
        cached_tok = reused_tok_ptr->load(std::memory_order_acquire);
      }
      json ms = {
          {"type", "message_start"},
          {"message",
           {{"id", msg_id},
            {"type", "message"},
            {"role", "assistant"},
            {"model", model},
            {"content", json::array()},
            {"stop_reason", nullptr},
            {"stop_sequence", nullptr},
            {"usage", make_anthropic_usage(in_tok, cached_tok, 0)}}},
      };
      out += sse_event("message_start", ms);
    }

    void close_current_block(std::string& out) {
      if (cur_kind == 0) return;
      out += sse_event("content_block_stop", {{"type", "content_block_stop"}, {"index", cur_index}});
      cur_kind = 0;
      cur_tool_slot = -1;
    }

    void finish_stream(std::string& out) {
      if (finished) return;
      finished = true;
      if (cached_tok == 0 && reused_tok_ptr) {
        cached_tok = reused_tok_ptr->load(std::memory_order_acquire);
      }
      ensure_started(out);
      close_current_block(out);
      json md = {
          {"type", "message_delta"},
          {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
          {"usage", make_anthropic_usage(in_tok, cached_tok, out_tok)},
      };
      out += sse_event("message_delta", md);
      out += sse_event("message_stop", {{"type", "message_stop"}});
    }
  };

  auto st = std::make_shared<StreamState>();
  st->msg_id = msg_id;
  st->model = req_model;
  st->in_tok = r.prompt_tokens;
  st->reused_tok_ptr = r.reused_tokens;

  auto mapper = [st](const std::string& ev) -> std::string {
    std::string out;
    if (ev == "[DONE]") {
      st->finish_stream(out);
      return out;
    }
    json j;
    try {
      j = parse_json_bounded(ev);
    } catch (...) {
      return {};
    }
    if (j.contains("error") && j["error"].is_object()) {
      const std::string emsg = j["error"].value("message", "internal error");
      out += sse_event("error", {{"type", "error"}, {"error", {{"type", "api_error"}, {"message", emsg}}}});
      st->finished = true;
      return out;
    }
    const bool has_usage = j.contains("usage") && j["usage"].is_object();
    if (has_usage) {
      const json& u = j["usage"];
      if (u.contains("prompt_tokens") && u["prompt_tokens"].is_number_integer())
        st->in_tok = u["prompt_tokens"].get<int64_t>();
      if (u.contains("completion_tokens") && u["completion_tokens"].is_number_integer())
        st->out_tok = u["completion_tokens"].get<int64_t>();
      if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object())
        st->cached_tok = u["prompt_tokens_details"].value("cached_tokens", int64_t{0});
    }
    // Defer message_start past the synthetic initial role-only OpenAI chunk so admit() has run
    // (giving exact input_tokens + cache_read_input_tokens and avoiding message_start before admission errors).
    if (!st->started && !has_usage && j.contains("choices") && j["choices"].is_array() && !j["choices"].empty()) {
      const json& ch0 = j["choices"][0];
      const bool no_finish = !ch0.contains("finish_reason") || ch0["finish_reason"].is_null();
      if (no_finish && ch0.contains("delta") && ch0["delta"].is_object()) {
        const json& dl0 = ch0["delta"];
        const bool has_role = dl0.contains("role") && dl0["role"].is_string() && dl0["role"].get<std::string>() == "assistant";
        const bool empty_content = !dl0.contains("content") || dl0["content"].is_null() ||
                                   (dl0["content"].is_string() && dl0["content"].get<std::string>().empty());
        const bool no_reasoning = !dl0.contains("reasoning_content") || dl0["reasoning_content"].is_null() ||
                                  (dl0["reasoning_content"].is_string() && dl0["reasoning_content"].get<std::string>().empty());
        const bool no_tools = !dl0.contains("tool_calls") || dl0["tool_calls"].is_null() ||
                              (dl0["tool_calls"].is_array() && dl0["tool_calls"].empty());
        if (has_role && empty_content && no_reasoning && no_tools) {
          return {};
        }
      }
    }
    st->ensure_started(out);
    if (!j.contains("choices") || !j["choices"].is_array() || j["choices"].empty()) return out;
    const json& ch = j["choices"][0];
    if (ch.contains("finish_reason") && ch["finish_reason"].is_string()) {
      st->stop_reason = map_stop_reason(ch["finish_reason"].get<std::string>());
    }
    if (!ch.contains("delta") || !ch["delta"].is_object()) return out;
    const json& dl = ch["delta"];

    // 1) Thinking delta
    if (dl.contains("reasoning_content") && dl["reasoning_content"].is_string()) {
      const std::string th = dl["reasoning_content"].get<std::string>();
      if (!th.empty()) {
        if (st->cur_kind != 1) {
          st->close_current_block(out);
          st->cur_index += 1;
          st->cur_kind = 1;
          out += sse_event("content_block_start",
                           {{"type", "content_block_start"},
                            {"index", st->cur_index},
                            {"content_block", {{"type", "thinking"}, {"thinking", ""}}}});
        }
        out += sse_event("content_block_delta",
                         {{"type", "content_block_delta"},
                          {"index", st->cur_index},
                          {"delta", {{"type", "thinking_delta"}, {"thinking", th}}}});
      }
    }

    // 2) Text delta
    if (dl.contains("content") && dl["content"].is_string()) {
      const std::string txt = dl["content"].get<std::string>();
      if (!txt.empty()) {
        if (st->cur_kind != 2) {
          st->close_current_block(out);
          st->cur_index += 1;
          st->cur_kind = 2;
          out += sse_event("content_block_start",
                           {{"type", "content_block_start"},
                            {"index", st->cur_index},
                            {"content_block", {{"type", "text"}, {"text", ""}}}});
        }
        out += sse_event("content_block_delta",
                         {{"type", "content_block_delta"},
                          {"index", st->cur_index},
                          {"delta", {{"type", "text_delta"}, {"text", txt}}}});
      }
    }

    // 3) Tool call deltas
    if (dl.contains("tool_calls") && dl["tool_calls"].is_array()) {
      for (const auto& tc : dl["tool_calls"]) {
        if (!tc.is_object()) continue;
        const int tslot = tc.value("index", 0);
        auto it = st->tool_slot_to_block_idx.find(tslot);
        if (it == st->tool_slot_to_block_idx.end()) {
          st->close_current_block(out);
          st->cur_index += 1;
          st->cur_kind = 3;
          st->cur_tool_slot = tslot;
          st->tool_slot_to_block_idx[tslot] = st->cur_index;
          const std::string tid = tc.value("id", std::format("toolu_{}_{}", st->msg_id, tslot));
          std::string name;
          if (tc.contains("function") && tc["function"].is_object()) {
            name = tc["function"].value("name", "");
          }
          out += sse_event("content_block_start",
                           {{"type", "content_block_start"},
                            {"index", st->cur_index},
                            {"content_block",
                             {{"type", "tool_use"}, {"id", tid}, {"name", name}, {"input", json::object()}}}});
          it = st->tool_slot_to_block_idx.find(tslot);
        }
        if (tc.contains("function") && tc["function"].is_object() &&
            tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
          const std::string part = tc["function"]["arguments"].get<std::string>();
          if (!part.empty()) {
            out += sse_event("content_block_delta",
                             {{"type", "content_block_delta"},
                              {"index", it->second},
                              {"delta", {{"type", "input_json_delta"}, {"partial_json", part}}}});
          }
        }
      }
    }
    return out;
  };

  return AnthropicResult{HttpReply{}, r.stream, std::move(mapper), r.request};
}

HttpReply anthropic_count_tokens(const Api& api, const std::string& body, const std::string& model_id) {
  try {
    std::string req_model;
    bool stream = false;
    const json obody = build_openai_body(parse_json_bounded(body), model_id, /*require_max_tokens=*/false, req_model, stream);
    const int64_t n = api.count_chat_tokens(dumps(obody));
    return HttpReply{200, "application/json", dumps(json{{"input_tokens", n}})};
  } catch (const std::exception& e) {
    return anthropic_err(400, e.what());
  }
}

}  // namespace vx::serve
