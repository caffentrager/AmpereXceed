#include "core/env_registry.h"
#include "core/parse_util.h"
#include "serve/anthropic.h"
#include "serve/backend.h"
#include "serve/chat_template.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/prefix_disk_cache.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/dmtp_policy.h"
#include "spec/drafter_file.h"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg = "", std::source_location loc = std::source_location::current()) {
  ++g_checks;
  if (!cond) {
    std::cerr << "FAIL check #" << g_checks << " (" << loc.file_name() << ":" << loc.line() << ") " << msg << std::endl;
    throw std::runtime_error(std::string("check failed: ") + msg);
  }
}

vx::serve::VocabData make_test_vocab(const std::string& tmpl) {
  vx::serve::VocabData vd;
  vd.model = "gpt2";
  vd.pre = "qwen35";
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    const uint32_t cp = printable ? b : (256 + extra++);
    std::string u8;
    if (cp < 0x80) {
      u8.push_back(static_cast<char>(cp));
    } else {
      u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    vd.tokens.push_back(std::move(u8));
    vd.types.push_back(vx::serve::kTokNormal);
  }
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_sp("<|endoftext|>", vx::serve::kTokControl);
  (void)add_sp("<|im_start|>", vx::serve::kTokControl);
  const int32_t eos = add_sp("<|im_end|>", vx::serve::kTokControl);
  (void)add_sp("<think>", vx::serve::kTokUserDefined);
  (void)add_sp("</think>", vx::serve::kTokUserDefined);
  (void)add_sp("<tool_call>", vx::serve::kTokUserDefined);
  (void)add_sp("</tool_call>", vx::serve::kTokUserDefined);
  vd.eos = eos;
  vd.chat_template = tmpl;
  return vd;
}

// Deterministic scripted backend: emits an exact sequence of token IDs one token per decode step.
struct ScriptedBackend final : vx::serve::Backend {
  vx::serve::BackendInfo bi;
  mutable std::mutex mu;
  std::vector<int32_t> script;
  std::vector<size_t> pos_by_slot;
  std::vector<size_t> script_idx;
  std::vector<bool> in_use;
  vx::serve::BackendStats st;
  bool throw_fault = false;

  explicit ScriptedBackend(int32_t n_vocab, int32_t eos_id) {
    bi.name = "scripted-mock";
    bi.n_vocab = n_vocab;
    bi.eos = {eos_id};
    bi.max_slots = 4;
    bi.max_context = 4096;
    bi.max_rows = 8;
    bi.mode = "default";
    pos_by_slot.assign(4, 0);
    script_idx.assign(4, 0);
    in_use.assign(4, false);
  }

  void set_script(std::vector<int32_t> toks) {
    std::lock_guard lk(mu);
    script = std::move(toks);
  }

  const vx::serve::BackendInfo& info() const override { return bi; }

  int open() override {
    std::lock_guard lk(mu);
    for (int i = 0; i < bi.max_slots; ++i) {
      if (!in_use[static_cast<size_t>(i)]) {
        in_use[static_cast<size_t>(i)] = true;
        pos_by_slot[static_cast<size_t>(i)] = 0;
        script_idx[static_cast<size_t>(i)] = 0;
        return i;
      }
    }
    return -1;
  }

  void close(int slot) override {
    std::lock_guard lk(mu);
    if (slot >= 0 && slot < bi.max_slots) {
      in_use[static_cast<size_t>(slot)] = false;
      pos_by_slot[static_cast<size_t>(slot)] = 0;
      script_idx[static_cast<size_t>(slot)] = 0;
    }
  }

  int position(int slot) const override {
    std::lock_guard lk(mu);
    return (slot >= 0 && slot < static_cast<int>(pos_by_slot.size()))
               ? static_cast<int>(pos_by_slot[static_cast<size_t>(slot)])
               : 0;
  }

  void prefill(std::vector<vx::serve::PrefillItem>& items) override {
    std::lock_guard lk(mu);
    if (throw_fault) throw std::runtime_error("CUDA illegal memory access during prefill");
    for (auto& it : items) {
      pos_by_slot[static_cast<size_t>(it.slot)] += it.tokens.size();
      st.prefill_tokens += it.tokens.size();
      if (it.want_logits) {
        it.logits.assign(static_cast<size_t>(bi.n_vocab), -10.f);
        const int32_t first = script.empty() ? bi.eos[0] : script[0];
        script_idx[static_cast<size_t>(it.slot)] = script.empty() ? 0 : 1;
        if (first >= 0 && first < bi.n_vocab) it.logits[static_cast<size_t>(first)] = 20.f;
      }
    }
  }

  void decode(std::vector<vx::serve::DecodeItem>& items) override {
    std::lock_guard lk(mu);
    ++st.windows;
    for (auto& it : items) {
      ++st.decode_rows;
      pos_by_slot[static_cast<size_t>(it.slot)] += 1;
      size_t& idx = script_idx[static_cast<size_t>(it.slot)];
      const int32_t nxt = idx < script.size() ? script[idx++] : bi.eos[0];
      it.out = {nxt};
    }
  }

  vx::serve::BackendStats stats() const override {
    std::lock_guard lk(mu);
    return st;
  }
};

std::shared_ptr<const vx::serve::VocabTrie> make_trie(const vx::serve::Tokenizer& tok) {
  std::vector<std::string> bytes(static_cast<size_t>(tok.n_vocab()));
  std::vector<int32_t> specials;
  for (int32_t i = 0; i < tok.n_vocab(); ++i) {
    bytes[static_cast<size_t>(i)] = tok.token_bytes(i);
    if (tok.is_special(i) || tok.type(i) == vx::serve::kTokUnused) specials.push_back(i);
  }
  return vx::serve::build_vocab_trie(bytes, specials);
}

bool grammar_accepts_text(const vx::serve::Tokenizer& tok,
                          const std::shared_ptr<const vx::serve::VocabTrie>& trie,
                          const std::string& gbnf,
                          const std::string& text) {
  vx::serve::GrammarSpec gs;
  gs.gbnf = gbnf;
  gs.root = "root";
  gs.end_tokens = {tok.data().eos};
  auto g = vx::serve::make_grammar(gs, trie);
  auto st = g->start();
  const auto ids = tok.encode(text, true);
  std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
  for (int32_t tid : ids) {
    g->allowed(st, allow);
    if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
    st = g->advance(st, tid);
  }
  g->allowed(st, allow);
  return allow[static_cast<size_t>(tok.data().eos)] != 0;
}

void test_think_without_prefill_and_budget() {
  // Template intentionally does NOT prefill <think>; model itself emits <think>...</think>
  static constexpr const char* kNoPrefillTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kNoPrefillTmpl));
  vx::serve::ChatTemplate tmpl(kNoPrefillTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  // 1) Model emits leading <think>plan</think>\nFinal answer -> cleanly split & reasoning_tokens > 0
  auto seq = tok.encode("<think>plan</think>\nFinal answer", true);
  seq.push_back(tok.data().eos);
  backend.set_script(seq);
  const std::string req_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto res = api.chat(req_body);
  check(res.reply.status == 200, "think split status 200");
  const json j = json::parse(res.reply.body);
  check(j["choices"][0]["message"]["reasoning_content"] == "plan", "reasoning_content extracted without prefill");
  check(j["choices"][0]["message"]["content"] == "Final answer", "content cleaned of <think>");
  check(j["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 4,
        "reasoning_tokens counts bytes inside <think>");

  // 2) Reasoning budget cap forces </think> even when template did NOT prefill <think>
  auto long_think = tok.encode("<think>abcdefghij", true);
  long_think.push_back(tok.data().eos);
  backend.set_script(long_think);
  const std::string budget_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "budget test"}}})},
      {"temperature", 0},
      {"reasoning_budget_tokens", 3},
      {"stream", false},
  }.dump();
  auto bres = api.chat(budget_body);
  check(bres.reply.status == 200, "budget status 200");
  const json bj = json::parse(bres.reply.body);
  check(bj["choices"][0]["message"]["reasoning_content"] == "ab", "reasoning stopped at budget via forced </think>");
  check(bj["choices"][0]["message"]["content"] == "defghij", "post-budget tokens routed to content");
  check(bj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "reasoning_tokens capped at 3");

  // 2b) Leading >= 6 whitespace tokens before <think> still track reasoning & enforce budget
  auto ws_think = tok.encode("\n\n\n\n\n\n<think>abcdefgh", true);
  ws_think.push_back(tok.data().eos);
  backend.set_script(ws_think);
  auto wres = api.chat(budget_body);
  check(wres.reply.status == 200, "leading-ws think status 200");
  const json wj = json::parse(wres.reply.body);
  check(wj["choices"][0]["message"]["reasoning_content"] == "ab", "leading >=6 ws before <think> still capped");
  check(wj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 3, "leading-ws reasoning_tokens == 3");

  // 2c) Non-whitespace token before <think> must NOT enter reasoning or inject </think> under budget
  auto literal_think = tok.encode("Use <think>abcdefgh", true);
  literal_think.push_back(tok.data().eos);
  backend.set_script(literal_think);
  auto lres = api.chat(budget_body);
  check(lres.reply.status == 200, "literal <think> status 200");
  const json lj = json::parse(lres.reply.body);
  check(!lj["choices"][0]["message"].contains("reasoning_content"), "literal <think> after content is not reasoning");
  check(lj["choices"][0]["message"]["content"] == "Use <think>abcdefgh", "literal <think> content uncorrupted");
  check(lj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "literal <think> reasoning_tokens == 0");

  // 2d) response_format: json_object with <think> inside value is never hijacked by budget guard
  auto json_think = tok.encode(R"({"t":"<think>abcdef"})", true);
  json_think.push_back(tok.data().eos);
  backend.set_script(json_think);
  const std::string jf_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "json"}}})},
      {"response_format", {{"type", "json_object"}}},
      {"reasoning_budget_tokens", 2},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto jfres = api.chat(jf_body);
  check(jfres.reply.status == 200, "json_object <think> status 200");
  const json jfj = json::parse(jfres.reply.body);
  check(jfj["choices"][0]["message"]["content"] == R"({"t":"<think>abcdef"})", "json_object output uncorrupted");
  check(jfj["usage"]["completion_tokens_details"]["reasoning_tokens"].get<int>() == 0, "json_object reasoning_tokens == 0");

  // 3) Unclosed <think> in an earlier assistant turn must NOT trigger reasoning_start on the new turn
  static constexpr const char* kMultiTurnTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
      "{% if message['role'] == 'assistant' %}<think>old{% endif %}"
      "{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::ChatTemplate mt_tmpl(kMultiTurnTmpl, "", "<|im_end|>");
  vx::serve::Api mt_api(sched, tok, &mt_tmpl, trie, ac);
  auto plain_seq = tok.encode("Plain reply", true);
  plain_seq.push_back(tok.data().eos);
  backend.set_script(plain_seq);
  const std::string mt_body = json{
      {"model", "qwen4-35b-a3b"},
      {"messages",
       json::array({json{{"role", "user"}, {"content", "q1"}},
                    json{{"role", "assistant"}, {"content", "a1"}},
                    json{{"role", "user"}, {"content", "q2"}}})},
      {"temperature", 0},
      {"stream", false},
  }.dump();
  auto mt_res = mt_api.chat(mt_body);
  check(mt_res.reply.status == 200, "multi-turn status 200");
  const json mtj = json::parse(mt_res.reply.body);
  check(!mtj["choices"][0]["message"].contains("reasoning_content"), "earlier unclosed <think> must not hijack new turn");
  check(mtj["choices"][0]["message"]["content"] == "Plain reply", "plain reply stays in content");

  sched.stop();
}

void test_streaming_tool_calls_json_fallback_and_gbnf() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.thinking_default = false;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({json{
      {"type", "function"},
      {"function",
       {{"name", "write_file"},
        {"description", "Write a file"},
        {"parameters",
         {{"type", "object"},
          {"properties",
           {{"path", {{"type", "string"}}},
            {"content", {{"type", "string"}}},
            {"line_count", {{"type", "integer"}}}}},
          {"required", json::array({"path", "content"})}}}}}}});

  // 1) Verify tool_gbnf allows HTML/JSX/C++ \n< lines and enforces required parameters
  const std::string gbnf = api.render_tool_gbnf(tools.dump(), "write_file", false);
  const std::string html_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "<parameter=content>\n<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>\n</parameter>\n"
      "<parameter=line_count>\n7\n</parameter>\n"
      "</function>\n</tool_call>";
  check(grammar_accepts_text(tok, trie, gbnf, html_call), "tool_gbnf accepts HTML/JSX/C++/conflict-marker \\n< lines");

  const std::string missing_req_call =
      "<tool_call>\n<function=write_file>\n"
      "<parameter=path>\napp.tsx\n</parameter>\n"
      "</function>\n</tool_call>";
  check(!grammar_accepts_text(tok, trie, gbnf, missing_req_call), "tool_gbnf rejects missing required parameter");

  // 2) Incremental SSE streaming of XML tool_call arguments matches non-streaming byte-for-byte
  auto xml_toks = tok.encode(html_call, true);
  xml_toks.push_back(tok.data().eos);
  backend.set_script(xml_toks);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write app.tsx"}}})},
      {"tools", tools},
      {"temperature", 0},
  };
  json nonstream_req = base_req;
  nonstream_req["stream"] = false;
  auto ns_res = api.chat(nonstream_req.dump());
  check(ns_res.reply.status == 200, "non-stream tool call status 200");
  const json ns_j = json::parse(ns_res.reply.body);
  check(ns_j["choices"][0]["finish_reason"] == "tool_calls", "non-stream finish_reason tool_calls");
  const std::string ns_args = ns_j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>();
  const json ns_args_obj = json::parse(ns_args);
  check(ns_args_obj["path"] == "app.tsx", "parsed path");
  check(ns_args_obj["content"] == "<div>\n  <Button/>\n</div>\n</p>\n<<<<<<<\n\ntemplate<typename T>",
        "parsed multi-line HTML/JSX content");
  check(ns_args_obj["line_count"] == 7, "parsed integer schema type");

  // Streaming version: verify multiple argument delta events arrive incrementally
  backend.set_script(xml_toks);
  json stream_req = base_req;
  stream_req["stream"] = true;
  auto st_res = api.chat(stream_req.dump());
  check(st_res.stream != nullptr, "stream tool call returns EventQueue");
  std::string streamed_name, streamed_id, streamed_args, streamed_finish;
  int arg_chunks = 0;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!st_res.stream->pop(ev, 5000, to)) {
      check(!to, "stream timed out");
      break;
    }
    if (ev == "[DONE]") break;
    const json c = json::parse(ev);
    if (!c.contains("choices") || c["choices"].empty()) continue;
    const json& ch = c["choices"][0];
    if (ch.contains("finish_reason") && ch["finish_reason"].is_string())
      streamed_finish = ch["finish_reason"].get<std::string>();
    const json& dl = ch["delta"];
    if (dl.contains("tool_calls") && dl["tool_calls"].is_array() && !dl["tool_calls"].empty()) {
      const json& tc = dl["tool_calls"][0];
      if (tc.contains("id") && tc["id"].is_string()) streamed_id = tc["id"].get<std::string>();
      const json& fn = tc["function"];
      if (fn.contains("name") && fn["name"].is_string()) streamed_name = fn["name"].get<std::string>();
      if (fn.contains("arguments") && fn["arguments"].is_string() && !fn["arguments"].get<std::string>().empty()) {
        streamed_args += fn["arguments"].get<std::string>();
        ++arg_chunks;
      }
    }
  }
  check(!streamed_id.empty(), "streamed tool call id emitted");
  check(streamed_name == "write_file", "streamed tool call name emitted");
  check(arg_chunks >= 4, "tool call arguments streamed incrementally across multiple SSE chunks");
  check(streamed_args == ns_args, "concatenated streamed tool args match non-streaming byte-for-byte");
  check(streamed_finish == "tool_calls", "streamed finish_reason == tool_calls");

  // 3) Ollama /api/chat streaming reassembles incremental tool deltas into a valid JSON object
  backend.set_script(xml_toks);
  const std::string ol_req = json{
      {"model", "qwen4-35b-a3b"},
      {"messages", json::array({json{{"role", "user"}, {"content", "write"}}})},
      {"tools", tools},
      {"options", {{"temperature", 0}}},
      {"stream", true},
  }.dump();
  auto ol_res = vx::serve::ollama_chat(api, ol_req, "qwen4-35b-a3b");
  check(ol_res.stream != nullptr, "ollama streaming returns queue");
  json ol_tool_args;
  bool ol_saw_tool = false;
  bool ol_saw_done = false;
  for (;;) {
    std::string ev;
    bool to = false;
    if (!ol_res.stream->pop(ev, 5000, to)) {
      check(!to, "ollama stream timed out");
      break;
    }
    const std::string line = ol_res.line(ev);
    if (line.empty()) continue;
    const json lj = json::parse(line);
    if (lj.contains("message") && lj["message"].contains("tool_calls")) {
      ol_saw_tool = true;
      ol_tool_args = lj["message"]["tool_calls"][0]["function"]["arguments"];
    }
    if (lj.value("done", false)) ol_saw_done = true;
  }
  check(ol_saw_tool && ol_saw_done, "ollama streaming emitted reassembled tool_calls + done line");
  check(ol_tool_args.is_object() && ol_tool_args["path"] == "app.tsx" && ol_tool_args["line_count"] == 7,
        "ollama streaming tool arguments parsed as JSON object");

  // 4) JSON <tool_call>{"name":...,"arguments":...}</tool_call> fallback
  const std::string json_call = R"(<tool_call>{"name":"write_file","arguments":{"path":"b.py","content":"x=1","line_count":1}}</tool_call>)";
  auto json_toks = tok.encode(json_call, true);
  json_toks.push_back(tok.data().eos);
  backend.set_script(json_toks);
  auto jres = api.chat(nonstream_req.dump());
  check(jres.reply.status == 200, "JSON tool_call fallback status 200");
  const json jj = json::parse(jres.reply.body);
  check(jj["choices"][0]["finish_reason"] == "tool_calls", "JSON fallback finish_reason == tool_calls");
  check(jj["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "write_file", "JSON fallback name");
  const json jargs = json::parse(jj["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].get<std::string>());
  check(jargs["path"] == "b.py" && jargs["line_count"] == 1, "JSON fallback arguments");

  // 5) Omitted </tool_call> after </function> must NOT erase subsequent text or second tool call
  const std::string two_calls_omitted_close =
      "<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n"
      "Next:\n"
      "<tool_call>\n<function=write_file>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>";
  auto two_toks = tok.encode(two_calls_omitted_close, true);
  two_toks.push_back(tok.data().eos);
  backend.set_script(two_toks);
  auto two_res = api.chat(nonstream_req.dump());
  check(two_res.reply.status == 200, "omitted </tool_call> status 200");
  const json two_j = json::parse(two_res.reply.body);
  check(two_j["choices"][0]["message"]["tool_calls"].size() == 2, "both tool calls preserved when first omits </tool_call>");
  check(two_j["choices"][0]["message"]["content"] == "Next:", "intervening text preserved");

  // 6) Malformed <parameter=foo\n</function>\n</tool_call> does not swallow subsequent assistant content
  const std::string malformed_param =
      "<tool_call>\n<function=write_file>\n<parameter=path\n</function>\n</tool_call>\nRecovered text";
  auto mf_toks = tok.encode(malformed_param, true);
  mf_toks.push_back(tok.data().eos);
  backend.set_script(mf_toks);
  auto mf_res = api.chat(nonstream_req.dump());
  check(mf_res.reply.status == 200, "malformed <parameter= status 200");
  const json mf_j = json::parse(mf_res.reply.body);
  check(mf_j["choices"][0]["message"]["content"] == "Recovered text", "content after malformed parameter preserved");

  sched.stop();
}

void test_http_endpoints_and_metadata() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  ac.model_meta.size_bytes = 21'000'000'000ULL;
  ac.model_meta.n_layer = 40;
  ac.model_meta.n_embd = 2048;
  ac.model_meta.parameter_size = "35B";
  ac.model_meta.quantization_level = "FITQ";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());
  {
    auto r = cli.Get("/");
    check(r && r->status == 200 && r->body == "Ollama is running", "GET / Ollama readiness");
  }
  {
    auto r = cli.Get("/v1/models/qwen4-35b-a3b");
    check(r && r->status == 200, "GET /v1/models/:id found");
    const json mj = json::parse(r->body);
    check(mj["id"] == "qwen4-35b-a3b" && mj["object"] == "model", "GET /v1/models/:id body");
  }
  {
    auto r = cli.Get("/v1/models/nonexistent-model");
    check(r && r->status == 404, "GET /v1/models/:id 404 for unknown model");
    const json ej = json::parse(r->body);
    check(ej["error"]["code"] == "model_not_found", "404 model_not_found code");
  }
  {
    auto r = cli.Get("/metrics");
    check(r && r->status == 200, "GET /metrics status 200");
    check(r->body.find("vx_up 1\n") != std::string::npos, "/metrics has vx_up 1");
    check(r->body.find("vx_requests_submitted_total ") != std::string::npos, "/metrics has submitted counter");
    check(r->body.find("vx_context_max_tokens 4096\n") != std::string::npos, "/metrics has context max tokens");
  }
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/chat/completions", h);
    check(r && r->status == 204, "CORS preflight 204");
    const std::string allow_hdrs = r->get_header_value("Access-Control-Allow-Headers");
    check(allow_hdrs.find("x-stainless-lang") != std::string::npos, "CORS allows OpenAI JS SDK x-stainless-*");
    check(allow_hdrs.find("x-api-key") != std::string::npos, "CORS allows x-api-key");
  }
  {
    auto r = cli.Post("/api/show", "{}", "application/json");
    check(r && r->status == 200, "POST /api/show 200");
    const json sj = json::parse(r->body);
    check(sj["model_info"]["qwen4exp.context_length"] == 4096, "/api/show exposes real context_length");
    check(sj["details"]["parameter_size"] == "35B", "/api/show exposes parameter_size");
    check(sj["details"]["quantization_level"] == "FITQ", "/api/show exposes quantization_level");
  }
  {
    auto r = cli.Get("/api/tags");
    check(r && r->status == 200, "GET /api/tags 200");
    const json tj = json::parse(r->body);
    check(tj["models"][0]["size"].get<uint64_t>() == 21'000'000'000ULL, "/api/tags exposes real size");
  }
  {
    auto r = cli.Get("/api/ps");
    check(r && r->status == 200, "GET /api/ps 200");
    const json pj = json::parse(r->body);
    check(pj["models"][0]["context_length"] == 4096, "/api/ps exposes context_length");
  }
  {
    // Trigger sticky backend fault: /health must return 503 while /metrics must STILL return 200 with vx_up 0
    {
      std::lock_guard lk(backend.mu);
      backend.throw_fault = true;
    }
    const std::string bad_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "boom"}}})},
        {"stream", false},
    }.dump();
    auto fr = api.chat(bad_req);
    check(fr.reply.status == 503, "faulted chat returns 503");
    auto hr = cli.Get("/health");
    check(hr && hr->status == 503, "/health returns 503 when faulted");
    auto mr = cli.Get("/metrics");
    check(mr && mr->status == 200, "/metrics still returns HTTP 200 when faulted so Prometheus ingests vx_up 0");
    check(mr->body.find("vx_up 0\n") != std::string::npos, "/metrics reports vx_up 0 when faulted");
  }

  sched.stop();
  svr.stop();
}

void test_dmtp_policy_host() {
  using namespace vx::spec::dflash2;
  // Qwen4 H=2048 defaults to attn_mix + {20, 24, 28, 32, 36}
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(tc.attn_mix, "Qwen4 H=2048 defaults to attn_mix");
    check((tc.layers == std::array<int, 5>{20, 24, 28, 32, 36}), "Qwen4 default tap layers");
    check(tc.slot_for_layer(28) == 2 && tc.is_last_tap_layer(36), "TapConfig lookup helpers");
  }
  // Flash-Next H=2560 defaults to hc4_mean + {5, 15, 25, 35, 45}
  {
    TapConfigInputs in;
    in.hidden_size = 2560;
    in.target_body_layers = 48;
    const TapConfig tc = resolve_tap_config_from_inputs(in);
    check(!tc.attn_mix, "Flash-Next H=2560 defaults to hc4_mean");
    check((tc.layers == std::array<int, 5>{5, 15, 25, 35, 45}), "Flash-Next default tap layers");
  }
  // Out-of-range layer (e.g. nextn layer 40 on 40-layer Qwen4) throws
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,28,32,40";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "out-of-range tap layer rejected");
  }
  // Non-ascending tap layers rejected
  {
    TapConfigInputs in;
    in.hidden_size = 2048;
    in.target_body_layers = 40;
    in.env_tap_layers = "20,24,24,32,36";
    bool threw = false;
    try {
      (void)resolve_tap_config_from_inputs(in);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "duplicate tap layer rejected");
  }
  // Discrete bucket-aware DMTP cutoff selects longer chain on high confidence and stops at EOS
  {
    DmtpBucketCostParams p;
    p.r2_ms = 11.0f;
    p.r4_ms = 13.5f;
    p.r8_ms = 17.0f;
    p.r16_ms = 24.0f;
    p.draft_wait_ms = 0.8;
    const std::array<int32_t, 6> hi_toks = {10, 11, 12, 13, 14, 15};
    const std::array<float, 6> hi_probs = {0.96f, 0.95f, 0.94f, 0.93f, 0.92f, 0.90f};
    const int n_hi = choose_dmtp_ext_len(p, 0.98f, hi_toks.data(), hi_probs.data(), 6, 999);
    check(n_hi == 6, "high-confidence chain fills R=8 bucket (6 ext tokens)");

    const std::array<float, 6> lo_probs = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    const int n_lo = choose_dmtp_ext_len(p, 0.60f, hi_toks.data(), lo_probs.data(), 6, 999);
    check(n_lo == 0, "low-confidence continuation stops at 0 ext tokens");

    const std::array<int32_t, 6> eos_toks = {10, 999, 12, 13, 14, 15};
    const int n_eos = choose_dmtp_ext_len(p, 0.98f, eos_toks.data(), hi_probs.data(), 6, 999);
    check(n_eos <= 2, "EOS stops continuation early");

    // R=3 bucket awareness: when r3_ms is cheaper than r4_ms, moderate T2 / low T3 picks n_ext=1 (R=3)
    DmtpBucketCostParams p3 = p;
    p3.r2_ms = 6.10f;
    p3.r3_ms = 6.30f;
    p3.r4_ms = 8.50f;
    p3.r8_ms = 11.50f;
    p3.draft_wait_ms = 0.5;
    const std::array<float, 6> r3_probs = {0.75f, 0.15f, 0.10f, 0.10f, 0.10f, 0.10f};
    const int n_r3 = choose_dmtp_ext_len(p3, 0.90f, hi_toks.data(), r3_probs.data(), 6, 999);
    check(n_r3 == 1, "R=3 bucket selects 1 ext token without overpaying for R=4");
  }
  // Online EWMA tracker converges, respects env locks, ignores R=1, winsorizes spikes while converging on slow GPUs
  {
    DmtpBucketEwma ewma;
    ewma.init(6.5f, 7.0f, 7.5f, 10.5f, 14.5f, /*lock2=*/true, false, false, false, false);
    ewma.observe(1, 2.0);   // R=1 single-row window -> ignored
    ewma.observe(8, 22.0);  // >1.75x cold CUDA-graph capture spike on n=0 -> winsorized, not poisoning prior
    check(ewma.r_ms[3] < 10.9f, "EWMA damps cold CUDA-graph capture spike on first observation");
    for (int i = 0; i < 12; ++i) {
      ewma.observe(2, 4.0);   // env-locked -> must remain 6.5
      ewma.observe(3, 6.2);   // converges toward 6.2, monotonic floor clamps to 6.5 in fill_params
      ewma.observe(4, 7.1);
      ewma.observe(8, 9.2);
      ewma.observe(12, 11.2);
      ewma.observe(16, 13.0);
    }
    ewma.observe(8, 90.0);  // >2.5x outlier spike -> winsorized gently
    DmtpBucketCostParams fp;
    ewma.fill_params(fp);
    check(std::fabs(fp.r2_ms - 6.5f) < 1e-4f, "EWMA respects env-locked R=2");
    check(fp.r3_ms >= fp.r2_ms && fp.r4_ms >= fp.r3_ms && fp.r8_ms >= fp.r4_ms &&
          fp.r12_ms >= fp.r8_ms && fp.r16_ms >= fp.r12_ms,
          "EWMA fill_params enforces monotonicity across R=2..16 (incl. R=12)");
    check(fp.r8_ms < 10.5f, "EWMA converged R=8 below prior and damped 90ms outlier");
    check(fp.r12_ms < 12.2f && fp.r12_ms > 9.5f, "EWMA converged R=12 toward live 11.2ms");
    check(fp.r16_ms < 13.6f, "EWMA converged R=16 toward live 13.0ms");

    // Slow GPU / offload convergence: 2-sample confirmation converges rapidly without flat-clamp inversion
    DmtpBucketEwma slow_ewma;
    slow_ewma.init(6.4f, 6.75f, 7.1f, 9.3f, 13.5f);
    for (int i = 0; i < 60; ++i) slow_ewma.observe(8, 22.0);
    check(slow_ewma.r_ms[3] > 20.0f, "EWMA converges upward on genuinely slower GPUs");

    // Offload-aware adaptive verify depth: rapid 2-round convergence, proportional unobserved scaling,
    // selects shallow R<=4 on prose and deep R=16 on high-confidence structured prompts!
    DmtpBucketEwma off_ewma;
    off_ewma.init(6.2f, 6.5f, 6.75f, 8.4f, 12.2f);
    off_ewma.configure_offload(0.42);  // RTX 3060 12 GB 4.2bpw offload coverage
    check(off_ewma.offload_mode, "configure_offload(0.42) enables offload_mode");
    off_ewma.observe(4, 38.0, 4);
    off_ewma.observe(4, 36.0, 4);
    DmtpBucketCostParams ofp;
    off_ewma.fill_params(ofp);
    check(ofp.offload_mode && ofp.r4_ms > 30.0f && ofp.r8_ms > ofp.r4_ms * 1.4f && ofp.r16_ms > ofp.r8_ms * 1.4f,
          "Offload EWMA proportionally rescales unobserved R=8/R=16 instead of flat-clamping to R=4");
    check(eval_bucket_cost_ms(ofp, 6) > eval_bucket_cost_ms(ofp, 4) + 5.0 &&
          eval_bucket_cost_ms(ofp, 8) > eval_bucket_cost_ms(ofp, 6) + 5.0,
          "Offload cost model interpolates smoothly across live rows instead of flat bucket steps");
    ofp.cutoff_mode = 2;
    ofp.dmtp_bucket_cost = true;
    ofp.gamma = 1.2f;
    ofp.draft_wait_ms = 2.5;
    const std::array<int32_t, 14> toks14 = {1,2,3,4,5,6,7,8,9,10,11,12,13,14};
    const std::array<float, 14> prose_p = {0.72f, 0.58f, 0.45f, 0.35f, 0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.08f, 0.08f, 0.08f, 0.08f};
    const std::array<float, 14> struct_p = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const int n_prose_off = choose_dmtp_ext_len(ofp, 0.80f, toks14.data(), prose_p.data(), 14, 999);
    const int n_struct_off = choose_dmtp_ext_len(ofp, 0.99f, toks14.data(), struct_p.data(), 14, 999);
    check(n_prose_off <= 3, "Offload adaptive policy picks shallow depth (<=R5) on low-confidence prose");
    check(n_struct_off >= 12, "Offload adaptive policy retains deep depth (R14..16) on high-confidence structured");

    // NaN probabilities must not poison cutoff or knapsack selection
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::array<int32_t, 3> nt = {10, 11, 12};
    const std::array<float, 3> np = {qnan, 0.9f, 0.9f};
    const int n_nan = choose_dmtp_ext_len(fp, qnan, nt.data(), np.data(), 3, 999);
    check(n_nan == 0, "NaN probabilities safely choose 0 extension tokens");
  }
  // Free-slot Top-2 tree branching fills unused slots in R=8 bucket without exceeding max_branches
  {
    const std::array<int32_t, 3> ext_t = {100, 101, 102};
    const std::array<float, 3> ext_p = {0.70f, 0.65f, 0.60f};
    const std::array<int32_t, 3> alt_t = {200, 101, 202};  // idx 1 duplicates ext_t[1] -> skipped
    const std::array<float, 3> alt_p = {0.25f, 0.30f, 0.20f};
    // used_rows = 2 + 3 = 5, bucket = 8 -> 3 free slots, 2 distinct valid alt branches
    const auto br = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                   alt_t.data(), alt_p.data(),
                                                   3, /*verify_bucket_rows=*/8, /*max_branches=*/4,
                                                   1.0f, 0.04f, 999);
    check(br.size() == 2 && br[0].chain_ext_idx == 0 && br[0].token == 200 &&
          br[1].chain_ext_idx == 2 && br[1].token == 202,
          "free-slot Top-2 branches select non-duplicate high-EV siblings");
    const auto br_cap1 = choose_dmtp_free_slot_branches(0.95f, ext_t.data(), ext_p.data(),
                                                        alt_t.data(), alt_p.data(),
                                                        3, /*verify_bucket_rows=*/8, /*max_branches=*/1,
                                                        1.0f, 0.04f, 999);
    check(br_cap1.size() == 1 && br_cap1[0].chain_ext_idx == 0,
          "free-slot Top-2 branches respect max_branches cap and pick highest EV");
  }
  // Joint N=2 shared-bucket knapsack allocates rows to higher-confidence request without spilling R=8
  {
    DmtpBucketEwma bewma;
    bewma.init(6.1f, 6.4f, 6.8f, 9.5f, 16.0f);
    const std::array<int32_t, 4> t0 = {10, 11, 12, 13};
    const std::array<float, 4> p0 = {0.95f, 0.94f, 0.93f, 0.92f};  // high confidence
    const std::array<int32_t, 4> t1 = {20, 21, 22, 23};
    const std::array<float, 4> p1 = {0.20f, 0.15f, 0.10f, 0.10f};  // low confidence
    std::vector<DmtpBatchItemPolicy> items(2);
    items[0] = {0.96f, t0.data(), p0.data(), 4, 999, 1.0f};
    items[1] = {0.80f, t1.data(), p1.data(), 4, 999, 1.0f};
    const auto lens = choose_dmtp_batch_ext_lens(items, bewma, /*max_total_rows=*/8, 0.8, false, 2, 0.05f);
    check(lens.size() == 2 && lens[0] >= 3 && lens[0] > lens[1] && (4 + lens[0] + lens[1]) <= 8,
          "joint N=2 knapsack shifts shared R=8 budget toward high-confidence request");
  }
}

void test_parse_util_and_env_registry() {
  using namespace vx::cli;
  check(trim_ascii("  \t hello \r\n ") == "hello", "trim_ascii strips surrounding whitespace");
  check(trim_ascii("   ").empty(), "trim_ascii handles whitespace-only string");

  check(norm_bool01("1") == std::optional<std::string>("1"), "norm_bool01 1");
  check(norm_bool01("True") == std::optional<std::string>("1"), "norm_bool01 True");
  check(norm_bool01("ON") == std::optional<std::string>("1"), "norm_bool01 ON");
  check(norm_bool01("0") == std::optional<std::string>("0"), "norm_bool01 0");
  check(norm_bool01("false") == std::optional<std::string>("0"), "norm_bool01 false");
  check(norm_bool01("Off") == std::optional<std::string>("0"), "norm_bool01 Off");
  check(!norm_bool01("yes").has_value() && !norm_bool01("").has_value(), "norm_bool01 rejects invalid tokens");

  check(parse_strict_int(" -42 ", "--x") == -42, "parse_strict_int valid");
  check(parse_strict_i64(" 9000000000 ", "--x") == 9000000000LL, "parse_strict_i64 valid");
  check(parse_strict_u64(" 18446744073709551615 ", "--x") == std::numeric_limits<uint64_t>::max(), "parse_strict_u64 max");
  check(std::fabs(parse_strict_double(" 3.5 ", "--x") - 3.5) < 1e-9, "parse_strict_double valid");

  auto expect_throw = [](auto fn, const char* msg) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const vx::Error&) {
      threw = true;
    }
    check(threw, msg);
  };
  expect_throw([] { return parse_strict_int("", "--x"); }, "parse_strict_int empty");
  expect_throw([] { return parse_strict_int("12abc", "--x"); }, "parse_strict_int trailing chars");
  expect_throw([] { return parse_strict_int("99999999999999999999", "--x"); }, "parse_strict_int overflow");
  expect_throw([] { return parse_strict_i64("7.5", "--x"); }, "parse_strict_i64 float trailing");
  expect_throw([] { return parse_strict_u64("-1", "--x"); }, "parse_strict_u64 negative");
  expect_throw([] { return parse_strict_u64("12x", "--x"); }, "parse_strict_u64 trailing");
  expect_throw([] { return parse_strict_double("nan", "--x"); }, "parse_strict_double NaN");
  expect_throw([] { return parse_strict_double("inf", "--x"); }, "parse_strict_double Inf");
  expect_throw([] { return parse_strict_double("1.2ms", "--x"); }, "parse_strict_double trailing");

  // Validate central public VX_* environment variable registry invariants
  std::set<std::string_view> seen;
  bool api_key_secret = false;
  for (const auto& ev : vx::kPublicEnvVars) {
    check(ev.name.rfind("VX_", 0) == 0, "env registry names must start with VX_");
    check(seen.insert(ev.name).second, "env registry names must be unique");
    check(!ev.category.empty() && !ev.summary.empty(), "env registry entries must have category and summary");
    if (ev.name == "VX_API_KEY") api_key_secret = ev.secret;
  }
  check(seen.size() == vx::kPublicEnvVars.size() && seen.size() >= 45, "env registry populated");
  check(api_key_secret, "VX_API_KEY must be marked secret for redaction");
}

void test_grammar_fast_helpers_exact_parity() {
  // Build a compact vocabulary covering ASCII, multi-byte UTF-8 (Korean), empty token, specials, and EOS.
  std::vector<std::string> vocab = {
      "<|im_end|>",       // 0: EOS (special)
      "<|trigger|>",      // 1: trigger (special)
      "",                 // 2: empty bytes
      "{",                // 3
      "}",                // 4
      "\"name\"",         // 5
      ":",                // 6
      "\"",               // 7
      "a",                // 8
      "b",                // 9
      ",",                // 10
      "\"n\"",            // 11
      "1",                // 12
      "23",               // 13
      " ",                // 14
      "\xED",             // 15: UTF-8 lead byte of '한' (ED 95 9C)
      "\x95",             // 16: UTF-8 mid continuation byte
      "\x9C",             // 17: UTF-8 final continuation byte
      "\xED\x95\x9C",     // 18: complete '한'
      "\xEA\xB0",         // 19: partial '가' (EA B0 80)
      "\x80",             // 20: final byte of '가'
      "<|lit|>",          // 21: special token referenced literally
      "x",                // 22
  };
  const int32_t V = static_cast<int32_t>(vocab.size());
  auto trie = vx::serve::build_vocab_trie(vocab, {0, 1, 21});

  auto verify_state_exact = [&](const vx::spec::Grammar& g, uint64_t st, const char* label) {
    // 1. Cold is_allowed() BEFORE allowed() populates the full mask cache
    std::vector<uint8_t> cold(static_cast<size_t>(V), 0);
    for (int32_t t = 0; t < V; ++t) cold[static_cast<size_t>(t)] = g.is_allowed(st, t) ? 1u : 0u;
    check(!g.is_allowed(st, -1) && !g.is_allowed(st, V), "is_allowed rejects out-of-range tokens");

    // 2. Compare against full allowed() bit-for-bit
    std::vector<uint8_t> ref;
    g.allowed(st, ref);
    check(static_cast<int32_t>(ref.size()) == V, label);
    int32_t ref_unique = -1, ref_cnt = 0;
    for (int32_t t = 0; t < V; ++t) {
      check(cold[static_cast<size_t>(t)] == ref[static_cast<size_t>(t)], label);
      if (ref[static_cast<size_t>(t)]) {
        ref_unique = t;
        ++ref_cnt;
      }
    }

    // 3. Warm is_allowed() after mask cache population
    for (int32_t t = 0; t < V; ++t) {
      check((g.is_allowed(st, t) ? 1u : 0u) == ref[static_cast<size_t>(t)], label);
    }

    // 4. Packed u32 bitmask copy parity (including tail-bit masking when V is not a multiple of 32)
    std::vector<uint32_t> u32(static_cast<size_t>((V + 31) / 32), 0xAAAAAAAAu);
    check(g.copy_allowed_u32(st, u32.data(), V), label);
    for (int32_t t = 0; t < V; ++t) {
      const uint8_t bit = static_cast<uint8_t>((u32[static_cast<size_t>(t >> 5)] >> (t & 31)) & 1u);
      check(bit == ref[static_cast<size_t>(t)], label);
    }
    if ((V & 31) != 0) {
      const uint32_t tail_mask = ~((1u << (V & 31)) - 1u);
      check((u32.back() & tail_mask) == 0u, "copy_allowed_u32 clears padding tail bits");
    }

    // 5. Unique-token fast check parity
    const int32_t got_unique = g.unique_allowed_token(st);
    check(got_unique == (ref_cnt == 1 ? ref_unique : -1), label);
  };

  // A. Strict JSON schema grammar walking ASCII + split UTF-8 Hangul + forced tokens + EOS
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"name":{"type":"string"},"n":{"type":"integer"}},"required":["name","n"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    // Sequence: { "name" : " [ED] [95] [9C] a " , "n" : 1 23 }
    const std::vector<int32_t> seq = {3, 5, 6, 7, 15, 16, 17, 8, 7, 10, 11, 6, 12, 13, 4};
    for (int32_t tid : seq) {
      verify_state_exact(*g, st, "json schema state parity");
      check(g->is_allowed(st, tid), "sequence token allowed");
      st = g->advance(st, tid);
    }
    verify_state_exact(*g, st, "json schema terminal state parity");
    check(g->is_allowed(st, 0), "EOS allowed at JSON end");
    check(g->unique_allowed_token(st) == 0, "unique EOS at JSON end");
  }

  // B. Lazy grammar (kWaiting before trigger, then strict literal special + forced token)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= \"<|lit|>\" \"x\"";
    gs.root = "root";
    gs.trigger = 1;
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "lazy waiting state parity");
    st = g->advance(st, 1);
    verify_state_exact(*g, st, "lazy post-trigger literal special parity");
    check(g->unique_allowed_token(st) == 21, "unique special literal token");
    st = g->advance(st, 21);
    verify_state_exact(*g, st, "lazy post-special parity");
    check(g->unique_allowed_token(st) == 22, "unique 'x' token");
    st = g->advance(st, 22);
    verify_state_exact(*g, st, "lazy terminal state parity");
  }

  // C. Token-element grammar (<[id]> and !<[id]>)
  {
    vx::serve::GrammarSpec gs;
    gs.gbnf = "root ::= <[8]> !<[9]>";
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);
    uint64_t st = g->start();
    verify_state_exact(*g, st, "token-elem <[8]> parity");
    check(g->unique_allowed_token(st) == 8, "unique <[8]> token");
    st = g->advance(st, 8);
    verify_state_exact(*g, st, "token-elem !<[9]> parity");
    check(!g->is_allowed(st, 9) && !g->is_allowed(st, 2) && g->is_allowed(st, 8), "!<[9]> excludes 9 and empty");
  }
}

void test_mode_presets_and_selection_opts() {
  using namespace vx::serve;
  using namespace vx::kern;

  // 1. --mode default: strictly lossless greedy relax=0.0 by default
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && !s.fast_preset && !s.lossless_preset, "default mode preset");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "default mode keeps greedy speculative verification strictly lossless (relax=0)");
  }

  // 2. --mode fast: bundles pf_hi, pf_far, relax=0.30/0.10, individually overridable
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Default && s.fast_preset && s.has_opt_in("pf_hi") &&
              s.has_opt_in("pf_far") && s.has_opt_in("relax"),
          "fast mode injects pf_hi, pf_far, relax opt-ins");
    float rr = 0.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(std::fabs(rr - 0.30f) < 1e-5f && std::fabs(rp - 0.10f) < 1e-5f,
          "fast mode enables default greedy relax (0.30 / 0.10)");
  }
  {
    const std::map<std::string, std::string> opts = {{"mode", "fast"}, {"no-relax", "1"}, {"pf-far-topk", "0"}};
    const Selection s = build_serve_selection(opts);
    check(s.fast_preset && s.has_disable("relax") && s.has_disable("pf_far") && s.pf_far_topk == 0,
          "fast mode respects individual --no-relax and --pf-far-topk 0 overrides");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f && rp == -1.0f, "fast mode with --no-relax disables relax cleanly");
  }

  // 3. --mode lossless: Mode::Exact + lossless_preset=true (admits kcheck_compat lossless formats & dense2 on Ampere!)
  {
    const std::map<std::string, std::string> opts = {{"mode", "lossless"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Exact && s.lossless_preset && !s.fast_preset && !s.has_disable("*/dense2", false),
          "lossless mode sets Exact + lossless_preset and preserves lossless dense2");
    float rr = -1.f, rp = -1.f;
    resolve_serve_relax_defaults(opts, s, rr, rp);
    check(rr == 0.0f, "lossless mode keeps relax=0");
  }

  // 4. --route-tau validation (allowed in default/fast, rejected in exact/lossless/reproducible)
  {
    const std::map<std::string, std::string> opts = {{"mode", "default"}, {"route-tau", "0.04"}};
    const Selection s = build_serve_selection(opts);
    check(std::fabs(s.route_tau - 0.04f) < 1e-5f && s.has_opt_in("route-tau"),
          "--route-tau auto-opts-in route-tau in default mode");
  }
  {
    bool threw = false;
    try {
      (void)build_serve_selection({{"mode", "lossless"}, {"route-tau", "0.04"}});
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw, "--route-tau rejected in lossless mode");
  }
}

void test_v042_jump_forward_and_anthropic_api() {
  // 1) Grammar Jump-Forward (forced_tokens) over multi-token JSON Schema literal keys where unique_allowed_token() == -1
  {
    const std::vector<std::string> vocab = {
        "<|im_end|>",    // 0: special EOS
        "{",             // 1
        "\"",            // 2
        "g",             // 3: prefix of gpuIndex (forces unique_allowed_token == -1!)
        "gpu",           // 4: longest-match part 1
        "Index",         // 5: longest-match part 2
        "\":",           // 6
        " ",             // 7
        "0",             // 8
        "1",             // 9
        "}",             // 10
        ",",             // 11
    };
    auto trie = vx::serve::build_vocab_trie(vocab, {0});
    vx::serve::GrammarSpec gs;
    gs.gbnf = vx::serve::json_schema_to_gbnf(
        R"({"type":"object","properties":{"gpuIndex":{"type":"integer"}},"required":["gpuIndex"],"additionalProperties":false})");
    gs.root = "root";
    gs.end_tokens = {0};
    auto g = vx::serve::make_grammar(gs, trie);

    uint64_t st = g->start();
    // Advance '{' and '"' -> now grammar forces literal bytes `gpuIndex"`!
    st = g->advance(st, 1);  // '{'
    st = g->advance(st, 2);  // '"'
    // Because both "g" (3) and "gpu" (4) are valid prefixes, unique_allowed_token() returns -1,
    // yet forced_tokens() jumps the entire mandatory key + colon (`gpu` + `Index` + `":`) in O(1)!
    check(g->unique_allowed_token(st) == -1, "BPE prefix split causes unique_allowed_token == -1");
    const auto jf = g->forced_tokens(st, 8);
    check(jf.size() == 3 && jf[0] == 4 && jf[1] == 5 && jf[2] == 6,
          "forced_tokens jumps entire mandatory JSON key + colon ('gpu' + 'Index' + '\":')");
    for (int32_t ft : jf) {
      check(g->is_allowed(st, ft), "every jump-forward token is strictly allowed");
      st = g->advance(st, ft);
    }
    // After `":`, integer digits `[0-9]` / optional whitespace branch -> forced_tokens returns empty cleanly
    check(g->forced_tokens(st, 8).empty(), "forced_tokens returns empty at branching integer value state");
  }

  // 2) Anthropic /v1/messages (non-stream, SSE streaming with thinking+text+tool_use, count_tokens, error envelope, HTTP CORS)
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  ScriptedBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  hc.cors_allow_origin = "https://ui.example";
  vx::serve::HttpServer svr(api, hc);
  svr.start();
  httplib::Client cli("127.0.0.1", svr.port());

  // 2a. CORS allows anthropic-version & anthropic-beta
  {
    httplib::Headers h = {{"Origin", "https://ui.example"}};
    auto r = cli.Options("/v1/messages", h);
    check(r && r->status == 204, "OPTIONS /v1/messages CORS 204");
    const std::string ah = r->get_header_value("Access-Control-Allow-Headers");
    check(ah.find("anthropic-version") != std::string::npos && ah.find("anthropic-beta") != std::string::npos,
          "CORS exposes anthropic-version & anthropic-beta");
  }

  // 2b. Missing max_tokens returns Anthropic error envelope
  {
    const std::string bad = json{{"model", "qwen4-35b-a3b"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}}.dump();
    auto r = cli.Post("/v1/messages", bad, "application/json");
    check(r && r->status == 400, "POST /v1/messages missing max_tokens -> 400");
    const json ej = json::parse(r->body);
    check(ej["type"] == "error" && ej["error"]["type"] == "invalid_request_error",
          "Anthropic error envelope format");
  }

  // 2c. POST /v1/messages/count_tokens
  {
    const std::string ct_body = json{
        {"model", "qwen4-35b-a3b"},
        {"system", json::array({json{{"type", "text"}, {"text", "You are helpful."}, {"cache_control", {{"type", "ephemeral"}}}}})},
        {"messages", json::array({json{{"role", "user"}, {"content", "hello world"}}})},
    }.dump();
    auto r = cli.Post("/v1/messages/count_tokens", ct_body, "application/json");
    check(r && r->status == 200, "POST /v1/messages/count_tokens -> 200");
    const json cj = json::parse(r->body);
    check(cj.contains("input_tokens") && cj["input_tokens"].get<int64_t>() > 0,
          "count_tokens returns positive input_tokens");
  }

  // 2d. Non-streaming /v1/messages with thinking + text + tool_use + multi-turn tool_result
  const json anth_tools = json::array({
      json{{"name", "write_file"},
           {"description", "Write file"},
           {"input_schema",
            {{"type", "object"},
             {"properties", {{"path", {{"type", "string"}}}, {"line_count", {{"type", "integer"}}}}},
             {"required", {"path"}}}}},
  });
  const std::string scripted =
      "<think>plan</think>Done!\n<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=line_count>\n3\n</parameter>\n</function>\n</tool_call>";
  auto script_toks = tok.encode(scripted, true);
  script_toks.push_back(tok.data().eos);
  backend.set_script(script_toks);

  const json msg_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 256},
      {"system", json::array({json{{"type", "text"}, {"text", "Be concise."}, {"cache_control", {{"type", "ephemeral"}}}}})},
      {"messages",
       json::array({
           json{{"role", "user"}, {"content", "init"}},
           json{{"role", "assistant"},
                {"content",
                 json::array({json{{"type", "thinking"}, {"thinking", "ok"}},
                              json{{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "write_file"}, {"input", {{"path", "x.py"}}}}})}},
           json{{"role", "user"},
                {"content",
                 json::array({json{{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"content", "ok"}},
                              json{{"type", "text"}, {"text", "next"}}})}},
       })},
      {"tools", anth_tools},
      {"tool_choice", {{"type", "auto"}}},
      {"thinking", {{"type", "enabled"}, {"budget_tokens", 128}}},
      {"temperature", 0},
      {"stream", false},
  };
  {
    auto r = cli.Post("/v1/messages", msg_req.dump(), "application/json");
    check(r && r->status == 200, "POST /v1/messages non-stream -> 200");
    const json aj = json::parse(r->body);
    check(aj["type"] == "message" && aj["role"] == "assistant" && aj["stop_reason"] == "tool_use",
          "Anthropic non-stream type/role/stop_reason");
    check(aj["content"].size() == 3 &&
              aj["content"][0]["type"] == "thinking" && aj["content"][0]["thinking"] == "plan" &&
              aj["content"][1]["type"] == "text" && aj["content"][1]["text"] == "Done!" &&
              aj["content"][2]["type"] == "tool_use" && aj["content"][2]["name"] == "write_file" &&
              aj["content"][2]["input"]["path"] == "a.py" && aj["content"][2]["input"]["line_count"] == 3,
          "Anthropic non-stream thinking + text + tool_use blocks exact");
    check(aj["usage"]["input_tokens"].get<int64_t>() > 0 && aj["usage"]["output_tokens"].get<int64_t>() > 0,
          "Anthropic usage populated");
  }

  // 2e. Streaming SSE /v1/messages emits canonical Anthropic SSE lifecycle
  {
    backend.set_script(script_toks);
    json sreq = msg_req;
    sreq["stream"] = true;
    auto ar = vx::serve::anthropic_messages(api, sreq.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "Anthropic streaming returns queue");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    check(full_sse.find("event: message_start\n") != std::string::npos, "SSE has message_start");
    check(full_sse.find("\"type\":\"thinking_delta\"") != std::string::npos, "SSE has thinking_delta");
    check(full_sse.find("\"type\":\"text_delta\"") != std::string::npos, "SSE has text_delta");
    check(full_sse.find("\"type\":\"tool_use\"") != std::string::npos, "SSE has tool_use block");
    check(full_sse.find("\"type\":\"input_json_delta\"") != std::string::npos, "SSE has input_json_delta");
    check(full_sse.find("event: content_block_stop\n") != std::string::npos, "SSE has content_block_stop");
    check(full_sse.find("event: message_delta\n") != std::string::npos && full_sse.find("\"stop_reason\":\"tool_use\"") != std::string::npos,
          "SSE has message_delta with stop_reason=tool_use");
    check(full_sse.find("event: message_stop\n") != std::string::npos, "SSE has message_stop");
  }

  // 2f. OpenAI API top_nsigma & xtc validation (valid 200 vs invalid 400)
  {
    auto ok_toks = tok.encode("hi", true);
    ok_toks.push_back(tok.data().eos);
    backend.set_script(ok_toks);
    const std::string ok_req = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"top_nsigma", 1.2},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.1},
        {"stream", false},
    }.dump();
    auto r_ok = api.chat(ok_req);
    check(r_ok.reply.status == 200, "OpenAI chat accepts valid top_nsigma + xtc");
    const std::string bad_xtc = json{
        {"model", "qwen4-35b-a3b"},
        {"messages", {{{"role", "user"}, {"content", "hi"}}}},
        {"temperature", 0.9},
        {"xtc_probability", 0.5},
        {"xtc_threshold", 0.9},
        {"stream", false},
    }.dump();
    auto r_bad = api.chat(bad_xtc);
    check(r_bad.reply.status == 400, "OpenAI chat rejects xtc_threshold > 0.5");
  }

  sched.stop();
  svr.stop();
}

void test_v050_m3_hicache_radix_l2_l3() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_v050_m3_hicache";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage usage{};
    std::vector<int32_t> tokens;
    bool on_tokens(const int32_t* t, size_t n) override {
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& u, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      usage = u;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int max_tok = 4) {
    auto sink = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = max_tok;
    gr.sampler.temperature = 0.f;
    gr.seed = 42;
    gr.reuse = true;
    gr.sink = sink;
    sched.submit(std::move(gr));
    sink->wait();
    return sink;
  };

  // Build two distinct 128-token prompts (2 KV pages each at page_tokens=64).
  std::vector<int32_t> pA(128), pB(128), pC(128);
  for (int i = 0; i < 128; ++i) {
    pA[static_cast<size_t>(i)] = 10 + (i % 50);
    pB[static_cast<size_t>(i)] = 100 + (i % 50);
    pC[static_cast<size_t>(i)] = 200 + (i % 50);
  }

  // Phase 1: Tight VRAM KV pool (5 pages total, page_tokens=64) with L2 RAM + L3 NVMe enabled.
  // Running pA (2 pages), pB (2 pages), pC (2 pages) MUST trigger L1->L2 demotion to free VRAM pages,
  // then re-running pA MUST hit L2 Host RAM with 100% prefix reuse (0 prefill tokens) and exact same output!
  std::vector<int32_t> expected_out_A;
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 5;  // Only 5 VRAM pages total -> forces L1->L2 demotion!
    mc.salt = 0x12345678ULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;  // Disable slot parking so every hit goes through Radix HiCache!
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.max_radix_nodes = 16;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA1 = run_one(sched, pA, 4);
    check(rA1->done && rA1->fin == vx::serve::Finish::Length, "M3 phase1 pA1 finishes cleanly");
    check(rA1->usage.reused == 0, "M3 phase1 pA1 starts cold");
    expected_out_A = rA1->tokens;

    auto rB1 = run_one(sched, pB, 4);
    check(rB1->done && rB1->fin == vx::serve::Finish::Length, "M3 phase1 pB1 finishes cleanly");

    auto rC1 = run_one(sched, pC, 4);
    check(rC1->done && rC1->fin == vx::serve::Finish::Length, "M3 phase1 pC1 finishes cleanly under tight VRAM");

    const auto st_after_c = sched.stats();
    check(st_after_c.radix_demotions > 0, "M3 tight VRAM triggered L1->L2 Radix demotion");
    check(st_after_c.radix_disk_writes >= 3, "M3 write-through persisted checkpoints to L3 NVMe dir");

    // Re-run pA: must hit L2 Host RAM with 100% reused prefix and bit-exact output!
    auto rA2 = run_one(sched, pA, 4);
    check(rA2->done && rA2->fin == vx::serve::Finish::Length, "M3 phase1 pA2 finishes cleanly");
    check(rA2->usage.reused == 128, "M3 phase1 pA2 reused 100% of prompt from L2 RAM");
    check(rA2->tokens == expected_out_A, "M3 phase1 pA2 output matches cold run bit-exact");
    check(sched.stats().radix_l2_hits >= 1, "M3 recorded radix_l2_hits >= 1");

    sched.stop();
  }

  // Phase 2: Cold Server Restart Recovery! Fresh Backend + Scheduler pointing to the SAME cache_dir.
  // pA MUST hit L3 NVMe disk cache on the very first request with 0 prefill tokens and exact same output!
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x12345678ULL;  // Same compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 32;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_cold = run_one(sched, pA, 4);
    check(rA_cold->done && rA_cold->fin == vx::serve::Finish::Length, "M3 phase2 cold-restart pA finishes cleanly");
    check(rA_cold->usage.reused == 128, "M3 phase2 cold-restart pA reused 100% of prompt from L3 NVMe");
    check(rA_cold->tokens == expected_out_A, "M3 phase2 cold-restart pA output bit-exact with Phase 1");
    check(sched.stats().radix_l3_hits >= 1, "M3 phase2 recorded radix_l3_hits >= 1");
    check(sched.stats().prefill_tokens == 0, "M3 phase2 ran ZERO prompt prefill tokens on exact L3 hit");

    sched.stop();
  }

  // Phase 3: Compatibility Guard! Different model salt -> stale disk files must be safely ignored.
  {
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 64;
    mc.kv_pool_pages = 8;
    mc.salt = 0x99999999ULL;  // Different compat_hash!
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;

    vx::serve::Scheduler sched(*backend, sc);

    auto rA_diff = run_one(sched, pA, 4);
    check(rA_diff->done && rA_diff->fin == vx::serve::Finish::Length, "M3 phase3 mismatched compat_hash runs cleanly");
    check(rA_diff->usage.reused == 0 && sched.stats().radix_l3_hits == 0,
          "M3 phase3 mismatched compat_hash safely ignored stale L3 files");

    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_v050_m4_async_cpu_overlap() {
  struct SlowOverlapSink final : public vx::serve::Sink {
    bool allow_async = true;
    int cpu_ms_per_batch = 15;
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool saw_tokens_after_done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    std::vector<int32_t> tokens;
    bool supports_async_delivery() const override { return allow_async; }
    bool on_tokens(const int32_t* t, size_t n) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(cpu_ms_per_batch));
      std::lock_guard lk(mu);
      if (done) saw_tokens_after_done = true;
      tokens.insert(tokens.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_mode = [](bool overlap_on, std::vector<int32_t>& out_toks, uint64_t& async_batches) -> double {
    vx::serve::MockConfig mc;
    mc.n_vocab = 256;
    mc.eos = {1};
    mc.max_slots = 2;
    mc.max_context = 256;
    mc.max_rows = 4;
    mc.window_ms = 15.0;  // 15 ms simulated GPU decode window
    mc.salt = 0x55AA55AAULL;
    auto backend = vx::serve::make_mock_backend(mc);

    vx::serve::SchedConfig sc;
    sc.async_overlap = overlap_on;
    sc.reproducible = false;
    vx::serve::Scheduler sched(*backend, sc);

    auto sink = std::make_shared<SlowOverlapSink>();
    sink->allow_async = true;
    sink->cpu_ms_per_batch = 15;

    vx::serve::GenRequest gr;
    gr.prompt = {10, 20, 30, 40, 50, 60, 70, 80};
    gr.max_tokens = 10;
    gr.sampler.temperature = 0.f;
    gr.seed = 77;
    gr.reuse = false;
    gr.sink = sink;

    const auto t0 = std::chrono::steady_clock::now();
    sched.submit(std::move(gr));
    sink->wait();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    check(sink->done && sink->fin == vx::serve::Finish::Length, "M4 request finishes cleanly");
    check(!sink->saw_tokens_after_done, "M4 strict FIFO guarantees on_tokens strictly precedes on_done");
    out_toks = sink->tokens;
    async_batches = sched.stats().async_deliver_batches;
    sched.stop();
    return ms;
  };

  std::vector<int32_t> toks_sync, toks_async;
  uint64_t b_sync = 0, b_async = 0;
  const double ms_sync = run_mode(false, toks_sync, b_sync);
  const double ms_async = run_mode(true, toks_async, b_async);

  check(toks_sync == toks_async && toks_sync.size() == 10, "M4 async overlap produces bit-exact identical tokens");
  check(b_sync == 0 && b_async == 10, "M4 async_deliver_batches tracks overlapped batches accurately");
  check(ms_async < ms_sync * 0.78, "M4 async CPU-GPU overlap measurably accelerates end-to-end latency");
}

void test_v050_m6_lora_and_model_hotswap() {
  // Custom mock backend with hot-scalable LoRA adapter table
  struct LoraMockBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float adapter_scale = 1.0f;
    explicit LoraMockBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 12}};
    }
    std::string lora_json() const override {
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":12}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mcA;
  mcA.n_vocab = tok.n_vocab();
  mcA.eos = {tok.data().eos};
  mcA.max_slots = 4;
  mcA.max_context = 512;
  mcA.max_rows = 4;
  mcA.salt = 101;
  auto bA = std::make_unique<LoraMockBackend>(mcA);
  vx::serve::SchedConfig sc;
  auto sA = std::make_unique<vx::serve::Scheduler>(*bA, sc);
  vx::serve::ApiConfig acA;
  acA.model_id = "model-alpha-v1";
  auto apiA = std::make_unique<vx::serve::Api>(*sA, tok, &tmpl, trie, acA);

  // Model B holder allocated on live swap
  std::unique_ptr<LoraMockBackend> bB;
  std::unique_ptr<vx::serve::Scheduler> sB;
  std::unique_ptr<vx::serve::Api> apiB;

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(*apiA, hc);
  svr.set_swap_handler([&](const std::string& body, std::function<void(vx::serve::Api*)> publish) -> vx::serve::HttpReply {
    const json j = json::parse(body);
    const std::string next_id = j.value("model", "");
    if (next_id.empty()) return vx::serve::HttpReply{400, "application/json", R"({"error":"missing model"})"};
    publish(nullptr);
    sA->stop();
    vx::serve::MockConfig mcB = mcA;
    mcB.salt = 202;
    bB = std::make_unique<LoraMockBackend>(mcB);
    sB = std::make_unique<vx::serve::Scheduler>(*bB, sc);
    vx::serve::ApiConfig acB = acA;
    acB.model_id = next_id;
    apiB = std::make_unique<vx::serve::Api>(*sB, tok, &tmpl, trie, acB);
    publish(apiB.get());
    return vx::serve::HttpReply{200, "application/json", json{{"status", "swapped"}, {"model", next_id}}.dump()};
  });
  svr.start();

  httplib::Client cli("127.0.0.1", svr.port());

  // 1) Verify Model A active + GET /v1/lora + POST /v1/lora live hot-scale
  auto r_m1 = cli.Get("/v1/models");
  check(r_m1 && r_m1->status == 200 && json::parse(r_m1->body)["data"][0]["id"] == "model-alpha-v1",
        "M6 initial model is model-alpha-v1");

  auto r_l1 = cli.Get("/v1/lora");
  check(r_l1 && r_l1->status == 200 && json::parse(r_l1->body)["adapters"][0]["name"] == "coder_v1",
        "M6 GET /v1/lora returns loaded adapters");

  auto r_l2 = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_l2 && r_l2->status == 200 && std::fabs(bA->adapter_scale - 0.25f) < 1e-5f,
        "M6 POST /v1/lora dynamically scales adapter at runtime");

  // 2) Live Model Hot-Swap on the SAME open HTTP port -> model-beta-v2!
  auto r_sw = cli.Post("/v1/models/swap", R"({"model":"model-beta-v2"})", "application/json");
  check(r_sw && r_sw->status == 200 && json::parse(r_sw->body)["status"] == "swapped",
        "M6 POST /v1/models/swap succeeds with 200 OK");

  auto r_m2 = cli.Get("/v1/models");
  check(r_m2 && r_m2->status == 200 && json::parse(r_m2->body)["data"][0]["id"] == "model-beta-v2",
        "M6 GET /v1/models reflects swapped model-beta-v2 on same port");

  auto r_chat = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0})",
                         "application/json");
  check(r_chat && r_chat->status == 200 && json::parse(r_chat->body)["model"] == "model-beta-v2",
        "M6 POST /v1/chat/completions serves cleanly from hot-swapped model-beta-v2");

  // P1 #4 regression: explicit dry_multiplier=0 and repetition_penalty=1.1 in JSON override server ApiConfig defaults cleanly.
  auto r_samp = cli.Post("/v1/chat/completions",
                         R"({"model":"model-beta-v2","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0,"repetition_penalty":1.1,"dry_multiplier":0.0})",
                         "application/json");
  check(r_samp && r_samp->status == 200,
        "POST /v1/chat/completions accepts explicit repetition_penalty and dry_multiplier=0.0");

  if (sB) sB->stop();
  svr.stop();
}

void test_pr48_p0_01_prefix_disk_cache_ownership() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vx_test_pr48_p0_01_pfx_own";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir, ec);

  // Filename grammar checks
  uint64_t parsed_hex = 0;
  check(vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcdef.vxp", &parsed_hex) &&
            parsed_hex == 0x0123456789abcdefULL,
        "P0-01: valid owned filename parses exact 64-bit hex hash");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("other.vxp"),
        "P0-01: rejects unrelated .vxp filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789ABCDEF.vxp"),
        "P0-01: rejects uppercase hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename("vx_pfx_0123456789abcde.vxp"),
        "P0-01: rejects short hex filename");
  check(!vx::serve::PrefixDiskCache::is_owned_cache_filename(".tmp_0123456789abcdef.vxp"),
        "P0-01: rejects temp filename");

  // Unrelated 2 MiB user file with .vxp extension
  const fs::path other_vxp = dir / "other.vxp";
  {
    std::ofstream out(other_vxp, std::ios::binary | std::ios::trunc);
    std::vector<char> payload(2u * 1024u * 1024u, 'U');
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    check(out.good(), "P0-01: created unrelated 2 MiB other.vxp");
  }

  // Collision file with exact vx_pfx_<hash>.vxp name for tokens_colliding, but invalid/non-cache header
  const std::vector<int32_t> tokens_colliding = {11, 22, 33, 44, 55, 66, 77, 88};
  const uint64_t th_coll = vx::serve::PrefixDiskCache::hash_tokens(tokens_colliding, vx::serve::PrefillPath::Existing);
  const std::string fake_content = "NOT_A_VOLTAXCEED_CACHE_FILE_DO_NOT_DELETE_OR_OVERWRITE";
  const fs::path fake_owned_name = dir / std::format("vx_pfx_{:016x}.vxp", th_coll);
  {
    std::ofstream out(fake_owned_name, std::ios::binary | std::ios::trunc);
    out.write(fake_content.data(), static_cast<std::streamsize>(fake_content.size()));
    check(out.good(), "P0-01: created unowned fake vx_pfx_<hex>.vxp");
  }

  // Tight cap (1024 bytes): would immediately delete other.vxp (2 MiB) & fake_owned_name if unguarded!
  vx::serve::PrefixDiskCache cache(dir.string(), 1024);
  check(!cache.verify_owned_cache_file(other_vxp), "P0-01: other.vxp fails ownership verification");
  check(!cache.verify_owned_cache_file(fake_owned_name), "P0-01: fake vx_pfx_<hex>.vxp fails ownership verification");

  // 1) save() colliding with an unowned file at the target path MUST refuse to overwrite/delete it
  const std::vector<uint8_t> small_blob(128, 0xAB);
  const std::string coll_res = cache.save(0xCAFEBABEULL, tokens_colliding, vx::serve::PrefillPath::Existing, {}, false, small_blob);
  check(coll_res.empty(), "P0-01: save() refuses to overwrite unowned file at target path");
  check(fs::exists(fake_owned_name, ec), "P0-01: unowned fake vx_pfx_<hex>.vxp still exists after colliding save()");
  {
    std::ifstream in(fake_owned_name, std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    check(got == fake_content, "P0-01: unowned fake vx_pfx_<hex>.vxp content untouched");
  }

  // 2) Saving real cache entries triggers prune_lru(), which evicts ONLY old owned cache files, NEVER other.vxp or fake_owned_name
  const std::vector<int32_t> t1 = {1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<int32_t> t2 = {9, 10, 11, 12, 13, 14, 15, 16};
  const std::vector<uint8_t> blob600(600, 0x33);
  const std::string p1 = cache.save(0xCAFEBABEULL, t1, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p1.empty() && fs::exists(p1, ec), "P0-01: first owned cache file saved");
  check(cache.verify_owned_cache_file(p1), "P0-01: first owned cache file passes verify_owned_cache_file");

  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const std::string p2 = cache.save(0xCAFEBABEULL, t2, vx::serve::PrefillPath::Existing, {}, false, blob600);
  check(!p2.empty() && fs::exists(p2, ec), "P0-01: second owned cache file saved");
  check(!fs::exists(p1, ec), "P0-01: prune_lru evicted older owned cache file exceeding 1024-byte cap");
  check(fs::exists(other_vxp, ec) && fs::file_size(other_vxp, ec) == 2u * 1024u * 1024u,
        "P0-01: prune_lru NEVER deleted unrelated 2 MiB other.vxp");
  check(fs::exists(fake_owned_name, ec) && fs::file_size(fake_owned_name, ec) == fake_content.size(),
        "P0-01: prune_lru NEVER deleted fake vx_pfx_<hex>.vxp with invalid header");

  // 3) scan() ignores both unowned files and returns only valid owned file p2
  const auto scanned = cache.scan(0xCAFEBABEULL);
  check(scanned.size() == 1 && scanned[0].tokens == t2, "P0-01: scan() returns only verified owned cache file");

  // 4) No leftover temp files from refused save()
  for (const auto& de : fs::directory_iterator(dir, ec)) {
    const std::string fn = de.path().filename().string();
    check(fn.rfind(".tmp_", 0) != 0, "P0-01: no leftover .tmp_* files after refused save");
  }

  fs::remove_all(dir, ec);
}

void test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_03_noreuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 32;
  mc.salt = 0x4803ULL;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 16;
  sc.max_snapshots = 8;
  sc.park_slots = 2;
  sc.radix_cache = true;
  sc.hicache_ram_mb = 32;
  sc.prefix_cache_dir = cache_dir.string();
  sc.prefix_cache_max_gb = 1.0;

  vx::serve::Scheduler sched(*backend, sc);

  std::vector<int32_t> secret_prompt(96);
  for (int i = 0; i < 96; ++i) secret_prompt[static_cast<size_t>(i)] = 20 + i;

  auto s1 = std::make_shared<DoneSink>();
  {
    vx::serve::GenRequest req;
    req.prompt = secret_prompt;
    req.max_tokens = 4;
    req.sampler.temperature = 0.0f;
    req.seed = 1;
    req.reuse = false;
    req.shared_prefix = 64;
    req.sink = s1;
    sched.submit(std::move(req));
  }
  s1->wait();
  check(s1->done && s1->fin == vx::serve::Finish::Length, "P1-03: no-reuse request finishes cleanly");

  const auto st = sched.stats();
  check(st.radix_nodes == 0 && st.radix_disk_writes == 0 && st.snapshots == 0 && st.snapshots_held == 0 && st.parked == 0,
        "P1-03: reuse=false request with shared_prefix>0 creates ZERO radix nodes, ZERO snapshots, ZERO disk writes");

  size_t vxp_files = 0;
  if (fs::exists(cache_dir, ec)) {
    for (const auto& de : fs::directory_iterator(cache_dir, ec)) {
      if (de.path().extension() == ".vxp") ++vxp_files;
    }
  }
  check(vxp_files == 0, "P1-03: no .vxp files written to prefix_cache_dir for reuse=false request");

  {
    vx::serve::MockConfig mc2 = mc;
    mc2.window_ms = 20.0;
    auto b2 = vx::serve::make_mock_backend(mc2);
    vx::serve::SchedConfig sc2 = sc;
    sc2.prefix_cache_dir.clear();
    vx::serve::Scheduler sched2(*b2, sc2);

    std::vector<int32_t> p_no_reuse(96), p_reuse(96);
    for (int i = 0; i < 64; ++i) p_no_reuse[static_cast<size_t>(i)] = p_reuse[static_cast<size_t>(i)] = 30 + i;
    for (int i = 64; i < 96; ++i) {
      p_no_reuse[static_cast<size_t>(i)] = 200 + i;
      p_reuse[static_cast<size_t>(i)] = 300 + i;
    }
    auto sa = std::make_shared<DoneSink>();
    auto sb = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rA;
      rA.prompt = p_no_reuse;
      rA.max_tokens = 6;
      rA.reuse = false;
      rA.shared_prefix = 0;
      rA.sink = sa;
      sched2.submit(std::move(rA));
    }
    {
      vx::serve::GenRequest rB;
      rB.prompt = p_reuse;
      rB.max_tokens = 2;
      rB.reuse = true;
      rB.shared_prefix = 0;
      rB.sink = sb;
      sched2.submit(std::move(rB));
    }
    sa->wait();
    sb->wait();
    std::vector<int32_t> p_probe = p_no_reuse;
    p_probe[64] = 450;
    auto sc_sink = std::make_shared<DoneSink>();
    {
      vx::serve::GenRequest rC;
      rC.prompt = p_probe;
      rC.max_tokens = 2;
      rC.reuse = true;
      rC.sink = sc_sink;
      sched2.submit(std::move(rC));
    }
    sc_sink->wait();
    check(sc_sink->done && sc_sink->u.reuse_kind != "shared",
          "P1-03: reuse=false request prompt was never snapshotted as shared LCP for another request");
    sched2.stop();
  }

  sched.stop();
  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_05_l3_promotion_respects_ram_cap() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_p1_05_ramcap";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);

  struct SizedHiCacheBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    uint64_t l2_bytes_per_prefix = 0;
    mutable std::mutex mu;
    std::set<vx::serve::PrefixId> l2_pids;
    SizedHiCacheBackend(const vx::serve::MockConfig& mc, uint64_t per_l2_bytes)
        : inner(vx::serve::make_mock_backend(mc)), l2_bytes_per_prefix(per_l2_bytes) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override { return inner->save_prefix(slot); }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      {
        std::lock_guard lk(mu);
        l2_pids.erase(id);
      }
      inner->drop_prefix(id);
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      std::lock_guard lk(mu);
      if (id < 0) return static_cast<uint64_t>(l2_pids.size()) * l2_bytes_per_prefix;
      return l2_pids.count(id) ? l2_bytes_per_prefix : 0ULL;
    }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_compat_hash() const override { return inner->prefix_compat_hash(); }
    std::vector<uint8_t> export_prefix_blob(vx::serve::PrefixId id) override { return inner->export_prefix_blob(id); }
    vx::serve::PrefixId import_prefix_blob(const uint8_t* data, size_t n) override {
      const auto id = inner->import_prefix_blob(data, n);
      if (id >= 0) {
        std::lock_guard lk(mu);
        l2_pids.insert(id);
      }
      return id;
    }
  };

  struct SyncSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  auto run_one = [](vx::serve::Scheduler& s, const std::vector<int32_t>& prompt) {
    auto sk = std::make_shared<SyncSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.sampler.temperature = 0.0f;
    gr.seed = 7;
    gr.reuse = true;
    gr.sink = sk;
    s.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> pA(64), pB(64), pC(64);
  for (int i = 0; i < 64; ++i) {
    pA[static_cast<size_t>(i)] = 10 + i;
    pB[static_cast<size_t>(i)] = 100 + i;
    pC[static_cast<size_t>(i)] = 200 + i;
  }

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 256;
  mc.max_rows = 4;
  mc.page_tokens = 64;
  mc.kv_pool_pages = 8;
  mc.salt = 0x4805ULL;

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 16;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    check(run_one(sched, pA)->done, "P1-05: seed pA");
    check(run_one(sched, pB)->done, "P1-05: seed pB");
    check(run_one(sched, pC)->done, "P1-05: seed pC");
    check(sched.stats().radix_disk_writes >= 3, "P1-05: persisted 3 L3 entries");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 2ULL * 1024ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    auto r = run_one(sched, pA);
    check(r->done && r->u.reused == 64, "P1-05A: oversized L3 entry still restores cleanly");
    const auto st = sched.stats();
    check(st.radix_l3_hits >= 1, "P1-05A: recorded L3 hit");
    check(st.radix_l2_nodes == 0 && b.prefix_host_bytes() == 0,
          "P1-05A: oversized L3 checkpoint was NOT retained in L2 RAM (temp pid dropped)");
    sched.stop();
  }

  {
    SizedHiCacheBackend b(mc, 600ULL * 1024ULL);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.hicache_ram_mb = 1;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(b, sc);
    for (const auto* prm : {&pA, &pB, &pC}) {
      auto r = run_one(sched, *prm);
      check(r->done && r->u.reused == 64, "P1-05B: L3 hit restores cleanly");
      check(b.prefix_host_bytes() <= 1024ULL * 1024ULL,
            "P1-05B: L2 RAM usage stays strictly <= hicache_ram_mb (1 MiB) after every L3->L2 promotion");
    }
    const auto st = sched.stats();
    check(st.radix_l3_hits == 3, "P1-05B: all 3 cold prompts hit L3");
    check(st.radix_l2_nodes <= 1 && st.radix_l3_nodes >= 2,
          "P1-05B: trim_radix_cache demoted evicted L2 entries back to L3");
    sched.stop();
  }

  fs::remove_all(cache_dir, ec);
}

void test_pr48_p1_08_lora_conflict_while_active() {
  struct ActiveLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    int32_t eos_id = 0;
    mutable std::mutex lora_mu;
    float adapter_scale = 1.0f;
    std::mutex gate_mu;
    std::condition_variable gate_cv;
    bool in_decode = false;
    std::atomic<bool> allow_finish{false};
    ActiveLoraBackend(const vx::serve::MockConfig& mc, int32_t eos)
        : inner(vx::serve::make_mock_backend(mc)), eos_id(eos) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      {
        std::lock_guard lk(gate_mu);
        in_decode = true;
      }
      gate_cv.notify_all();
      if (!allow_finish.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        for (auto& it : items) {
          it.out = {static_cast<int32_t>('a')};
        }
        return;
      }
      for (auto& it : items) {
        it.out = {eos_id};
      }
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override {
      std::lock_guard lk(lora_mu);
      return {vx::serve::LoraAdapterState{"coder_v1", "", adapter_scale, 16.0f, 4}};
    }
    std::string lora_json() const override {
      std::lock_guard lk(lora_mu);
      return std::string("{\"adapters\":[{\"index\":0,\"name\":\"coder_v1\",\"scale\":") +
             std::to_string(adapter_scale) + ",\"alpha\":16,\"tensors\":4}]}";
    }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      std::lock_guard lk(lora_mu);
      if (name_or_idx == "0" || name_or_idx == "coder_v1") {
        adapter_scale = scale;
        return true;
      }
      return false;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.salt = 4808;
  auto b = std::make_unique<ActiveLoraBackend>(mc, tok.data().eos);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "lora-busy-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  vx::serve::HttpConfig hc;
  hc.host = "127.0.0.1";
  hc.port = 0;
  vx::serve::HttpServer svr(api, hc);
  svr.start();

  std::thread req_th([&] {
    httplib::Client c_req("127.0.0.1", svr.port());
    auto r = c_req.Post("/v1/chat/completions",
                        R"({"model":"lora-busy-model","messages":[{"role":"user","content":"hello"}],"max_tokens":200,"temperature":0})",
                        "application/json");
    check(r && r->status == 200, "P1-08: active request completes cleanly after release");
  });

  {
    std::unique_lock lk(b->gate_mu);
    check(b->gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return b->in_decode; }),
          "P1-08: request entered active decode");
  }

  httplib::Client cli("127.0.0.1", svr.port());
  auto r_busy = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_busy && r_busy->status == 409, "P1-08: POST /v1/lora returns 409 Conflict while request is active");

  b->allow_finish.store(true, std::memory_order_release);
  req_th.join();

  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 1.0f) < 1e-6f, "P1-08: LoRA scale remained unchanged after 409 Conflict");
  }

  auto r_ok = cli.Post("/v1/lora", R"({"name":"coder_v1","scale":0.25})", "application/json");
  check(r_ok && r_ok->status == 200, "P1-08: POST /v1/lora succeeds with 200 once idle");
  {
    std::lock_guard lk(b->lora_mu);
    check(std::fabs(b->adapter_scale - 0.25f) < 1e-6f, "P1-08: LoRA scale updated cleanly once idle");
  }
  const auto r_get = cli.Get("/v1/lora");
  check(r_get && r_get->status == 200 && std::fabs(json::parse(r_get->body)["adapters"][0]["scale"].get<double>() - 0.25) < 1e-5,
        "P1-09: GET /v1/lora reflects updated cached snapshot");

  sched.stop();
  svr.stop();
}

void test_pr48_p1_12_draft_explicit_zero() {
  struct InspectDraftBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<int> max_seen_draft_nodes{0};
    explicit InspectDraftBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      for (const auto& it : items) {
        int cur = max_seen_draft_nodes.load();
        while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
      }
      inner->decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
      std::lock_guard lk(mu);
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(5), [&] { return done; });
    }
  };

  struct AllowAllGrammar final : public vx::spec::Grammar {
    int32_t v = 64;
    uint64_t start() const override { return 0; }
    void allowed(uint64_t, std::vector<uint8_t>& ok) const override { ok.assign(static_cast<size_t>(v), 1u); }
    uint64_t advance(uint64_t s, int32_t) const override { return s; }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 64;
  mc.eos = {1};
  mc.max_slots = 2;
  mc.max_context = 128;
  mc.max_rows = 16;

  auto run_case = [&](bool draft_explicit, bool with_grammar) -> int {
    InspectDraftBackend b(mc);
    vx::serve::SchedConfig sc;
    sc.policy.max_nodes = 0;
    sc.policy.max_depth = 1;
    sc.draft_explicit = draft_explicit;
    sc.reproducible = false;
    vx::serve::Scheduler sched(b, sc);
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest req;
    req.prompt = {5, 6, 7, 8};
    req.max_tokens = 4;
    req.draft_nodes = -1;
    if (with_grammar) req.sampler.grammar = std::make_shared<AllowAllGrammar>();
    req.sink = sk;
    sched.submit(std::move(req));
    sk->wait();
    check(sk->done, "P1-12: request completes");
    sched.stop();
    return b.max_seen_draft_nodes.load();
  };

  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/false) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 without grammar (blocks suffix auto-draft)");
  check(run_case(/*draft_explicit=*/true, /*with_grammar=*/true) == 0,
        "P1-12: explicit --draft 0 keeps draft_nodes == 0 with grammar (blocks grammar-jump auto-draft)");
  check(run_case(/*draft_explicit=*/false, /*with_grammar=*/true) > 0,
        "P1-12: implicit max_nodes == 0 (no explicit --draft) still permits grammar-jump auto-draft");
}

void test_pr48_p1_15_anthropic_stream_input_and_cache_tokens() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 16;
  mc.kv_pool_pages = 32;
  mc.salt = 4815;
  auto backend = vx::serve::make_mock_backend(mc);

  vx::serve::SchedConfig sc;
  sc.min_reuse_tokens = 8;
  sc.radix_cache = true;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*backend, sc);

  vx::serve::ApiConfig ac;
  ac.model_id = "qwen4-35b-a3b";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json base_req = {
      {"model", "qwen4-35b-a3b"},
      {"max_tokens", 5},
      {"system", "You are a concise assistant that follows instructions carefully."},
      {"messages", json::array({json{{"role", "user"}, {"content", "Explain prefix caching briefly in one sentence."}}})},
      {"temperature", 0},
  };

  auto parse_anth_sse = [](const std::string& sse, json& msg_start_out, json& msg_delta_out, bool& saw_error) {
    msg_start_out = json();
    msg_delta_out = json();
    saw_error = false;
    size_t pos = 0;
    while (pos < sse.size()) {
      size_t end = sse.find("\n\n", pos);
      if (end == std::string::npos) end = sse.size();
      const std::string frame = sse.substr(pos, end - pos);
      pos = (end < sse.size()) ? (end + 2) : sse.size();
      std::string ev_name, data_str;
      size_t lp = 0;
      while (lp < frame.size()) {
        size_t le = frame.find('\n', lp);
        if (le == std::string::npos) le = frame.size();
        const std::string line = frame.substr(lp, le - lp);
        lp = (le < frame.size()) ? (le + 1) : frame.size();
        if (line.rfind("event: ", 0) == 0) ev_name = line.substr(7);
        else if (line.rfind("data: ", 0) == 0) data_str = line.substr(6);
      }
      if (ev_name == "message_start" && !data_str.empty()) msg_start_out = json::parse(data_str);
      else if (ev_name == "message_delta" && !data_str.empty()) msg_delta_out = json::parse(data_str);
      else if (ev_name == "error") saw_error = true;
    }
  };

  auto run_stream = [&](const json& req_j, json& ms, json& md, bool& saw_err) {
    auto ar = vx::serve::anthropic_messages(api, req_j.dump(), "qwen4-35b-a3b");
    check(ar.stream != nullptr, "P1-15: Anthropic stream created");
    std::string full_sse;
    for (;;) {
      std::string ev;
      bool to = false;
      if (!ar.stream->pop(ev, 5000, to)) {
        check(!to, "P1-15: Anthropic stream timed out");
        break;
      }
      full_sse += ar.sse_chunk(ev);
      if (ev == "[DONE]") break;
    }
    parse_anth_sse(full_sse, ms, md, saw_err);
  };

  json req_ns = base_req;
  req_ns["stream"] = false;
  auto ns_res = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
  check(ns_res.reply.status == 200, "P1-15: non-streaming request succeeds");
  const json ns_j = json::parse(ns_res.reply.body);
  const int64_t expected_in = ns_j["usage"]["input_tokens"].get<int64_t>();
  check(expected_in > 0 && ns_j["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
        "P1-15: cold non-streaming reports full uncached input_tokens and 0 cache_read_input_tokens");

  {
    json req_cold = base_req;
    req_cold["messages"] = json::array({json{{"role", "user"}, {"content", "Cold prompt with different content."}}});
    req_cold["stream"] = true;
    req_cold["vx_reuse"] = false;
    json ct_req = req_cold;
    const auto ct_rep = vx::serve::anthropic_count_tokens(api, ct_req.dump(), "qwen4-35b-a3b");
    check(ct_rep.status == 200, "P1-15: count_tokens succeeds");
    const int64_t cold_in = json::parse(ct_rep.body)["input_tokens"].get<int64_t>();

    json ms, md;
    bool saw_err = false;
    run_stream(req_cold, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: cold stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == cold_in && cold_in > 0,
          "P1-15: cold stream message_start reports exact non-zero input_tokens");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == 0,
          "P1-15: cold stream message_start reports 0 cache_read_input_tokens");
    check(md["usage"]["input_tokens"].get<int64_t>() == cold_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: cold stream message_delta reports exact input_tokens and output_tokens");
  }

  {
    // Warm non-streaming cache hit: input_tokens is uncached portion (0), cache_read_input_tokens is expected_in (no double-count).
    auto ns_warm = vx::serve::anthropic_messages(api, req_ns.dump(), "qwen4-35b-a3b");
    check(ns_warm.reply.status == 200, "P1-15: warm non-streaming request succeeds");
    const json nsw_j = json::parse(ns_warm.reply.body);
    check(nsw_j["usage"]["input_tokens"].get<int64_t>() == 0 &&
              nsw_j["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm non-streaming separates uncached input_tokens (0) from cache_read_input_tokens");
  }

  {
    json req_warm = base_req;
    req_warm["stream"] = true;
    json ms, md;
    bool saw_err = false;
    run_stream(req_warm, ms, md, saw_err);
    check(!saw_err && ms.is_object() && md.is_object(), "P1-15: warm stream emits message_start and message_delta");
    check(ms["message"]["usage"]["input_tokens"].get<int64_t>() == 0,
          "P1-15: warm stream message_start separates uncached input_tokens (0) on full cache hit");
    check(ms["message"]["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in,
          "P1-15: warm stream message_start reports exact cache_read_input_tokens on cache hit");
    check(md["usage"]["input_tokens"].get<int64_t>() == 0 &&
              md["usage"]["cache_read_input_tokens"].get<int64_t>() == expected_in &&
              md["usage"]["output_tokens"].get<int64_t>() > 0,
          "P1-15: warm stream message_delta separates uncached input_tokens from cache_read_input_tokens");
  }

  {
    json req_huge = base_req;
    req_huge["stream"] = true;
    req_huge["messages"] = json::array({json{{"role", "user"}, {"content", std::string(1024, 'a')}}});
    json ms, md;
    bool saw_err = false;
    run_stream(req_huge, ms, md, saw_err);
    check(saw_err && ms.is_null(), "P1-15: admission error emits error event without spurious message_start");
  }

  sched.stop();
}

void test_pr48_r2_l1_to_l2_eviction_respects_ram_cap() {
  struct SizedPrefixBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    vx::serve::BackendInfo bi;
    uint64_t demoted_bytes_each = 2ULL << 20;
    std::map<vx::serve::PrefixId, bool> on_host_map;
    uint64_t peak_host_bytes = 0;
    explicit SizedPrefixBackend(const vx::serve::MockConfig& mc, uint64_t demoted_b, bool zero_kv_bpt = false)
        : inner(vx::serve::make_mock_backend(mc)), bi(inner->info()), demoted_bytes_each(demoted_b) {
      if (zero_kv_bpt) bi.kv_bytes_per_token = 0;
    }
    void update_peak() {
      const uint64_t cur = prefix_host_bytes(-1);
      if (cur > peak_host_bytes) peak_host_bytes = cur;
    }
    const vx::serve::BackendInfo& info() const override { return bi; }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    void set_kv_evict_callback(std::function<int(int)> cb) override { inner->set_kv_evict_callback(std::move(cb)); }
    int kv_total_pages() const override { return inner->kv_total_pages(); }
    int kv_free_pages() const override { return inner->kv_free_pages(); }
    int kv_pages_needed(int slot, size_t cur_len, size_t add_len) const override {
      return inner->kv_pages_needed(slot, cur_len, add_len);
    }
    vx::serve::PrefixId save_prefix(int slot) override {
      const auto id = inner->save_prefix(slot);
      if (id >= 0) {
        on_host_map[id] = false;
        update_peak();
      }
      return id;
    }
    bool restore_prefix(vx::serve::PrefixId id, int slot) override { return inner->restore_prefix(id, slot); }
    void drop_prefix(vx::serve::PrefixId id) override {
      on_host_map.erase(id);
      inner->drop_prefix(id);
      update_peak();
    }
    int prefix_position(vx::serve::PrefixId id) const override { return inner->prefix_position(id); }
    bool demote_prefix_to_ram(vx::serve::PrefixId id) override {
      const bool ok = inner->demote_prefix_to_ram(id);
      if (ok) {
        on_host_map[id] = true;
        update_peak();
      }
      return ok;
    }
    bool prefix_in_ram(vx::serve::PrefixId id) const override { return inner->prefix_in_ram(id); }
    uint64_t prefix_host_bytes(vx::serve::PrefixId id = -1) const override {
      if (id >= 0) {
        auto it = on_host_map.find(id);
        if (it == on_host_map.end()) return 0;
        return it->second ? demoted_bytes_each : 64ull;
      }
      uint64_t total = 0;
      for (const auto& [k, h] : on_host_map) {
        (void)k;
        total += h ? demoted_bytes_each : 64ull;
      }
      return total;
    }
    uint64_t prefix_demoted_bytes(vx::serve::PrefixId id) const override {
      return on_host_map.count(id) ? demoted_bytes_each : 0ull;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4824;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 2ULL << 20);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    json r1 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(70, 'A')}}})},
               {"max_tokens", 2},
               {"temperature", 0}};
    check(api.chat(r1.dump()).reply.status == 200, "R2 #4A: first request caches L1 radix prefix");
    json r2 = {{"model", "r2-ram-cap-a"},
               {"messages", json::array({{{"role", "user"}, {"content", std::string(80, 'B')}}})},
               {"max_tokens", 2},
               {"temperature", 0},
               {"vx_reuse", false}};
    check(api.chat(r2.dump()).reply.status == 200, "R2 #4A: second vx_reuse=false request forces VRAM eviction");
    const auto st = sched.stats();
    check(st.radix_l2_nodes == 0 && b->prefix_host_bytes() <= (1ULL << 20),
          "R2 #4A: oversized L1 checkpoint must not exceed 1 MiB RAM cap after VRAM-pressure eviction");
    sched.stop();
  }

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.eos_after = 2;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4825;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-ram-cap-b";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    for (char ch : {'X', 'Y', 'Z'}) {
      json r = {{"model", "r2-ram-cap-b"},
                {"messages", json::array({{{"role", "user"}, {"content", std::string(72, ch)}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_reuse", ch != 'Z'}};
      check(api.chat(r.dump()).reply.status == 200, "R2 #4B: request succeeds under tight KV pool");
    }
    const auto st = sched.stats();
    check(st.radix_l2_nodes <= 1 && b->prefix_host_bytes() <= (1ULL << 20) && b->peak_host_bytes <= (1ULL << 20),
          "R2 #4B: repeated VRAM-pressure L1->L2 demotions must trim L2 and keep peak RAM <= 1 MiB");
    sched.stop();
  }

  {
    struct DoneSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      vx::serve::Finish fin = vx::serve::Finish::None;
      bool on_tokens(const int32_t*, size_t) override { return true; }
      void on_done(vx::serve::Finish f, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        fin = f;
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };
    vx::serve::MockConfig mc;
    mc.n_vocab = 512;
    mc.eos = {1};
    mc.eos_after = 1;
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.page_tokens = 16;
    mc.kv_pool_pages = 8;
    mc.salt = 4833;
    auto b = std::make_unique<SizedPrefixBackend>(mc, 600ULL << 10, /*zero_kv_bpt=*/true);
    vx::serve::SchedConfig sc;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 16;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.hicache_ram_mb = 1;
    vx::serve::Scheduler sched(*b, sc);

    auto run_raw = [&](const std::vector<int32_t>& prompt, bool reuse) {
      auto sk = std::make_shared<DoneSink>();
      vx::serve::GenRequest gr;
      gr.prompt = prompt;
      gr.max_tokens = 1;
      gr.sampler.temperature = 0.0f;
      gr.seed = 9;
      gr.reuse = reuse;
      gr.sink = sk;
      sched.submit(std::move(gr));
      sk->wait();
      return sk;
    };

    for (int k = 0; k < 3; ++k) {
      std::vector<int32_t> p(32);
      for (int i = 0; i < 32; ++i) p[static_cast<size_t>(i)] = 20 + k * 100 + i;
      auto sk = run_raw(p, /*reuse=*/true);
      check(sk->done && sk->fin != vx::serve::Finish::Error, "R3 P1-03: seed L1 checkpoint succeeds");
    }
    const auto stats_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_pre = sched.stats();
    while (st_pre.radix_nodes < 3 && std::chrono::steady_clock::now() < stats_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_pre = sched.stats();
    }
    check(st_pre.radix_nodes == 3 && st_pre.radix_l2_nodes == 0,
          "R3 P1-03: all 3 distinct 2-page checkpoints reside in L1 before single-call burst eviction");

    std::vector<int32_t> p_burst(112);
    for (int i = 0; i < 112; ++i) p_burst[static_cast<size_t>(i)] = 350 + (i % 100);
    auto sk_burst = run_raw(p_burst, /*reuse=*/false);
    check(sk_burst->done && sk_burst->fin != vx::serve::Finish::Error,
          "R3 P1-03: 112-token 7-page burst request succeeds after single-call multi-leaf eviction");
    const auto st_post = sched.stats();
    check(b->peak_host_bytes <= (1ULL << 20),
          "R3 P1-03: peak L2 RAM NEVER spiked above 1 MiB during single-call multi-leaf L1->L2 demotion");
    check(b->prefix_host_bytes() <= (1ULL << 20) && st_post.radix_l2_nodes <= 1 && st_post.radix_demotions >= 1,
          "R3 P1-03: final L2 RAM stays <= 1 MiB with <= 1 retained L2 checkpoint");
    sched.stop();
  }
}

void test_pr48_r2_atomic_lora_batch_and_multireplica() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  {
    vx::serve::MockConfig mc;
    mc.n_vocab = tok.n_vocab();
    mc.eos = {tok.data().eos};
    mc.max_slots = 4;
    mc.max_context = 512;
    mc.max_rows = 4;
    mc.lora_adapters = {
        vx::serve::LoraAdapterState{"adapter_a", "", 1.0f, 16.0f, 8},
        vx::serve::LoraAdapterState{"adapter_b", "", 0.5f, 16.0f, 8},
    };
    auto b0 = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    vx::serve::ApiConfig ac;
    ac.model_id = "r2-lora-a";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0},{"name":"missing","scale":1}]})");
    check(rep.status == 404, "R2 #9A: invalid second adapter in batch returns 404");
    const auto st = sched.lora_adapters_state();
    check(st.size() == 2 && std::fabs(st[0].scale - 1.0f) < 1e-6f && std::fabs(st[1].scale - 0.5f) < 1e-6f,
          "R2 #9A: adapter 0 scale remains 1.0 (zero partial mutation on failed multi-adapter batch)");
    const auto ok_rep = api.lora_update(R"({"adapters":[{"index":0,"scale":0.25},{"name":"adapter_b","scale":0.75}]})");
    check(ok_rep.status == 200, "R2 #9A: valid multi-adapter batch returns 200");
    const auto st2 = sched.lora_adapters_state();
    check(st2.size() == 2 && std::fabs(st2[0].scale - 0.25f) < 1e-6f && std::fabs(st2[1].scale - 0.75f) < 1e-6f,
          "R2 #9A: valid multi-adapter batch updates both adapters");
    sched.stop();
  }

  {
    std::atomic<bool> fail_rep1{true};
    vx::serve::MockConfig mc0;
    mc0.n_vocab = tok.n_vocab();
    mc0.eos = {tok.data().eos};
    mc0.max_slots = 4;
    mc0.max_context = 512;
    mc0.max_rows = 4;
    mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
    vx::serve::MockConfig mc1 = mc0;
    mc1.lora_scale_hook = [&](const std::string&, float) { return !fail_rep1.load(std::memory_order_acquire); };
    auto b0 = vx::serve::make_mock_backend(mc0);
    auto b1 = vx::serve::make_mock_backend(mc1);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"0", 0.0f}});
    check(st != vx::serve::LoraScaleStatus::Ok, "R2 #9B: replica 1 failure rejects batch");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R2 #9B: replica 0 rolled back cleanly so both replicas retain scale=1.0");
    fail_rep1.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.3f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.3f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.3f) < 1e-6f,
          "R2 #9B: subsequent batch updates both replicas atomically to 0.3");
    sched.stop();
  }
}

void test_pr48_r2_ko_en_penalty_force_propagation() {
  check(vx::spec::is_embedded_drafter_spec("@embedded") && vx::spec::is_embedded_drafter_spec("embedded") &&
            !vx::spec::is_embedded_drafter_spec("mtp.vxd") && !vx::spec::is_embedded_drafter_spec(""),
        "R2 #1: is_embedded_drafter_spec distinguishes @embedded/embedded from file paths");

  struct ForceCaptureBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    float last_pf_ov = -99.f;
    bool last_pf_force = false;
    float last_lg_ov = -99.f;
    bool last_lg_force = false;
    explicit ForceCaptureBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      for (const auto& it : items) {
        last_pf_ov = it.ko_en_penalty_override;
        last_pf_force = it.ko_en_penalty_force;
      }
      inner->prefill(items);
    }
    bool apply_first_token_lang_guard(int slot, const std::vector<int32_t>& prompt,
                                      bool has_grammar, std::vector<float>& logits,
                                      bool has_tools = false,
                                      float ko_en_penalty_override = -1.f,
                                      bool ko_en_penalty_force = false) override {
      last_lg_ov = ko_en_penalty_override;
      last_lg_force = ko_en_penalty_force;
      return inner->apply_first_token_lang_guard(slot, prompt, has_grammar, logits, has_tools,
                                                 ko_en_penalty_override, ko_en_penalty_force);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);
  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  auto b = std::make_unique<ForceCaptureBackend>(mc);
  vx::serve::SchedConfig sc;
  sc.radix_cache = false;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(*b, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "r2-force-model";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello world"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", "force:3.0"}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: string vx_ko_en_penalty='force:3.0' succeeds");
    check(std::fabs(b->last_lg_ov - 3.0f) < 1e-5f && b->last_lg_force &&
              std::fabs(b->last_pf_ov - 3.0f) < 1e-5f && b->last_pf_force,
          "R2 #10: string 'force:3.0' propagates override=3.0 and force=true to prefill & first-token guard");
  }
  {
    b->last_lg_ov = -99.f;
    b->last_lg_force = false;
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello again"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5},
                {"vx_ko_en_penalty_force", true}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: numeric + vx_ko_en_penalty_force=true succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && b->last_lg_force && b->last_pf_force,
          "R2 #10: numeric + vx_ko_en_penalty_force=true propagates override=2.5 and force=true");
  }
  {
    json req = {{"model", "r2-force-model"},
                {"messages", json::array({{{"role", "user"}, {"content", "Hello plain"}}})},
                {"max_tokens", 2},
                {"temperature", 0},
                {"vx_ko_en_penalty", 2.5}};
    check(api.chat(req.dump()).reply.status == 200, "R2 #10: plain numeric vx_ko_en_penalty succeeds");
    check(std::fabs(b->last_lg_ov - 2.5f) < 1e-5f && !b->last_lg_force && !b->last_pf_force,
          "R2 #10: plain numeric vx_ko_en_penalty leaves force=false");
  }
  {
    json areq = {{"model", "r2-force-model"},
                 {"max_tokens", 2},
                 {"messages", json::array({{{"role", "user"}, {"content", "Hello anthropic"}}})},
                 {"vx_ko_en_penalty", 3.5},
                 {"vx_ko_en_penalty_force", true}};
    const auto ares = vx::serve::anthropic_messages(api, areq.dump(), "r2-force-model");
    check(ares.reply.status == 200 && std::fabs(b->last_lg_ov - 3.5f) < 1e-5f && b->last_lg_force,
          "R2 #10: Anthropic endpoint forwards vx_ko_en_penalty_force=true");
  }
  sched.stop();
}

void test_pr48_r3_sleep_lora_concurrent_request() {
  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  std::mutex hook_mu;
  std::condition_variable hook_cv;
  bool rep1_in_hook = false;
  bool release_rep1 = false;

  vx::serve::MockConfig mc0;
  mc0.n_vocab = tok.n_vocab();
  mc0.eos = {tok.data().eos};
  mc0.eos_after = 2;
  mc0.max_slots = 4;
  mc0.max_context = 512;
  mc0.max_rows = 4;
  mc0.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};
  vx::serve::MockConfig mc1 = mc0;
  mc1.lora_scale_hook = [&](const std::string&, float) {
    std::unique_lock lk(hook_mu);
    rep1_in_hook = true;
    hook_cv.notify_all();
    hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return release_rep1; });
    return true;
  };

  auto b0 = vx::serve::make_mock_backend(mc0);
  auto b1 = vx::serve::make_mock_backend(mc1);
  vx::serve::SchedConfig sc;
  vx::serve::Scheduler sched(*b0, sc);
  sched.add_replica(*b1);
  vx::serve::ApiConfig ac;
  ac.model_id = "r3-sleep-lora";
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  sched.request_sleep();
  const auto sleep_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R3 P1-01: both replicas entered sleeping state");

  vx::serve::LoraScaleStatus lora_st = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th([&] {
    lora_st = sched.set_lora_scales_batch({{"shared_lora", 0.4f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R3 P1-01: replica 1 entered LoRA scale hook while admission paused");
  }

  const auto mid_ads = sched.lora_adapters_state();
  check(mid_ads.size() == 1 && std::fabs(mid_ads[0].scale - 1.0f) < 1e-6f,
        "R3 P2-1: primary /v1/lora state stays at 1.0 until every replica commits");

  int chat_status = 0;
  std::thread chat_th([&] {
    json req = {{"model", "r3-sleep-lora"},
                {"messages", json::array({{{"role", "user"}, {"content", "wake up cleanly"}}})},
                {"max_tokens", 2},
                {"temperature", 0}};
    chat_status = api.chat(req.dump()).reply.status;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th.join();
  chat_th.join();

  check(lora_st == vx::serve::LoraScaleStatus::Ok, "R3 P1-01: concurrent LoRA batch succeeds");
  check(chat_status == 200, "R3 P1-01: request arriving while sleeping + LoRA paused wakes and returns 200 (not 503)");
  check(std::fabs(b0->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(b1->lora_adapters_state()[0].scale - 0.4f) < 1e-6f &&
            std::fabs(sched.lora_adapters_state()[0].scale - 0.4f) < 1e-6f,
        "R3 P1-01/P2-1: both replicas and published primary state converge to 0.4");

  sched.request_sleep();
  const auto sleep2_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!(b0->sleeping() && b1->sleeping()) && std::chrono::steady_clock::now() < sleep2_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(b0->sleeping() && b1->sleeping(), "R4 P1-01: both replicas re-entered sleeping state");
  {
    std::lock_guard lk(hook_mu);
    rep1_in_hook = false;
    release_rep1 = false;
  }
  vx::serve::LoraScaleStatus lora_st2 = vx::serve::LoraScaleStatus::NotFound;
  std::thread lora_th2([&] {
    lora_st2 = sched.set_lora_scales_batch({{"shared_lora", 0.7f}});
  });
  {
    std::unique_lock lk(hook_mu);
    check(hook_cv.wait_for(lk, std::chrono::seconds(5), [&] { return rep1_in_hook; }),
          "R4 P1-01: replica 1 entered second LoRA scale hook");
  }
  sched.request_wake();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  {
    std::lock_guard lk(hook_mu);
    release_rep1 = true;
  }
  hook_cv.notify_all();
  lora_th2.join();
  check(lora_st2 == vx::serve::LoraScaleStatus::Ok, "R4 P1-01: second concurrent LoRA batch succeeds");
  const auto wake_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while ((b0->sleeping() || b1->sleeping()) && std::chrono::steady_clock::now() < wake_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  check(!b0->sleeping() && !b1->sleeping(),
        "R4 P1-01: explicit request_wake() arriving during LoRA pause wakes BOTH replicas cleanly (never lost)");
  sched.stop();
}

void test_pr48_r3_lora_post_mutation_throw_and_fault_latch() {
  struct MutateThenThrowLoraBackend final : public vx::serve::Backend {
    std::unique_ptr<vx::serve::Backend> inner;
    std::atomic<bool> throw_on_apply{false};
    std::atomic<bool> throw_on_rollback{false};
    std::atomic<int> prefill_calls{0};
    float original_scale = 1.0f;
    explicit MutateThenThrowLoraBackend(const vx::serve::MockConfig& mc)
        : inner(vx::serve::make_mock_backend(mc)) {}
    const vx::serve::BackendInfo& info() const override { return inner->info(); }
    int open() override { return inner->open(); }
    void close(int slot) override { inner->close(slot); }
    int position(int slot) const override { return inner->position(slot); }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      prefill_calls.fetch_add(1, std::memory_order_acq_rel);
      inner->prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override { inner->decode(items); }
    vx::serve::BackendStats stats() const override { return inner->stats(); }
    std::vector<vx::serve::LoraAdapterState> lora_adapters_state() const override { return inner->lora_adapters_state(); }
    std::string lora_json() const override { return inner->lora_json(); }
    bool set_lora_scale(const std::string& name_or_idx, float scale) override {
      const bool is_rb = (std::fabs(scale - original_scale) < 1e-6f);
      if (is_rb && throw_on_rollback.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated rollback runtime_error");
      }
      const bool ok = inner->set_lora_scale(name_or_idx, scale);
      if (!is_rb && throw_on_apply.load(std::memory_order_acquire)) {
        throw std::runtime_error("simulated post-mutation runtime_error");
      }
      return ok;
    }
  };

  static constexpr const char* kTmpl =
      "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
      "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
  vx::serve::Tokenizer tok(make_test_vocab(kTmpl));
  vx::serve::ChatTemplate tmpl(kTmpl, "", "<|im_end|>");
  auto trie = make_trie(tok);

  vx::serve::MockConfig mc;
  mc.n_vocab = tok.n_vocab();
  mc.eos = {tok.data().eos};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.lora_adapters = {vx::serve::LoraAdapterState{"shared_lora", "", 1.0f, 16.0f, 6}};

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04A: post-mutation runtime_error returns Faulted status");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f &&
              std::fabs(sched.lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04A: BOTH replica 0 and failing replica 1 rolled back cleanly to 1.0");
    check(!sched.backend_faulted(),
          "R3 P1-04A: verified rollback keeps healthy replicas unfaulted");
    b1->throw_on_apply.store(false, std::memory_order_release);
    const auto st2 = sched.set_lora_scales_batch({{"shared_lora", 0.5f}});
    check(st2 == vx::serve::LoraScaleStatus::Ok &&
              std::fabs(b0->lora_adapters_state()[0].scale - 0.5f) < 1e-6f &&
              std::fabs(b1->lora_adapters_state()[0].scale - 0.5f) < 1e-6f,
          "R3 P1-04A: subsequent LoRA update succeeds atomically across both replicas");
    sched.stop();
  }

  {
    auto b = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b->throw_on_apply.store(true, std::memory_order_release);
    b->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b, sc);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted && sched.backend_faulted(),
          "R3 P1-04B: unrecoverable rollback failure latches backend_faulted() even on plain runtime_error");
    sched.stop();
  }

  {
    auto b0 = vx::serve::make_mock_backend(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b1->throw_on_apply.store(true, std::memory_order_release);
    b1->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r3-lora-isolate";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R3 P1-04C: multi-replica rollback failure returns Faulted");
    check(std::fabs(b0->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R3 P1-04C: healthy replica 0 rolled back cleanly to 1.0");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r3-lora-isolate"},
                  {"messages", json::array({{{"role", "user"}, {"content", "hello " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R3 P1-04C: healthy replica 0 serves request cleanly");
    }
    check(b1->prefill_calls.load(std::memory_order_acquire) == 0,
          "R3 P1-04C: fault-latched replica 1 received ZERO requests after rollback failure");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_apply.store(true, std::memory_order_release);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r4-primary-lora-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R4 P1-03D: primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R4 P1-03D: healthy replica 1 was never mutated and stays at 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R4 P1-03D: published primary lora_adapters_state()/lora_json() preserve clean 1.0 (NOT polluted with failed 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r4-primary-lora-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "primary fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R4 P1-03D: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R4 P1-03D: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }

  {
    auto b0 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    auto b1 = std::make_unique<MutateThenThrowLoraBackend>(mc);
    b0->throw_on_rollback.store(true, std::memory_order_release);
    b1->throw_on_apply.store(true, std::memory_order_release);
    vx::serve::SchedConfig sc;
    vx::serve::Scheduler sched(*b0, sc);
    sched.add_replica(*b1);
    vx::serve::ApiConfig ac;
    ac.model_id = "r5-primary-comp-rb-fail";
    vx::serve::Api api(sched, tok, &tmpl, trie, ac);

    const auto st = sched.set_lora_scales_batch({{"shared_lora", 0.0f}});
    check(st == vx::serve::LoraScaleStatus::Faulted,
          "R5 P1-2E: compensating primary rollback failure returns Faulted");
    check(std::fabs(b1->lora_adapters_state()[0].scale - 1.0f) < 1e-6f,
          "R5 P1-2E: healthy replica 1 rolled back cleanly to 1.0");
    const auto pub_ads = sched.lora_adapters_state();
    const auto pub_j = json::parse(sched.lora_json());
    check(pub_ads.size() == 1 && std::fabs(pub_ads[0].scale - 1.0f) < 1e-6f &&
              std::fabs(pub_j["adapters"][0]["scale"].get<double>() - 1.0) < 1e-6,
          "R5 P1-2E: published primary lora_adapters_state()/lora_json() stay at 1.0 (NEVER leak uncommitted 0.0)");

    for (int i = 0; i < 6; ++i) {
      json req = {{"model", "r5-primary-comp-rb-fail"},
                  {"messages", json::array({{{"role", "user"}, {"content", "comp fail " + std::to_string(i)}}})},
                  {"max_tokens", 2},
                  {"temperature", 0},
                  {"vx_reuse", false}};
      check(api.chat(req.dump()).reply.status == 200, "R5 P1-2E: healthy replica 1 serves cleanly");
    }
    check(b0->prefill_calls.load(std::memory_order_acquire) == 0 &&
              b1->prefill_calls.load(std::memory_order_acquire) == 6,
          "R5 P1-2E: fault-latched primary received 0 requests; healthy replica 1 served all 6");
    sched.stop();
  }
}

void test_pr48_r4_prefix_compat_hash_chunk_max() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r4_chunk_compat";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct DoneSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    bool on_tokens(const int32_t*, size_t) override { return true; }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 2;
  mc.max_context = 512;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 16;
  mc.salt = 0x4842ULL;

  std::vector<int32_t> prompt(96);
  for (int i = 0; i < 96; ++i) prompt[static_cast<size_t>(i)] = 15 + i;

  uint64_t hash_4096 = 0;
  uint64_t hash_1024 = 0;

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_4096 = sched.prefix_compat_hash();
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->fin != vx::serve::Finish::Error && sched.stats().radix_disk_writes >= 1,
          "R4 P1-02A: saved L3 checkpoint under prefill_chunk_max=4096");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 4096;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    check(sched.prefix_compat_hash() == hash_4096,
          "R4 P1-02A: matching chunk_max=4096 reproduces identical prefix_compat_hash()");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 96 && sched.stats().radix_l3_hits >= 1,
          "R4 P1-02A: matching chunk_max=4096 hits L3 checkpoint cleanly");
    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 0;
    sc.max_snapshots = 0;
    sc.radix_cache = true;
    sc.prefill_chunk_max = 1024;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);
    hash_1024 = sched.prefix_compat_hash();
    check(hash_4096 != 0 && hash_1024 != 0 && hash_4096 != hash_1024,
          "R4 P1-02A: Scheduler::prefix_compat_hash() differs between chunk_max=4096 and chunk_max=1024");
    auto sk = std::make_shared<DoneSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    check(sk->done && sk->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R4 P1-02A: restart with chunk_max=1024 rejected chunk_max=4096 L3 checkpoint");
    sched.stop();
  }
}

void test_pr48_r5_exact_prompt_reuse_only_for_pf_far() {
  namespace fs = std::filesystem;
  const fs::path cache_dir = fs::temp_directory_path() / "vx_test_pr48_r5_pf_far_exact_reuse";
  std::error_code ec;
  fs::remove_all(cache_dir, ec);
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() { std::error_code e; fs::remove_all(p, e); }
  } guard{cache_dir};

  struct CollectSink final : public vx::serve::Sink {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    vx::serve::Finish fin = vx::serve::Finish::None;
    vx::serve::Usage u{};
    std::vector<int32_t> out_toks;
    bool on_tokens(const int32_t* t, size_t n) override {
      std::lock_guard lk(mu);
      out_toks.insert(out_toks.end(), t, t + n);
      return true;
    }
    void on_done(vx::serve::Finish f, const vx::serve::Usage& us, const std::string&) override {
      std::lock_guard lk(mu);
      fin = f;
      u = us;
      done = true;
      cv.notify_all();
    }
    bool cancelled() const override { return false; }
    void wait() {
      std::unique_lock lk(mu);
      cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
    }
  };

  vx::serve::MockConfig mc;
  mc.n_vocab = 512;
  mc.eos = {1};
  mc.eos_after = 2;
  mc.max_slots = 4;
  mc.max_context = 1024;
  mc.max_rows = 4;
  mc.page_tokens = 32;
  mc.kv_pool_pages = 64;
  mc.salt = 0x4851ULL;
  mc.exact_prompt_reuse_only = true;

  std::vector<int32_t> p_a(256);
  for (int i = 0; i < 256; ++i) p_a[static_cast<size_t>(i)] = 20 + (i % 100);

  std::vector<int32_t> p_b(p_a.begin(), p_a.begin() + 64);
  for (int i = 0; i < 32; ++i) p_b.push_back(250 + i);

  std::vector<int32_t> p_c = p_a;
  for (int i = 0; i < 64; ++i) p_c.push_back(300 + i);

  auto submit_one = [](vx::serve::Scheduler& sched, const std::vector<int32_t>& prompt, int shared_pfx = 0) {
    auto sk = std::make_shared<CollectSink>();
    vx::serve::GenRequest gr;
    gr.prompt = prompt;
    gr.max_tokens = 2;
    gr.reuse = true;
    gr.shared_prefix = shared_pfx;
    gr.sink = sk;
    sched.submit(std::move(gr));
    sk->wait();
    return sk;
  };

  std::vector<int32_t> gen_a;
  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    auto r_a = submit_one(sched, p_a, /*shared_pfx=*/64);
    check(r_a->done && r_a->fin != vx::serve::Finish::Error && r_a->u.reused == 0,
          "R5 P1-1: cold chunked prompt A completes cleanly");
    gen_a = r_a->out_toks;
    const auto st_a_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    auto st_a = sched.stats();
    while (st_a.radix_nodes < 1 && std::chrono::steady_clock::now() < st_a_deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      st_a = sched.stats();
    }
    check(st_a.radix_nodes == 1 && st_a.parked == 0,
          "R5 P1-1: only 1 full-prompt radix node saved (0 intermediate chunk nodes, 0 shared partial nodes, 0 parked slots)");

    auto r_b = submit_one(sched, p_b);
    check(r_b->done && r_b->u.reused == 0,
          "R5 P1-1: shorter prompt B sharing prefix with A gets ZERO partial reuse");

    auto r_c = submit_one(sched, p_c);
    check(r_c->done && r_c->u.reused == 0,
          "R5 P1-1: longer prompt C extending A gets ZERO prefix reuse");

    auto r_a2 = submit_one(sched, p_a);
    check(r_a2->done && r_a2->u.reused == 256 && r_a2->out_toks == gen_a,
          "R5 P1-1: exact full-prompt repeat A' hits cache (reused == 256)");

    std::vector<int32_t> p_d = p_a;
    p_d.insert(p_d.end(), gen_a.begin(), gen_a.end());
    auto r_d = submit_one(sched, p_d);
    check(r_d->done && r_d->u.reused == 0,
          "R5 P1-1: post-decode continuation prompt D gets ZERO reuse (no parked post-decode state)");

    sched.stop();
  }

  {
    auto b = vx::serve::make_mock_backend(mc);
    vx::serve::SchedConfig sc;
    sc.park_slots = 2;
    sc.max_snapshots = 4;
    sc.radix_cache = true;
    sc.min_reuse_tokens = 32;
    sc.prefill_chunk_max = 64;
    sc.prefix_cache_dir = cache_dir.string();
    sc.prefix_cache_max_gb = 1.0;
    vx::serve::Scheduler sched(*b, sc);

    std::vector<int32_t> p_b_novel(p_a.begin(), p_a.begin() + 64);
    for (int i = 0; i < 32; ++i) p_b_novel.push_back(400 + i);
    auto r_bn = submit_one(sched, p_b_novel);
    check(r_bn->done && r_bn->u.reused == 0 && sched.stats().radix_l3_hits == 0,
          "R5 P1-1: cold restart rejects partial prefix L3 reuse for different-length prompt");

    auto r_a_l3 = submit_one(sched, p_a);
    check(r_a_l3->done && r_a_l3->u.reused == 256 && sched.stats().radix_l3_hits >= 1,
          "R5 P1-1: cold restart hits L3 cleanly for exact full-prompt match A");
    sched.stop();
  }
}

std::string to_gpt2_byte_alphabet(std::string_view raw) {
  std::array<uint32_t, 256> alpha{};
  uint32_t extra = 0;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    alpha[b] = printable ? b : (256u + extra++);
  }
  std::string out;
  for (unsigned char ch : raw) {
    const uint32_t cp = alpha[ch];
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  return out;
}

vx::serve::VocabData make_mistral_test_vocab(const std::string& pre, const std::string& tmpl, bool add_bos = true) {
  vx::serve::VocabData vd;
  vd.model = "gpt2";
  vd.pre = pre;
  vd.add_bos = add_bos;
  for (uint32_t b = 0; b < 256; ++b) {
    const char ch = static_cast<char>(b);
    vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
    vd.types.push_back(vx::serve::kTokNormal);
  }
  auto add_norm = [&](std::string_view raw) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
    vd.types.push_back(vx::serve::kTokNormal);
    return id;
  };
  auto add_sp = [&](const char* txt, vx::serve::TokenType tp) -> int32_t {
    const int32_t id = static_cast<int32_t>(vd.tokens.size());
    vd.tokens.emplace_back(txt);
    vd.types.push_back(tp);
    return id;
  };
  (void)add_norm("Hello");
  (void)add_norm(" world");
  (void)add_norm("123");
  (void)add_norm("456");
  (void)add_norm("789");
  (void)add_norm("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C");  // "서울시"
  vd.bos = add_sp("<s>", vx::serve::kTokControl);
  vd.eos = add_sp("</s>", vx::serve::kTokControl);
  (void)add_sp("[INST]", vx::serve::kTokControl);
  (void)add_sp("[/INST]", vx::serve::kTokControl);
  (void)add_sp("[SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[/SYSTEM_PROMPT]", vx::serve::kTokControl);
  (void)add_sp("[THINK]", vx::serve::kTokControl);
  (void)add_sp("[/THINK]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_CALLS]", vx::serve::kTokControl);
  (void)add_sp("[CALL_ID]", vx::serve::kTokControl);
  (void)add_sp("[ARGS]", vx::serve::kTokControl);
  (void)add_sp("[TOOL_RESULTS]", vx::serve::kTokControl);
  (void)add_sp("[/TOOL_RESULTS]", vx::serve::kTokControl);
  vd.chat_template = tmpl;
  return vd;
}

void test_mistral5_tekken_and_serve_protocol() {
  using vs = std::vector<std::string>;
  // 1) Tekken v15 (tekken-num3 & tekken) pre-split, ignore_merges, special tokens
  {
    vx::serve::Tokenizer tok3(make_mistral_test_vocab("tekken-num3", "", true));
    check(tok3.pre_split("HTTPRequest") == vs{"HTTPRequest"}, "tekken-num3: HTTPRequest stays one piece");
    check(tok3.pre_split("camelCase") == vs{"camel", "Case"}, "tekken-num3: camelCase splits before Upper");
    check(tok3.pre_split("HTTP") == vs{"HTTP"}, "tekken-num3: ALLCAPS via Alt 2");
    check(tok3.pre_split(" HTTPRequest") == vs{" HTTPRequest"}, "tekken-num3: leading space + HTTPRequest");
    check(tok3.pre_split("!ABC") == vs{"!ABC"}, "tekken-num3: leading punct + ALLCAPS via Alt 2");
    check(tok3.pre_split("aB") == vs{"a", "B"}, "tekken-num3: lower then upper");
    check(tok3.pre_split("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C") == vs{"\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C"},
          "tekken-num3: Hangul Lo run stays together");
    check(tok3.pre_split("\xEC\x84\x9C" "A") == vs{"\xEC\x84\x9C", "A"},
          "tekken-num3: Lo followed by Lu backtracks U* cleanly");
    check(tok3.pre_split("Stra\xC3\x9F" "e") == vs{"Stra\xC3\x9F" "e"},
          "tekken-num3: German ss (kExtraLower) stays in word");
    check(tok3.pre_split("1") == vs{"1"}, "tekken-num3: 1 digit");
    check(tok3.pre_split("12") == vs{"12"}, "tekken-num3: 2 digits");
    check(tok3.pre_split("123") == vs{"123"}, "tekken-num3: 3 digits");
    check(tok3.pre_split("1234") == vs{"1", "234"}, "tekken-num3: 4 digits right-aligned");
    check(tok3.pre_split("12345") == vs{"12", "345"}, "tekken-num3: 5 digits right-aligned");
    check(tok3.pre_split("123456") == vs{"123", "456"}, "tekken-num3: 6 digits right-aligned");
    check(tok3.pre_split("1234567") == vs{"1", "234", "567"}, "tekken-num3: 7 digits right-aligned");
    check(tok3.pre_split("1234567890") == vs{"1", "234", "567", "890"}, "tekken-num3: 10 digits right-aligned");
    check(tok3.pre_split(" /foo") == vs{" /", "foo"}, "tekken-num3: leading space + slash + word");
    check(tok3.pre_split("://\n") == vs{"://\n"}, "tekken-num3: punct + trailing newline");
    check(tok3.pre_split("!\n//\n") == vs{"!\n//\n"}, "tekken-num3: punct + mixed newline/slash tail");

    vx::serve::Tokenizer tok1(make_mistral_test_vocab("tekken", "", true));
    check(tok1.pre_split("1234567") == vs{"1", "2", "3", "4", "5", "6", "7"},
          "tekken: single-digit splitting when num3=false");

    const auto ids_hw = tok3.encode("Hello world", false);
    check(ids_hw.size() == 2 && tok3.decode(ids_hw) == "Hello world",
          "tekken-num3: ignore_merges matches whole normal tokens directly");
    const auto ids_ko = tok3.encode("\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C", false);
    check(ids_ko.size() == 1 && tok3.decode(ids_ko) == "\xEC\x84\x9C\xEC\x9A\xB8\xEC\x8B\x9C",
          "tekken-num3: ignore_merges matches whole UTF-8 Hangul normal token");

    const auto ids_sp = tok3.encode("<s>[INST]Hello[/INST][THINK][TOOL_CALLS]", true);
    check(ids_sp.size() == 6 && ids_sp[0] == tok3.find("<s>") && ids_sp[1] == tok3.find("[INST]") &&
              ids_sp[3] == tok3.find("[/INST]") && ids_sp[4] == tok3.find("[THINK]") &&
              ids_sp[5] == tok3.find("[TOOL_CALLS]"),
          "tekken-num3: Mistral v15 control tokens encode to exact special ids");
  }

  // 1b) Tekken without tokenizer.ggml.merges runs exact rank-based BPE (lower normal token ID merges first)
  {
    auto make_rank_vocab = [](std::initializer_list<std::pair<std::string, vx::serve::TokenType>> lead_specials,
                              std::initializer_list<std::string> extra_normal) {
      vx::serve::VocabData vd;
      vd.model = "gpt2";
      vd.pre = "tekken-num3";
      vd.add_bos = false;
      for (const auto& [txt, tp] : lead_specials) {
        vd.tokens.push_back(txt);
        vd.types.push_back(tp);
      }
      for (uint32_t b = 0; b < 256; ++b) {
        const char ch = static_cast<char>(b);
        vd.tokens.push_back(to_gpt2_byte_alphabet(std::string_view(&ch, 1)));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      for (const auto& raw : extra_normal) {
        vd.tokens.push_back(to_gpt2_byte_alphabet(raw));
        vd.types.push_back(vx::serve::kTokNormal);
      }
      return vd;
    };

    {
      vx::serve::Tokenizer tr(make_rank_vocab({}, {"whole", "ab"}));
      const int32_t id_whole = tr.find(to_gpt2_byte_alphabet("whole"));
      const int32_t id_ab = tr.find(to_gpt2_byte_alphabet("ab"));
      const int32_t id_c = tr.find(to_gpt2_byte_alphabet("c"));
      check(tr.encode("whole", false) == std::vector<int32_t>{id_whole},
            "tekken rank-BPE: whole-piece match");
      const auto ids_abc = tr.encode("abc", false);
      check(ids_abc == std::vector<int32_t>({id_ab, id_c}) && tr.decode(ids_abc) == "abc",
            "tekken rank-BPE: partial merge abc -> [ab, c] instead of raw bytes");
    }

    {
      vx::serve::Tokenizer tr_ab(make_rank_vocab({}, {"ab", "bc"}));
      const auto ids_ab = tr_ab.encode("abc", false);
      check(ids_ab == std::vector<int32_t>({tr_ab.find("ab"), tr_ab.find("c")}) && tr_ab.decode(ids_ab) == "abc",
            "tekken rank-BPE: lower rank ab merges before bc");

      vx::serve::Tokenizer tr_bc(make_rank_vocab({}, {"bc", "ab"}));
      const auto ids_bc = tr_bc.encode("abc", false);
      check(ids_bc == std::vector<int32_t>({tr_bc.find("a"), tr_bc.find("bc")}) && tr_bc.decode(ids_bc) == "abc",
            "tekken rank-BPE: lower rank bc merges before ab");

      vx::serve::Tokenizer tr_chain(make_rank_vocab({}, {"ab", "cd", "bc"}));
      const auto ids_abab = tr_chain.encode("abab", false);
      check(ids_abab == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("ab")}),
            "tekken rank-BPE: leftmost tie-breaking merges ab+ab");
      const auto ids_abcd = tr_chain.encode("abcd", false);
      check(ids_abcd == std::vector<int32_t>({tr_chain.find("ab"), tr_chain.find("cd")}),
            "tekken rank-BPE: rank order ab < cd < bc yields [ab, cd]");
    }

    {
      const std::string kSeoul = "\xEC\x84\x9C\xEC\x9A\xB8";
      const std::string kSi = "\xEC\x8B\x9C";
      const std::string kSeoulFull = "\xEC\x84\x9C\xEC\x9A\xB8\xED\x8A\xB9\xEB\xB3\x84\xEC\x8B\x9C";
      const std::string kEacute = "\xC3\xA9";
      vx::serve::Tokenizer tr_utf8(make_rank_vocab(
          {},
          {
              std::string("\xEC\x84"), std::string("\xEC\x84\x9C"),
              std::string("\xEC\x9A"), std::string("\xEC\x9A\xB8"),
              kSeoul,
              std::string("\xEC\x8B"), kSi,
              "ca", "caf", kEacute,
          }));
      const int32_t id_seoul = tr_utf8.find(to_gpt2_byte_alphabet(kSeoul));
      const int32_t id_si = tr_utf8.find(to_gpt2_byte_alphabet(kSi));
      const auto ids_ko = tr_utf8.encode(kSeoulFull, false);
      check(ids_ko.size() == 8 && ids_ko.front() == id_seoul && ids_ko.back() == id_si &&
                tr_utf8.decode(ids_ko) == kSeoulFull,
            "tekken rank-BPE: multi-byte UTF-8 Hangul partial merge");
      const auto ids_cafe = tr_utf8.encode(std::string("caf") + kEacute, false);
      check(ids_cafe == std::vector<int32_t>({tr_utf8.find(to_gpt2_byte_alphabet("caf")),
                                              tr_utf8.find(to_gpt2_byte_alphabet(kEacute))}) &&
                tr_utf8.decode(ids_cafe) == std::string("caf") + kEacute,
            "tekken rank-BPE: multi-byte UTF-8 cafe partial merge");
    }

    {
      vx::serve::Tokenizer tr_ctrl(make_rank_vocab({{"xy", vx::serve::kTokControl}}, {"yz"}));
      const auto ids_xyz = tr_ctrl.encode("xyz", false);
      const int32_t id_ctrl_xy = tr_ctrl.find("xy");
      const int32_t id_x = tr_ctrl.find("x");
      const int32_t id_yz = tr_ctrl.find("yz");
      check(id_ctrl_xy == 0 && ids_xyz == std::vector<int32_t>({id_x, id_yz}) && tr_ctrl.decode(ids_xyz) == "xyz",
            "tekken rank-BPE: low-ID control token is never merged during normal BPE");
    }

    {
      vx::serve::Tokenizer tr_heap(make_rank_vocab({}, {"ab", "abab"}));
      std::string long_w;
      for (int i = 0; i < 45; ++i) long_w += "ab";
      const auto ids_long = tr_heap.encode(long_w, false);
      const int32_t id_ab = tr_heap.find("ab");
      const int32_t id_abab = tr_heap.find("abab");
      std::vector<int32_t> expected(22, id_abab);
      expected.push_back(id_ab);
      check(ids_long == expected && tr_heap.decode(ids_long) == long_w,
            "tekken rank-BPE: heap path (>64 bytes) matches exact lowest-rank leftmost merges");
    }
  }

  // 2) Mistral v15 ChatTemplate + add_bos (no double-BOS) + [THINK] + multi-call [TOOL_CALLS] (non-stream & stream) + GBNF + logprobs
  static constexpr const char* kMistralTmpl =
      "{{- bos_token }}"
      "{% for message in messages %}"
      "{% if message['role'] == 'system' %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]"
      "{% elif message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
      "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
      "{% endif %}"
      "{% endfor %}";
  vx::serve::Tokenizer tok(make_mistral_test_vocab("tekken-num3", kMistralTmpl, true));
  vx::serve::ChatTemplate tmpl(kMistralTmpl, "<s>", "</s>");
  auto trie = make_trie(tok);

  struct PromptCaptureBackend final : vx::serve::Backend {
    ScriptedBackend inner;
    mutable std::mutex cap_mu;
    std::vector<int32_t> last_prompt;
    std::shared_ptr<const vx::spec::Grammar> last_grammar;
    explicit PromptCaptureBackend(int32_t nv, int32_t eos_id) : inner(nv, eos_id) {}
    const vx::serve::BackendInfo& info() const override { return inner.info(); }
    int open() override { return inner.open(); }
    void close(int slot) override { inner.close(slot); }
    int position(int slot) const override { return inner.position(slot); }
    void clear_grammar() {
      std::lock_guard lk(cap_mu);
      last_grammar.reset();
    }
    std::shared_ptr<const vx::spec::Grammar> grammar_copy() const {
      std::lock_guard lk(cap_mu);
      return last_grammar;
    }
    void prefill(std::vector<vx::serve::PrefillItem>& items) override {
      if (!items.empty()) last_prompt = items[0].tokens;
      inner.prefill(items);
    }
    void decode(std::vector<vx::serve::DecodeItem>& items) override {
      if (!items.empty() && items[0].cfg) {
        std::lock_guard lk(cap_mu);
        last_grammar = items[0].cfg->grammar;
      }
      inner.decode(items);
    }
    vx::serve::BackendStats stats() const override { return inner.stats(); }
  };

  PromptCaptureBackend backend(tok.n_vocab(), tok.data().eos);
  vx::serve::SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  vx::serve::Scheduler sched(backend, sc);
  vx::serve::ApiConfig ac;
  ac.model_id = "mistral5-nano-95b";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  vx::serve::Api api(sched, tok, &tmpl, trie, ac);

  const json tools = json::array({
      json{{"type", "function"},
           {"function", {{"name", "fn"}, {"parameters", {{"type", "object"}, {"properties", {{"x", {{"type", "integer"}}}}}}}}}},
      json{{"type", "function"},
           {"function", {{"name", "fn2"}, {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "integer"}}}}}}}}}},
  });

  // 2a) Non-streaming: [THINK]...[/THINK] + content + multi-call [TOOL_CALLS] + single BOS check
  {
    const std::string reply_text =
        "[THINK]plan step[/THINK]Calling tools."
        "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", false},
    }.dump();
    auto res = api.chat(req);
    check(res.reply.status == 200, "mistral5 chat status 200");
    check(backend.last_prompt.size() >= 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] != tok.data().bos,
          "mistral5 chat: no double-BOS when template emits bos_token");
    const json j = json::parse(res.reply.body);
    const json& ch0 = j["choices"][0];
    check(ch0["finish_reason"] == "tool_calls", "mistral5 chat: finish_reason == tool_calls");
    check(ch0["message"]["reasoning_content"] == "plan step", "mistral5 chat: [THINK] extracted to reasoning_content");
    check(ch0["message"]["content"] == "Calling tools.", "mistral5 chat: content extracted cleanly");
    check(ch0["message"]["tool_calls"].is_array() && ch0["message"]["tool_calls"].size() == 2,
          "mistral5 chat: 2 consecutive [TOOL_CALLS] parsed");
    check(ch0["message"]["tool_calls"][0]["id"] == "abc" &&
              ch0["message"]["tool_calls"][0]["function"]["name"] == "fn" &&
              ch0["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":1}",
          "mistral5 chat: first tool call preserves [CALL_ID] and JSON args");
    check(ch0["message"]["tool_calls"][1]["id"].get<std::string>().rfind("call_", 0) == 0 &&
              ch0["message"]["tool_calls"][1]["function"]["name"] == "fn2" &&
              ch0["message"]["tool_calls"][1]["function"]["arguments"] == "{\"y\":2}",
          "mistral5 chat: second tool call without [CALL_ID] gets generated id and JSON args");
  }

  // 2b) Streaming: incremental [THINK], content, and nested/escaped multi-call [TOOL_CALLS] deltas
  {
    const std::string reply_text =
        "[THINK]stream think[/THINK]"
        "[TOOL_CALLS]fn[CALL_ID]cid99[ARGS]{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}"
        "[TOOL_CALLS]fn2[ARGS]{\"y\":2}";
    auto seq = tok.encode(reply_text, true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);

    const std::string req = json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", tools},
        {"temperature", 0},
        {"stream", true},
    }.dump();
    auto res = api.chat(req);
    check(res.stream != nullptr, "mistral5 streaming chat opens EventQueue");
    std::string acc_reason, acc_content;
    std::vector<std::string> tc_ids(2), tc_names(2), tc_args(2);
    int arg_delta_events = 0;
    std::string fin_reason;
    for (;;) {
      std::string ev;
      bool timed_out = false;
      if (!res.stream->pop(ev, 5000, timed_out)) break;
      if (ev == "[DONE]") break;
      const json cj = json::parse(ev);
      if (!cj.contains("choices") || cj["choices"].empty()) continue;
      const json& c0 = cj["choices"][0];
      if (c0.contains("finish_reason") && c0["finish_reason"].is_string()) fin_reason = c0["finish_reason"].get<std::string>();
      const json& d = c0["delta"];
      if (d.contains("reasoning_content") && d["reasoning_content"].is_string()) acc_reason += d["reasoning_content"].get<std::string>();
      if (d.contains("content") && d["content"].is_string()) acc_content += d["content"].get<std::string>();
      if (d.contains("tool_calls") && d["tool_calls"].is_array()) {
        for (const auto& tcd : d["tool_calls"]) {
          const int idx = tcd["index"].get<int>();
          check(idx == 0 || idx == 1, "mistral5 stream: tool call index in range");
          if (tcd.contains("id") && tcd["id"].is_string()) tc_ids[static_cast<size_t>(idx)] = tcd["id"].get<std::string>();
          if (tcd.contains("function") && tcd["function"].is_object()) {
            const auto& f = tcd["function"];
            if (f.contains("name") && f["name"].is_string()) tc_names[static_cast<size_t>(idx)] = f["name"].get<std::string>();
            if (f.contains("arguments") && f["arguments"].is_string()) {
              const std::string ad = f["arguments"].get<std::string>();
              if (!ad.empty()) {
                ++arg_delta_events;
                tc_args[static_cast<size_t>(idx)] += ad;
              }
            }
          }
        }
      }
    }
    check(acc_reason == "stream think", "mistral5 stream: reasoning_content reconstructed");
    check(acc_content.empty(), "mistral5 stream: no spurious whitespace content around tool calls");
    check(fin_reason == "tool_calls", "mistral5 stream: finish_reason == tool_calls");
    check(arg_delta_events > 2, "mistral5 stream: JSON arguments streamed incrementally across multiple deltas");
    check(tc_ids[0] == "cid99" && tc_names[0] == "fn" &&
              tc_args[0] == "{\"msg\":\"a } \\\" [TOOL_CALLS] b\",\"x\":1}",
          "mistral5 stream: call 0 escaped braces/quotes reconstructed intact");
    check(tc_ids[1].rfind("call_", 0) == 0 && tc_names[1] == "fn2" && tc_args[1] == "{\"y\":2}",
          "mistral5 stream: call 1 reconstructed intact");
  }

  // 2c) Raw /v1/completions prepends BOS when add_bos=true, and still rejects empty prompt with 400
  {
    auto seq = tok.encode(" world", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto r_cmpl = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", "Hello"}, {"temperature", 0}}.dump());
    check(r_cmpl.reply.status == 200, "mistral5 completions status 200");
    check(backend.last_prompt.size() == 2 && backend.last_prompt[0] == tok.data().bos &&
              backend.last_prompt[1] == tok.find("Hello"),
          "mistral5 completions: add_bos prepends single BOS on raw string prompt");
    auto r_empty = api.completions(json{{"model", "mistral5-nano-95b"}, {"prompt", ""}, {"temperature", 0}}.dump());
    check(r_empty.reply.status == 400, "mistral5 completions: empty string prompt still rejected with 400");
  }

  // 2d) Template-prefilled [THINK] after [/INST] vs earlier-turn [THINK]
  {
    static constexpr const char* kPrefillThinkTmpl =
        "{% for message in messages %}"
        "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
        "{% elif message['role'] == 'assistant' %}[THINK]old[/THINK]{{ message['content'] }}</s>"
        "{% endif %}"
        "{% endfor %}[THINK]";
    vx::serve::ChatTemplate pt(kPrefillThinkTmpl, "<s>", "</s>");
    vx::serve::Api api_pt(sched, tok, &pt, trie, ac);
    auto seq = tok.encode("prefilled thought[/THINK]Final", true);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res = api_pt.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
    }.dump());
    check(res.reply.status == 200, "mistral5 prefilled [THINK] status 200");
    check(!backend.last_prompt.empty() && backend.last_prompt[0] == tok.data().bos,
          "mistral5 chat without template bos_token still gets single BOS via add_bos");
    const json j = json::parse(res.reply.body);
    check(j["choices"][0]["message"]["reasoning_content"] == "prefilled thought" &&
              j["choices"][0]["message"]["content"] == "Final",
          "mistral5 prefilled [THINK] after [/INST] splits reasoning/content");
  }

  // 2e) Mistral v15 tool_gbnf validation (parallel=true and single function only="fn", parallel=false)
  {
    const std::string g_par = api.render_tool_gbnf(tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[CALL_ID]abc[ARGS]{\"x\":1}[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(parallel=true): accepts multi-call with and without [CALL_ID]");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared property for schema-constrained fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 tool_gbnf(parallel=true): rejects wrong property type for fn");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]undeclared[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(parallel=true): rejects undeclared function name");
    check(!grammar_accepts_text(tok, trie, g_par, "[TOOL_CALLS]fn[ARGS]{bad}"),
          "mistral5 tool_gbnf(parallel=true): rejects malformed JSON args");

    const json any_tools = json::array({
        json{{"type", "function"}, {"function", {{"name", "fn_any"}, {"parameters", {{"type", "object"}}}}}},
    });
    const std::string g_any = api.render_tool_gbnf(any_tools.dump(), "", true);
    check(grammar_accepts_text(tok, trie, g_any, "[TOOL_CALLS]fn_any[ARGS]{\"a\":[1,true,null,\"ok\"]}"),
          "mistral5 tool_gbnf: unconstrained object schema accepts rich JSON args");

    const std::string g_one = api.render_tool_gbnf(tools.dump(), "fn", false);
    check(grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[CALL_ID]cid_1[ARGS]{\"x\":1}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): accepts fn");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn2[ARGS]{\"y\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects other function");
    check(!grammar_accepts_text(tok, trie, g_one, "[TOOL_CALLS]fn[ARGS]{\"x\":1}[TOOL_CALLS]fn[ARGS]{\"x\":2}"),
          "mistral5 tool_gbnf(only=fn, parallel=false): rejects second call when parallel=false");
  }

  // 2f) Mistral forced tool calling enforces declared parameters JSON Schema & strict:true validation
  {
    const json strict_tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "fn"},
               {"strict", true},
               {"parameters",
                {{"type", "object"},
                 {"properties", {{"x", {{"type", "integer"}}}}},
                 {"required", json::array({"x"})},
                 {"additionalProperties", false}}}}}},
    });
    const std::string g_strict = api.render_tool_gbnf(strict_tools.dump(), "", true);
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{}"),
          "mistral5 strict tool_gbnf: rejects missing required field x");
    check(!grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
          "mistral5 strict tool_gbnf: rejects string for integer field x");
    check(grammar_accepts_text(tok, trie, g_strict, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
          "mistral5 strict tool_gbnf: accepts valid integer x=42");

    {
      auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
      seq.push_back(tok.data().eos);
      backend.inner.set_script(seq);
      auto res = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "required"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res.reply.status == 200, "mistral5 strict required tool_choice chat returns 200");
      const json j = json::parse(res.reply.body);
      check(j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict required tool_choice returns exact schema-valid arguments");
    }

    {
      const json ref_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "fn_int"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "integer"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
          json{{"type", "function"},
               {"function",
                {{"name", "fn_str"},
                 {"strict", true},
                 {"parameters",
                  {{"type", "object"},
                   {"$defs", {{"Item", {{"type", "string"}}}}},
                   {"properties", {{"v", {{"$ref", "#/$defs/Item"}}}}},
                   {"required", json::array({"v"})},
                   {"additionalProperties", false}}}}}},
      });
      const std::string g_refs = api.render_tool_gbnf(ref_tools.dump(), "", true);
      check(grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":7}[TOOL_CALLS]fn_str[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: isolated per-function $defs/$ref schemas accept matching types");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_int[ARGS]{\"v\":\"hi\"}"),
            "mistral5 tool_gbnf: fn_int rejects string even when fn_str defines $defs/Item as string");
      check(!grammar_accepts_text(tok, trie, g_refs, "[TOOL_CALLS]fn_str[ARGS]{\"v\":7}"),
            "mistral5 tool_gbnf: fn_str rejects integer even when fn_int defines $defs/Item as integer");
    }

    {
      const json bad_strict_tools = json::array({
          json{{"type", "function"},
               {"function",
                {{"name", "bad_fn"},
                 {"strict", true},
                 {"parameters", {{"type", "object"}, {"not", {{"type", "string"}}}}}}}},
      });
      for (const char* tc : {"required", "auto"}) {
        auto res = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", bad_strict_tools},
            {"tool_choice", tc},
            {"temperature", 0},
        }.dump());
        const std::string msg =
            std::string("mistral5 strict unsupported schema rejected with 400 under tool_choice=") + tc;
        check(res.reply.status == 400, msg.c_str());
      }
    }

    // 2f-ii) tool_choice="auto" (and omitted) with strict:true installs lazy grammar triggered on [TOOL_CALLS]
    {
      auto captured_grammar_accepts = [&](const std::shared_ptr<const vx::spec::Grammar>& g,
                                          const std::string& text) -> bool {
        if (!g) return false;
        auto st = g->start();
        const auto ids = tok.encode(text, true);
        std::vector<uint8_t> allow(static_cast<size_t>(tok.n_vocab()), 0);
        for (int32_t tid : ids) {
          g->allowed(st, allow);
          if (tid < 0 || static_cast<size_t>(tid) >= allow.size() || allow[static_cast<size_t>(tid)] == 0) return false;
          st = g->advance(st, tid);
        }
        g->allowed(st, allow);
        return allow[static_cast<size_t>(tok.data().eos)] != 0;
      };

      // Plain text reply succeeds without tool calls AND DecodeItem received the active lazy strict grammar
      backend.clear_grammar();
      {
        auto seq = tok.encode("Hello", false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_plain = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_plain.reply.status == 200, "mistral5 strict auto: plain text reply returns 200");
      const json j_plain = json::parse(res_plain.reply.body);
      check(!j_plain["choices"][0]["message"].contains("tool_calls") &&
                j_plain["choices"][0]["message"]["content"] == "Hello",
            "mistral5 strict auto: plain text reply preserves content without tool_calls");
      const auto g_auto = backend.grammar_copy();
      check(g_auto != nullptr, "mistral5 strict auto: DecodeItem receives non-null lazy grammar");
      check(captured_grammar_accepts(g_auto, "Hello"),
            "mistral5 strict auto: lazy grammar permits plain text before [TOOL_CALLS]");
      check(captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar accepts valid strict tool call");
      check(captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}"),
            "mistral5 strict auto: lazy grammar permits [THINK] before valid strict tool call");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}"),
            "mistral5 strict auto: lazy grammar rejects wrong argument type after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[TOOL_CALLS]fn[ARGS]{}"),
            "mistral5 strict auto: lazy grammar rejects missing required field after [TOOL_CALLS]");
      check(!captured_grammar_accepts(g_auto, "[THINK]ok[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"bad\"}"),
            "mistral5 strict auto: lazy grammar rejects invalid strict tool call after [THINK]");

      // Valid tool call with omitted tool_choice returns 200 with exact schema-valid arguments
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
      }
      auto res_call = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"temperature", 0},
          {"enable_thinking", false},
      }.dump());
      check(res_call.reply.status == 200, "mistral5 strict omitted tool_choice: valid tool call returns 200");
      const json j_call = json::parse(res_call.reply.body);
      check(j_call["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}",
            "mistral5 strict omitted tool_choice: returns exact schema-valid arguments");

      // Combining non-text response_format or stop sequences with strict tools returns HTTP 400
      auto res_rf = api.chat(json{
          {"model", "mistral5-nano-95b"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "auto"},
          {"response_format", {{"type", "json_object"}}},
          {"temperature", 0},
      }.dump());
      check(res_rf.reply.status == 400, "mistral5 strict auto + response_format=json_object rejected with 400");

      for (const char* tc : {"auto", "required"}) {
        auto res_stop = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", tc},
            {"stop", json::array({"}"})},
            {"temperature", 0},
        }.dump());
        check(res_stop.reply.status == 400, "mistral5 strict tool_choice + stop sequence rejected with 400");
      }

      // Multi-token plain ASCII "[TOOL_CALLS]..." (WITHOUT single control token ID) must NOT be parsed as tool_calls
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ascii = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ascii.reply.status == 200, "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] returns 200");
        const json ja = json::parse(res_ascii.reply.body);
        check(!ja["choices"][0]["message"].contains("tool_calls") &&
                  ja["choices"][0]["finish_reason"] == "stop",
              "mistral5 strict auto: multi-token ASCII [TOOL_CALLS] stays plain content without tool_calls");
      }

      // Truncated strict tool call (unclosed JSON, e.g. max_tokens) must NOT emit partial tool_calls (non-stream & stream)
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_tr = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr.reply.status == 200, "mistral5 strict auto: truncated call non-stream returns 200");
        const json jtr = json::parse(res_tr.reply.body);
        check(!jtr["choices"][0]["message"].contains("tool_calls") &&
                  jtr["choices"][0]["finish_reason"] != "tool_calls",
              "mistral5 strict auto: truncated JSON never finalizes as tool_calls (non-stream)");

        backend.inner.set_script(seq);
        auto res_tr_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_tr_s.stream != nullptr, "mistral5 strict auto: truncated call stream opens");
        bool saw_tc_delta = false;
        std::string fin_tr;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_tr_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) saw_tc_delta = true;
          if (!ch["finish_reason"].is_null()) fin_tr = ch["finish_reason"].get<std::string>();
        }
        check(!saw_tc_delta && fin_tr != "tool_calls",
              "mistral5 strict auto: truncated JSON never streams tool_calls delta or finish_reason=tool_calls");
      }

      // Complete strict auto tool call in streaming mode emits tool_calls delta + finish_reason="tool_calls"
      {
        auto seq = tok.encode("[TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        seq.push_back(tok.data().eos);
        backend.inner.set_script(seq);
        auto res_ok_s = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "auto"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_ok_s.stream != nullptr, "mistral5 strict auto: valid call stream opens");
        std::string streamed_args, fin_ok;
        for (;;) {
          std::string ev;
          bool timed_out = false;
          if (!res_ok_s.stream->pop(ev, 5000, timed_out)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                streamed_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) fin_ok = ch["finish_reason"].get<std::string>();
        }
        check(streamed_args == "{\"x\":42}" && fin_ok == "tool_calls",
              "mistral5 strict auto: valid streaming call emits complete arguments and finish_reason=tool_calls");
      }

      // Non-Mistral Qwen4 dialect rejects strict:true under tool_choice="auto" with HTTP 400
      static constexpr const char* kQwenTmpl =
          "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
      vx::serve::Tokenizer qtok(make_test_vocab(kQwenTmpl));
      vx::serve::ChatTemplate qtmpl(kQwenTmpl, "", "<|im_end|>");
      auto qtrie = make_trie(qtok);
      ScriptedBackend qbackend(qtok.n_vocab(), qtok.data().eos);
      vx::serve::SchedConfig qsc;
      qsc.park_slots = 0;
      qsc.max_snapshots = 0;
      vx::serve::Scheduler qsched(qbackend, qsc);
      vx::serve::ApiConfig qac;
      qac.model_id = "qwen4-test";
      qac.reuse = false;
      vx::serve::Api qapi(qsched, qtok, &qtmpl, qtrie, qac);
      auto res_q = qapi.chat(json{
          {"model", "qwen4-test"},
          {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
          {"tools", strict_tools},
          {"tool_choice", "auto"},
          {"temperature", 0},
      }.dump());
      check(res_q.reply.status == 400, "non-Mistral dialect rejects strict:true under tool_choice=auto with 400");

      // Qwen4 strict required streaming must hold back deltas until complete call (no partial tool_calls on truncation)
      {
        auto q_trunc = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42", true);
        q_trunc.push_back(qtok.data().eos);
        qbackend.set_script(q_trunc);
        auto rq_ns = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ns.reply.status == 200, "qwen4 strict required truncated non-stream returns 200");
        const json jq_ns = json::parse(rq_ns.reply.body);
        check(!jq_ns["choices"][0]["message"].contains("tool_calls"),
              "qwen4 strict required truncated non-stream omits incomplete tool_calls");

        qbackend.set_script(q_trunc);
        auto rq_st = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_st.stream != nullptr, "qwen4 strict required truncated stream opens");
        bool q_saw_tc = false;
        std::string q_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_st.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) q_saw_tc = true;
          if (!ch["finish_reason"].is_null()) q_fin = ch["finish_reason"].get<std::string>();
        }
        check(!q_saw_tc && q_fin != "tool_calls",
              "qwen4 strict required truncated stream emits zero partial tool_calls deltas");

        auto q_ok = qtok.encode("<tool_call>\n<function=fn>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call>", true);
        q_ok.push_back(qtok.data().eos);
        qbackend.set_script(q_ok);
        auto rq_ok = qapi.chat(json{
            {"model", "qwen4-test"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"stream", true},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(rq_ok.stream != nullptr, "qwen4 strict required complete stream opens");
        std::string q_args, q_ok_fin;
        for (;;) {
          std::string ev;
          bool to = false;
          if (!rq_ok.stream->pop(ev, 5000, to)) break;
          if (ev == "[DONE]") break;
          const json cj = json::parse(ev);
          const json& ch = cj["choices"][0];
          if (ch["delta"].contains("tool_calls")) {
            for (const auto& tcd : ch["delta"]["tool_calls"]) {
              if (tcd.contains("function") && tcd["function"].contains("arguments"))
                q_args += tcd["function"]["arguments"].get<std::string>();
            }
          }
          if (!ch["finish_reason"].is_null()) q_ok_fin = ch["finish_reason"].get<std::string>();
        }
        check(q_args == "{\"x\":42}" && q_ok_fin == "tool_calls",
              "qwen4 strict required complete stream emits full arguments and finish_reason=tool_calls");
      }
      qsched.stop();

      // Selecting a non-strict function B when sibling A is strict:true must allow stop sequences (no false 400)
      {
        const json mixed_tools = json::array({
            strict_tools[0],
            json{{"type", "function"},
                 {"function",
                  {{"name", "fn_non_strict"},
                   {"strict", false},
                   {"parameters", {{"type", "object"}, {"properties", {{"y", {{"type", "string"}}}}}}}}}},
        });
        auto seq_b = tok.encode("[TOOL_CALLS]fn_non_strict[ARGS]{\"y\":\"ok\"}", true);
        seq_b.push_back(tok.data().eos);
        backend.inner.set_script(seq_b);
        auto res_b = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn_non_strict"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_b.reply.status == 200,
              "selecting non-strict function B with stop sequence succeeds even when sibling A is strict:true");

        auto res_a = api.chat(json{
            {"model", "mistral5-nano-95b"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", mixed_tools},
            {"tool_choice", {{"type", "function"}, {"function", {{"name", "fn"}}}}},
            {"stop", json::array({"END"})},
            {"temperature", 0},
            {"enable_thinking", false},
        }.dump());
        check(res_a.reply.status == 400,
              "selecting strict function A with stop sequence is still rejected with 400");
      }

      // Prefilled [THINK] + strict tool_choice="required": multi-token ASCII "[/THINK][TOOL_CALLS]..." must NOT exit reasoning
      {
        static constexpr const char* kPrefillThinkTmpl =
            "{{- bos_token }}"
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]"
            "{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}"
            "{% endif %}"
            "{% endfor %}"
            "{% if add_generation_prompt %}[THINK]{% endif %}";
        vx::serve::Tokenizer ptok(make_mistral_test_vocab("tekken-num3", kPrefillThinkTmpl, true));
        vx::serve::ChatTemplate ptmpl(kPrefillThinkTmpl, "<s>", "</s>");
        auto ptrie = make_trie(ptok);
        ScriptedBackend pbackend(ptok.n_vocab(), ptok.data().eos);
        vx::serve::SchedConfig psc;
        psc.park_slots = 0;
        psc.max_snapshots = 0;
        vx::serve::Scheduler psched(pbackend, psc);
        vx::serve::ApiConfig pac;
        pac.model_id = "mistral5-think";
        pac.thinking_default = true;
        pac.reuse = false;
        vx::serve::Api papi(psched, ptok, &ptmpl, ptrie, pac);

        // Multi-token ASCII (parse_special=false) does NOT trigger think_end token ID -> stays in reasoning, zero tool_calls
        auto bad_seq = ptok.encode("[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":\"wrong\"}", /*parse_special=*/false);
        bad_seq.push_back(ptok.data().eos);
        pbackend.set_script(bad_seq);
        auto res_spoof = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_spoof.reply.status == 200, "prefilled [THINK] strict required ASCII spoof returns 200");
        const json jsp = json::parse(res_spoof.reply.body);
        check(!jsp["choices"][0]["message"].contains("tool_calls") &&
                  jsp["choices"][0]["finish_reason"] != "tool_calls",
              "prefilled [THINK] strict required ignores multi-token ASCII [/THINK] and registers zero tool_calls");

        // Real single control token [/THINK] triggers grammar + reasoning end -> valid strict tool call emitted
        auto good_seq = ptok.encode("thought[/THINK][TOOL_CALLS]fn[ARGS]{\"x\":42}", /*parse_special=*/true);
        good_seq.push_back(ptok.data().eos);
        pbackend.set_script(good_seq);
        auto res_ok_th = papi.chat(json{
            {"model", "mistral5-think"},
            {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
            {"tools", strict_tools},
            {"tool_choice", "required"},
            {"temperature", 0},
        }.dump());
        check(res_ok_th.reply.status == 200, "prefilled [THINK] strict required real [/THINK] token returns 200");
        const json jok = json::parse(res_ok_th.reply.body);
        check(jok["choices"][0]["message"]["reasoning_content"] == "thought" &&
                  jok["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"x\":42}" &&
                  jok["choices"][0]["finish_reason"] == "tool_calls",
              "prefilled [THINK] strict required real [/THINK] token parses reasoning + schema-valid tool_calls");
        psched.stop();
      }
    }
  }

  // 2g) AmpereXceed logprobs parity on Mistral 5 chat endpoint & HTTP 400 on vision image without vision backend
  {
    auto seq = tok.encode("Hello", false);
    seq.push_back(tok.data().eos);
    backend.inner.set_script(seq);
    auto res_lp = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"temperature", 0},
        {"logprobs", true},
        {"top_logprobs", 2},
    }.dump());
    check(res_lp.reply.status == 200, "mistral5 chat with logprobs returns 200");
    const json jlp = json::parse(res_lp.reply.body);
    check(jlp["choices"][0].contains("logprobs") && jlp["choices"][0]["logprobs"]["content"].is_array() &&
              !jlp["choices"][0]["logprobs"]["content"].empty(),
          "mistral5 chat emits OpenAI logprobs payload cleanly");

    auto res_img = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"},
                                       {"content", json::array({json{{"type", "image_url"},
                                                                     {"image_url", {{"url", "data:image/png;base64,AAAA"}}}}})}}})},
        {"temperature", 0},
    }.dump());
    check(res_img.reply.status == 400, "mistral5 chat rejects image_url cleanly with 400 when vision backend is absent");

    // Per-request vx_ko_en_penalty rejected with HTTP 400 when backend sets supports_ko_en_penalty=false
    backend.inner.bi.supports_ko_en_penalty = false;
    auto res_kp_force = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "force:3.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_force.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty='force:3.0' with 400");
    auto res_kp_num = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 1.5},
        {"temperature", 0},
    }.dump());
    check(res_kp_num.reply.status == 400, "mistral5 chat rejects active vx_ko_en_penalty=1.5 with 400");
    auto res_kp_flag = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty_force", true},
        {"temperature", 0},
    }.dump());
    check(res_kp_flag.reply.status == 400, "mistral5 chat rejects vx_ko_en_penalty_force=true with 400");
    backend.inner.set_script(seq);
    auto res_kp_zero = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", 0.0},
        {"temperature", 0},
    }.dump());
    check(res_kp_zero.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty=0.0");
    backend.inner.set_script(seq);
    auto res_kp_str0 = api.chat(json{
        {"model", "mistral5-nano-95b"},
        {"messages", json::array({json{{"role", "user"}, {"content", "Hello"}}})},
        {"vx_ko_en_penalty", "0.0"},
        {"temperature", 0},
    }.dump());
    check(res_kp_str0.reply.status == 200, "mistral5 chat allows disabled vx_ko_en_penalty='0.0'");
  }

  sched.stop();

  // 3) Reproducible mode batch invariance: stochastic (T > 0) requests stay on plain 1-token decode
  //    even when explicit --draft 1 is configured and concurrency exceeds max_rows.
  {
    struct InspectReproBackend final : public vx::serve::Backend {
      std::unique_ptr<vx::serve::Backend> inner;
      std::atomic<int> max_seen_draft_nodes{0};
      explicit InspectReproBackend(const vx::serve::MockConfig& mc) : inner(vx::serve::make_mock_backend(mc)) {}
      const vx::serve::BackendInfo& info() const override { return inner->info(); }
      int open() override { return inner->open(); }
      void close(int slot) override { inner->close(slot); }
      int position(int slot) const override { return inner->position(slot); }
      void prefill(std::vector<vx::serve::PrefillItem>& items) override { inner->prefill(items); }
      void decode(std::vector<vx::serve::DecodeItem>& items) override {
        for (const auto& it : items) {
          int cur = max_seen_draft_nodes.load();
          while (it.policy.max_nodes > cur && !max_seen_draft_nodes.compare_exchange_weak(cur, it.policy.max_nodes)) {}
        }
        inner->decode(items);
      }
      vx::serve::BackendStats stats() const override { return inner->stats(); }
    };
    struct CollectSink final : public vx::serve::Sink {
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      std::vector<int32_t> tokens;
      bool on_tokens(const int32_t* t, size_t n) override {
        std::lock_guard lk(mu);
        tokens.insert(tokens.end(), t, t + n);
        return true;
      }
      void on_done(vx::serve::Finish, const vx::serve::Usage&, const std::string&) override {
        std::lock_guard lk(mu);
        done = true;
        cv.notify_all();
      }
      bool cancelled() const override { return false; }
      void wait() {
        std::unique_lock lk(mu);
        cv.wait_for(lk, std::chrono::seconds(10), [&] { return done; });
      }
    };

    auto run_batch = [&](int n_req, int& max_draft_seen) -> std::vector<int32_t> {
      vx::serve::MockConfig mc;
      mc.n_vocab = 64;
      mc.eos = {1};
      mc.max_slots = 6;
      mc.max_context = 128;
      mc.max_rows = 4;
      mc.salt = 2026;
      InspectReproBackend rb(mc);
      vx::serve::SchedConfig rsc;
      rsc.reproducible = true;
      rsc.draft_explicit = true;
      rsc.policy.max_nodes = 1;
      rsc.policy.max_depth = 1;
      rsc.park_slots = 0;
      rsc.max_snapshots = 0;
      vx::serve::Scheduler rsched(rb, rsc);
      std::vector<std::shared_ptr<CollectSink>> sinks;
      for (int i = 0; i < n_req; ++i) {
        auto sk = std::make_shared<CollectSink>();
        vx::serve::GenRequest req;
        req.prompt = {5, 6, 7, 8};
        req.max_tokens = 12;
        req.draft_nodes = 1;
        req.sampler.temperature = 0.7f;
        req.seed = 3;
        req.reuse = false;
        req.sink = sk;
        sinks.push_back(sk);
        rsched.submit(std::move(req));
      }
      for (auto& sk : sinks) {
        sk->wait();
        check(sk->done, "reproducible stochastic batch: request completed");
      }
      max_draft_seen = rb.max_seen_draft_nodes.load();
      std::vector<int32_t> first_toks = sinks[0]->tokens;
      for (int i = 1; i < n_req; ++i) {
        check(sinks[i]->tokens == first_toks, "reproducible stochastic batch: all identical peers match bit-identically");
      }
      rsched.stop();
      return first_toks;
    };

    int d1 = -1, d5 = -1;
    const auto out_n1 = run_batch(1, d1);
    const auto out_n5 = run_batch(5, d5);
    check(d1 == 0 && d5 == 0,
          "reproducible stochastic batch: explicit --draft 1 stays on plain 1-token decode (max_nodes==0) for N=1 and N=5");
    check(out_n1 == out_n5 && !out_n1.empty(),
          "reproducible stochastic batch: N=1 and N=5 (max_rows=4, T=0.7, seed=3) produce bit-identical tokens");
  }
}

}  // namespace

int main() {
  test_think_without_prefill_and_budget();
  test_streaming_tool_calls_json_fallback_and_gbnf();
  test_http_endpoints_and_metadata();
  test_dmtp_policy_host();
  test_parse_util_and_env_registry();
  test_grammar_fast_helpers_exact_parity();
  test_mode_presets_and_selection_opts();
  test_v042_jump_forward_and_anthropic_api();
  test_v050_m3_hicache_radix_l2_l3();
  test_v050_m4_async_cpu_overlap();
  test_v050_m6_lora_and_model_hotswap();
  test_pr48_p0_01_prefix_disk_cache_ownership();
  test_pr48_p1_03_no_reuse_blocks_shared_prefix_and_lcp();
  test_pr48_p1_05_l3_promotion_respects_ram_cap();
  test_pr48_p1_08_lora_conflict_while_active();
  test_pr48_p1_12_draft_explicit_zero();
  test_pr48_p1_15_anthropic_stream_input_and_cache_tokens();
  test_pr48_r2_l1_to_l2_eviction_respects_ram_cap();
  test_pr48_r2_atomic_lora_batch_and_multireplica();
  test_pr48_r2_ko_en_penalty_force_propagation();
  test_pr48_r3_sleep_lora_concurrent_request();
  test_pr48_r3_lora_post_mutation_throw_and_fault_latch();
  test_pr48_r4_prefix_compat_hash_chunk_max();
  test_pr48_r5_exact_prompt_reuse_only_for_pf_far();
  test_mistral5_tekken_and_serve_protocol();
  std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
  return 0;
}
