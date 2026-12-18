#include "core/env_registry.h"
#include "core/parse_util.h"
#include "serve/anthropic.h"
#include "serve/backend.h"
#include "serve/chat_template.h"
#include "serve/grammar.h"
#include "serve/http_server.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sched.h"
#include "serve/selection_opts.h"
#include "serve/tokenizer.h"
#include "spec/dmtp_policy.h"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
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

void test_tekken_and_mistral_protocol() {
  using namespace vx::serve;
  using Pieces = std::vector<std::string>;
  const std::string mistral_template = "<s>[INST]{{ messages[0]['content'] }}[/INST]";
  auto vocab = make_test_vocab(mistral_template);
  // Keep only the byte alphabet. A Qwen <think> token would select the Qwen router.
  vocab.tokens.resize(256);
  vocab.types.resize(256);
  vocab.pre = "tekken-num3";
  vocab.add_bos = true;
  const Pieces specials = {"<s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"};
  std::string special_text;
  std::vector<int32_t> special_ids;
  for (const auto& tag : specials) {
    special_text += tag;
    special_ids.push_back(static_cast<int32_t>(vocab.tokens.size()));
    vocab.tokens.push_back(tag);
    vocab.types.push_back(kTokControl);
  }
  vocab.bos = special_ids.front();
  vocab.eos = special_ids.back();
  const int32_t whole = static_cast<int32_t>(vocab.tokens.size());
  vocab.tokens.push_back("weather");  // No merge rules can produce this token.
  vocab.types.push_back(kTokNormal);

  Tokenizer tok(vocab);
  check(tok.pre_split("1234567") == Pieces{"1", "234", "567"}, "num3 groups from the right");
  check(tok.pre_split("2026") == Pieces{"2", "026"}, "num3 preserves leading zero");
  check(tok.pre_split("12") == Pieces{"12"}, "num3 short number");
  check(tok.pre_split("camelCase") == Pieces{"camel", "Case"}, "Tekken camel case");
  check(tok.pre_split("HTTPServer") == Pieces{"HTTPServer"}, "Tekken acronym");
  check(tok.pre_split("한ABC") == Pieces{"한", "ABC"}, "Hangul before capitals");
  check(tok.pre_split("ABC한") == Pieces{"ABC한"}, "Hangul after capitals");
  check(tok.pre_split("a\u0301B") == Pieces{"a\u0301", "B"}, "mark follows lowercase letter");
  check(tok.pre_split("\u0301ABC") == Pieces{"\u0301ABC"}, "mark as optional lead");
  check(tok.pre_split("!!\u0301ABC") == Pieces{"!!\u0301", "ABC"}, "punctuation absorbs mark");
  check(tok.encode("weather", false) == std::vector<int32_t>{whole}, "num3 ignores merges");
  check(tok.encode(special_text, true) == special_ids, "each Mistral tag is one token");
  check(tok.decode(special_ids) == special_text, "Mistral tags round trip");
  vocab.pre = "tekken";
  Tokenizer single(std::move(vocab));
  check(single.pre_split("2026") == Pieces{"2", "0", "2", "6"}, "Tekken single digits");
  check(single.encode("weather", false) == std::vector<int32_t>{whole}, "Tekken ignores merges");

  // Capture the actual prompt order for /v1/completions, including any inserted BOS.
  struct RecordingBackend final : Backend {
    ScriptedBackend scripted;
    std::vector<int32_t> prompt;
    explicit RecordingBackend(const Tokenizer& t) : scripted(t.n_vocab(), t.data().eos) {}
    const BackendInfo& info() const override { return scripted.info(); }
    int open() override { return scripted.open(); }
    void close(int slot) override { scripted.close(slot); }
    int position(int slot) const override { return scripted.position(slot); }
    void prefill(std::vector<PrefillItem>& items) override {
      for (const auto& item : items) prompt.insert(prompt.end(), item.tokens.begin(), item.tokens.end());
      scripted.prefill(items);
    }
    void decode(std::vector<DecodeItem>& items) override { scripted.decode(items); }
    BackendStats stats() const override { return scripted.stats(); }
  };
  SchedConfig sc;
  sc.park_slots = 0;
  sc.max_snapshots = 0;
  ApiConfig ac;
  ac.model_id = "mistral";
  ac.thinking_default = true;
  ac.reuse = false;
  ac.share_system_prompt = false;
  ac.temperature = 0.f;
  json req = {{"messages", json::array({json{{"role", "user"}, {"content", "hi"}}})}};
  auto tools = [](const char* name) {
    const json function = {{"name", name}, {"parameters", {{"type", "object"}}}};
    return json::array({json{{"type", "function"}, {"function", function}}});
  };
  {
    ChatTemplate tmpl(mistral_template, "<s>", "</s>");
    RecordingBackend backend(tok);
    Scheduler sched(backend, sc);
    Api api(sched, tok, &tmpl, make_trie(tok), ac);
    backend.scripted.set_script(tok.encode("[THINK]step 1[/THINK]final answer", true));
    auto res = api.chat(req.dump());
    check(res.reply.status == 200, "Mistral chat succeeds");
    const json msg = json::parse(res.reply.body).at("choices").at(0).at("message");
    check(msg.at("reasoning_content") == "step 1", "Mistral reasoning");
    check(msg.at("content") == "final answer", "Mistral final answer");

    backend.scripted.set_script(tok.encode("[THINK]plan[/THINK]ok", true));
    req["stream"] = true;
    auto stream = api.chat(req.dump()).stream;
    check(stream != nullptr, "Mistral SSE stream");
    std::string reasoning, content;
    for (;;) {
      std::string event;
      bool timeout = false;
      check(stream->pop(event, 5000, timeout), "Mistral stream ended before DONE");
      if (event == "[DONE]") break;
      const json chunk = json::parse(event);
      if (chunk.at("choices").empty()) continue;
      const auto& delta = chunk.at("choices").at(0).at("delta");
      if (delta.contains("reasoning_content")) {
        check(content.empty(), "reasoning precedes answer");
        reasoning += delta.at("reasoning_content").get<std::string>();
      }
      content += delta.value("content", "");
    }
    check(reasoning == "plan" && content == "ok", "Mistral SSE separates reasoning and content");

    req["stream"] = false;
    req["tools"] = tools("get_weather");
    const std::string args = R"({"city":"Seoul","meta":{"a":"}b"}})";
    backend.scripted.set_script(tok.encode("[TOOL_CALLS]get_weather[ARGS]" + args, true));
    auto call = api.chat(req.dump());
    check(call.reply.status == 200, "Mistral tool request succeeds");
    const json choice = json::parse(call.reply.body).at("choices").at(0);
    check(choice.at("finish_reason") == "tool_calls", "Mistral tool finish reason");
    const auto& calls = choice.at("message").at("tool_calls");
    check(calls.size() == 1, "one Mistral tool call");
    const auto& fn = calls.at(0).at("function");
    check(fn.at("name") == "get_weather", "Mistral function name");
    check(fn.at("arguments") == args, "nested JSON with quoted brace preserved byte-for-byte");

    backend.scripted.set_script({tok.data().eos});
    for (const char* prompt : {"hi", "<s>hi"}) {
      backend.prompt.clear();
      auto completion = api.completions(json{{"prompt", prompt}}.dump());
      check(completion.reply.status == 200, "Mistral completions succeeds");
      check(backend.prompt == std::vector<int32_t>{tok.data().bos, 'h', 'i'}, "exactly one leading BOS");
    }
  }

  const std::string qwen_template = "<|im_start|>user\n{{ messages[0]['content'] }}<|im_end|>\n<|im_start|>assistant\n";
  Tokenizer qwen(make_test_vocab(qwen_template));
  ChatTemplate tmpl(qwen_template, "", "<|im_end|>");
  ScriptedBackend backend(qwen.n_vocab(), qwen.data().eos);
  Scheduler sched(backend, sc);
  ac.model_id = "qwen4-35b-a3b";
  Api api(sched, qwen, &tmpl, make_trie(qwen), ac);
  req["tools"] = tools("foo");
  const std::string literal = R"(hello [TOOL_CALLS]foo[ARGS]{"a":1})";
  backend.set_script(qwen.encode("<think>note [/THINK] still reasoning</think>" + literal, true));
  auto res = api.chat(req.dump());
  check(res.reply.status == 200, "Qwen chat with tools succeeds");
  const json msg = json::parse(res.reply.body).at("choices").at(0).at("message");
  check(msg.at("reasoning_content") == "note [/THINK] still reasoning", "Qwen ignores Mistral closing tag");
  check(msg.at("content") == literal, "Qwen preserves literal Mistral tool syntax");
  check(!msg.contains("tool_calls"), "no spurious Qwen tool call");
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

  // 3. --mode lossless: Mode::Exact + lossless_preset=true (admits kcheck_compat lossless formats on Ampere!)
  {
    const std::map<std::string, std::string> opts = {{"mode", "lossless"}};
    const Selection s = build_serve_selection(opts);
    check(s.mode == Mode::Exact && s.lossless_preset && !s.fast_preset, "lossless mode sets Exact + lossless_preset");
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

  if (sB) sB->stop();
  svr.stop();
}

}  // namespace

int main() {
  test_tekken_and_mistral_protocol();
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
  std::cout << "serve_protocol_fixture: " << g_checks << " checks passed\n";
  return 0;
}
