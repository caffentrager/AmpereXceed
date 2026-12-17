#include "serve/http_server.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <string_view>
#include <thread>

#include <httplib/httplib.h>

#include "core/error.h"
#include "serve/anthropic.h"
#include "serve/ollama.h"
#include "serve/openai.h"
#include "serve/sha256.h"

namespace vx::serve {

bool is_loopback(const std::string& host) {
  std::string h;
  h.reserve(host.size());
  for (unsigned char ch : host) h.push_back(static_cast<char>(std::tolower(ch)));
  if (h == "localhost" || h == "::1" || h == "[::1]") return true;
  if (h.rfind("127.", 0) == 0) {
    int dots = 0, cur = -1;
    for (size_t i = 4; i < h.size(); ++i) {
      const char ch = h[i];
      if (ch == '.') {
        if (cur < 0 || cur > 255 || ++dots > 2) return false;
        cur = -1;
      } else if (ch >= '0' && ch <= '9') {
        cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
        if (cur > 255) return false;
      } else {
        return false;
      }
    }
    return dots == 2 && cur >= 0 && cur <= 255;
  }
  return false;
}

namespace {
bool valid_port_str(std::string_view p) {
  if (p.empty() || p.size() > 5) return false;
  unsigned val = 0;
  for (char ch : p) {
    if (ch < '0' || ch > '9') return false;
    val = val * 10u + static_cast<unsigned>(ch - '0');
  }
  return val <= 65535u;
}
std::string strip_host_port(std::string h) {
  if (h.empty()) return {};
  if (h.front() == '[') {
    const size_t rb = h.find(']');
    if (rb == std::string::npos) return {};
    if (rb + 1 == h.size()) return h.substr(0, rb + 1);
    if (h[rb + 1] == ':' && valid_port_str(std::string_view(h).substr(rb + 2))) return h.substr(0, rb + 1);
    return {};  // rejects forged suffixes like "[::1].evil.com" or non-numeric ports
  }
  const size_t colon = h.rfind(':');
  if (colon != std::string::npos && h.find(':') == colon) {
    if (!valid_port_str(std::string_view(h).substr(colon + 1))) return {};
    return h.substr(0, colon);
  }
  return h;
}
std::string media_type_essence(std::string_view ct) {
  const size_t semi = ct.find(';');
  if (semi != std::string_view::npos) ct = ct.substr(0, semi);
  while (!ct.empty() && (ct.front() == ' ' || ct.front() == '\t')) ct.remove_prefix(1);
  while (!ct.empty() && (ct.back() == ' ' || ct.back() == '\t')) ct.remove_suffix(1);
  std::string out;
  out.reserve(ct.size());
  for (unsigned char ch : ct) out.push_back(static_cast<char>(std::tolower(ch)));
  return out;
}
// constant-time comparison over fixed-length SHA-256 digests (no length-modulo timing leak)
bool same_key(const std::string& a, const std::string& b) {
  const std::string ha = sha256_hex(a.data(), a.size());
  const std::string hb = sha256_hex(b.data(), b.size());
  volatile uint8_t d = static_cast<uint8_t>(ha.size() ^ hb.size());
  const size_t n = std::min(ha.size(), hb.size());
  for (size_t i = 0; i < n; ++i) d = static_cast<uint8_t>(d | (static_cast<uint8_t>(ha[i]) ^ static_cast<uint8_t>(hb[i])));
  return d == 0;
}
}  // namespace

struct HttpServer::Impl {
  mutable std::shared_mutex api_mu;
  Api* api_ptr = nullptr;
  HttpServer::SwapFn swap_fn;
  HttpConfig c;
  httplib::Server svr;
  std::thread th;
  int bound = 0;
  std::mutex log_mu;
  std::ofstream log;

  Impl(Api& a, const HttpConfig& cfg) : api_ptr(&a), c(cfg) {
    svr.set_tcp_nodelay(true);
  }

  static std::string sanitize_log_field(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char ch : s) {
      if (ch < 0x20u || ch == 0x7fu) out.push_back('?');
      else out.push_back(static_cast<char>(ch));
    }
    return out;
  }

  void access(const httplib::Request& req, int status, double ms) {
    if (!log.is_open()) return;
    std::lock_guard lk(log_mu);
    log << std::format("{} {} {} {} {:.1f}ms\n", std::chrono::system_clock::now().time_since_epoch().count(),
                       sanitize_log_field(req.remote_addr),
                       sanitize_log_field(req.method) + " " + sanitize_log_field(req.path),
                       status, ms);
    log.flush();
  }

  static void reply(httplib::Response& res, const HttpReply& r) {
    res.status = r.status;
    res.set_content(r.body, r.content_type);
  }

  // A streaming reply: SSE events pulled from the request's queue on this connection's thread. A failed write = the
  // client is gone: the queue is marked and the scheduler cancels the request at the next window boundary.
  static void stream(httplib::Response& res, const Api::Result& r) {
    auto q = r.stream;
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(r.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 1000, timed_out)) {
            std::string batch;
            batch.reserve(std::max<size_t>(256u, ev.size() + 8u));
            bool done = false;
            for (;;) {
              batch.append("data: ");
              batch.append(ev);
              batch.append("\n\n");
              if (ev == "[DONE]") {
                done = true;
                break;
              }
              if (batch.size() >= 65536u) break;
              bool nb_to = false;
              if (!q->pop(ev, 0, nb_to)) {
                if (!nb_to) done = true;  // closed without [DONE] (cancelled)
                break;
              }
            }
            if (!sink.write(batch.data(), batch.size())) {
              q->client_gone();
              return false;
            }
            if (done) sink.done();
            return true;
          }
          if (!timed_out) {  // closed without [DONE] (cancelled)
            sink.done();
            return true;
          }
          if (sink.is_writable && !sink.is_writable()) {
            q->client_gone();
            return false;
          }
          static const std::string ping = ": ping\n\n";  // SSE comment keeps proxies and idle checks quiet
          if (!sink.write(ping.data(), ping.size())) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  // Ollama's streaming form: one JSON object per line (application/x-ndjson), converted from the OpenAI events
  static void stream_lines(httplib::Response& res, const OllamaResult& o) {
    auto q = o.stream;
    auto conv = o.line;
    res.status = 200;
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [q, conv](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 1000, timed_out)) {
            if (ev == "[DONE]") {
              sink.done();
              return true;
            }
            const std::string l = conv(ev);
            if (!l.empty()) {
              const std::string line = l + "\n";
              if (!sink.write(line.data(), line.size())) {
                q->client_gone();
                return false;
              }
            }
            return true;
          }
          if (!timed_out) {
            sink.done();
            return true;
          }
          if (sink.is_writable && !sink.is_writable()) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  // Anthropic Messages API streaming SSE: typed `event: <type>\ndata: <json>\n\n` frames converted from OpenAI events.
  static void stream_anthropic(httplib::Response& res, const AnthropicResult& ar) {
    auto q = ar.stream;
    auto conv = ar.sse_chunk;
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-VX-Request", std::to_string(ar.request));
    res.set_chunked_content_provider(
        "text/event-stream",
        [q, conv](size_t, httplib::DataSink& sink) {
          std::string ev;
          bool timed_out = false;
          if (q->pop(ev, 1000, timed_out)) {
            std::string batch;
            bool done = false;
            for (;;) {
              batch.append(conv(ev));
              if (ev == "[DONE]") {
                done = true;
                break;
              }
              if (batch.size() >= 65536u) break;
              bool nb_to = false;
              if (!q->pop(ev, 0, nb_to)) {
                if (!nb_to) done = true;
                break;
              }
            }
            if (!batch.empty() && !sink.write(batch.data(), batch.size())) {
              q->client_gone();
              return false;
            }
            if (done) sink.done();
            return true;
          }
          if (!timed_out) {
            sink.done();
            return true;
          }
          if (sink.is_writable && !sink.is_writable()) {
            q->client_gone();
            return false;
          }
          static const std::string ping = "event: ping\ndata: {\"type\":\"ping\"}\n\n";
          if (!sink.write(ping.data(), ping.size())) {
            q->client_gone();
            return false;
          }
          return true;
        },
        [q](bool success) {
          if (!success) q->client_gone();
        });
  }

  void routes() {
    svr.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
      if (!c.cors_allow_origin.empty()) {
        res.set_header("Access-Control-Allow-Origin", c.cors_allow_origin);
        res.set_header(
            "Access-Control-Allow-Headers",
            "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta, openai-beta, "
            "x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, "
            "x-stainless-runtime, x-stainless-runtime-version, x-stainless-retry-count, x-stainless-timeout");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
      }
      if (req.path == "/health") {
        if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
          res.status = 204;
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.method != "GET" && req.method != "HEAD") {
          res.status = 405;
          res.set_header("Allow", "GET, HEAD");
          res.set_content(R"json({"error":{"message":"method not allowed on /health","type":"invalid_request_error","param":null,"code":"method_not_allowed"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.get_header_value_u64("Content-Length") > 0 ||
            req.has_header("Transfer-Encoding")) {
          res.status = 400;
          res.set_content(R"json({"error":{"message":"/health does not accept a request body","type":"invalid_request_error","param":null,"code":"invalid_request"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
      }
      // Localhost DNS-rebinding & Browser CSRF guards: when bound to loopback without an API key,
      // reject forged/duplicate Host headers and cross-origin browser requests unless --cors-allow-origin is configured.
      if (c.api_key.empty() && is_loopback(c.host)) {
        const size_t n_host = req.headers.count("Host");
        const std::string raw_host = req.get_header_value("Host");
        const std::string host_hdr = strip_host_port(raw_host);
        if (n_host > 1 || (n_host == 0 && req.version == "HTTP/1.1") ||
            (n_host > 0 && (raw_host.empty() || host_hdr.empty() || !is_loopback(host_hdr)))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"forbidden Host header on unauthenticated loopback listener (DNS rebinding guard); pass --host <addr> and --api-key <key> when serving via Docker or a reverse proxy","type":"invalid_request_error","param":null,"code":"forbidden_host"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
          res.status = 204;
          return httplib::Server::HandlerResponse::Handled;
        }
        const std::string origin_hdr = req.get_header_value("Origin");
        if (!origin_hdr.empty() && (c.cors_allow_origin.empty() || (c.cors_allow_origin != "*" && c.cors_allow_origin != origin_hdr))) {
          res.status = 403;
          res.set_content(R"json({"error":{"message":"cross-origin browser request blocked on unauthenticated localhost; pass --cors-allow-origin <origin> or --api-key <key> (with --host 0.0.0.0 if listening beyond loopback)","type":"invalid_request_error","param":null,"code":"forbidden_origin"}})json",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
        // RFC 9112 §6.3: requests without Content-Length or Transfer-Encoding carry a 0-length body.
        const bool has_post_body = !req.body.empty() ||
                                   req.get_header_value_u64("Content-Length") > 0 ||
                                   req.has_header("Transfer-Encoding");
        if (req.method == "POST" && has_post_body) {
          const std::string ct = media_type_essence(req.get_header_value("Content-Type"));
          if (ct != "application/json") {
            res.status = 415;
            res.set_content(R"json({"error":{"message":"Content-Type must be application/json on POST endpoints","type":"invalid_request_error","param":null,"code":"unsupported_media_type"}})json",
                            "application/json");
            return httplib::Server::HandlerResponse::Handled;
          }
        }
      } else if (req.method == "OPTIONS" && !c.cors_allow_origin.empty()) {
        res.status = 204;
        return httplib::Server::HandlerResponse::Handled;
      }
      if (!c.api_key.empty()) {
        const std::string h = req.get_header_value("Authorization");
        const std::string xk = req.get_header_value("x-api-key");
        const std::string want = "Bearer " + c.api_key;
        if (!same_key(h, want) && !same_key(xk, c.api_key)) {
          res.status = 401;
          res.set_content(R"({"error":{"message":"invalid or missing API key","type":"invalid_request_error","param":null,"code":"invalid_api_key"}})",
                          "application/json");
          return httplib::Server::HandlerResponse::Handled;
        }
      }
      return httplib::Server::HandlerResponse::Unhandled;
    });
    auto post_gen = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        Api::Result r;
        {
          std::shared_lock lk(api_mu);
          if (!api_ptr) {
            reply(res, HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress","type":"server_error"}})"});
            return;
          }
          r = chat ? api_ptr->chat(req.body, is_closed) : api_ptr->completions(req.body, is_closed);
        }
        if (r.stream) stream(res, r);
        else reply(res, r.reply);
      };
    };
    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
      res.status = 200;
      res.set_content("Ollama is running", "text/plain");
    });
    svr.Post("/v1/chat/completions", post_gen(true));
    svr.Post("/v1/completions", post_gen(false));
    svr.Post("/v1/messages", [this](const httplib::Request& req, httplib::Response& res) {
      auto is_closed = [&req]() { return req.is_connection_closed(); };
      AnthropicResult ar;
      {
        std::shared_lock lk(api_mu);
        if (!api_ptr) {
          reply(res, HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress","type":"server_error"}})"});
          return;
        }
        ar = anthropic_messages(*api_ptr, req.body, api_ptr->model_id(), is_closed);
      }
      if (ar.stream) stream_anthropic(res, ar);
      else reply(res, ar.reply);
    });
    svr.Post("/v1/messages/count_tokens", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      if (!api_ptr) { reply(res, HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"}); return; }
      reply(res, anthropic_count_tokens(*api_ptr, req.body, api_ptr->model_id()));
    });
    svr.Get("/v1/models", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->models() : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Post("/v1/models/swap", [this](const httplib::Request& req, httplib::Response& res) {
      std::unique_lock lk(api_mu);
      if (!swap_fn) {
        reply(res, HttpReply{501, "application/json", R"({"error":{"message":"model hot-swap not enabled on this server","type":"invalid_request_error"}})"});
        return;
      }
      try {
        reply(res, swap_fn(req.body, [this](Api* next_api) { api_ptr = next_api; }));
      } catch (const std::exception& e) {
        reply(res, HttpReply{500, "application/json", std::format(R"({{"error":{{"message":"{}","type":"server_error"}}}})", sanitize_log_field(e.what()))});
      }
    });
    svr.Get(R"(/v1/models/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->model_by_id(req.matches[1]) : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Get("/v1/lora", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->lora_list() : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Post("/v1/lora", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->lora_update(req.body) : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Get("/v1/status", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->status() : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Get("/metrics", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->metrics() : HttpReply{503, "text/plain", ""});
    });
    svr.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->health() : HttpReply{503, "application/json", R"({"status":"swapping"})"});
    });
    svr.Post("/v1/cancel", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->cancel(req.body) : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Post("/v1/sleep", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->sleep_wake(true) : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    svr.Post("/v1/wake", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->sleep_wake(false) : HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
    });
    auto ollama = [this](bool chat) {
      return [this, chat](const httplib::Request& req, httplib::Response& res) {
        auto is_closed = [&req]() { return req.is_connection_closed(); };
        OllamaResult o;
        {
          std::shared_lock lk(api_mu);
          if (!api_ptr) {
            reply(res, HttpReply{503, "application/json", R"({"error":{"message":"model swap in progress"}})"});
            return;
          }
          o = chat ? ollama_chat(*api_ptr, req.body, api_ptr->model_id(), is_closed)
                   : ollama_generate(*api_ptr, req.body, api_ptr->model_id(), is_closed);
        }
        if (o.stream) stream_lines(res, o);
        else reply(res, o.reply);
      };
    };
    svr.Post("/api/chat", ollama(true));
    svr.Post("/api/generate", ollama(false));
    svr.Get("/api/tags", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? ollama_tags(api_ptr->model_id(), api_ptr->model_meta()) : HttpReply{503, "application/json", "{}"});
    });
    svr.Get("/api/version", [](const httplib::Request&, httplib::Response& res) { reply(res, ollama_version()); });
    svr.Get("/api/ps", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? ollama_ps(api_ptr->model_id(), api_ptr->sleeping(), api_ptr->model_meta()) : HttpReply{503, "application/json", "{}"});
    });
    svr.Post("/api/show", [this](const httplib::Request&, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? ollama_show(api_ptr->model_id(), api_ptr->model_meta()) : HttpReply{503, "application/json", "{}"});
    });
    svr.Post("/tokenize", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->tokenize(req.body) : HttpReply{503, "application/json", "{}"});
    });
    svr.Post("/detokenize", [this](const httplib::Request& req, httplib::Response& res) {
      std::shared_lock lk(api_mu);
      reply(res, api_ptr ? api_ptr->detokenize(req.body) : HttpReply{503, "application/json", "{}"});
    });
    svr.set_logger([this](const httplib::Request& req, const httplib::Response& res) {
      if (!log.is_open()) return;
      double ms = 0.0;
      if (req.start_time_ != (std::chrono::steady_clock::time_point::min)()) {
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - req.start_time_).count();
        if (ms < 0.0) ms = 0.0;
      }
      access(req, res.status, ms);
    });
    svr.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
      try {
        if (ep) std::rethrow_exception(ep);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "http: unhandled exception on %s %s: %s\n", req.method.c_str(), req.path.c_str(), e.what());
      } catch (...) {
        std::fprintf(stderr, "http: unhandled non-std exception on %s %s\n", req.method.c_str(), req.path.c_str());
      }
      res.status = 500;
      res.set_content(R"({"error":{"message":"internal server error","type":"server_error","param":null,"code":null}})", "application/json");
    });
  }
};

HttpServer::HttpServer(Api& api, const HttpConfig& c) : impl_(std::make_unique<Impl>(api, c)) {}
HttpServer::~HttpServer() { stop(); }

void HttpServer::start() {
  Impl& m = *impl_;
  if (!is_loopback(m.c.host) && m.c.api_key.empty())
    fail("refusing to listen on {} without an API key (--api-key or VX_API_KEY): only localhost is open by default", m.c.host);
  for (unsigned char ch : m.c.cors_allow_origin) {
    if (ch < 0x20 || ch == 0x7f) fail("invalid control character in --cors-allow-origin");
  }
  if (!m.c.access_log.empty()) {
    const std::filesystem::path log_path(
        std::u8string_view(reinterpret_cast<const char8_t*>(m.c.access_log.data()), m.c.access_log.size()));
    m.log.open(log_path, std::ios::app);
    if (!m.log.is_open()) fail("cannot open access log: {}", m.c.access_log);
  }
  const int threads = std::max(4, m.c.threads);
  m.svr.new_task_queue = [threads] {
    return new httplib::ThreadPool(static_cast<size_t>(threads), 0, static_cast<size_t>(threads) * 4);
  };
  m.svr.set_read_timeout(30);
  m.svr.set_header_read_timeout(m.c.header_read_timeout_ms > 0 ? m.c.header_read_timeout_ms : 10000);
  m.svr.set_write_timeout(600);
  m.svr.set_payload_max_length(64ull << 20);
  m.routes();
  if (m.c.port == 0) {
    m.bound = m.svr.bind_to_any_port(m.c.host);
    if (m.bound <= 0) fail("cannot bind {}", m.c.host);
  } else {
    if (!m.svr.bind_to_port(m.c.host, m.c.port)) fail("cannot bind {}:{} (in use?)", m.c.host, m.c.port);
    m.bound = m.c.port;
  }
  m.th = std::thread([&m] { m.svr.listen_after_bind(); });
  m.svr.wait_until_ready();
}

void HttpServer::stop() {
  if (!impl_) return;
  if (impl_->svr.is_running()) impl_->svr.stop();
  if (impl_->th.joinable()) impl_->th.join();
}

int HttpServer::port() const { return impl_->bound; }

void HttpServer::wait() {
  if (impl_->th.joinable()) impl_->th.join();
}

void HttpServer::set_swap_handler(SwapFn fn) {
  std::unique_lock lk(impl_->api_mu);
  impl_->swap_fn = std::move(fn);
}

}  // namespace vx::serve
