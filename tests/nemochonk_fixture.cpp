// Offline + GPU parity fixture for Mistral 5 Nano (GGUF arch "nemochonk"):
//   1. Model binding & ledger validation (GDP + Dense, GDP-only, MQA+DSA + Latent MoE, embedded MTP)
//   2. tekken-num3 pre-tokenizer (right-aligned 3-digit grouping, case splitting, ignore_merges, specials)
//   3. CPU FP32 RefModel determinism, DSA top-k (> top_k), and router weight sum
//   4. CUDA Engine vs CPU RefModel exact parity (native BF16 + FP32 KV, batched prefill, VRAM hot-expert cache,
//      PlanarQ8 dp4a auto-trunk + F16 KV, slot snapshot/restore)
//   5. Serving Backend (`make_nemochonk_backend`) lifecycle + logprobs + snapshots
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/ggml_types.h"
#include "gguf/gguf.h"
#include "model/qwen4exp.h"
#include "nemochonk/nemochonk_cpu_moe.h"
#include "nemochonk/nemochonk_ref.h"
#include "plan/ledger.h"
#include "serve/chat_template.h"
#include "serve/tokenizer.h"

#if defined(VX_HAVE_CUDA)
#include <cuda_runtime.h>
#include "nemochonk/nemochonk_backend.h"
#include "nemochonk/nemochonk_engine.h"
#include "spec/sampler.h"
#endif

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_fail;
  }
}

#if defined(VX_HAVE_CUDA)
int32_t argmax_vec(const std::vector<float>& v) {
  int32_t best = 0;
  float bv = -std::numeric_limits<float>::infinity();
  for (int32_t i = 0; i < static_cast<int32_t>(v.size()); ++i) {
    if (v[static_cast<size_t>(i)] > bv) {
      bv = v[static_cast<size_t>(i)];
      best = i;
    }
  }
  return best;
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}
#endif

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1e30f;
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30f;
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

}  // namespace

int main() {
  namespace fs = std::filesystem;
  const uint64_t uniq_tag = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const fs::path tmp = fs::temp_directory_path() / ("vx_nemochonk_fixture_" + std::to_string(uniq_tag) + ".gguf");
  vx::nemochonk::write_synthetic_nemochonk_gguf(tmp, /*seed=*/12345, /*use_mxfp4_experts=*/true, /*indexer_top_k=*/4);

  // 0. Host CpuMoePool FP16 subnormal Q8_0 scale accuracy check (2^-15 -> 0x0200, 2^-24 -> 0x0001)
  {
    vx::nemochonk::CpuMoePool pool(2);
    std::vector<float> row(32, 0.0f);
    // amax / 127.0 == 2^-15 -> amax = 127.0 * 2^-15
    row[0] = 127.0f * std::ldexp(1.0f, -15);
    std::vector<uint8_t> q8(34, 0);
    pool.convert_matrix_to_q8_0(reinterpret_cast<const uint8_t*>(row.data()),
                                static_cast<uint32_t>(vx::GgmlType::F32), 1, 32, 32 * sizeof(float), q8.data());
    uint16_t d16 = 0;
    std::memcpy(&d16, q8.data(), 2);
    check(d16 == 0x0200u, "Q8_0 FP16 subnormal scale 2^-15 encodes as 0x0200");
    row[0] = 127.0f * std::ldexp(1.0f, -24);
    pool.convert_matrix_to_q8_0(reinterpret_cast<const uint8_t*>(row.data()),
                                static_cast<uint32_t>(vx::GgmlType::F32), 1, 32, 32 * sizeof(float), q8.data());
    std::memcpy(&d16, q8.data(), 2);
    check(d16 == 0x0001u, "Q8_0 FP16 min subnormal scale 2^-24 encodes as 0x0001");
  }

  // 1. GGUF open, validate, bind_model, ledger state_shape
  const auto mf = vx::gguf::ModelFiles::open(tmp);
  check(mf.validate().empty(), "synthetic nemochonk GGUF validate() empty");
  const auto mb = vx::model::bind_model(mf);
  check(mb.hp.is_nemochonk(), "arch == nemochonk");
  check(mb.missing.empty(), "no missing tensors");
  check(mb.unknown.empty(), "no unknown tensors");
  check(mb.hp.n_layer == 3, "n_layer == 3 body layers");
  check(mb.hp.n_layer_nextn == 1, "n_layer_nextn == 1");
  check(mb.has_mtp && mb.has_embedded_mtp, "embedded MTP detected");
  check(mb.kinds.size() == 3 && mb.kinds[0] == vx::model::LayerKind::GDN &&
            mb.kinds[1] == vx::model::LayerKind::GDN && mb.kinds[2] == vx::model::LayerKind::QSA,
        "layer kinds GDN, GDN, QSA");
  check(mb.bytes.routed_expert > 0 && mb.bytes.dense > 0 && mb.bytes.token_embd > 0 && mb.bytes.mtp > 0,
        "byte categories populated");
  const auto ss = vx::plan::state_shape(mb);
  check(ss.n_gdn == 2 && ss.n_qsa == 1 && ss.ix_ratio == 1 && ss.conv_dim == 2816,
        "ledger state_shape matches NemoChonk");

  // 1B. "mistral5" architecture alias binds identically to "nemochonk"
  {
    const fs::path tmp_m5 = fs::temp_directory_path() / ("vx_mistral5_fixture_" + std::to_string(uniq_tag) + ".gguf");
    vx::nemochonk::write_synthetic_nemochonk_gguf(tmp_m5, /*seed=*/54321, /*use_mxfp4_experts=*/true,
                                                  /*indexer_top_k=*/4, /*arch=*/"mistral5");
    const auto mf_m5 = vx::gguf::ModelFiles::open(tmp_m5);
    const auto mb_m5 = vx::model::bind_model(mf_m5);
    check(mb_m5.hp.arch == "mistral5" && mb_m5.hp.is_nemochonk(), "arch mistral5 recognized as nemochonk");
    check(mb_m5.missing.empty() && mb_m5.unknown.empty(), "mistral5 binds with 0 missing and 0 unknown tensors");
    check(mb_m5.has_embedded_mtp, "mistral5 embedded MTP detected");
    std::error_code ec_m5;
    fs::remove(tmp_m5, ec_m5);
  }

  // 2. tekken-num3 tokenizer + chat template
  {
    const auto vd = vx::serve::load_vocab_gguf(mf);
    check(vd.pre == "tekken-num3", "vocab pre == tekken-num3");
    check(vd.add_bos, "add_bos == true");
    vx::serve::Tokenizer tok(vd);
    const auto p_num7 = tok.pre_split("1234567");
    check(p_num7.size() == 3 && p_num7[0] == "1" && p_num7[1] == "234" && p_num7[2] == "567",
          "tekken-num3 right-aligned 3-digit split (1234567 -> 1, 234, 567)");
    const auto p_num4 = tok.pre_split("2026");
    check(p_num4.size() == 2 && p_num4[0] == "2" && p_num4[1] == "026",
          "tekken-num3 right-aligned 3-digit split (2026 -> 2, 026)");
    const auto p_camel = tok.pre_split("camelCase");
    check(p_camel.size() == 2 && p_camel[0] == "camel" && p_camel[1] == "Case",
          "tekken-num3 camelCase split");
    const auto p_ko_uc = tok.pre_split("\xED\x95\x9C" "ABC");  // "한ABC" -> ["한", "ABC"]
    check(p_ko_uc.size() == 2 && p_ko_uc[0] == "\xED\x95\x9C" && p_ko_uc[1] == "ABC",
          "tekken-num3 mixed Hangul+uppercase backtracking split");
    const auto ids_hello = tok.encode("hello", false);
    check(ids_hello.size() == 1 && ids_hello[0] == tok.find("hello"),
          "tekken-num3 ignore_merges matches whole normal token");
    const std::string prompt_txt = "<s>[INST]hello[/INST][THINK]hi[/THINK]ok</s>";
    const auto ids_sp = tok.encode(prompt_txt, true);
    check(tok.decode(ids_sp) == prompt_txt, "tekken-num3 special tokens lossless round-trip");
    check(ids_sp.front() == vd.bos && ids_sp.back() == vd.eos, "BOS/EOS ids match");

    vx::serve::ChatTemplate tmpl(vd.chat_template, "<s>", "</s>");
    nlohmann::ordered_json msgs = nlohmann::ordered_json::array({{{"role", "user"}, {"content", "hello"}}});
    const std::string rendered = tmpl.render(msgs, nlohmann::ordered_json(), true, nlohmann::ordered_json());
    check(rendered == "<s>[INST]hello[/INST]", "Mistral chat template renders cleanly");
  }

  // 3. CPU FP32 RefModel determinism + DSA > top_k (8 tokens > indexer_top_k=4)
  const std::vector<int32_t> seq = {1, 3, 25, 40, 80, 110, 150, 200};
  vx::nemochonk::RefModel ref(mf, mb, 2);
  std::vector<std::vector<float>> ref_logits;
  vx::nemochonk::StepTrace trace;
  for (size_t i = 0; i < seq.size(); ++i) {
    ref_logits.push_back(ref.step(seq[i], &trace));
    check(std::isfinite(trace.logits_l2) && trace.logits_l2 > 0.0f, "RefModel logits finite and non-zero");
    double wsum = 0.0;
    for (float w : trace.layers[2].topk_weights) wsum += w;
    check(std::fabs(wsum - mb.hp.expert_weights_scale) < 1e-4, "MoE normalized router weights sum to scale (3.16)");
  }
  ref.reset();
  const auto ref_repeat = ref.step_tokens(seq, true);
  check(max_abs_diff(ref_repeat, ref_logits.back()) == 0.0f, "RefModel reset + replay bit-exact");

#if defined(VX_HAVE_CUDA)
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
    // 4A. CUDA Engine exact mode (native BF16 + FP32 KV + pure CPU AVX2 MoE overlap)
    {
      vx::nemochonk::EngineConfig cfg;
      cfg.max_slots = 2;
      cfg.max_context = 64;
      cfg.prefill_chunk = 3;
      cfg.trunk_q8 = 0;
      cfg.kv_fp32 = true;
      cfg.expert_vram_bytes = 0;
      cfg.mtp_draft_k = 0;
      vx::nemochonk::Engine eng(mf, mb, cfg);
      const int sl = eng.open_slot();
      float worst = 0.0f;
      int argmax_ok = 0;
      for (size_t i = 0; i < seq.size(); ++i) {
        const auto z = eng.decode_one(sl, seq[i]);
        worst = std::max(worst, max_abs_diff(z, ref_logits[i]));
        if (argmax_vec(z) == argmax_vec(ref_logits[i])) ++argmax_ok;
      }
      std::printf("CUDA exact (BF16+FP32KV, CPU-AVX2 MoE): max_abs_diff=%.6f, argmax=%d/%zu\n",
                  worst, argmax_ok, seq.size());
      check(worst < 1e-3f, "CUDA exact decode_one matches CPU RefModel (< 1e-3)");
      check(argmax_ok == static_cast<int>(seq.size()), "CUDA exact argmax matches CPU RefModel 8/8");

      // 4B. Batched prefill (chunk=3 over 8 tokens -> chunks 3,3,2) vs CPU RefModel
      eng.reset_slot(sl);
      const auto pf_z = eng.prefill(sl, seq, true);
      const float pf_diff = max_abs_diff(pf_z, ref_logits.back());
      std::printf("CUDA batched prefill (chunk=3): max_abs_diff=%.6f\n", pf_diff);
      check(pf_diff < 1e-3f, "CUDA batched prefill matches CPU RefModel (< 1e-3)");
      check(argmax_vec(pf_z) == argmax_vec(ref_logits.back()), "CUDA batched prefill argmax matches");

      // 4E. Slot snapshot & restore
      eng.reset_slot(sl);
      eng.prefill(sl, {seq[0], seq[1], seq[2], seq[3]}, false);
      const auto snap = eng.save_slot(sl);
      check(snap.pos == 4, "snapshot pos == 4");
      const int sl2 = eng.open_slot();
      eng.load_slot(sl2, snap);
      check(eng.position(sl2) == 4, "restored slot pos == 4");
      const auto rest_z = eng.prefill(sl2, {seq[4], seq[5], seq[6], seq[7]}, true);
      const float rest_diff = max_abs_diff(rest_z, pf_z);
      std::printf("CUDA snapshot/restore diff=%.7f\n", rest_diff);
      check(rest_diff < 1e-5f, "snapshot/restore bit-consistent (< 1e-5)");
      eng.close_slot(sl);
      eng.close_slot(sl2);
    }

    // 4C. Dynamic VRAM Hot-Expert Cache parity (MXFP4 on GPU!)
    {
      vx::nemochonk::EngineConfig cfg;
      cfg.max_slots = 1;
      cfg.max_context = 64;
      cfg.prefill_chunk = 4;
      cfg.trunk_q8 = 0;
      cfg.kv_fp32 = true;
      cfg.expert_vram_bytes = 32ll * 1024 * 1024;
      cfg.mtp_draft_k = 0;
      vx::nemochonk::Engine eng(mf, mb, cfg);
      const int sl = eng.open_slot();
      // Pass 1 warms cache; Pass 2 runs with VRAM hits!
      (void)eng.prefill(sl, seq, false);
      eng.reset_slot(sl);
      float worst = 0.0f;
      for (size_t i = 0; i < seq.size(); ++i) {
        const auto z = eng.decode_one(sl, seq[i]);
        worst = std::max(worst, max_abs_diff(z, ref_logits[i]));
      }
      const auto es = eng.stats();
      std::printf("CUDA VRAM hot-expert cache: slots=%d, hits=%llu, misses=%llu, max_abs_diff=%.6f\n",
                  es.expert_cache_slots, static_cast<unsigned long long>(es.expert_hits),
                  static_cast<unsigned long long>(es.expert_misses), worst);
      check(es.expert_hits > 0, "VRAM hot-expert cache served hits");
      check(worst < 1e-3f, "CUDA VRAM MXFP4 expert matches CPU RefModel (< 1e-3)");
      eng.close_slot(sl);
    }

    // 4D. PlanarQ8 dp4a auto-trunk + F16 KV parity
    {
      vx::nemochonk::EngineConfig cfg;
      cfg.max_slots = 1;
      cfg.max_context = 64;
      cfg.prefill_chunk = 4;
      cfg.trunk_q8 = 1;
      cfg.kv_fp32 = false;
      cfg.expert_vram_bytes = 32ll * 1024 * 1024;
      cfg.mtp_draft_k = 0;
      vx::nemochonk::Engine eng(mf, mb, cfg);
      const int sl = eng.open_slot();
      const auto z_q8 = eng.prefill(sl, seq, true);
      const double cos_s = cosine_sim(z_q8, ref_logits.back());
      std::printf("CUDA PlanarQ8 dp4a + F16 KV: cosine=%.6f, argmax_ref=%d, argmax_q8=%d\n",
                  cos_s, argmax_vec(ref_logits.back()), argmax_vec(z_q8));
      check(eng.stats().trunk_quantized_q8, "PlanarQ8 trunk active");
      check(cos_s > 0.998, "PlanarQ8 dp4a cosine similarity > 0.998 vs FP32 RefModel");
      eng.close_slot(sl);
    }

    // 4F. Embedded blk.3 MTP lossless speculative decode + GDP/KV rollback + snapshot/restore
    {
      vx::nemochonk::EngineConfig base_cfg;
      base_cfg.max_slots = 1;
      base_cfg.max_context = 64;
      base_cfg.prefill_chunk = 4;
      base_cfg.trunk_q8 = 0;
      base_cfg.kv_fp32 = true;
      base_cfg.expert_vram_bytes = 0;
      base_cfg.mtp_draft_k = 0;
      vx::nemochonk::Engine base_eng(mf, mb, base_cfg);
      const int bsl = base_eng.open_slot();
      const auto base_pf = base_eng.prefill(bsl, seq, true);
      std::vector<int32_t> ref_gen;
      int32_t cur = argmax_vec(base_pf);
      ref_gen.push_back(cur);
      std::vector<float> base_final_z;
      for (int step = 0; step < 12; ++step) {
        base_final_z = base_eng.decode_one(bsl, cur);
        cur = argmax_vec(base_final_z);
        ref_gen.push_back(cur);
      }
      base_eng.close_slot(bsl);

      // Run MTP k=3 (p_min=0.0 -> drafts every step, heavily exercising GDP/KV rollback!)
      vx::nemochonk::EngineConfig mtp_cfg = base_cfg;
      mtp_cfg.max_slots = 2;
      mtp_cfg.mtp_draft_k = 3;
      mtp_cfg.mtp_p_min = 0.0f;
      vx::nemochonk::Engine mtp_eng(mf, mb, mtp_cfg);
      check(mtp_eng.has_mtp() && mtp_eng.stats().mtp_active, "embedded blk.3 MTP active");
      const int msl = mtp_eng.open_slot();
      const auto mtp_pf = mtp_eng.prefill(msl, seq, true);
      check(max_abs_diff(mtp_pf, base_pf) < 1e-5f, "MTP prefill logits match non-MTP (< 1e-5)");

      std::vector<int32_t> mtp_gen;
      mtp_gen.push_back(argmax_vec(mtp_pf));
      while (mtp_gen.size() < ref_gen.size()) {
        const int rem = static_cast<int>(ref_gen.size() - mtp_gen.size());
        auto emitted = mtp_eng.decode_spec_greedy(msl, mtp_gen.back(), std::min(3, rem - 1));
        for (int32_t tok : emitted) mtp_gen.push_back(tok);
      }
      check(mtp_gen == ref_gen, "MTP decode_spec_greedy bit-exact identical to non-MTP across 12 tokens");
      check(mtp_eng.position(msl) == static_cast<int>(seq.size()) + 12, "MTP slot position matches after rollback");

      // Verify final state after speculative rollbacks produces bit-consistent next logits
      const auto mtp_next_z = mtp_eng.decode_one(msl, mtp_gen.back());
      const auto base_next_z = [&] {
        vx::nemochonk::Engine be2(mf, mb, base_cfg);
        const int s = be2.open_slot();
        be2.prefill(s, seq, false);
        for (size_t i = 0; i + 1 < ref_gen.size(); ++i) (void)be2.decode_one(s, ref_gen[i]);
        auto z = be2.decode_one(s, ref_gen.back());
        be2.close_slot(s);
        return z;
      }();
      const float mtp_state_diff = max_abs_diff(mtp_next_z, base_next_z);
      std::printf("CUDA embedded MTP (k=3) greedy parity: %zu/%zu exact, post-rollback diff=%.7f, steps=%llu\n",
                  mtp_gen.size(), ref_gen.size(), mtp_state_diff,
                  static_cast<unsigned long long>(mtp_eng.stats().mtp_steps));
      check(mtp_state_diff < 1e-5f, "MTP GDP/KV rollback state bit-consistent (< 1e-5)");

      // Verify confidence early-stop (n_dft == 0 path) + snapshot/restore with MTP active
      mtp_eng.reset_slot(msl);
      const auto pf2 = mtp_eng.prefill(msl, seq, true);
      const auto msnap = mtp_eng.save_slot(msl);
      const int msl2 = mtp_eng.open_slot();
      mtp_eng.load_slot(msl2, msnap);
      const auto step_a = mtp_eng.decode_spec_greedy(msl, argmax_vec(pf2), 2);
      const auto step_b = mtp_eng.decode_spec_greedy(msl2, argmax_vec(pf2), 2);
      check(step_a == step_b, "MTP snapshot/restore produces identical speculative decode");

      // Verify spec_draft_and_verify + spec_abort recovery (leaves engine clean for next call!)
      auto vb_ab = mtp_eng.spec_draft_and_verify(msl2, step_b.back(), 2);
      check(vb_ab.drafts.size() == 2 && vb_ab.target_logits.size() == 3 * static_cast<size_t>(mb.hp.n_vocab),
            "spec_draft_and_verify returned expected batch shape");
      mtp_eng.spec_abort(msl2);
      const auto post_abort_z = mtp_eng.decode_one(msl2, argmax_vec(pf2));
      check(post_abort_z.size() == static_cast<size_t>(mb.hp.n_vocab), "engine usable after spec_abort");

      // Verify confidence early-stop (mtp_p_min = 0.999 -> n_dft == 0 path stays bit-exact)
      vx::nemochonk::EngineConfig hi_cfg = mtp_cfg;
      hi_cfg.mtp_p_min = 0.999f;
      vx::nemochonk::Engine hi_eng(mf, mb, hi_cfg);
      const int hsl = hi_eng.open_slot();
      const auto hpf = hi_eng.prefill(hsl, seq, true);
      std::vector<int32_t> hi_gen;
      hi_gen.push_back(argmax_vec(hpf));
      for (int s = 0; s < 4; ++s) {
        auto em = hi_eng.decode_spec_greedy(hsl, hi_gen.back(), 3);
        for (int32_t tok : em) hi_gen.push_back(tok);
      }
      check(hi_gen.size() >= 5 && std::equal(hi_gen.begin(), hi_gen.begin() + 5, ref_gen.begin()),
            "MTP confidence early-stop (p_min=0.999) bit-exact");
      hi_eng.close_slot(hsl);

      mtp_eng.close_slot(msl);
      mtp_eng.close_slot(msl2);
    }

    // 4G. Large-T prefill (T=70 > sub_T=64): sub-chunking, IMMA Tensor Core, GPU radix DSA,
    //     T>8 single-pass CPU MoE, hybrid PCIe 4-slot GPU streamer, D2D cache fill, and MTP d_streams aliasing.
    {
      std::vector<int32_t> seq70;
      seq70.reserve(70);
      for (int i = 0; i < 70; ++i) {
        seq70.push_back(1 + ((i * 37 + 11) % 240));
      }
      const int32_t next_tok = 42;
      ref.reset();
      const auto ref_z70 = ref.step_tokens(seq70, true);
      const auto ref_z71 = ref.step(next_tok);

      // 4G-1: Exact mode (BF16 + FP32 KV + T>8 CPU MoE + GPU radix DSA + MTP active)
      {
        vx::nemochonk::EngineConfig cfg;
        cfg.max_slots = 1;
        cfg.max_context = 128;
        cfg.prefill_chunk = 128;
        cfg.trunk_q8 = 0;
        cfg.kv_fp32 = true;
        cfg.expert_vram_bytes = 0;
        cfg.mtp_draft_k = 2;
        vx::nemochonk::Engine eng(mf, mb, cfg);
        const int sl = eng.open_slot();
        const auto z70 = eng.prefill(sl, seq70, true);
        const auto z71 = eng.decode_one(sl, next_tok);
        const float d70 = max_abs_diff(z70, ref_z70);
        const float d71 = max_abs_diff(z71, ref_z71);
        std::printf("CUDA large-T exact (T=70 > sub_T=64): pf_diff=%.6f, post_dec_diff=%.6f\n", d70, d71);
        check(d70 < 1e-3f, "large-T exact prefill (T=70) matches CPU RefModel (< 1e-3)");
        check(argmax_vec(z70) == argmax_vec(ref_z70), "large-T exact prefill argmax matches");
        check(d71 < 1e-3f, "large-T post-prefill decode_one matches CPU RefModel (< 1e-3)");
        eng.close_slot(sl);
      }

      // 4G-2: PlanarQ8 IMMA + F16 KV + partial VRAM cache (mix of VRAM hits, PCIe stream, and CPU MoE) + MTP
      {
        vx::nemochonk::EngineConfig cfg;
        cfg.max_slots = 1;
        cfg.max_context = 128;
        cfg.prefill_chunk = 128;
        cfg.trunk_q8 = 1;
        cfg.kv_fp32 = false;
        cfg.expert_vram_bytes = 64ll * 1024;  // ~7 slots out of 16 experts -> exercises cached + streamed + CPU together
        cfg.mtp_draft_k = 2;
        cfg.mtp_p_min = 0.0f;
        vx::nemochonk::Engine eng(mf, mb, cfg);
        const int sl = eng.open_slot();

        // Pass 1 (cold cache): exercises PCIe streaming + D2D empty-slot fill + CPU MoE
        const auto z_cold = eng.prefill(sl, seq70, true);
        const auto es1 = eng.stats();
        const double cos_cold = cosine_sim(z_cold, ref_z70);

        // Pass 2 (warm partial cache): exercises grouped VRAM dp4a hits + PCIe streaming + CPU MoE simultaneously
        eng.reset_slot(sl);
        const auto z_warm = eng.prefill(sl, seq70, true);
        const auto es2 = eng.stats();
        const double cos_warm = cosine_sim(z_warm, ref_z70);
        const double cos_cw = cosine_sim(z_cold, z_warm);
        const float cold_warm_diff = max_abs_diff(z_cold, z_warm);
        const auto spec_out = eng.decode_spec_greedy(sl, argmax_vec(z_warm), 2);

        std::printf("CUDA large-T PlanarQ8+IMMA+Stream (T=70): slots=%d, hits1=%llu, hits2=%llu, "
                    "stream_jobs=%llu, d2d_admits=%llu, cos_cold=%.6f, cos_warm=%.6f, cos_cw=%.6f, "
                    "cold_vs_warm=%.6f, spec_emitted=%zu\n",
                    es2.expert_cache_slots,
                    static_cast<unsigned long long>(es1.expert_hits),
                    static_cast<unsigned long long>(es2.expert_hits),
                    static_cast<unsigned long long>(es1.expert_streamed_jobs),
                    static_cast<unsigned long long>(es1.expert_d2d_admits),
                    cos_cold, cos_warm, cos_cw, cold_warm_diff, spec_out.size());
        check(eng.has_mtp() && es2.mtp_active, "large-T embedded MTP active");
        check(es2.expert_cache_slots > 0 && es2.expert_cache_slots < 16,
              "large-T partial VRAM cache allocated (< E experts)");
        check(es1.expert_streamed_jobs > 0, "large-T cold prefill executed PCIe GPU expert streaming");
        check(es1.expert_d2d_admits > 0, "large-T cold prefill executed zero-PCIe D2D cache admission");
        check(es2.expert_hits > es1.expert_hits, "large-T warm prefill served VRAM cache hits");
        check(cos_cold > 0.995, "large-T cold PlanarQ8+Stream cosine > 0.995 vs RefModel");
        check(cos_warm > 0.995, "large-T warm PlanarQ8+Hits+Stream cosine > 0.995 vs RefModel");
        check(cos_cw > 0.999 && cold_warm_diff < 0.05f, "large-T cold vs warm hybrid MoE consistent");
        check(!spec_out.empty(), "large-T post-prefill MTP decode_spec_greedy succeeded");
        eng.close_slot(sl);
      }
    }

    // 5. Serving Backend (`make_nemochonk_backend`) with embedded MTP active
    {
      std::string notes;
      std::map<std::string, std::string> opt = {{"slots", "2"}, {"ctx", "64"}, {"kv", "f32"}, {"draft", "2"}, {"draft-conf", "0.0"}};
      auto be = vx::nemochonk::make_nemochonk_backend(mf, mb, opt, notes);
      check(be->info().n_vocab == mb.hp.n_vocab, "backend n_vocab matches");
      check(be->info().snapshots, "backend supports snapshots");
      check(be->info().drafter && be->info().auto_draft_nodes == 2, "backend embedded MTP active (k=2)");
      const int sl = be->open();
      check(sl >= 0, "backend open slot");
      std::vector<vx::serve::PrefillItem> pitems(1);
      pitems[0].slot = sl;
      pitems[0].tokens = seq;
      pitems[0].want_logits = true;
      be->prefill(pitems);
      check(pitems[0].logits.size() == static_cast<size_t>(mb.hp.n_vocab), "backend prefill returned logits");
      check(be->position(sl) == static_cast<int>(seq.size()), "backend position == seq.size()");

      const auto snap_id = be->snapshot(sl);
      check(snap_id > 0 && be->snapshot_position(snap_id) == static_cast<int>(seq.size()), "backend snapshot ok");

      // 5A. Greedy + logprobs + MTP active
      vx::spec::SamplerConfig scfg;
      scfg.temperature = 0.0f;
      vx::spec::SamplerState sst;
      std::vector<vx::serve::DecodeItem> ditems(1);
      ditems[0].slot = sl;
      ditems[0].root = argmax_vec(pitems[0].logits);
      ditems[0].cfg = &scfg;
      ditems[0].st = &sst;
      ditems[0].seed = 42;
      ditems[0].policy.max_nodes = 2;
      ditems[0].want_top_logprobs = 3;
      be->decode(ditems);
      check(ditems[0].error_status == 0 && !ditems[0].out.empty(), "backend MTP greedy decode succeeded");
      check(ditems[0].logprobs.size() == ditems[0].out.size() && ditems[0].logprobs[0].top.size() == 3,
            "backend MTP logprobs populated");

      // 5B. Restore + stochastic lossless speculative sampling (temp=1.0, min_p=0.005)
      check(be->restore(snap_id, sl) && be->position(sl) == static_cast<int>(seq.size()), "backend restore ok");
      vx::spec::SamplerConfig scfg_stoch;
      scfg_stoch.temperature = 1.0f;
      scfg_stoch.min_p = 0.005f;
      vx::spec::SamplerState sst_stoch;
      ditems[0].cfg = &scfg_stoch;
      ditems[0].st = &sst_stoch;
      ditems[0].seed = 12345;
      ditems[0].policy.max_nodes = 2;
      ditems[0].want_top_logprobs = 2;
      be->decode(ditems);
      check(ditems[0].error_status == 0 && !ditems[0].out.empty(), "backend MTP stochastic decode succeeded");
      check(ditems[0].logprobs.size() == ditems[0].out.size(), "backend MTP stochastic logprobs match emitted count");

      // 5C. Pure greedy fast GPU argmax + MTP path (want_top_logprobs = -1)
      ditems[0].root = ditems[0].out.back();
      ditems[0].cfg = &scfg;
      ditems[0].st = &sst;
      ditems[0].policy.max_nodes = 2;
      ditems[0].want_top_logprobs = -1;
      be->decode(ditems);
      check(ditems[0].error_status == 0 && !ditems[0].out.empty(), "backend MTP fast GPU greedy decode succeeded");

      be->drop(snap_id);
      be->close(sl);
      const std::string sj = be->status_json();
      check(sj.find("\"arch\":\"nemochonk\"") != std::string::npos, "backend status_json arch ok");
      check(sj.find("\"mtp_active\":true") != std::string::npos, "backend status_json mtp_active ok");

      // 5D. Backend --mode exact + --draft auto parity
      std::string notes_ex;
      std::map<std::string, std::string> opt_ex = {{"slots", "1"}, {"ctx", "64"}, {"mode", "exact"}, {"draft", "auto"}};
      auto be_ex = vx::nemochonk::make_nemochonk_backend(mf, mb, opt_ex, notes_ex);
      check(be_ex->info().mode == "exact", "backend --mode exact honored");
      check(be_ex->info().kv_mode == vx::KvMode::F32, "backend --mode exact forces F32 KV");
      check(be_ex->info().drafter && be_ex->info().auto_draft_nodes >= 2, "backend --draft auto enables MTP");
    }
  } else {
    std::printf("No CUDA device detected; skipping GPU parity checks.\n");
  }
#endif

  std::error_code ec;
  fs::remove(tmp, ec);

  if (g_fail == 0) {
    std::printf("ALL NEMOCHONK FIXTURE CHECKS PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "NEMOCHONK FIXTURE FAILED (%d failures)\n", g_fail);
  return 1;
}
