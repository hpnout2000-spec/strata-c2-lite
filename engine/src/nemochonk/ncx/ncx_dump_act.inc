// ncx_dump_act.inc - Activation dumping subcommand (`ncx dump-act`) for runtime ablation fitting.
// Included by ncx_main.cu. Operates purely on token IDs over stdin/stdout and writes binary FP32
// activation tensors strictly into --out-dir (zero prompt/response text ever logged or written elsewhere).
//
// Protocol:
//   Engine -> stdout: DUMP_READY <n_layers> <hidden_size>
//   Caller -> stdin:  PROMPT <idx> <max_tokens> <in_think_init> <tok_0> <tok_1> ...
//   Engine -> stdout: DUMP_OK <idx> <think_count> <gen_count> <used_fallback> <saw_think> <n_gen_ids> [id ...]
//   Caller -> stdin:  QUIT
//
// Output files in --out-dir:
//   prompt_acts.f32   sequentially appended float32[n_layers, H] per prompt (mean of 3 streams at last prompt token)
//   think_acts.f32    sequentially appended float32[n_layers, H] per prompt (mean over [THINK]..[/THINK] tokens,
//                     or mean over all generated tokens if [THINK] never opened; zeros when max_tokens <= 1)
static int cmd_dump_act(Engine& e, const std::string& out_dir, int tmax) {
    if (out_dir.empty()) {
        std::fprintf(stderr, "[dump-act] error: --out-dir is required\n");
        return 1;
    }
    {
        std::error_code ec;
        std::filesystem::create_directories(out_dir, ec);
        if (ec) {
            std::fprintf(stderr, "[dump-act] error: cannot create --out-dir '%s': %s\n", out_dir.c_str(), ec.message().c_str());
            return 1;
        }
    }

    const std::string prompt_bin = out_dir + "/prompt_acts.f32";
    const std::string think_bin = out_dir + "/think_acts.f32";
    FILE* f_prompt = std::fopen(prompt_bin.c_str(), "wb");
    FILE* f_think = std::fopen(think_bin.c_str(), "wb");
    if (!f_prompt || !f_think) {
        if (f_prompt) std::fclose(f_prompt);
        if (f_think) std::fclose(f_think);
        std::fprintf(stderr, "[dump-act] error: cannot open binary outputs inside '%s'\n", out_dir.c_str());
        return 1;
    }

    const int n_layers = static_cast<int>(e.L.size());
    const size_t act_elems = static_cast<size_t>(n_layers) * static_cast<size_t>(H);
    const int chunk_cap = std::max(1, std::min(tmax, e.Tmax));

    float* d_act_mean = nullptr;
    CK(cudaMalloc(&d_act_mean, static_cast<size_t>(H) * sizeof(float)));

    std::vector<float> prompt_acts(act_elems, 0.0f);
    std::vector<float> cur_acts(act_elems, 0.0f);
    std::vector<double> think_sum(act_elems, 0.0);
    std::vector<double> gen_sum(act_elems, 0.0);
    std::vector<float> think_out(act_elems, 0.0f);

    std::printf("DUMP_READY %d %d\n", n_layers, H);
    std::fflush(stdout);

    int rc = 0;
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("PROMPT ", 0) != 0) {
            std::printf("DUMP_ERR unknown_command\n");
            std::fflush(stdout);
            rc = 1;
            break;
        }

        std::istringstream iss(line.substr(7));
        int idx = 0, max_tokens = 1, in_think_init = 0;
        if (!(iss >> idx >> max_tokens >> in_think_init)) {
            std::printf("DUMP_ERR bad_header\n");
            std::fflush(stdout);
            rc = 1;
            break;
        }
        std::vector<int> ids;
        int tok = 0;
        while (iss >> tok) ids.push_back(tok);
        if (ids.empty()) {
            std::printf("DUMP_ERR empty_prompt\n");
            std::fflush(stdout);
            rc = 1;
            break;
        }
        max_tokens = std::max(1, max_tokens);
        if (static_cast<int>(ids.size()) + max_tokens > e.max_ctx) {
            std::fprintf(stderr, "[dump-act] prompt %d (%zu + %d) exceeds --ctx %d\n", idx, ids.size(), max_tokens, e.max_ctx);
            std::printf("DUMP_ERR exceeds_ctx\n");
            std::fflush(stdout);
            rc = 1;
            break;
        }

        e.reset();
        std::fill(prompt_acts.begin(), prompt_acts.end(), 0.0f);

        // Chunked prefill respecting e.Tmax; capture last-token layer means on the final chunk only.
        const int n = static_cast<int>(ids.size());
        int last_step = 0;
        for (int off = 0; off < n; off += chunk_cap) {
            const int step = std::min(chunk_cap, n - off);
            const bool is_last = (off + step == n);
            if (is_last) {
                e.tap_cb = [&](int bi, int T) {
                    if (bi >= 0 && bi < n_layers) {
                        ncx::c2::launch_stream_mean_last(e.d_streams, T, H, R, d_act_mean, e.st);
                        CK(cudaMemcpyAsync(prompt_acts.data() + static_cast<size_t>(bi) * H, d_act_mean,
                                           static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost, e.st));
                    }
                };
            } else {
                e.tap_cb = nullptr;
            }
            e.forward(ids.data() + off, step);
            if (is_last) CK(cudaStreamSynchronize(e.st));
            last_step = step;
        }
        e.tap_cb = nullptr;

        e.logits(last_step - 1, 1);
        int cur = e.argmax_row0();

        std::vector<int> gen_ids;
        int think_count = 0;
        int gen_count = 0;
        bool saw_think = (in_think_init != 0);
        bool in_think = (in_think_init != 0);
        std::fill(think_sum.begin(), think_sum.end(), 0.0);
        std::fill(gen_sum.begin(), gen_sum.end(), 0.0);

        if (max_tokens == 1) {
            gen_ids.push_back(cur);
        } else {
            e.tap_cb = [&](int bi, int T) {
                if (bi >= 0 && bi < n_layers) {
                    ncx::c2::launch_stream_mean_last(e.d_streams, T, H, R, d_act_mean, e.st);
                    CK(cudaMemcpyAsync(cur_acts.data() + static_cast<size_t>(bi) * H, d_act_mean,
                                       static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost, e.st));
                }
            };
            for (int g = 0; g < max_tokens; ++g) {
                gen_ids.push_back(cur);
                if (cur == 2) break;  // </s> EOS
                if (cur == 34) {      // [THINK]
                    in_think = true;
                    saw_think = true;
                } else if (cur == 35) {  // [/THINK]
                    in_think = false;
                }
                const bool capture_think = in_think;
                e.forward(&cur, 1);
                CK(cudaStreamSynchronize(e.st));
                for (size_t i = 0; i < act_elems; ++i) {
                    const double v = static_cast<double>(cur_acts[i]);
                    gen_sum[i] += v;
                    if (capture_think) think_sum[i] += v;
                }
                ++gen_count;
                if (capture_think) ++think_count;
                if (g + 1 < max_tokens) {
                    e.logits(0, 1);
                    cur = e.argmax_row0();
                }
            }
            e.tap_cb = nullptr;
        }

        int used_fallback = 0;
        if (think_count > 0) {
            const double inv = 1.0 / static_cast<double>(think_count);
            for (size_t i = 0; i < act_elems; ++i) think_out[i] = static_cast<float>(think_sum[i] * inv);
        } else if (gen_count > 0) {
            used_fallback = 1;
            const double inv = 1.0 / static_cast<double>(gen_count);
            for (size_t i = 0; i < act_elems; ++i) think_out[i] = static_cast<float>(gen_sum[i] * inv);
        } else {
            std::fill(think_out.begin(), think_out.end(), 0.0f);
        }

        if (std::fwrite(prompt_acts.data(), sizeof(float), act_elems, f_prompt) != act_elems ||
            std::fwrite(think_out.data(), sizeof(float), act_elems, f_think) != act_elems) {
            std::fprintf(stderr, "[dump-act] error: failed writing binary activations for prompt %d\n", idx);
            std::printf("DUMP_ERR io_write\n");
            std::fflush(stdout);
            rc = 1;
            break;
        }
        std::fflush(f_prompt);
        std::fflush(f_think);

        std::printf("DUMP_OK %d %d %d %d %d %zu", idx, think_count, gen_count, used_fallback, saw_think ? 1 : 0, gen_ids.size());
        for (int gid : gen_ids) std::printf(" %d", gid);
        std::printf("\n");
        std::fflush(stdout);
    }

    e.tap_cb = nullptr;
    CK(cudaFree(d_act_mean));
    std::fclose(f_prompt);
    std::fclose(f_think);
    return rc;
}
