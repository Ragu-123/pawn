// Fast multi-threaded C++ preprocessor for Lichess evaluation JSONL -> binary shards.
// Compile: g++ -O3 -march=native -pthread -std=c++17 prep_fast.cpp -o prep_fast
// Usage:   python stream_to_cpp.py | ./prep_fast <exclude_keys.txt> <out_dir> <max_pos> <shard_size> <val_size>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

static constexpr int K = 5;
static constexpr uint16_t PAD = 65535;
static constexpr double POLICY_TAU = 0.02;

#pragma pack(push, 1)
struct Record {
    uint8_t board[64];
    uint8_t aux[3];       // castle, ep, halfmove_bucket
    uint16_t pol_idx[K];  // 65535 = pad
    float pol_p[K];
    float value;
};
#pragma pack(pop)
static_assert(sizeof(Record) == 64 + 3 + 10 + 20 + 4, "Unexpected Record size");

static inline int piece_code(char c, bool flip) {
    bool white = (c >= 'A' && c <= 'Z');
    char u = white ? c : (c - 'a' + 'A');
    bool mine = (white != flip);
    int base = 0;
    switch (u) {
        case 'P': base = 1; break;
        case 'N': base = 2; break;
        case 'B': base = 3; break;
        case 'R': base = 4; break;
        case 'Q': base = 5; break;
        case 'K': base = 6; break;
        default: return 0;
    }
    return mine ? base : (base + 6);
}

static inline uint8_t halfmove_bucket(int hm) {
    if (hm <= 0) return 0;
    int b = 1 + (hm * 15) / 100;
    return static_cast<uint8_t>(std::min(15, b));
}

static inline double cp_to_wp(double cp) {
    return 1.0 / (1.0 + std::exp(-0.00368208 * cp));
}

static inline uint16_t uci_to_idx(std::string_view uci, bool flip) {
    int f = (uci[0] - 'a') + 8 * (uci[1] - '1');
    int t = (uci[2] - 'a') + 8 * (uci[3] - '1');
    if (flip) {
        f ^= 56;
        t ^= 56;
    }
    return static_cast<uint16_t>(f * 64 + t);
}

static bool parse_fen(std::string_view fen, uint8_t board[64], uint8_t aux[3], bool &flip, std::string &key_out) {
    size_t p1 = fen.find(' ');
    if (p1 == std::string_view::npos) return false;
    size_t p2 = fen.find(' ', p1 + 1);
    if (p2 == std::string_view::npos) return false;
    size_t p3 = fen.find(' ', p2 + 1);
    if (p3 == std::string_view::npos) return false;
    size_t p4 = fen.find(' ', p3 + 1);

    std::string_view placement = fen.substr(0, p1);
    std::string_view stm = fen.substr(p1 + 1, p2 - p1 - 1);
    std::string_view castling = fen.substr(p2 + 1, p3 - p2 - 1);
    std::string_view ep = (p4 == std::string_view::npos) ? fen.substr(p3 + 1) : fen.substr(p3 + 1, p4 - p3 - 1);

    if (p4 == std::string_view::npos) {
        key_out.assign(fen);
    } else {
        key_out.assign(fen.substr(0, p4));
    }

    int hm = 0;
    if (p4 != std::string_view::npos && p4 + 1 < fen.size()) {
        size_t p5 = fen.find(' ', p4 + 1);
        std::string_view hm_sv = (p5 == std::string_view::npos) ? fen.substr(p4 + 1) : fen.substr(p4 + 1, p5 - p4 - 1);
        for (char ch : hm_sv) {
            if (ch >= '0' && ch <= '9') hm = hm * 10 + (ch - '0');
        }
    }

    flip = (stm == "b");
    std::memset(board, 0, 64);
    int rank = 7, file = 0;
    for (char ch : placement) {
        if (ch == '/') {
            rank--;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += (ch - '0');
        } else {
            int sq = rank * 8 + file;
            if (flip) sq ^= 56;
            board[sq] = static_cast<uint8_t>(piece_code(ch, flip));
            file++;
        }
    }

    uint8_t c = 0;
    if (castling != "-") {
        char ok = flip ? 'k' : 'K';
        char oq = flip ? 'q' : 'Q';
        char ek = flip ? 'K' : 'k';
        char eq = flip ? 'Q' : 'q';
        if (castling.find(ok) != std::string_view::npos) c |= 1;
        if (castling.find(oq) != std::string_view::npos) c |= 2;
        if (castling.find(ek) != std::string_view::npos) c |= 4;
        if (castling.find(eq) != std::string_view::npos) c |= 8;
    }
    uint8_t e = (ep == "-") ? 0 : static_cast<uint8_t>(ep[0] - 'a' + 1);
    aux[0] = c;
    aux[1] = e;
    aux[2] = halfmove_bucket(hm);
    return true;
}

static bool parse_int(std::string_view s, size_t &i, int &out) {
    while (i < s.size() && (s[i] == ' ' || s[i] == ':')) i++;
    if (i >= s.size()) return false;
    bool neg = false;
    if (s[i] == '-') { neg = true; i++; }
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    long val = 0;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        val = val * 10 + (s[i] - '0');
        i++;
    }
    out = neg ? -static_cast<int>(val) : static_cast<int>(val);
    return true;
}

struct PV {
    double wp;
    std::string_view move;
};

static bool parse_line(std::string_view line, const std::unordered_set<std::string> &exclude, Record &rec) {
    // Find "fen":"..."
    size_t fpos = line.find("\"fen\":\"");
    if (fpos == std::string_view::npos) return false;
    fpos += 7;
    size_t fend = line.find('"', fpos);
    if (fend == std::string_view::npos) return false;
    std::string_view fen = line.substr(fpos, fend - fpos);

    bool flip = false;
    std::string key;
    if (!parse_fen(fen, rec.board, rec.aux, flip, key)) return false;
    if (exclude.find(key) != exclude.end()) return false;

    size_t epos = line.find("\"evals\":[", fend);
    if (epos == std::string_view::npos) return false;

    // Pick eval block with max (depth, pvs_count)
    int best_depth = -1;
    int best_pvs_count = -1;
    std::array<PV, K> best_pvs;

    size_t pos = epos + 9;
    while (pos < line.size()) {
        // Look for next eval object '{' before ']'
        while (pos < line.size() && line[pos] != '{' && line[pos] != ']') pos++;
        if (pos >= line.size() || line[pos] == ']') break;

        // Scan until matching '}' of this eval object (depth 1 -> 0)
        int brace = 0;
        size_t obj_start = pos;
        size_t obj_end = pos;
        for (; obj_end < line.size(); obj_end++) {
            if (line[obj_end] == '{') brace++;
            else if (line[obj_end] == '}') {
                brace--;
                if (brace == 0) { obj_end++; break; }
            }
        }
        std::string_view obj = line.substr(obj_start, obj_end - obj_start);
        pos = obj_end;

        int depth = 0;
        size_t dpos = obj.find("\"depth\":");
        if (dpos != std::string_view::npos) {
            size_t di = dpos + 8;
            parse_int(obj, di, depth);
        }

        std::array<PV, K> cur_pvs;
        int cur_cnt = 0;
        size_t pvs_pos = obj.find("\"pvs\":[");
        if (pvs_pos == std::string_view::npos) continue;
        size_t pi = pvs_pos + 7;
        while (pi < obj.size() && obj[pi] != ']') {
            size_t pv_s = obj.find('{', pi);
            if (pv_s == std::string_view::npos) break;
            size_t pv_e = obj.find('}', pv_s);
            if (pv_e == std::string_view::npos) break;
            std::string_view pv_obj = obj.substr(pv_s, pv_e - pv_s + 1);
            pi = pv_e + 1;

            if (cur_cnt >= K) {
                // Still count total pvs for tie-breaking
                cur_cnt++;
                continue;
            }

            size_t lpos = pv_obj.find("\"line\":\"");
            if (lpos == std::string_view::npos) continue;
            lpos += 8;
            size_t lend = pv_obj.find('"', lpos);
            if (lend == std::string_view::npos || lend == lpos) continue;
            std::string_view line_str = pv_obj.substr(lpos, lend - lpos);
            size_t sp = line_str.find(' ');
            std::string_view mv = (sp == std::string_view::npos) ? line_str : line_str.substr(0, sp);
            if (mv.size() < 4) continue;

            double wp = 0.5;
            size_t mpos = pv_obj.find("\"mate\":");
            if (mpos != std::string_view::npos) {
                size_t mi = mpos + 7;
                int mate = 0;
                if (parse_int(pv_obj, mi, mate)) {
                    wp = (mate > 0) ? 1.0 : 0.0;
                }
            } else {
                size_t cpos = pv_obj.find("\"cp\":");
                if (cpos != std::string_view::npos) {
                    size_t ci = cpos + 5;
                    int cp = 0;
                    if (parse_int(pv_obj, ci, cp)) {
                        wp = cp_to_wp(static_cast<double>(cp));
                    }
                }
            }
            cur_pvs[cur_cnt++] = PV{wp, mv};
        }

        if (cur_cnt > 0 && (depth > best_depth || (depth == best_depth && cur_cnt > best_pvs_count))) {
            best_depth = depth;
            best_pvs_count = std::min(cur_cnt, K);
            best_pvs = cur_pvs;
        }
    }

    if (best_pvs_count <= 0) return false;

    double wps[K];
    double best_wp = -1.0;
    for (int k = 0; k < best_pvs_count; k++) {
        double wp = flip ? (1.0 - best_pvs[k].wp) : best_pvs[k].wp;
        wps[k] = wp;
        if (wp > best_wp) best_wp = wp;
    }

    double weights[K];
    double sum_w = 0.0;
    for (int k = 0; k < best_pvs_count; k++) {
        weights[k] = std::exp((wps[k] - best_wp) / POLICY_TAU);
        sum_w += weights[k];
    }

    for (int k = 0; k < K; k++) {
        if (k < best_pvs_count) {
            std::string_view mv = best_pvs[k].move;
            uint16_t idx = uci_to_idx(mv, flip);
            // Fix castling king-takes-rook encoding if piece on from_sq is own king (6)
            if (rec.board[idx / 64] == 6) {
                if (mv == "e1h1") idx = uci_to_idx("e1g1", flip);
                else if (mv == "e1a1") idx = uci_to_idx("e1c1", flip);
                else if (mv == "e8h8") idx = uci_to_idx("e8g8", flip);
                else if (mv == "e8a8") idx = uci_to_idx("e8c8", flip);
            }
            rec.pol_idx[k] = idx;
            rec.pol_p[k] = static_cast<float>(weights[k] / sum_w);
        } else {
            rec.pol_idx[k] = PAD;
            rec.pol_p[k] = 0.0f;
        }
    }
    rec.value = static_cast<float>(wps[0]);
    return true;
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    if (argc < 6) {
        std::cerr << "Usage: prep_fast <exclude.txt> <out_dir> <max_pos> <shard_size> <val_size>\n";
        return 1;
    }
    std::string excl_path = argv[1];
    std::string out_dir = argv[2];
    size_t max_pos = std::stoull(argv[3]);
    size_t shard_size = std::stoull(argv[4]);
    size_t val_size = std::stoull(argv[5]);
    int n_threads = (argc > 6) ? std::stoi(argv[6]) : static_cast<int>(std::thread::hardware_concurrency());
    if (n_threads < 1) n_threads = 4;

    std::unordered_set<std::string> exclude;
    {
        std::ifstream ef(excl_path);
        std::string line;
        while (std::getline(ef, line)) {
            if (!line.empty()) exclude.insert(line);
        }
    }
    std::cerr << "Loaded " << exclude.size() << " excluded puzzle keys, using " << n_threads << " threads\n";

    std::vector<Record> buf;
    buf.reserve(shard_size + 65536);
    bool val_done = (val_size == 0);
    size_t total_train = 0;
    int shard_i = 0;

    auto flush_shard = [&](const std::string &name, size_t count) {
        std::string path = out_dir + "/" + name;
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(buf.data()), count * sizeof(Record));
        out.close();
        std::cerr << "wrote " << name << " (" << count << ") total train " << total_train << "\n";
    };

    const size_t BATCH = 32768;
    std::vector<std::string> lines;
    lines.reserve(BATCH);
    std::string line;

    while (total_train < max_pos) {
        lines.clear();
        while (lines.size() < BATCH && std::getline(std::cin, line)) {
            if (!line.empty()) lines.push_back(std::move(line));
        }
        if (lines.empty()) break;

        std::vector<std::vector<Record>> thread_recs(n_threads);
        std::vector<std::thread> pool;
        size_t chunk = (lines.size() + n_threads - 1) / n_threads;
        for (int t = 0; t < n_threads; t++) {
            size_t s = t * chunk;
            size_t e = std::min(lines.size(), s + chunk);
            pool.emplace_back([&, t, s, e]() {
                auto &out_v = thread_recs[t];
                out_v.reserve(e - s);
                Record r;
                for (size_t i = s; i < e; i++) {
                    if (parse_line(lines[i], exclude, r)) {
                        out_v.push_back(r);
                    }
                }
            });
        }
        for (auto &th : pool) th.join();

        for (int t = 0; t < n_threads; t++) {
            buf.insert(buf.end(), thread_recs[t].begin(), thread_recs[t].end());
        }

        size_t target = val_done ? shard_size : val_size;
        if (buf.size() >= target) {
            if (!val_done) {
                flush_shard("val.bin", buf.size());
                val_done = true;
            } else {
                char fname[64];
                std::snprintf(fname, sizeof(fname), "train_%03d.bin", shard_i++);
                total_train += buf.size();
                flush_shard(fname, buf.size());
            }
            buf.clear();
        }
    }

    if (!buf.empty() && total_train < max_pos) {
        char fname[64];
        std::snprintf(fname, sizeof(fname), "train_%03d.bin", shard_i++);
        total_train += buf.size();
        flush_shard(fname, buf.size());
    }
    std::cerr << "done: " << total_train << " train positions\n";
    return 0;
}
