import time
import numpy as np

import wah_v66 as w66
import exp_ign as ei
import exp_ign2 as e2


# 32 сбалансированных 9-битных слова (5-битный уникальный префикс -> 4-битный суффикс, шанс 4/4 = 6.25%)
def make_words_32():
    out = []
    rng = np.random.default_rng(12345)
    for x in range(32):
        pr = f"{x:05b}"
        ones = pr.count("1")
        need = 4 - ones
        cands = [f"{y:04b}" for y in range(16) if f"{y:04b}".count("1") in (max(0, min(4, need)), max(0, min(4, need + 1)))]
        sf = cands[int(rng.integers(0, len(cands)))]
        out.append(pr + sf)
    assert len({w[:5] for w in out}) == 32
    return out


WORDS_32 = make_words_32()


def _fmt(h, t):
    return f"{h:3d}/{t:<3d}({100*h/t:3.0f}%)" if t else "  0/0  ( - )"


def make_w(seed, sens_step=2, inh_step=900, ctx_step=50, ref_ticks=2):
    return e2.Ign2World(
        seed=seed,
        sens_base=1000,
        sens_step=sens_step,
        exc_step=60,
        ctx_step=ctx_step,
        inh_step=inh_step,
        v_th=24000,
        max_mt=72,
        ref_ticks=ref_ticks,
    )


def eval_all(label, sens_step, inh_step, ctx_step, ref_ticks, n_seeds=12):
    print(f"\n=== {label} (sens_step={sens_step}, inh={inh_step}, ctx={ctx_step}, ref={ref_ticks}) ===", flush=True)

    # 1) AA>>BB, DIR, CTX (R=2)
    for title, pairs, unp in [
        ("AA>>BB", [("0000", "1111"), ("1111", "0000")], ["0000", "1111"]),
        ("DIR   ", [("0000", "1111"), ("1111", "1111")], ["0000", "1111", "1111", "1111"]),
        ("CTX   ", [("0010", "1111"), ("1110", "0000")], ["0010", "1110", "1111", "0000"]),
    ]:
        bst = {True: [0, 0], False: [0, 0]}
        est = {True: [0, 0], False: [0, 0]}
        for s in range(n_seeds):
            seed = 41000 + s
            for paired in (True, False):
                rng = np.random.default_rng(seed)
                w = make_w(seed, sens_step, inh_step, ctx_step, ref_ticks)
                seqs = [c + t for c, t in pairs] if paired else unp
                for _ in range(2):
                    for idx in rng.permutation(len(seqs)):
                        w.reset_activity()
                        for ch in seqs[int(idx)]:
                            w.step(int(ch), plastic=1)
                for cue, tgt in pairs:
                    wq = w.clone()
                    wq.reset_activity()
                    for ch in cue:
                        wq.step(int(ch), plastic=0)
                    ok = True
                    for t in range(len(tgt)):
                        o = wq.step(-1, plastic=0)
                        if o == int(tgt[t]):
                            bst[paired][0] += 1
                        else:
                            ok = False
                        bst[paired][1] += 1
                    est[paired][0] += int(ok)
                    est[paired][1] += 1
        print(f"  {title} R=2: бит {_fmt(*bst[True])} vs {_fmt(*bst[False])} | 4/4 {_fmt(*est[True])} vs {_fmt(*est[False])}", flush=True)

    # 2) K=4, K=8, K=16 (4->4), K=32 (5->4)
    for tag, words, pr_len, rounds, do_cont in [
        ("K= 4 R=2", ei.WORDS_4, 4, 2, True),
        ("K= 8 R=2", ei.WORDS_8, 4, 2, False),
        ("K=16 R=2", e2.WORDS_16, 4, 2, False),
        ("K=32 R=2", WORDS_32, 5, 2, False),
    ]:
        t0 = time.perf_counter()
        bst = {True: [0, 0], False: [0, 0]}
        est = {True: [0, 0], False: [0, 0]}
        b_old, e_old, b_new, e_new = [0, 0], [0, 0], [0, 0], [0, 0]
        ec_l, me_l, tch_l, spk_l, ov_l = [], [], [], [], []
        e_noise_l, me_noise_l = [], []
        use_seeds = n_seeds if len(words) <= 8 else (8 if len(words) == 16 else 6)
        for s in range(use_seeds):
            seed = 42000 + s
            for paired in (True, False):
                rng = np.random.default_rng(seed)
                w = make_w(seed, sens_step, inh_step, ctx_step, ref_ticks)
                for _ in range(rounds):
                    if paired:
                        for idx in rng.permutation(len(words)):
                            w.reset_activity()
                            for ch in words[int(idx)]:
                                w.step(int(ch), plastic=1)
                    else:
                        items = [(i, 0) for i in range(len(words))] + [(i, 1) for i in range(len(words))]
                        for oi in rng.permutation(len(items)):
                            wi, kd = items[int(oi)]
                            seg = words[wi][:pr_len] if kd == 0 else words[wi][pr_len:]
                            w.reset_activity()
                            for ch in seg:
                                w.step(int(ch), plastic=1)
                if paired:
                    ec, me, tch = w66.connection_stats(w.exc_bits, w66.POPCOUNT_8, w66.BYTE_SHIFTS)
                    ec_l.append(ec)
                    me_l.append(me)
                    tch_l.append(tch)
                cues = []
                for ws in words:
                    wq = w.clone()
                    wq.reset_activity()
                    for ch in ws[:pr_len]:
                        wq.step(int(ch), plastic=0)
                    if paired:
                        cues.append(set(wq._cur_sp[:wq.last_nsp].tolist()))
                    outs, ok = [], True
                    for t in range(4):
                        o = wq.step(-1, plastic=0)
                        spk_l.append(wq.last_nsp)
                        outs.append("." if o is None else str(o))
                        if o == int(ws[pr_len + t]):
                            bst[paired][0] += 1
                        else:
                            ok = False
                        bst[paired][1] += 1
                    est[paired][0] += int(ok)
                    est[paired][1] += 1
                    if paired and s == 0 and len(words) == 8:
                        print(f"    s{seed} {ws[:pr_len]}| -> {''.join(outs)}  (надо {ws[pr_len:]})", flush=True)
                if paired:
                    ovs = []
                    for i in range(len(cues)):
                        for j in range(i + 1, len(cues)):
                            a, b = cues[i], cues[j]
                            ovs.append(len(a & b) / len(a | b) if (a or b) else 0.0)
                    ov_l.append(float(np.mean(ovs)))

                if do_cont and paired:
                    nrng = np.random.default_rng(seed + 777)
                    for _ in range(24):
                        w.reset_activity()
                        for b in nrng.integers(0, 2, size=8):
                            w.step(int(b), plastic=1)
                    for _ in range(rounds):
                        for idx in rng.permutation(len(ei.WORDS_4_NEW)):
                            w.reset_activity()
                            for ch in ei.WORDS_4_NEW[int(idx)]:
                                w.step(int(ch), plastic=1)
                    en, men, _ = w66.connection_stats(w.exc_bits, w66.POPCOUNT_8, w66.BYTE_SHIFTS)
                    e_noise_l.append(en)
                    me_noise_l.append(men)
                    for ws in words:
                        wq = w.clone()
                        wq.reset_activity()
                        for ch in ws[:4]:
                            wq.step(int(ch), plastic=0)
                        ok = True
                        for t in range(4):
                            o = wq.step(-1, plastic=0)
                            if o == int(ws[4 + t]):
                                b_old[0] += 1
                            else:
                                ok = False
                            b_old[1] += 1
                        e_old[0] += int(ok)
                        e_old[1] += 1
                    for ws in ei.WORDS_4_NEW:
                        wq = w.clone()
                        wq.reset_activity()
                        for ch in ws[:4]:
                            wq.step(int(ch), plastic=0)
                        ok = True
                        for t in range(4):
                            o = wq.step(-1, plastic=0)
                            if o == int(ws[4 + t]):
                                b_new[0] += 1
                            else:
                                ok = False
                            b_new[1] += 1
                        e_new[0] += int(ok)
                        e_new[1] += 1
        print(
            f"  {tag} [{time.perf_counter()-t0:4.1f}s] E={int(np.mean(ec_l)):5d}(m{max(me_l):2d},tch={int(np.mean(tch_l)):4d}/2700) "
            f"spk={np.mean(spk_l):4.1f} ov={np.mean(ov_l):.3f} | "
            f"бит {_fmt(*bst[True])} vs {_fmt(*bst[False])} | 4/4 {_fmt(*est[True])} vs {_fmt(*est[False])}",
            flush=True,
        )
        if do_cont:
            print(
                f"    ПОСЛЕ ШУМА + 4 НОВЫХ (E={int(np.mean(e_noise_l))}, m{max(me_noise_l)}): "
                f"старые бит={_fmt(*b_old)} (4/4={_fmt(*e_old)}) | новые бит={_fmt(*b_new)} (4/4={_fmt(*e_new)})",
                flush=True,
            )

    # 3) Проверка БЕЗ reset_activity() (gap=2) + пауза
    bst, est = [0, 0], [0, 0]
    gap_spks = []
    for s in range(8):
        seed = 43000 + s
        rng = np.random.default_rng(seed)
        w = make_w(seed, sens_step, inh_step, ctx_step, ref_ticks)
        for _ in range(2):
            for idx in rng.permutation(4):
                for ch in ei.WORDS_4[int(idx)]:
                    w.step(int(ch), plastic=1)
                for _ in range(2):
                    w.step(-1, plastic=0)
                    if s == 0:
                        gap_spks.append(w.last_nsp)
        for ws in ei.WORDS_4:
            wq = w.clone()
            wq.step(-1, plastic=0)
            wq.step(-1, plastic=0)
            for ch in ws[:4]:
                wq.step(int(ch), plastic=0)
            ok = True
            for t in range(4):
                o = wq.step(-1, plastic=0)
                if o == int(ws[4 + t]):
                    bst[0] += 1
                else:
                    ok = False
                bst[1] += 1
            est[0] += int(ok)
            est[1] += 1
    print(f"  [БЕЗ reset, K=4, R=2, gap=2] бит={_fmt(*bst)} | 4/4={_fmt(*est)} | gap_spk_s0={gap_spks[:8]}", flush=True)


def main():
    make_w(0).step(0, plastic=1)
    eval_all("ss=2 (равномерный пул 2700)", 2, 900, 50, 2, n_seeds=12)
    eval_all("ss=1 (ещё шире, ctx рулит)",  1, 900, 50, 2, n_seeds=12)
    eval_all("ss=2, ctx=70, inh=1200",      2, 1200, 70, 2, n_seeds=12)


if __name__ == "__main__":
    main()
