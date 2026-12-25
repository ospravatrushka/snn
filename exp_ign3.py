import time
import numpy as np

import wah_v66 as w66
import exp_ign as ei
import exp_ign2 as e2


def _fmt(h, t):
    return f"{h:3d}/{t:<3d}({100*h/t:3.0f}%)" if t else "  0/0  ( - )"


def make_w(seed, inh_step=500, ctx_step=40, ref_ticks=2):
    return e2.Ign2World(
        seed=seed,
        sens_base=1000,
        sens_step=15,
        exc_step=60,
        ctx_step=ctx_step,
        inh_step=inh_step,
        v_th=24000,
        max_mt=72,
        ref_ticks=ref_ticks,
    )


def eval_suite(label, inh_step, ctx_step, ref_ticks, n_seeds=12):
    print(f"\n=== {label} (inh={inh_step}, ctx={ctx_step}, ref={ref_ticks}) ===", flush=True)

    # 1) AA>>BB, DIR, CTX (R=2)
    for title, pairs, unp in [
        ("AA>>BB", [("0000", "1111"), ("1111", "0000")], ["0000", "1111"]),
        ("DIR   ", [("0000", "1111"), ("1111", "1111")], ["0000", "1111", "1111", "1111"]),
        ("CTX   ", [("0010", "1111"), ("1110", "0000")], ["0010", "1110", "1111", "0000"]),
    ]:
        bst = {True: [0, 0], False: [0, 0]}
        est = {True: [0, 0], False: [0, 0]}
        for s in range(n_seeds):
            seed = 31000 + s
            for paired in (True, False):
                rng = np.random.default_rng(seed)
                w = make_w(seed, inh_step, ctx_step, ref_ticks)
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

    # 2) K=4, K=8, K=16 слов (R=2 и R=4) + непрерывное обучение на K=4
    for tag, words, rounds, do_cont in [
        ("K= 4 R=2", ei.WORDS_4, 2, True),
        ("K= 8 R=2", ei.WORDS_8, 2, False),
        ("K=16 R=2", e2.WORDS_16, 2, False),
        ("K=16 R=4", e2.WORDS_16, 4, False),
    ]:
        t0 = time.perf_counter()
        bst = {True: [0, 0], False: [0, 0]}
        est = {True: [0, 0], False: [0, 0]}
        b_old, e_old, b_new, e_new = [0, 0], [0, 0], [0, 0], [0, 0]
        ec_l, spk_l, ov_l = [], [], []
        use_seeds = n_seeds if len(words) <= 8 else max(6, n_seeds // 2)
        for s in range(use_seeds):
            seed = 32000 + s
            for paired in (True, False):
                rng = np.random.default_rng(seed)
                w = make_w(seed, inh_step, ctx_step, ref_ticks)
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
                            seg = words[wi][:4] if kd == 0 else words[wi][4:]
                            w.reset_activity()
                            for ch in seg:
                                w.step(int(ch), plastic=1)
                if paired:
                    ec, _, _ = w66.connection_stats(w.exc_bits, w66.POPCOUNT_8, w66.BYTE_SHIFTS)
                    ec_l.append(ec)
                cues = []
                for ws in words:
                    wq = w.clone()
                    wq.reset_activity()
                    for ch in ws[:4]:
                        wq.step(int(ch), plastic=0)
                    if paired:
                        cues.append(set(wq._cur_sp[:wq.last_nsp].tolist()))
                    outs, ok = [], True
                    for t in range(4):
                        o = wq.step(-1, plastic=0)
                        spk_l.append(wq.last_nsp)
                        outs.append("." if o is None else str(o))
                        if o == int(ws[4 + t]):
                            bst[paired][0] += 1
                        else:
                            ok = False
                        bst[paired][1] += 1
                    est[paired][0] += int(ok)
                    est[paired][1] += 1
                    if do_cont and paired and s == 0:
                        print(f"    s{seed} {ws[:4]}| -> {''.join(outs)}  (надо {ws[4:]})", flush=True)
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
            f"  {tag} [{time.perf_counter()-t0:4.1f}s] E={int(np.mean(ec_l)):6d} spk={np.mean(spk_l):4.1f} ov={np.mean(ov_l):.3f} | "
            f"бит {_fmt(*bst[True])} vs {_fmt(*bst[False])} | 4/4 {_fmt(*est[True])} vs {_fmt(*est[False])}",
            flush=True,
        )
        if do_cont:
            print(
                f"    ПОСЛЕ ШУМА 24x8б + 4 НОВЫХ: старые бит={_fmt(*b_old)} (4/4={_fmt(*e_old)}) | "
                f"новые бит={_fmt(*b_new)} (4/4={_fmt(*e_new)})",
                flush=True,
            )


def eval_stream_no_reset(inh_step, ctx_step, ref_ticks, words, rounds=2, n_seeds=8):
    # Без единого reset_activity() — чистый поток с паузой в 2 пустых такта!
    bst, est = [0, 0], [0, 0]
    ec_l, spk_l = [], []
    for s in range(n_seeds):
        seed = 33000 + s
        rng = np.random.default_rng(seed)
        w = make_w(seed, inh_step, ctx_step, ref_ticks)
        for _ in range(rounds):
            for idx in rng.permutation(len(words)):
                for ch in words[int(idx)]:
                    w.step(int(ch), plastic=1)
                w.step(-1, plastic=0)
                w.step(-1, plastic=0)
        ec, _, _ = w66.connection_stats(w.exc_bits, w66.POPCOUNT_8, w66.BYTE_SHIFTS)
        ec_l.append(ec)
        for ws in words:
            wq = w.clone()
            wq.step(-1, plastic=0)
            wq.step(-1, plastic=0)
            for ch in ws[:4]:
                wq.step(int(ch), plastic=0)
            ok = True
            for t in range(4):
                o = wq.step(-1, plastic=0)
                spk_l.append(wq.last_nsp)
                if o == int(ws[4 + t]):
                    bst[0] += 1
                else:
                    ok = False
                bst[1] += 1
            est[0] += int(ok)
            est[1] += 1
    print(
        f"  [БЕЗ reset_activity(), K={len(words)}, R={rounds}] E={int(np.mean(ec_l)):6d} spk={np.mean(spk_l):4.1f} | "
        f"бит={_fmt(*bst)} | 4/4={_fmt(*est)}",
        flush=True,
    )


def main():
    make_w(0).step(0, plastic=1)
    for label, inh_s, ctx_s, ref_t in [
        ("A: tight",   600, 40, 2),
        ("B: tighter", 900, 50, 2),
        ("C: ref=3",   600, 50, 3),
    ]:
        eval_suite(label, inh_s, ctx_s, ref_t, n_seeds=12)
        eval_stream_no_reset(inh_s, ctx_s, ref_t, ei.WORDS_4, rounds=2, n_seeds=8)


if __name__ == "__main__":
    main()
