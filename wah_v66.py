import itertools
import math
import sys
import time

import numpy as np
from numba import njit


# ======================================================================
# wah_v66: NATIVE 4D+4D_K81 (Rook 81x81) + SPARSE DRAFT POOLS + sym_>>3
#   Физика:
#   * NMDA Hill-3 с честным накоплением во времени (v = pd + dv)
#   * Без противоречивой 80-тиковой усталости: пауза 2 такта + thr_ref>>3
#   * Симметричные черновики (draft -> solid при повторе) на exc и inh
#     в компактном пуле слотов (0 утечек памяти, авто-рост при всплесках)
#   * Причинное одноразовое торможение (exc[pre->post]==1, шунт в Фазе 3)
#   * 0 MB таблиц маршрутов (O(1) арифметика и для rook, и для 6d)
#   * 0% float, 1-битные синапсы, 0% LTD, 0% TopK/mean/Readout/учителя
# ======================================================================

DIM6 = 6
DEFAULT_ROOK_M = 81
DEFAULT_DIMS6 = (5, 5, 4, 3, 3, 3)

MAX_POTENTIAL = 65535
MAX_INH_NOW = 2000000000
DEFAULT_AMOUNT = 4096
DEFAULT_DELAY = 2
DEFAULT_GROWTH_OPS = 4
MAX_GROWTH_OPS = 14
DEFAULT_LEAK_SHIFT = 6
DEFAULT_LEAK_NUM = (1 << DEFAULT_LEAK_SHIFT) - 1
DEFAULT_THR_SHIFT = 3
DEFAULT_DRAFT_TTL = 48
DEFAULT_VOICE_SHIFT = 1
DEFAULT_INIT_POOL = 512

ALL_OFFS_6D = np.asarray(
    [o for o in itertools.product((-1, 0, 1), repeat=DIM6) if any(o)],
    dtype=np.int8,
)
NOFF_6D = len(ALL_OFFS_6D)
assert NOFF_6D == 728

BIT_MASK = np.asarray([np.uint64(1) << np.uint64(b) for b in range(64)], dtype=np.uint64)
BYTE_SHIFTS = np.asarray(range(0, 64, 8), dtype=np.uint64)
POPCOUNT_8 = np.asarray([bin(v).count("1") for v in range(256)], dtype=np.uint8)
BYTE_SET_CNT = np.zeros(256, dtype=np.int32)
BYTE_SET_OFFS = np.zeros((256, 8), dtype=np.int32)
for _v in range(256):
    _pos = 0
    for _b in range(8):
        if (_v >> _b) & 1:
            BYTE_SET_OFFS[_v, _pos] = _b
            _pos += 1
    BYTE_SET_CNT[_v] = _pos


def make_coprimes(k):
    return np.asarray([s for s in range(1, k) if math.gcd(s, k) == 1], dtype=np.uint16)


def make_strides_6d(dims):
    strides = np.zeros(DIM6, dtype=np.int32)
    s = 1
    for a in range(DIM6 - 1, -1, -1):
        strides[a] = s
        s *= int(dims[a])
    return strides


def make_terminals_rook(m):
    in0 = 0
    in1 = (m // 2) * m + (m // 2)
    out0 = (m // 8) * m + (m // 4)
    out1 = ((m // 2) + (m // 8)) * m + ((m // 2) + (m // 4))
    return {"in0": int(in0), "in1": int(in1), "out0": int(out0), "out1": int(out1)}


def make_terminals_6d(dims):
    d0, d1, d2, d3, d4, d5 = (int(x) for x in dims)
    c2_0 = d2 // 4 if d2 >= 4 else d2 // 2
    c2_1 = (c2_0 + d2 // 2) % d2
    coords = {
        "in0": (0, 0, 0, 0, 0, 0),
        "in1": (d0 // 2, d1 // 2, d2 // 2, d3 // 2, d4 // 2, d5 // 2),
        "out0": (0, d1 // 2, c2_0, 0, 0, 0),
        "out1": (d0 // 2, 0, c2_1, d3 // 2, d4 // 2, d5 // 2),
    }
    strides = make_strides_6d(dims)
    out = {}
    for k, co in coords.items():
        idx = 0
        for a in range(DIM6):
            idx += int(co[a]) * int(strides[a])
        out[k] = int(idx)
    return out


def build_torus_6d_tables(dims, seed=0):
    dims = tuple(int(d) for d in dims)
    if len(dims) != DIM6 or any(d < 3 for d in dims):
        raise ValueError(f"6d dims must be {DIM6} integers >= 3, got {dims}")
    n_cells = math.prod(dims)
    if n_cells > 65535:
        raise ValueError(f"uint16 cell index limit exceeded: {n_cells}")
    dims_arr = np.asarray(dims, dtype=np.int32)
    strides = make_strides_6d(dims)

    coords = np.empty((n_cells, DIM6), dtype=np.int8)
    idx_arr = np.arange(n_cells, dtype=np.int32)
    for a in range(DIM6):
        coords[:, a] = ((idx_arr // strides[a]) % dims_arr[a]).astype(np.int8)

    rng = np.random.default_rng(seed)
    ord_offs = ALL_OFFS_6D[rng.permutation(NOFF_6D)].copy()
    off_to_addr = np.full(729, -1, dtype=np.int16)
    pow3 = (1, 3, 9, 27, 81, 243)
    for addr in range(NOFF_6D):
        code = 0
        for a in range(DIM6):
            code += (int(ord_offs[addr, a]) + 1) * pow3[a]
        off_to_addr[code] = np.int16(addr)

    copr = make_coprimes(NOFF_6D)
    strides_2a = copr[idx_arr % len(copr)].copy()
    return dims_arr, strides, coords, ord_offs, off_to_addr, strides_2a


@njit
def rook_lookup(src, dst, m):
    if src == dst:
        return np.int32(-1)
    xs = src // m
    ys = src - xs * m
    xd = dst // m
    yd = dst - xd * m
    if ys == yd:
        return np.int32(xd if xd < xs else xd - 1)
    if xs == xd:
        return np.int32((m - 1) + (yd if yd < ys else yd - 1))
    return np.int32(-1)


@njit
def rook_dst(src, addr, m):
    xs = src // m
    ys = src - xs * m
    span = m - 1
    if addr < span:
        xd = addr if addr < xs else addr + 1
        return np.int32(xd * m + ys)
    off = addr - span
    yd = off if off < ys else off + 1
    return np.int32(xs * m + yd)


@njit
def torus_lookup(src, dst, coords, dims, off_to_addr):
    code = 0
    pow3 = 1
    for a in range(6):
        d = np.int32(coords[dst, a]) - np.int32(coords[src, a])
        dm = dims[a]
        if d == 0:
            t = 1
        elif d == 1 or d == 1 - dm:
            t = 2
        elif d == -1 or d == dm - 1:
            t = 0
        else:
            return np.int32(-1)
        code += t * pow3
        pow3 *= 3
    return np.int32(off_to_addr[code])


@njit
def torus_dst(src, addr, coords, dims, ord_offs, strides):
    idx = np.int32(0)
    for a in range(6):
        c = np.int32(coords[src, a]) + np.int32(ord_offs[addr, a])
        dm = dims[a]
        if c < 0:
            c += dm
        elif c >= dm:
            c -= dm
        idx += c * strides[a]
    return idx


@njit
def lookup_addr(src, dst, topo_mode, rook_m, coords, dims, off_to_addr):
    if topo_mode == 0:
        return rook_lookup(src, dst, rook_m)
    return torus_lookup(src, dst, coords, dims, off_to_addr)


@njit
def get_dst(src, addr, topo_mode, rook_m, coords, dims, ord_offs, strides):
    if topo_mode == 0:
        return rook_dst(src, addr, rook_m)
    return torus_dst(src, addr, coords, dims, ord_offs, strides)


@njit
def connection_stats(bits, popcount_8, byte_shifts):
    n = bits.shape[0]
    nwords = bits.shape[1]
    total = 0
    max_fo = 0
    touched = 0
    zero_u64 = np.uint64(0)
    mask_ff = np.uint64(0xFF)
    for cell in range(n):
        c = 0
        for wi in range(nwords):
            w = bits[cell, wi]
            if w == zero_u64:
                continue
            for b in range(8):
                c += np.int32(popcount_8[np.int32((w >> byte_shifts[b]) & mask_ff)])
        total += c
        if c > 0:
            touched += 1
        if c > max_fo:
            max_fo = c
    return total, max_fo, touched


@njit
def build_zone_flags(n_cells, in0, in1, out0, out1, topo_mode, rook_m, coords, dims, off_to_addr):
    z0 = np.zeros(n_cells, dtype=np.uint8)
    z1 = np.zeros(n_cells, dtype=np.uint8)
    c0_tot = 0
    c1_tot = 0
    for c in range(n_cells):
        if c == in0 or c == in1 or c == out0 or c == out1:
            continue
        a0 = lookup_addr(in0, c, topo_mode, rook_m, coords, dims, off_to_addr) >= 0
        a1 = lookup_addr(in1, c, topo_mode, rook_m, coords, dims, off_to_addr) >= 0
        if a0 and not a1:
            z0[c] = np.uint8(1)
            c0_tot += 1
        elif a1 and not a0:
            z1[c] = np.uint8(1)
            c1_tot += 1
    return z0, z1, c0_tot, c1_tot


@njit
def count_zones(spiking_buf, nsp, z0, z1):
    c0 = 0
    c1 = 0
    for k in range(nsp):
        c = spiking_buf[k]
        if z0[c] != 0:
            c0 += 1
        elif z1[c] != 0:
            c1 += 1
    return c0, c1


@njit
def _alloc_draft_slot(cell, draft_slot, pool_new, pool_old, pool_timer, pool_owner, free_stack, free_top):
    slot = draft_slot[cell]
    if slot >= 0:
        return slot, free_top
    if free_top <= 0:
        return np.int32(-1), free_top
    free_top -= 1
    slot = free_stack[free_top]
    nwords = pool_new.shape[1]
    zero_u64 = np.uint64(0)
    for wi in range(nwords):
        pool_new[slot, wi] = zero_u64
        pool_old[slot, wi] = zero_u64
    pool_timer[slot] = np.uint16(0)
    pool_owner[slot] = np.int32(cell)
    draft_slot[cell] = slot
    return slot, free_top


@njit
def _tick_draft_pool(draft_slot, pool_new, pool_old, pool_timer, pool_owner, free_stack, free_top, draft_ttl):
    cap = pool_timer.shape[0]
    nwords = pool_new.shape[1]
    zero_u64 = np.uint64(0)
    ttl_u16 = np.uint16(draft_ttl)
    for s_idx in range(cap):
        owner = pool_owner[s_idx]
        if owner < 0:
            continue
        dt_c = np.int32(pool_timer[s_idx])
        if dt_c <= 0:
            continue
        dt_c -= 1
        if dt_c == 0:
            has_any = False
            for wi in range(nwords):
                nw = pool_new[s_idx, wi]
                pool_old[s_idx, wi] = nw
                pool_new[s_idx, wi] = zero_u64
                if nw != zero_u64:
                    has_any = True
            if has_any:
                pool_timer[s_idx] = ttl_u16
            else:
                draft_slot[owner] = np.int32(-1)
                pool_owner[s_idx] = np.int32(-1)
                pool_timer[s_idx] = np.uint16(0)
                free_stack[free_top] = np.int32(s_idx)
                free_top += 1
        else:
            pool_timer[s_idx] = np.uint16(dt_c)
    return free_top


@njit
def step_kernel(
    potential,
    snapshot,
    exc_bits,
    inh_bits,
    next_addr,
    prev_spiking_buf,
    prev_spike_p,
    prev_nsp,
    inh_now,
    inh_next,
    prev_g_exc,
    prev_e_max,
    spiking_buf,
    spiked_flag,
    max_in_buf,
    exc_sum_buf,
    active_buf,
    refrac,
    thr_ref,
    exc_dslot,
    exc_pnew,
    exc_pold,
    exc_ptimer,
    exc_powner,
    exc_free,
    exc_free_top,
    inh_dslot,
    inh_pnew,
    inh_pold,
    inh_ptimer,
    inh_powner,
    inh_free,
    inh_free_top,
    topo_mode,
    rook_m,
    k_deg,
    coords,
    dims,
    ord_offs,
    strides,
    off_to_addr,
    strides_2a,
    bit_mask,
    byte_shifts,
    byte_set_cnt,
    byte_set_offs,
    tick,
    growth_ops,
    leak_num,
    leak_shift,
    max_potential,
    in0_idx,
    in1_idx,
    out0_idx,
    out1_idx,
    draft_ttl,
    thr_shift,
):
    n = potential.shape[0]
    nwords = exc_bits.shape[1]
    zero_u64 = np.uint64(0)
    mask_ff = np.uint64(0xFF)
    pool_starved = 0

    nactive = 0
    for cell in range(n):
        pi = np.int32(potential[cell])
        snapshot[cell] = pi
        spiked_flag[cell] = np.uint8(0)
        if pi > 0:
            active_buf[nactive] = cell
            nactive += 1

    # Фаза 1: решение о спайке (без двойного удара ГАМК и без 80-тиковой усталости)
    p0_raw = snapshot[out0_idx]
    th0 = np.int32(thr_ref[out0_idx]) >> thr_shift
    p0_eff = p0_raw if (refrac[out0_idx] == 0 and p0_raw > 0 and p0_raw > th0) else 0
    p1_raw = snapshot[out1_idx]
    th1 = np.int32(thr_ref[out1_idx]) >> thr_shift
    p1_eff = p1_raw if (refrac[out1_idx] == 0 and p1_raw > 0 and p1_raw > th1) else 0

    nsp = 0
    for k in range(nactive):
        cell = active_buf[k]
        if cell == out0_idx:
            spiking = (p0_eff > 0) and (p1_eff <= p0_eff)
        elif cell == out1_idx:
            spiking = (p1_eff > 0) and (p0_eff <= p1_eff)
        elif cell == in0_idx or cell == in1_idx:
            spiking = True
        else:
            spiking = (refrac[cell] == 0) and (snapshot[cell] > (np.int32(thr_ref[cell]) >> thr_shift))
        if spiking:
            spiking_buf[nsp] = cell
            spiked_flag[cell] = np.uint8(1)
            nsp += 1

    # Фаза 2а: стартовый рост в пустую клетку (O(1) адрес, взаимно-простой шаг)
    for k in range(nsp):
        src = spiking_buf[k]
        if src == out0_idx or src == out1_idx:
            continue
        pi = snapshot[src]
        cnt_exc = 0
        s_exc = np.int64(0)
        cong_snap = True
        for wi in range(nwords):
            w = exc_bits[src, wi]
            if w == zero_u64:
                continue
            base_addr = wi << 6
            for b in range(8):
                byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                if byte == 0:
                    continue
                b_base = base_addr + (b << 3)
                for m in range(byte_set_cnt[byte]):
                    dst = get_dst(src, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                    sv = snapshot[dst]
                    s_exc += np.int64(sv)
                    if sv == 0:
                        cong_snap = False
                    cnt_exc += 1
        if not ((cnt_exc == 0) or (cong_snap and np.int64(pi) > s_exc)):
            continue
        st_step = np.int32(strides_2a[src])
        for _ in range(growth_ops):
            address = np.int32(next_addr[src])
            if address >= k_deg:
                address = address % k_deg
            nxt = address + st_step
            if nxt >= k_deg:
                nxt -= k_deg
            next_addr[src] = np.uint16(nxt)
            dst = get_dst(src, address, topo_mode, rook_m, coords, dims, ord_offs, strides)
            if dst == src or dst == in0_idx or dst == in1_idx:
                continue
            if snapshot[dst] != 0 or refrac[dst] != 0:
                continue
            wi = address >> 6
            mask = bit_mask[address & 63]
            if (exc_bits[src, wi] & mask) != zero_u64 or (inh_bits[src, wi] & mask) != zero_u64:
                continue
            exc_bits[src, wi] |= mask
            break

    # Фаза 2б.1: вперёд (exc, пул черновиков -> постоянная при повторе)
    if prev_nsp > 0 and nsp > 0:
        for kp in range(prev_nsp):
            pre = prev_spiking_buf[kp]
            if pre == out0_idx or pre == out1_idx:
                continue
            p_pre = np.int32(prev_spike_p[pre])
            if p_pre <= 0:
                continue
            p_pre_64 = np.int64(p_pre)
            s_exc = np.int64(0)
            for wi in range(nwords):
                w = exc_bits[pre, wi]
                if w == zero_u64:
                    continue
                base_addr = wi << 6
                for b in range(8):
                    byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                    if byte == 0:
                        continue
                    b_base = base_addr + (b << 3)
                    for m in range(byte_set_cnt[byte]):
                        dst_e = get_dst(pre, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                        s_exc += np.int64(snapshot[dst_e])
            if s_exc >= p_pre_64:
                continue
            added = 0
            start = (pre + tick) % nsp
            for off in range(nsp):
                post = spiking_buf[(start + off) % nsp]
                if post == pre or post == in0_idx or post == in1_idx:
                    continue
                addr = lookup_addr(pre, post, topo_mode, rook_m, coords, dims, off_to_addr)
                if addr < 0:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[pre, wi] & mask) != zero_u64 or (inh_bits[pre, wi] & mask) != zero_u64:
                    continue
                slot = exc_dslot[pre]
                if slot >= 0 and (((exc_pnew[slot, wi] & mask) != zero_u64) or ((exc_pold[slot, wi] & mask) != zero_u64)):
                    exc_bits[pre, wi] |= mask
                    exc_pnew[slot, wi] &= ~mask
                    exc_pold[slot, wi] &= ~mask
                    s_exc += np.int64(snapshot[post])
                else:
                    slot, exc_free_top = _alloc_draft_slot(
                        pre, exc_dslot, exc_pnew, exc_pold, exc_ptimer, exc_powner, exc_free, exc_free_top
                    )
                    if slot < 0:
                        pool_starved = 1
                        break
                    exc_pnew[slot, wi] |= mask
                    if exc_ptimer[slot] == 0:
                        exc_ptimer[slot] = np.uint16(draft_ttl)
                added += 1
                if added >= growth_ops or s_exc >= p_pre_64:
                    break

    # Фаза 2б.2: назад (inh, причинность exc[pre->post]==1, черновик -> постоянная)
    if prev_nsp > 0 and nsp > 0:
        for k in range(nsp):
            post = spiking_buf[k]
            if post == in0_idx or post == in1_idx:
                continue
            ge = np.int64(prev_g_exc[post])
            emx = np.int64(prev_e_max[post])
            if ge <= emx:
                continue
            inh_lim = ge - emx
            s_inh = np.int64(0)
            for wi in range(nwords):
                w = inh_bits[post, wi]
                if w == zero_u64:
                    continue
                base_addr = wi << 6
                for b in range(8):
                    byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                    if byte == 0:
                        continue
                    b_base = base_addr + (b << 3)
                    for m in range(byte_set_cnt[byte]):
                        dst_i = get_dst(post, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                        s_inh += np.int64(snapshot[dst_i])
            if s_inh >= inh_lim:
                continue
            p_post = snapshot[post]
            added = 0
            start = (post + tick) % prev_nsp
            for off in range(prev_nsp):
                pre = prev_spiking_buf[(start + off) % prev_nsp]
                if pre == post or pre == in0_idx or pre == in1_idx:
                    continue
                if np.int32(prev_spike_p[pre]) <= p_post:
                    continue
                addr = lookup_addr(post, pre, topo_mode, rook_m, coords, dims, off_to_addr)
                if addr < 0:
                    continue
                ep_addr = lookup_addr(pre, post, topo_mode, rook_m, coords, dims, off_to_addr)
                if ep_addr < 0:
                    continue
                if (exc_bits[pre, ep_addr >> 6] & bit_mask[ep_addr & 63]) == zero_u64:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[post, wi] & mask) != zero_u64 or (inh_bits[post, wi] & mask) != zero_u64:
                    continue
                slot = inh_dslot[post]
                if slot >= 0 and (((inh_pnew[slot, wi] & mask) != zero_u64) or ((inh_pold[slot, wi] & mask) != zero_u64)):
                    inh_bits[post, wi] |= mask
                    inh_pnew[slot, wi] &= ~mask
                    inh_pold[slot, wi] &= ~mask
                    s_inh += np.int64(snapshot[pre])
                else:
                    slot, inh_free_top = _alloc_draft_slot(
                        post, inh_dslot, inh_pnew, inh_pold, inh_ptimer, inh_powner, inh_free, inh_free_top
                    )
                    if slot < 0:
                        pool_starved = 1
                        break
                    inh_pnew[slot, wi] |= mask
                    if inh_ptimer[slot] == 0:
                        inh_ptimer[slot] = np.uint16(draft_ttl)
                added += 1
                if added >= growth_ops or s_inh >= inh_lim:
                    break

    # Фаза 2б.3: вбок (inh, co-spike, черновик -> постоянная)
    if nsp > 1:
        for k in range(nsp):
            a = spiking_buf[k]
            if a == in0_idx or a == in1_idx or a == out0_idx or a == out1_idx:
                continue
            ge = np.int64(prev_g_exc[a])
            emx = np.int64(prev_e_max[a])
            if ge <= emx:
                continue
            inh_lim = ge - emx
            s_inh = np.int64(0)
            for wi in range(nwords):
                w = inh_bits[a, wi]
                if w == zero_u64:
                    continue
                base_addr = wi << 6
                for b in range(8):
                    byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                    if byte == 0:
                        continue
                    b_base = base_addr + (b << 3)
                    for m in range(byte_set_cnt[byte]):
                        dst_i = get_dst(a, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                        s_inh += np.int64(snapshot[dst_i])
            if s_inh >= inh_lim:
                continue
            p_a = snapshot[a]
            added = 0
            start = (a + tick) % nsp
            for off in range(nsp):
                b_cell = spiking_buf[(start + off) % nsp]
                if b_cell == a or b_cell == in0_idx or b_cell == in1_idx:
                    continue
                if p_a < snapshot[b_cell]:
                    continue
                addr = lookup_addr(a, b_cell, topo_mode, rook_m, coords, dims, off_to_addr)
                if addr < 0:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[a, wi] & mask) != zero_u64 or (inh_bits[a, wi] & mask) != zero_u64:
                    continue
                slot = inh_dslot[a]
                if slot >= 0 and (((inh_pnew[slot, wi] & mask) != zero_u64) or ((inh_pold[slot, wi] & mask) != zero_u64)):
                    inh_bits[a, wi] |= mask
                    inh_pnew[slot, wi] &= ~mask
                    inh_pold[slot, wi] &= ~mask
                    s_inh += np.int64(snapshot[b_cell])
                else:
                    slot, inh_free_top = _alloc_draft_slot(
                        a, inh_dslot, inh_pnew, inh_pold, inh_ptimer, inh_powner, inh_free, inh_free_top
                    )
                    if slot < 0:
                        pool_starved = 1
                        break
                    inh_pnew[slot, wi] |= mask
                    if inh_ptimer[slot] == 0:
                        inh_ptimer[slot] = np.uint16(draft_ttl)
                added += 1
                if added >= growth_ops or s_inh >= inh_lim:
                    break

    # Фаза 3: доставка и симметричный WTA-выход
    for cell in range(n):
        max_in_buf[cell] = 0
        exc_sum_buf[cell] = np.int64(0)
        inh_next[cell] = np.int64(0)

    out0_spiked = spiked_flag[out0_idx] != 0
    out1_spiked = spiked_flag[out1_idx] != 0
    wta_reset0 = out1_spiked and (not out0_spiked)
    wta_reset1 = out0_spiked and (not out1_spiked)
    out0_emit = snapshot[out0_idx] if wta_reset1 else 0
    out1_emit = snapshot[out1_idx] if wta_reset0 else 0

    for k in range(nsp):
        src = spiking_buf[k]
        pulse = np.int64(snapshot[src])
        if src == out0_idx or src == out1_idx:
            for wi in range(nwords):
                w = inh_bits[src, wi]
                if w == zero_u64:
                    continue
                base_addr = wi << 6
                for b in range(8):
                    byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                    if byte == 0:
                        continue
                    b_base = base_addr + (b << 3)
                    for m in range(byte_set_cnt[byte]):
                        dst = get_dst(src, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                        inh_next[dst] += pulse
            continue
        pulse_i32 = np.int32(pulse)
        for wi in range(nwords):
            w = exc_bits[src, wi]
            if w == zero_u64:
                continue
            base_addr = wi << 6
            for b in range(8):
                byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                if byte == 0:
                    continue
                b_base = base_addr + (b << 3)
                for m in range(byte_set_cnt[byte]):
                    dst = get_dst(src, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                    exc_sum_buf[dst] += pulse
                    if pulse_i32 > max_in_buf[dst]:
                        max_in_buf[dst] = pulse_i32
        for wi in range(nwords):
            w = inh_bits[src, wi]
            if w == zero_u64:
                continue
            base_addr = wi << 6
            for b in range(8):
                byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                if byte == 0:
                    continue
                b_base = base_addr + (b << 3)
                for m in range(byte_set_cnt[byte]):
                    dst = get_dst(src, b_base + byte_set_offs[byte, m], topo_mode, rook_m, coords, dims, ord_offs, strides)
                    inh_next[dst] += pulse

    l_num_64 = np.int64(leak_num)
    l_shift_64 = np.int64(leak_shift)
    max_in_64 = np.int64(MAX_INH_NOW)
    max_p_64 = np.int64(max_potential)
    max_p_seen = np.int32(0)

    for cell in range(n):
        pd = snapshot[cell]
        inh_cur = np.int64(inh_now[cell])
        g_exc = exc_sum_buf[cell]
        e_max = max_in_buf[cell]
        prev_g_exc[cell] = np.int32(max_in_64 if g_exc > max_in_64 else g_exc)
        prev_e_max[cell] = np.uint16(max_potential if e_max > max_potential else (0 if e_max < 0 else e_max))

        was_reset = (
            (spiked_flag[cell] != 0)
            or (cell == out0_idx and wta_reset0)
            or (cell == out1_idx and wta_reset1)
        )
        if cell == in0_idx or cell == in1_idx:
            if spiked_flag[cell] != 0:
                p_out = np.uint16(0)
            else:
                lv = (np.int64(pd) * l_num_64) >> l_shift_64
                p_out = np.uint16(0 if lv <= 0 else (max_potential if lv > max_p_64 else lv))
        else:
            if g_exc > 0 and e_max > 0:
                pd_64 = np.int64(pd)
                em_in = np.int64(e_max)
                k_val = em_in << 1
                if k_val <= 0:
                    k_val = np.int64(1)
                r = (g_exc << 8) // k_val
                if r > np.int64(512):
                    r = np.int64(512)
                r3 = r * r * r
                dv = (em_in * r3) // (r3 + np.int64(16777216))
                v_sum = dv if was_reset else (pd_64 + dv)
                if v_sum > max_p_64:
                    v_sum = max_p_64
                val_v = (v_sum * v_sum) // (v_sum + inh_cur) if inh_cur > 0 else v_sum
            else:
                val_v = np.int64(0) if was_reset else np.int64(pd)
                if (not was_reset) and inh_cur > 0 and val_v > 0:
                    val_v = (val_v * val_v) // (val_v + inh_cur)

            if val_v <= 0:
                p_out = np.uint16(0)
            else:
                if val_v > max_p_64:
                    val_v = max_p_64
                lv = (val_v * l_num_64) >> l_shift_64
                p_out = np.uint16(0 if lv <= 0 else (max_potential if lv > max_p_64 else lv))

        potential[cell] = p_out
        if np.int32(p_out) > max_p_seen:
            max_p_seen = np.int32(p_out)

        rc = np.int32(refrac[cell])
        if spiked_flag[cell] != 0 and cell != in0_idx and cell != in1_idx:
            refrac[cell] = np.uint8(2)
        elif rc > 0:
            refrac[cell] = np.uint8(rc - 1)

        dec_th = (np.int64(thr_ref[cell]) * l_num_64) >> l_shift_64
        em_l = (np.int64(e_max) * l_num_64) >> l_shift_64 if e_max > 0 else np.int64(0)
        nv_th = em_l if em_l > dec_th else dec_th
        thr_ref[cell] = np.uint16(0 if nv_th <= 0 else (max_potential if nv_th > max_p_64 else nv_th))

        in_val = inh_next[cell]
        inh_now[cell] = np.int32(max_in_64 if in_val > max_in_64 else in_val)

    exc_free_top = _tick_draft_pool(
        exc_dslot, exc_pnew, exc_pold, exc_ptimer, exc_powner, exc_free, exc_free_top, draft_ttl
    )
    inh_free_top = _tick_draft_pool(
        inh_dslot, inh_pnew, inh_pold, inh_ptimer, inh_powner, inh_free, inh_free_top, draft_ttl
    )

    for k in range(nsp):
        c = spiking_buf[k]
        prev_spiking_buf[k] = c
        val = snapshot[c]
        prev_spike_p[c] = np.uint16(max_potential if val > max_potential else (0 if val < 0 else val))

    n_sub = nactive - nsp
    if n_sub < 0:
        n_sub = 0
    return nsp, n_sub, out0_emit, out1_emit, max_p_seen, exc_free_top, inh_free_top, pool_starved


class World:
    def __init__(
        self,
        topo="rook",
        rook_m=DEFAULT_ROOK_M,
        dims=DEFAULT_DIMS6,
        seed=0,
        growth_ops=DEFAULT_GROWTH_OPS,
        delay=DEFAULT_DELAY,
        leak_shift=DEFAULT_LEAK_SHIFT,
        thr_shift=DEFAULT_THR_SHIFT,
        draft_ttl=DEFAULT_DRAFT_TTL,
        voice_shift=DEFAULT_VOICE_SHIFT,
        init_pool=DEFAULT_INIT_POOL,
        _cached_topo=None,
    ):
        self.topo = str(topo).lower()
        if self.topo not in ("rook", "6d"):
            raise ValueError(f"topo must be 'rook' or '6d', got {topo!r}")
        self.seed = int(seed)
        self.rook_m = int(rook_m)
        self.dims = tuple(int(d) for d in dims)

        if self.topo == "rook":
            if self.rook_m < 4 or self.rook_m * self.rook_m > 65535:
                raise ValueError(f"rook_m must be in 4..255, got {self.rook_m}")
            self.topo_mode = 0
            self.n_cells = self.rook_m * self.rook_m
            self.k_deg = 2 * (self.rook_m - 1)
            self.nwords = (self.k_deg + 63) // 64
            self.term_idx = make_terminals_rook(self.rook_m)
            if _cached_topo is not None:
                self._coords, self._dims_arr, self._ord_offs, self._strides, self._off_to_addr, self._strides_2a = _cached_topo
            else:
                self._coords = np.zeros((1, DIM6), dtype=np.int8)
                self._dims_arr = np.zeros(DIM6, dtype=np.int32)
                self._ord_offs = np.zeros((1, DIM6), dtype=np.int8)
                self._strides = np.zeros(DIM6, dtype=np.int32)
                self._off_to_addr = np.zeros(1, dtype=np.int16)
                copr = make_coprimes(self.k_deg)
                self._strides_2a = copr[np.arange(self.n_cells) % len(copr)].copy()
        else:
            if len(self.dims) != DIM6 or any(d < 3 for d in self.dims):
                raise ValueError(f"6d dims must be {DIM6} integers >= 3, got {self.dims}")
            self.topo_mode = 1
            self.n_cells = math.prod(self.dims)
            if self.n_cells > 65535:
                raise ValueError(f"uint16 cell limit exceeded: {self.n_cells}")
            self.k_deg = NOFF_6D
            self.nwords = (self.k_deg + 63) // 64
            self.term_idx = make_terminals_6d(self.dims)
            if len(set(self.term_idx.values())) != 4:
                raise ValueError(f"dims {self.dims} collapse terminals")
            if _cached_topo is not None:
                self._coords, self._dims_arr, self._ord_offs, self._strides, self._off_to_addr, self._strides_2a = _cached_topo
            else:
                self._dims_arr, self._strides, self._coords, self._ord_offs, self._off_to_addr, self._strides_2a = (
                    build_torus_6d_tables(self.dims, seed=self.seed)
                )

        self.in0 = self.term_idx["in0"]
        self.in1 = self.term_idx["in1"]
        self.out0 = self.term_idx["out0"]
        self.out1 = self.term_idx["out1"]

        n = self.n_cells
        nw = self.nwords
        self.potential = np.zeros(n, dtype=np.uint16)
        self.exc_bits = np.zeros((n, nw), dtype=np.uint64)
        self.inh_bits = np.zeros((n, nw), dtype=np.uint64)
        phase = (self.seed * 997) if self.topo == "rook" else 0
        self.next_addr = ((np.arange(n, dtype=np.int64) * 313 + phase) % self.k_deg).astype(np.uint16)
        self.prev_spike_p = np.zeros(n, dtype=np.uint16)
        self.inh_now = np.zeros(n, dtype=np.int32)
        self.prev_g_exc = np.zeros(n, dtype=np.int32)
        self.prev_e_max = np.zeros(n, dtype=np.uint16)
        self.refrac = np.zeros(n, dtype=np.uint8)
        self.thr_ref = np.zeros(n, dtype=np.uint16)
        self.prev_nsp = 0

        # Компактные пулы черновиков (выделяются только активным клеткам, освобождаются по TTL)
        cap = min(n, max(16, int(init_pool)))
        self.pool_cap_exc = cap
        self.pool_cap_inh = cap
        self.exc_dslot = np.full(n, -1, dtype=np.int32)
        self.exc_pnew = np.zeros((cap, nw), dtype=np.uint64)
        self.exc_pold = np.zeros((cap, nw), dtype=np.uint64)
        self.exc_ptimer = np.zeros(cap, dtype=np.uint16)
        self.exc_powner = np.full(cap, -1, dtype=np.int32)
        self.exc_free = np.arange(cap - 1, -1, -1, dtype=np.int32)
        self.exc_free_top = cap

        self.inh_dslot = np.full(n, -1, dtype=np.int32)
        self.inh_pnew = np.zeros((cap, nw), dtype=np.uint64)
        self.inh_pold = np.zeros((cap, nw), dtype=np.uint64)
        self.inh_ptimer = np.zeros(cap, dtype=np.uint16)
        self.inh_powner = np.full(cap, -1, dtype=np.int32)
        self.inh_free = np.arange(cap - 1, -1, -1, dtype=np.int32)
        self.inh_free_top = cap

        self._prev_spiking_buf = np.empty(n, dtype=np.int32)
        self._inh_next = np.empty(n, dtype=np.int64)
        self._snapshot = np.empty(n, dtype=np.int32)
        self._max_in = np.empty(n, dtype=np.int32)
        self._exc_sum = np.empty(n, dtype=np.int64)
        self._spiking = np.empty(n, dtype=np.int32)
        self._spiked_flag = np.empty(n, dtype=np.uint8)
        self._active = np.empty(n, dtype=np.int32)

        self._z0 = None
        self._z1 = None
        self._nz0 = 0
        self._nz1 = 0

        self.growth_ops = DEFAULT_GROWTH_OPS
        self.set_growth_ops(growth_ops)
        self.leak_shift = DEFAULT_LEAK_SHIFT
        self.leak_num = DEFAULT_LEAK_NUM
        self.set_leak_shift(leak_shift)
        self.thr_shift = DEFAULT_THR_SHIFT
        self.set_thr_shift(thr_shift)
        self.draft_ttl = DEFAULT_DRAFT_TTL
        self.set_draft_ttl(draft_ttl)
        self.voice_shift = int(voice_shift)
        self.delay = DEFAULT_DELAY
        self.q0 = [0] * self.delay
        self.q1 = [0] * self.delay
        self.set_delay(delay)

        self.in_env = 0
        self.tick = 0
        self.last_nsp = 0
        self.last_sub = 0
        self.last_hear = "."
        self.max_p = 0
        self.pool_starved = 0

    def ensure_zones(self):
        if self._z0 is None:
            self._z0, self._z1, self._nz0, self._nz1 = build_zone_flags(
                self.n_cells, self.in0, self.in1, self.out0, self.out1,
                self.topo_mode, self.rook_m, self._coords, self._dims_arr, self._off_to_addr,
            )

    def _grow_pool(self, is_exc, new_cap):
        new_cap = min(self.n_cells, int(new_cap))
        nw = self.nwords
        if is_exc:
            old_cap = self.pool_cap_exc
            if new_cap <= old_cap:
                return
            pnew = np.zeros((new_cap, nw), dtype=np.uint64)
            pold = np.zeros((new_cap, nw), dtype=np.uint64)
            ptimer = np.zeros(new_cap, dtype=np.uint16)
            powner = np.full(new_cap, -1, dtype=np.int32)
            pnew[:old_cap] = self.exc_pnew
            pold[:old_cap] = self.exc_pold
            ptimer[:old_cap] = self.exc_ptimer
            powner[:old_cap] = self.exc_powner
            nfree = np.empty(new_cap, dtype=np.int32)
            top = self.exc_free_top
            if top > 0:
                nfree[:top] = self.exc_free[:top]
            extra = new_cap - old_cap
            nfree[top:top + extra] = np.arange(new_cap - 1, old_cap - 1, -1, dtype=np.int32)
            self.exc_pnew, self.exc_pold, self.exc_ptimer, self.exc_powner = pnew, pold, ptimer, powner
            self.exc_free, self.exc_free_top = nfree, top + extra
            self.pool_cap_exc = new_cap
        else:
            old_cap = self.pool_cap_inh
            if new_cap <= old_cap:
                return
            pnew = np.zeros((new_cap, nw), dtype=np.uint64)
            pold = np.zeros((new_cap, nw), dtype=np.uint64)
            ptimer = np.zeros(new_cap, dtype=np.uint16)
            powner = np.full(new_cap, -1, dtype=np.int32)
            pnew[:old_cap] = self.inh_pnew
            pold[:old_cap] = self.inh_pold
            ptimer[:old_cap] = self.inh_ptimer
            powner[:old_cap] = self.inh_powner
            nfree = np.empty(new_cap, dtype=np.int32)
            top = self.inh_free_top
            if top > 0:
                nfree[:top] = self.inh_free[:top]
            extra = new_cap - old_cap
            nfree[top:top + extra] = np.arange(new_cap - 1, old_cap - 1, -1, dtype=np.int32)
            self.inh_pnew, self.inh_pold, self.inh_ptimer, self.inh_powner = pnew, pold, ptimer, powner
            self.inh_free, self.inh_free_top = nfree, top + extra
            self.pool_cap_inh = new_cap

    def clone(self):
        c = World.__new__(World)
        c.topo = self.topo
        c.topo_mode = self.topo_mode
        c.rook_m = self.rook_m
        c.dims = self.dims
        c.seed = self.seed
        c.n_cells = self.n_cells
        c.k_deg = self.k_deg
        c.nwords = self.nwords
        c.term_idx = dict(self.term_idx)
        c.in0, c.in1, c.out0, c.out1 = self.in0, self.in1, self.out0, self.out1
        c._coords, c._dims_arr, c._ord_offs, c._strides, c._off_to_addr, c._strides_2a = (
            self._coords, self._dims_arr, self._ord_offs, self._strides, self._off_to_addr, self._strides_2a
        )
        c._z0, c._z1, c._nz0, c._nz1 = self._z0, self._z1, self._nz0, self._nz1
        c.potential = self.potential.copy()
        c.exc_bits = self.exc_bits.copy()
        c.inh_bits = self.inh_bits.copy()
        c.next_addr = self.next_addr.copy()
        c.prev_spike_p = self.prev_spike_p.copy()
        c.inh_now = self.inh_now.copy()
        c.prev_g_exc = self.prev_g_exc.copy()
        c.prev_e_max = self.prev_e_max.copy()
        c.refrac = self.refrac.copy()
        c.thr_ref = self.thr_ref.copy()
        c.prev_nsp = self.prev_nsp
        c.pool_cap_exc = self.pool_cap_exc
        c.pool_cap_inh = self.pool_cap_inh
        c.exc_dslot = self.exc_dslot.copy()
        c.exc_pnew = self.exc_pnew.copy()
        c.exc_pold = self.exc_pold.copy()
        c.exc_ptimer = self.exc_ptimer.copy()
        c.exc_powner = self.exc_powner.copy()
        c.exc_free = self.exc_free.copy()
        c.exc_free_top = self.exc_free_top
        c.inh_dslot = self.inh_dslot.copy()
        c.inh_pnew = self.inh_pnew.copy()
        c.inh_pold = self.inh_pold.copy()
        c.inh_ptimer = self.inh_ptimer.copy()
        c.inh_powner = self.inh_powner.copy()
        c.inh_free = self.inh_free.copy()
        c.inh_free_top = self.inh_free_top

        n = self.n_cells
        c._prev_spiking_buf = np.empty(n, dtype=np.int32)
        if self.prev_nsp > 0:
            c._prev_spiking_buf[:self.prev_nsp] = self._prev_spiking_buf[:self.prev_nsp]
        c._inh_next = np.empty(n, dtype=np.int64)
        c._snapshot = np.empty(n, dtype=np.int32)
        c._max_in = np.empty(n, dtype=np.int32)
        c._exc_sum = np.empty(n, dtype=np.int64)
        c._spiking = np.empty(n, dtype=np.int32)
        c._spiked_flag = np.empty(n, dtype=np.uint8)
        c._active = np.empty(n, dtype=np.int32)

        c.growth_ops = self.growth_ops
        c.leak_shift = self.leak_shift
        c.leak_num = self.leak_num
        c.thr_shift = self.thr_shift
        c.draft_ttl = self.draft_ttl
        c.voice_shift = self.voice_shift
        c.delay = self.delay
        c.q0 = list(self.q0)
        c.q1 = list(self.q1)
        c.in_env = self.in_env
        c.tick = self.tick
        c.last_nsp = self.last_nsp
        c.last_sub = self.last_sub
        c.last_hear = self.last_hear
        c.max_p = self.max_p
        c.pool_starved = self.pool_starved
        return c

    def set_delay(self, value):
        value = int(value)
        if not 1 <= value <= 256:
            raise ValueError("delay must be in 1..256")
        self.delay = value
        self.q0 = [0] * self.delay
        self.q1 = [0] * self.delay

    def set_leak_shift(self, value):
        value = int(value)
        if not 4 <= value <= 10:
            raise ValueError("leak shift must be in 4..10")
        self.leak_shift = value
        self.leak_num = (1 << value) - 1

    def set_thr_shift(self, value):
        value = int(value)
        if not 2 <= value <= 6:
            raise ValueError("thr shift must be in 2..6")
        self.thr_shift = value

    def set_draft_ttl(self, value):
        value = int(value)
        if not 1 <= value <= 1024:
            raise ValueError("ttl must be in 1..1024")
        self.draft_ttl = value

    def set_growth_ops(self, value):
        value = int(value)
        if not 1 <= value <= MAX_GROWTH_OPS:
            raise ValueError(f"ops must be in 1..{MAX_GROWTH_OPS}")
        self.growth_ops = value

    def input_bit(self, bit, amount=DEFAULT_AMOUNT):
        if bit == 0:
            rail = self.in0
        elif bit == 1:
            rail = self.in1
        else:
            raise ValueError(f"bit must be 0 or 1, got {bit!r}")
        amount = int(amount)
        if amount < 0:
            raise ValueError("amount must be non-negative")
        clamped = MAX_POTENTIAL if amount > MAX_POTENTIAL else amount
        if clamped > self.in_env:
            self.in_env = clamped
        nv = int(self.potential[rail]) + amount
        self.potential[rail] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv

    def step(self):
        arr0, arr1 = self.q0[0], self.q1[0]
        if arr0 > 0:
            nv = int(self.potential[self.in0]) + arr0
            self.potential[self.in0] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv
        if arr1 > 0:
            nv = int(self.potential[self.in1]) + arr1
            self.potential[self.in1] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv
        if arr0 > 0 and arr1 == 0:
            self.last_hear = "0"
        elif arr1 > 0 and arr0 == 0:
            self.last_hear = "1"
        elif arr0 > 0 and arr1 > 0:
            self.last_hear = "?"
        else:
            self.last_hear = "."

        # Гарантируем запас свободных слотов пула до тика
        need = max(128, self.prev_nsp * 3 + 64)
        if self.exc_free_top < need and self.pool_cap_exc < self.n_cells:
            self._grow_pool(True, max(self.pool_cap_exc * 2, self.pool_cap_exc + need))
        if self.inh_free_top < need and self.pool_cap_inh < self.n_cells:
            self._grow_pool(False, max(self.pool_cap_inh * 2, self.pool_cap_inh + need))

        nsp, nsub, emit0, emit1, mp, etop, itop, starved = step_kernel(
            self.potential, self._snapshot, self.exc_bits, self.inh_bits, self.next_addr,
            self._prev_spiking_buf, self.prev_spike_p, self.prev_nsp, self.inh_now, self._inh_next,
            self.prev_g_exc, self.prev_e_max, self._spiking, self._spiked_flag,
            self._max_in, self._exc_sum, self._active,
            self.refrac, self.thr_ref,
            self.exc_dslot, self.exc_pnew, self.exc_pold, self.exc_ptimer, self.exc_powner, self.exc_free, self.exc_free_top,
            self.inh_dslot, self.inh_pnew, self.inh_pold, self.inh_ptimer, self.inh_powner, self.inh_free, self.inh_free_top,
            self.topo_mode, self.rook_m, self.k_deg,
            self._coords, self._dims_arr, self._ord_offs, self._strides, self._off_to_addr, self._strides_2a,
            BIT_MASK, BYTE_SHIFTS, BYTE_SET_CNT, BYTE_SET_OFFS, self.tick,
            self.growth_ops, self.leak_num, self.leak_shift, MAX_POTENTIAL,
            self.in0, self.in1, self.out0, self.out1,
            self.draft_ttl, self.thr_shift,
        )
        self.exc_free_top = int(etop)
        self.inh_free_top = int(itop)
        if starved:
            self.pool_starved += 1
        if mp > self.max_p:
            self.max_p = int(mp)
        self.prev_nsp = int(nsp)
        self.last_nsp = int(nsp)
        self.last_sub = int(nsub)
        self.tick += 1

        if self.voice_shift >= 0:
            ref = self.in_env >> self.voice_shift
            if emit0 > 0 and ref > emit0:
                emit0 = ref
            if emit1 > 0 and ref > emit1:
                emit1 = ref
        self.in_env = (self.in_env * self.leak_num) >> self.leak_shift
        for i in range(self.delay - 1):
            self.q0[i] = (self.q0[i + 1] * self.leak_num) >> self.leak_shift
            self.q1[i] = (self.q1[i + 1] * self.leak_num) >> self.leak_shift
        self.q0[self.delay - 1] = (int(emit0) * self.leak_num) >> self.leak_shift
        self.q1[self.delay - 1] = (int(emit1) * self.leak_num) >> self.leak_shift

    def run_bit(self, bit, amount=DEFAULT_AMOUNT):
        self.input_bit(bit, amount)
        self.step()
        return self.output_bit()

    def output_bit(self):
        sp = self._spiking[:self.last_nsp]
        o0 = np.any(sp == self.out0)
        o1 = np.any(sp == self.out1)
        if o0 and not o1:
            return 0
        if o1 and not o0:
            return 1
        if o0 and o1:
            return "?"
        return None

    def zone_bit(self):
        self.ensure_zones()
        c0, c1 = count_zones(self._spiking, self.last_nsp, self._z0, self._z1)
        lhs = c0 * self._nz1
        rhs = c1 * self._nz0
        if lhs > rhs:
            return 0
        if rhs > lhs:
            return 1
        return None

    def draft_pool_usage(self):
        return (self.pool_cap_exc - self.exc_free_top, self.pool_cap_exc, self.pool_cap_inh - self.inh_free_top, self.pool_cap_inh)

    def state_bytes(self):
        return (
            self.potential.nbytes + self.exc_bits.nbytes + self.inh_bits.nbytes
            + self.next_addr.nbytes + self.prev_spike_p.nbytes + self.inh_now.nbytes
            + self.prev_g_exc.nbytes + self.prev_e_max.nbytes
            + self.refrac.nbytes + self.thr_ref.nbytes
            + self.exc_dslot.nbytes + self.exc_pnew.nbytes + self.exc_pold.nbytes
            + self.exc_ptimer.nbytes + self.exc_powner.nbytes + self.exc_free.nbytes
            + self.inh_dslot.nbytes + self.inh_pnew.nbytes + self.inh_pold.nbytes
            + self.inh_ptimer.nbytes + self.inh_powner.nbytes + self.inh_free.nbytes
            + 2 * self.delay * 2 + 12
        )


def text_to_bits(text):
    return "".join(f"{b:08b}" for b in text.encode("utf-8"))


def bits_to_text(bits):
    if not bits:
        return ""
    if any(b not in "01" for b in bits):
        raise ValueError("bit stream must contain only 0 and 1")
    if len(bits) % 8:
        raise ValueError(f"bit count must be divisible by 8, got {len(bits)}")
    return bytes(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)).decode("utf-8")


def safe_text(outputs):
    if not outputs or len(outputs) % 8 != 0 or any(v not in (0, 1) for v in outputs):
        return None
    try:
        s = bits_to_text("".join(str(v) for v in outputs))
        return "".join(ch if (ch.isprintable() and ch != "\ufffd") else "." for ch in s)
    except UnicodeDecodeError:
        return None


def sparkline(vals):
    chars = " .:-=+*#%@"
    mx = max(vals) if vals else 0
    if mx <= 0:
        return "." * len(vals), 0
    return "".join(chars[min(9, int(round(9.0 * v / mx)))] if v > 0 else "." for v in vals), mx


def record_movie(w, bits, sil_ticks, amount, label):
    in_r, hr_r, out_r, zn_r, spk_v, sub_v, raw_z = [], [], [], [], [], [], []
    for ch in bits:
        o = w.run_bit(int(ch), amount=amount)
        z = w.zone_bit()
        in_r.append(ch)
        hr_r.append(w.last_hear)
        out_r.append("." if o is None else str(o))
        zn_r.append("." if z is None else str(z))
        spk_v.append(w.last_nsp)
        sub_v.append(w.last_sub)
        raw_z.append(z)
    for _ in range(sil_ticks):
        w.step()
        o = w.output_bit()
        z = w.zone_bit()
        in_r.append(".")
        hr_r.append(w.last_hear)
        out_r.append("." if o is None else str(o))
        zn_r.append("." if z is None else str(z))
        spk_v.append(w.last_nsp)
        sub_v.append(w.last_sub)
        raw_z.append(z)
    ss, smx = sparkline(spk_v)
    bs, bmx = sparkline(sub_v)
    print(
        f"  [{label}]\n"
        f"    in  : {''.join(in_r)}\n"
        f"    hear: {''.join(hr_r)}\n"
        f"    spk : {ss}  (max={smx})\n"
        f"    sub : {bs}  (max={bmx})\n"
        f"    out : {''.join(out_r)}\n"
        f"    zone: {''.join(zn_r)}",
        flush=True,
    )
    st = safe_text(raw_z[:len(bits)])
    if st is not None:
        print(f"    zone_text={st!r}")


def print_diag(w):
    names = {v: k for k, v in w.term_idx.items()}
    ec, me, tch_e = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
    ic, mi, tch_i = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
    eu, ecap, iu, icap = w.draft_pool_usage()
    w.ensure_zones()
    print(
        f"  topo={w.topo} N={w.n_cells} k={w.k_deg} NW={w.nwords} "
        f"exc={ec}(m{me},tch={tch_e}) inh={ic}(m{mi},tch={tch_i})\n"
        f"  draft_pool: exc={eu}/{ecap} inh={iu}/{icap} starved={w.pool_starved} "
        f"zones=({w._nz0},{w._nz1}) max_p={w.max_p} in_env={w.in_env}"
    )
    for nm in ("in0", "out0", "in1", "out1"):
        idx = w.term_idx[nm]
        fo_e = sum(int(w.exc_bits[idx, wi]).bit_count() for wi in range(w.nwords))
        fo_i = sum(int(w.inh_bits[idx, wi]).bit_count() for wi in range(w.nwords))
        print(
            f"  {nm:4s}({idx:4d}): pot={int(w.potential[idx]):5d} ref={int(w.refrac[idx])} "
            f"thr={int(w.thr_ref[idx]) >> w.thr_shift:4d} inh={int(w.inh_now[idx]):5d} "
            f"out_exc={fo_e:3d} out_inh={fo_i:3d} name={names[idx]}"
        )


def _fmt_frac(h, t):
    return f"{h:2d}/{t:<2d}({100*h/t:3.0f}%)" if t else " 0/0 ( - )"


def run_dir_bench(
    topo="rook",
    rook_m=DEFAULT_ROOK_M,
    dims=DEFAULT_DIMS6,
    n_seeds=24,
    rounds=16,
    growth_ops=DEFAULT_GROWTH_OPS,
    thr_shift=DEFAULT_THR_SHIFT,
    draft_ttl=DEFAULT_DRAFT_TTL,
    gap=16,
    cool=360,
    sil=8,
    seed_base=3000,
):
    t0 = time.perf_counter()
    st = {(p, kd): [0, 0, 0, 0, 0, 0] for p in (True, False) for kd in ("TRIG", "HOLD")}
    exc_l, inh_l, s4_l, mp_l = [], [], [], []
    cached = None
    if topo == "rook":
        w_tmp = World(topo="rook", rook_m=rook_m, seed=0)
        cached = (w_tmp._coords, w_tmp._dims_arr, w_tmp._ord_offs, w_tmp._strides, w_tmp._off_to_addr, w_tmp._strides_2a)
        w_tmp.ensure_zones()
        z0, z1, nz0, nz1 = w_tmp._z0, w_tmp._z1, w_tmp._nz0, w_tmp._nz1

    for s in range(n_seeds):
        seed = seed_base + s
        if topo == "6d":
            w_tmp = World(topo="6d", dims=dims, seed=seed)
            cached = (w_tmp._coords, w_tmp._dims_arr, w_tmp._ord_offs, w_tmp._strides, w_tmp._off_to_addr, w_tmp._strides_2a)
            w_tmp.ensure_zones()
            z0, z1, nz0, nz1 = w_tmp._z0, w_tmp._z1, w_tmp._nz0, w_tmp._nz1
        for mirror in (0, 1):
            if mirror == 0:
                pairs = [("0000", "1111"), ("1111", "1111")]
                unpaired = ["0000", "1111", "1111", "1111"]
                tc, tw, hc, hw = "0000", 1, "1111", 1
            else:
                pairs = [("1111", "0000"), ("0000", "0000")]
                unpaired = ["1111", "0000", "0000", "0000"]
                tc, tw, hc, hw = "1111", 0, "0000", 0
            for paired in (True, False):
                rng = np.random.default_rng(seed)
                w = World(
                    topo=topo, rook_m=rook_m, dims=dims, seed=seed,
                    growth_ops=growth_ops, thr_shift=thr_shift, draft_ttl=draft_ttl,
                    _cached_topo=cached,
                )
                for _ in range(rounds):
                    if paired:
                        for idx in rng.permutation(len(pairs)):
                            cue, tgt = pairs[int(idx)]
                            for ch in cue + tgt:
                                w.run_bit(int(ch))
                            for _ in range(gap):
                                w.step()
                    else:
                        for idx in rng.permutation(len(unpaired)):
                            for ch in unpaired[int(idx)]:
                                w.run_bit(int(ch))
                            for _ in range(gap):
                                w.step()
                for _ in range(cool):
                    w.step()
                if paired:
                    ec, _, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
                    ic, _, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
                    exc_l.append(ec)
                    inh_l.append(ic)
                    mp_l.append(w.max_p)
                for kd, cue, want in (("TRIG", tc, tw), ("HOLD", hc, hw)):
                    wq = w.clone()
                    for ch in cue:
                        wq.run_bit(int(ch))
                    arr = st[(paired, kd)]
                    for t in range(sil):
                        wq.step()
                        if paired and kd == "TRIG" and t == 4:
                            s4_l.append(wq.last_nsp)
                        c0, c1 = count_zones(wq._spiking, wq.last_nsp, z0, z1)
                        lhs = c0 * nz1
                        rhs = c1 * nz0
                        if lhs == rhs:
                            continue
                        o = 0 if lhs > rhs else 1
                        hit = int(o == want)
                        arr[4] += hit
                        arr[5] += 1
                        if t in (3, 4):
                            arr[0] += hit
                            arr[1] += 1
                        if t >= 4:
                            arr[2] += hit
                            arr[3] += 1

    tp, tu = st[(True, "TRIG")], st[(False, "TRIG")]
    hp, hu = st[(True, "HOLD")], st[(False, "HOLD")]
    dt = time.perf_counter() - t0
    kb = w.state_bytes() / 1024.0
    print(
        f"\n=== dir (wah_v66, topo={topo}, N={w.n_cells}, k={w.k_deg}, {kb:.1f} KB, seeds={n_seeds}x2 [{seed_base}..], R={rounds}, ops={growth_ops}, thr>>{thr_shift}, ttl={draft_ttl}) ===\n"
        f"  TRIG 34: {_fmt_frac(tp[0],tp[1])} vs {_fmt_frac(tu[0],tu[1])}  |  47: {_fmt_frac(tp[2],tp[3])} vs {_fmt_frac(tu[2],tu[3])}\n"
        f"  HOLD 47: {_fmt_frac(hp[2],hp[3])} vs {_fmt_frac(hu[2],hu[3])}  | all: {_fmt_frac(hp[4],hp[5])} vs {_fmt_frac(hu[4],hu[5])}\n"
        f"  E={int(round(np.mean(exc_l)))} I={int(round(np.mean(inh_l)))} s4={np.mean(s4_l):.1f} max_p={max(mp_l)} [{dt:.1f}s]",
        flush=True,
    )
    return st


def demo_movie(world, seed=0):
    w = World(
        topo=world.topo, rook_m=world.rook_m, dims=world.dims, seed=seed,
        growth_ops=world.growth_ops, delay=world.delay,
        leak_shift=world.leak_shift, thr_shift=world.thr_shift,
        draft_ttl=world.draft_ttl, voice_shift=world.voice_shift,
    )
    rng = np.random.default_rng(seed)
    for _ in range(16):
        for idx in rng.permutation(2):
            seq = "00001111" if idx == 0 else "11111111"
            for ch in seq:
                w.run_bit(int(ch))
            for _ in range(16):
                w.step()
    for _ in range(360):
        w.step()
    print(f"\n=== Живое кино (wah_v66, topo={w.topo}, N={w.n_cells}, seed={seed}, {w.state_bytes()/1024:.1f} KB) ===", flush=True)
    record_movie(w, "0000", 8, DEFAULT_AMOUNT, "после 16x (0000->1111, 1111->1111): проба TRIG 0000")
    record_movie(w, "1111", 8, DEFAULT_AMOUNT, "проба HOLD 1111 (ожидается удержание 1)")


# ======================================================================
# Тесты (18/18)
# ======================================================================

def test_default_rook_state_and_memory():
    w = World()
    assert w.topo == "rook" and w.rook_m == 81 and w.n_cells == 6561 and w.k_deg == 160 and w.nwords == 3
    assert w.state_bytes() < 600 * 1024, w.state_bytes()
    for bad in ("adj_addr", "order_dst", "nbr", "draft_new", "draft_old"):
        assert not hasattr(w, bad), f"bloated/legacy state: {bad}"


def test_rook_o1_bijection_and_symmetry():
    m = 81
    for src in (0, 17, 3280, 4110, m * m - 1):
        seen = set()
        for addr in range(2 * (m - 1)):
            dst = int(rook_dst(src, addr, m))
            assert dst != src and 0 <= dst < m * m
            back = int(rook_lookup(src, dst, m))
            assert back == addr, (src, addr, dst, back)
            assert int(rook_lookup(dst, src, m)) >= 0
            seen.add(dst)
        assert len(seen) == 2 * (m - 1)
    assert int(rook_lookup(0, 40 * m + 40, m)) == -1


def test_rook_equidistant_terminals_and_zones():
    w = World(topo="rook", rook_m=81)
    t = w.term_idx
    assert len(set(t.values())) == 4
    assert int(rook_lookup(t["in0"], t["in1"], w.rook_m)) == -1
    w.ensure_zones()
    assert w._nz0 == w._nz1 == 158, (w._nz0, w._nz1)


def test_6d_o1_bijection_and_symmetry():
    w = World(topo="6d", dims=DEFAULT_DIMS6, seed=0)
    assert w.n_cells == 2700 and w.k_deg == 728 and w.nwords == 12
    for src in (0, 243, 1174, w.n_cells - 1):
        seen = set()
        for addr in range(NOFF_6D):
            dst = int(torus_dst(src, addr, w._coords, w._dims_arr, w._ord_offs, w._strides))
            back = int(torus_lookup(src, dst, w._coords, w._dims_arr, w._off_to_addr))
            assert back == addr
            seen.add(dst)
        assert len(seen) == NOFF_6D
    w.ensure_zones()
    assert w._nz0 == w._nz1 == 674, (w._nz0, w._nz1)


def test_hill3_temporal_accumulation_and_scale_invariance():
    # thr_ref = amp * 3 -> th = 0.375*amp > 0.25*amp: dst не сбрасывается сам и честно копит pd + dv
    vals = []
    for amp in (1024, 4096, 16384):
        w = World(topo="rook", rook_m=10, voice_shift=-1)
        src, dst = 1, 2
        addr = int(rook_lookup(src, dst, 10))
        w.exc_bits[src, addr >> 6] |= BIT_MASK[addr & 63]
        w.thr_ref[dst] = amp * 3
        w.potential[src] = amp
        w.potential[dst] = amp // 4
        w.step()
        vals.append(int(w.potential[dst]) / float(amp))
        assert int(w.potential[dst]) > (amp // 4), (amp, int(w.potential[dst]))
    assert max(vals) - min(vals) < 0.005, vals


def test_clean_refrac_and_thr_ref():
    w = World(topo="rook", rook_m=10, voice_shift=-1)
    cell = 5
    w.thr_ref[cell] = 4096
    w.potential[cell] = 400
    w.step()
    assert int(w.refrac[cell]) == 0 and int(w.potential[cell]) == ((400 * DEFAULT_LEAK_NUM) >> DEFAULT_LEAK_SHIFT)
    w.potential[cell] = 1000
    w.step()
    assert int(w.refrac[cell]) == 2 and int(w.potential[cell]) == 0
    w.potential[cell] = 2000
    w.step()
    p_hold1 = (2000 * DEFAULT_LEAK_NUM) >> DEFAULT_LEAK_SHIFT
    assert int(w.refrac[cell]) == 1 and int(w.potential[cell]) == p_hold1
    w.step()
    p_hold2 = (p_hold1 * DEFAULT_LEAK_NUM) >> DEFAULT_LEAK_SHIFT
    assert int(w.refrac[cell]) == 0 and int(w.potential[cell]) == p_hold2
    w.step()
    assert int(w.refrac[cell]) == 2 and int(w.potential[cell]) == 0


def test_draft_promotion_and_expiration():
    w = World(topo="rook", rook_m=10, draft_ttl=8, voice_shift=-1)
    pre, post = 1, 2
    addr = int(rook_lookup(pre, post, 10))
    # Первый раз: попадает в черновик, НЕ в постоянную exc_bits
    w._prev_spiking_buf[0] = pre
    w.prev_spike_p[pre] = 4000
    w.prev_nsp = 1
    w.potential[post] = 2000
    w.step()
    assert (int(w.exc_bits[pre, addr >> 6]) & (1 << (addr & 63))) == 0
    eu, _, _, _ = w.draft_pool_usage()
    assert eu == 1
    # Пережидаем паузу refrac=2 у post внутри окна draft_ttl=8
    w.step()
    w.step()
    assert int(w.refrac[post]) == 0
    # Повтор в окне TTL: закрепляется в exc_bits!
    w._prev_spiking_buf[0] = pre
    w.prev_spike_p[pre] = 4000
    w.prev_nsp = 1
    w.potential[post] = 2000
    w.step()
    assert (int(w.exc_bits[pre, addr >> 6]) & (1 << (addr & 63))) != 0
    # Остывание: пул полностью освобождается!
    for _ in range(30):
        w.step()
    eu, _, iu, _ = w.draft_pool_usage()
    assert eu == 0 and iu == 0 and int(w.exc_dslot.max()) == -1


def test_causal_inh_only_targets_exc_sender():
    w = World(topo="rook", rook_m=10, draft_ttl=8, voice_shift=-1)
    pre_real, pre_bystander, post = 1, 3, 2
    ep = int(rook_lookup(pre_real, post, 10))
    w.exc_bits[pre_real, ep >> 6] |= BIT_MASK[ep & 63]
    w._prev_spiking_buf[0] = pre_real
    w._prev_spiking_buf[1] = pre_bystander
    w.prev_spike_p[pre_real] = 4000
    w.prev_spike_p[pre_bystander] = 4000
    w.prev_nsp = 2
    w.prev_g_exc[post] = 8000
    w.prev_e_max[post] = 4000
    w.potential[post] = 2000
    w.step()
    slot = int(w.inh_dslot[post])
    assert slot >= 0
    a_real = int(rook_lookup(post, pre_real, 10))
    a_by = int(rook_lookup(post, pre_bystander, 10))
    assert (int(w.inh_pnew[slot, a_real >> 6]) & (1 << (a_real & 63))) != 0
    assert (int(w.inh_pnew[slot, a_by >> 6]) & (1 << (a_by & 63))) == 0


def test_single_shunt_inh_no_double_gate():
    w = World(topo="rook", rook_m=10, voice_shift=-1)
    c = 5
    w.potential[c] = 1000
    w.inh_now[c] = 4000
    w.step()
    assert c in w._spiking[:w.last_nsp].tolist() and int(w.potential[c]) == 0


def test_symmetric_wta_no_index_bias():
    w1 = World(topo="rook", rook_m=20, voice_shift=-1)
    w1.potential[w1.out0] = 3000
    w1.potential[w1.out1] = 2000
    w1.step()
    assert w1.output_bit() == 0 and int(w1.potential[w1.out1]) == 0

    w2 = World(topo="rook", rook_m=20, voice_shift=-1)
    w2.potential[w2.out0] = 2000
    w2.potential[w2.out1] = 3000
    w2.step()
    assert w2.output_bit() == 1 and int(w2.potential[w2.out0]) == 0


def test_no_ltd_connections_monotonic():
    w = World(topo="rook", rook_m=81)
    for _ in range(4):
        for ch in "0011010011":
            w.run_bit(int(ch))
    ec0, _, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
    ic0, _, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
    for _ in range(200):
        w.step()
    ec1, _, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
    ic1, _, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert ec1 >= ec0 and ic1 >= ic0


def test_pool_auto_grow_bit_exact():
    w_small = World(topo="rook", rook_m=81, init_pool=16, seed=0)
    w_full = World(topo="rook", rook_m=81, init_pool=6561, seed=0)
    stream = "00001111" * 4 + "11001010" * 4
    for ch in stream:
        w_small.run_bit(int(ch))
        w_full.run_bit(int(ch))
    assert w_small.pool_starved == 0 and w_small.pool_cap_exc > 16
    assert np.array_equal(w_small.exc_bits, w_full.exc_bits)
    assert np.array_equal(w_small.inh_bits, w_full.inh_bits)
    assert np.array_equal(w_small.potential, w_full.potential)
    assert np.array_equal(w_small.inh_now, w_full.inh_now)


def test_finite_decay_and_draft_pool_cleanup():
    w = World(topo="rook", rook_m=81, delay=4)
    for ch in "00001111" * 2:
        w.run_bit(int(ch))
    eu0, _, iu0, _ = w.draft_pool_usage()
    assert eu0 > 0 or iu0 > 0
    for _ in range(500):
        w.step()
    assert int(w.potential.sum()) == 0
    assert int(w.inh_now.sum()) == 0
    assert int(w.prev_g_exc.sum()) == 0
    assert int(w.prev_e_max.sum()) == 0
    assert int(w.refrac.sum()) == 0
    assert int(w.thr_ref.sum()) == 0
    assert w.in_env == 0 and sum(w.q0) == 0 and sum(w.q1) == 0
    eu1, _, iu1, _ = w.draft_pool_usage()
    assert eu1 == 0 and iu1 == 0 and int(w.exc_dslot.max()) == -1 and int(w.inh_dslot.max()) == -1


def test_delayed_whisper_and_clone_preserves_all():
    w = World(topo="rook", rook_m=81, delay=4, thr_shift=4, draft_ttl=32)
    w.potential[w.out0] = 2000
    w.step()
    assert w.output_bit() == 0 and w.last_hear == "."
    for _ in range(3):
        w.step()
        assert w.last_hear == "."
    w.step()
    assert w.last_hear == "0"
    wc = w.clone()
    assert wc.delay == 4 and wc.thr_shift == 4 and wc.draft_ttl == 32
    wc.run_bit(1)
    assert wc.pool_starved == 0


def test_long_russian_phrase_bounded():
    phrase = text_to_bits("ехехе, буковку-то ты угадывать умеешь уже, молодцом!") * 2
    for topo in ("rook", "6d"):
        w = World(topo=topo, seed=0)
        for ch in phrase:
            w.run_bit(int(ch))
        for _ in range(40):
            w.step()
        _, me, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
        _, mi, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
        assert w.max_p < 15000 and me < 64 and mi < 96 and w.pool_starved == 0, (topo, w.max_p, me, mi)


def test_rook_dir_learning_beats_unpaired():
    st = run_dir_bench(topo="rook", rook_m=81, n_seeds=16, rounds=16)
    tp, tu = st[(True, "TRIG")], st[(False, "TRIG")]
    hp = st[(True, "HOLD")]
    p_trig = tp[2] / max(tp[3], 1)
    u_trig = tu[2] / max(tu[3], 1)
    p_hold = hp[4] / max(hp[5], 1)
    assert p_trig > u_trig + 0.25 and u_trig <= 0.10 and p_hold >= 0.85, (tp, tu, hp)


def test_6d_dir_learning_beats_unpaired():
    st = run_dir_bench(topo="6d", dims=DEFAULT_DIMS6, n_seeds=6, rounds=16)
    tp, tu = st[(True, "TRIG")], st[(False, "TRIG")]
    hp = st[(True, "HOLD")]
    p_trig = tp[2] / max(tp[3], 1)
    u_trig = tu[2] / max(tu[3], 1)
    p_hold = hp[4] / max(hp[5], 1)
    assert p_trig > u_trig + 0.25 and p_hold >= 0.70, (tp, tu, hp)


def test_utf8_safe_codec():
    text = "Привет, wah_v66!"
    bits = text_to_bits(text)
    assert len(bits) == 8 * len(text.encode("utf-8")) and bits_to_text(bits) == text


def run_tests():
    tests = [
        test_default_rook_state_and_memory,
        test_rook_o1_bijection_and_symmetry,
        test_rook_equidistant_terminals_and_zones,
        test_6d_o1_bijection_and_symmetry,
        test_hill3_temporal_accumulation_and_scale_invariance,
        test_clean_refrac_and_thr_ref,
        test_draft_promotion_and_expiration,
        test_causal_inh_only_targets_exc_sender,
        test_single_shunt_inh_no_double_gate,
        test_symmetric_wta_no_index_bias,
        test_no_ltd_connections_monotonic,
        test_pool_auto_grow_bit_exact,
        test_finite_decay_and_draft_pool_cleanup,
        test_delayed_whisper_and_clone_preserves_all,
        test_long_russian_phrase_bounded,
        test_rook_dir_learning_beats_unpaired,
        test_6d_dir_learning_beats_unpaired,
        test_utf8_safe_codec,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"[FAIL] {test.__name__}: {exc}", flush=True)
        else:
            print(f"[PASS] {test.__name__}", flush=True)
    print(f"\n{len(tests) - failures}/{len(tests)} passed")


def repl():
    world = World()
    amount = DEFAULT_AMOUNT

    print(
        "commands:\n"
        "  topo [rook [M] | 6d [d0..d5]]  переключить топологию (по ум. rook 81 = 4D+4D_K81)\n"
        "  amount [int]                   энергия входа (0..65535)\n"
        "  delay [n]                      задержка голоса out -> in (по ум. 2)\n"
        "  ops [1..14]                    попыток роста за такт (по ум. 4)\n"
        "  leak [4..10]                   утечка мембраны (по ум. 6 -> 63/64)\n"
        "  thr [2..6]                     порог thr_ref >> s (по ум. 3 -> 12.5%)\n"
        "  ttl [1..1024]                  время жизни черновиков (по ум. 48)\n"
        "  voice [off|0|1|2]              громкость выхода in_env >> s (по ум. 1 = 50%)\n"
        "  dir [seeds] [rounds] [topo]    тест направленной памяти TRIG/HOLD vs без пар\n"
        "  movie [seed]                   живое демо TRIG 0000 / HOLD 1111\n"
        "  bit <0|1>                      один бит\n"
        "  feed <bits> [sil]              живое кино (in/hear/spk/sub/out/zone)\n"
        "  chat <text>                    UTF-8 текст -> живое кино\n"
        "  listen [n]                     тишина n тактов -> живое кино\n"
        "  encode <text> | decode <bits>\n"
        "  step [n] | bench [n] | stats | diag | reset [seed] | quit\n"
        f"\ntopo={world.topo} N={world.n_cells} k={world.k_deg} NW={world.nwords} seed={world.seed} "
        f"amp={amount} D={world.delay} leak={world.leak_num}/{1 << world.leak_shift} "
        f"thr>>{world.thr_shift} ttl={world.draft_ttl} "
        f"(wah_v66, state={world.state_bytes() / 1024:.1f} KB, 0 MB N*N)"
    )

    while True:
        try:
            line = input("v66> ").rstrip("\r\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        cmd, _, arg = line.lstrip().partition(" ")

        if cmd in ("quit", "exit", "q"):
            break
        elif cmd == "topo":
            parts = arg.split()
            if not parts:
                print(f"topo={world.topo} N={world.n_cells} k={world.k_deg} rook_m={world.rook_m} dims={world.dims}")
                continue
            try:
                tname = parts[0].lower()
                if tname == "rook":
                    m = int(parts[1]) if len(parts) > 1 else DEFAULT_ROOK_M
                    nw = World(
                        topo="rook", rook_m=m, seed=world.seed,
                        growth_ops=world.growth_ops, delay=world.delay,
                        leak_shift=world.leak_shift, thr_shift=world.thr_shift,
                        draft_ttl=world.draft_ttl, voice_shift=world.voice_shift,
                    )
                elif tname == "6d":
                    dm = tuple(int(x) for x in parts[1:]) if len(parts) > 1 else DEFAULT_DIMS6
                    nw = World(
                        topo="6d", dims=dm, seed=world.seed,
                        growth_ops=world.growth_ops, delay=world.delay,
                        leak_shift=world.leak_shift, thr_shift=world.thr_shift,
                        draft_ttl=world.draft_ttl, voice_shift=world.voice_shift,
                    )
                else:
                    raise ValueError("usage: topo [rook [M] | 6d [d0 d1 d2 d3 d4 d5]]")
            except ValueError as exc:
                print(exc)
            else:
                world = nw
                print(f"rebuilt topo={world.topo} N={world.n_cells} k={world.k_deg} NW={world.nwords} state_kb={world.state_bytes() / 1024:.1f}")
        elif cmd == "amount":
            if not arg.strip():
                print(f"amount={amount}")
                continue
            try:
                v = int(arg)
                if not 0 <= v <= MAX_POTENTIAL:
                    raise ValueError
            except ValueError:
                print(f"amount must be in 0..{MAX_POTENTIAL}")
            else:
                amount = v
                print(f"amount={amount}")
        elif cmd == "delay":
            if not arg.strip():
                print(f"delay={world.delay}")
                continue
            try:
                world.set_delay(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"delay={world.delay}")
        elif cmd == "ops":
            if not arg.strip():
                print(f"ops={world.growth_ops}")
                continue
            try:
                world.set_growth_ops(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"ops={world.growth_ops}")
        elif cmd == "leak":
            if not arg.strip():
                print(f"leak={world.leak_num}/{1 << world.leak_shift}")
                continue
            try:
                world.set_leak_shift(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"leak={world.leak_num}/{1 << world.leak_shift}")
        elif cmd == "thr":
            if not arg.strip():
                print(f"thr>>{world.thr_shift}")
                continue
            try:
                world.set_thr_shift(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"thr>>{world.thr_shift}")
        elif cmd == "ttl":
            if not arg.strip():
                print(f"ttl={world.draft_ttl}")
                continue
            try:
                world.set_draft_ttl(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"ttl={world.draft_ttl}")
        elif cmd == "voice":
            a = arg.strip().lower()
            if not a:
                print(f"voice={'off' if world.voice_shift < 0 else world.voice_shift}")
                continue
            if a == "off":
                world.voice_shift = -1
            elif a in ("0", "1", "2"):
                world.voice_shift = int(a)
            else:
                print("voice must be off, 0, 1 or 2")
                continue
            print(f"voice={'off' if world.voice_shift < 0 else world.voice_shift}")
        elif cmd == "dir":
            parts = arg.split()
            try:
                ns = int(parts[0]) if len(parts) > 0 else 24
                rd = int(parts[1]) if len(parts) > 1 else 16
                tp = parts[2].lower() if len(parts) > 2 else world.topo
                if ns < 1 or rd < 1 or tp not in ("rook", "6d"):
                    raise ValueError
            except ValueError:
                print("usage: dir [seeds] [rounds] [rook|6d]")
            else:
                run_dir_bench(
                    topo=tp, rook_m=world.rook_m, dims=world.dims,
                    n_seeds=ns, rounds=rd, growth_ops=world.growth_ops,
                    thr_shift=world.thr_shift, draft_ttl=world.draft_ttl,
                )
        elif cmd == "movie":
            try:
                sd = int(arg) if arg.strip() else world.seed
            except ValueError:
                print("usage: movie [seed]")
            else:
                demo_movie(world, seed=sd)
        elif cmd == "bit":
            try:
                b = int(arg)
                if b not in (0, 1):
                    raise ValueError
            except ValueError:
                print(f"bad bit: {arg}")
                continue
            o = world.run_bit(b, amount=amount)
            z = world.zone_bit()
            print(f"out={o}  zone={z}  hear={world.last_hear}  spk={world.last_nsp}  sub={world.last_sub}  tick={world.tick}")
        elif cmd == "feed":
            parts = arg.split()
            if not parts or any(c not in "01" for c in parts[0]):
                print("usage: feed <bits> [silence_ticks]")
                continue
            sil = max(0, int(parts[1])) if len(parts) > 1 else 40
            record_movie(world, parts[0], sil, amount, f"t={world.tick}, topo={world.topo}, amp={amount}")
        elif cmd == "chat":
            if not arg:
                print("usage: chat <text>")
                continue
            bits = text_to_bits(arg)
            record_movie(world, bits, 40, amount, f"chat {arg!r} ({len(bits)}b, topo={world.topo})")
        elif cmd == "listen":
            try:
                cnt = int(arg) if arg.strip() else 40
                if cnt < 0:
                    raise ValueError
            except ValueError:
                print("usage: listen <n>")
                continue
            record_movie(world, "", cnt, amount, f"тишина t={world.tick}, topo={world.topo}")
        elif cmd == "encode":
            print(text_to_bits(arg) if arg else "encode requires text")
        elif cmd == "decode":
            try:
                print(repr(bits_to_text(arg.strip())))
            except (ValueError, UnicodeDecodeError) as exc:
                print(f"decode error: {exc}")
        elif cmd == "step":
            try:
                cnt = int(arg) if arg.strip() else 1
                if cnt < 0:
                    raise ValueError
            except ValueError:
                print(f"bad count: {arg}")
                continue
            for _ in range(cnt):
                world.step()
            print(f"tick={world.tick}  out={world.output_bit()}  zone={world.zone_bit()}  spk={world.last_nsp}  sub={world.last_sub}")
        elif cmd == "bench":
            try:
                cnt = int(arg) if arg.strip() else 1000
                if cnt <= 0:
                    raise ValueError
            except ValueError:
                print(f"bad count: {arg}")
                continue
            t0 = time.perf_counter()
            for _ in range(cnt):
                world.step()
            dt = time.perf_counter() - t0
            print(f"ticks={cnt}  seconds={dt:.6f}  ticks_per_second={cnt / dt:.2f}")
        elif cmd == "stats":
            ec, me, tch = connection_stats(world.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
            ic, mi, _ = connection_stats(world.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
            eu, ecap, iu, icap = world.draft_pool_usage()
            print(
                f"tick={world.tick}  topo={world.topo}  N={world.n_cells}  seed={world.seed}  "
                f"exc={ec}(m{me})  inh={ic}(m{mi})  tch={tch}/{world.n_cells}  "
                f"dp=({eu}/{ecap},{iu}/{icap})  max_p={world.max_p}  "
                f"spk={world.last_nsp}  sub={world.last_sub}  state_kb={world.state_bytes() / 1024:.1f}"
            )
        elif cmd == "diag":
            print_diag(world)
        elif cmd == "reset":
            try:
                sd = int(arg) if arg.strip() else world.seed
            except ValueError:
                print("usage: reset [seed]")
                continue
            world = World(
                topo=world.topo, rook_m=world.rook_m, dims=world.dims, seed=sd,
                growth_ops=world.growth_ops, delay=world.delay,
                leak_shift=world.leak_shift, thr_shift=world.thr_shift,
                draft_ttl=world.draft_ttl, voice_shift=world.voice_shift,
            )
            print(f"reset (topo={world.topo}, N={world.n_cells}, seed={sd}, state_kb={world.state_bytes() / 1024:.1f})")
        else:
            print(f"unknown command: {cmd}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_tests()
    elif len(sys.argv) > 1 and sys.argv[1] == "dir":
        _ns = int(sys.argv[2]) if len(sys.argv) > 2 else 24
        _rd = int(sys.argv[3]) if len(sys.argv) > 3 else 16
        _tp = sys.argv[4].lower() if len(sys.argv) > 4 else "rook"
        run_dir_bench(topo=_tp, n_seeds=_ns, rounds=_rd)
    else:
        repl()
