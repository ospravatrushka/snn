import itertools
import math
import sys
import time

import numpy as np
from numba import njit


# ======================================================================
# wah_v65: COINCIDENCE-DETECTING 6D SNN (NMDA Hill-3 DEFAULT)
#   Основа: чистая физика wah_v63 + замена v_cond (1 ребро = 50-89% от 10)
#   на масштабно-инвариантный NMDA Hill-3 (по умолчанию mech=3, ksh=1,
#   lat=off, hpc=0):
#   * r = min(512, (s_tot << 8) // K), K = em << ksh
#   * v_cond = (em * r^3) // (r^3 + 256^3 + 256^2 * inh_r)
#   * На 4096: 1 вход -> 447 (10.9%), 4 совпавших -> 3583 (87.5%, 8x!)
#   * Поток на AA>>BB (0000->1111) даёт чистый переворот в тишине на t=3..4
#   * 0% float, 1-битные синапсы, 0% LTD в коре, 0% TopK/mean/учителя
# ======================================================================

DIM = 6
DIMS = (5, 5, 4, 3, 3, 3)
N_CELLS = math.prod(DIMS)

MAX_POTENTIAL = 65535
MAX_INH_NOW = 2000000000
DEFAULT_AMOUNT = 4096
DEFAULT_DELAY = 2
DEFAULT_GROWTH_OPS = 4
MAX_GROWTH_OPS = 14

LEAK_NUM = 63
LEAK_SHIFT = 6
DEFAULT_TR_SHIFT = 4
DEFAULT_LAT_SHIFT = -1
DEFAULT_EI_RECIP = 1
DEFAULT_VOICE_SHIFT = 1
DEFAULT_MECH_MODE = 3
DEFAULT_K_SHIFT = 1
DEFAULT_AFFORD_MODE = 0

DEFAULT_HPC_ENABLED = 0
DEFAULT_HPC_TTL = 96
DEFAULT_HPC_OPS = 2
DEFAULT_HPC_MAX_SHIFT = 4
HPC_TR_NUM = 7
HPC_TR_SHIFT = 3
HPC_REC_QUIET = 2
HPC_PUSH_QUIET = 8

ALL_OFFS = np.asarray(
    [o for o in itertools.product((-1, 0, 1), repeat=DIM) if any(o)],
    dtype=np.int8,
)
NOFF = len(ALL_OFFS)
NWORDS = (NOFF + 63) // 64

assert N_CELLS == 2700
assert NOFF == 728
assert NWORDS == 12


def make_strides(dims):
    strides = np.zeros(DIM, dtype=np.int64)
    s = 1
    for a in range(DIM - 1, -1, -1):
        strides[a] = s
        s *= int(dims[a])
    return strides


def make_terminals(dims):
    d0, d1, d2, d3, d4, d5 = (int(x) for x in dims)
    c2_0 = d2 // 4 if d2 >= 4 else d2 // 2
    c2_1 = (c2_0 + d2 // 2) % d2
    return {
        "in0": (0, 0, 0, 0, 0, 0),
        "in1": (d0 // 2, d1 // 2, d2 // 2, d3 // 2, d4 // 2, d5 // 2),
        "out0": (0, d1 // 2, c2_0, 0, 0, 0),
        "out1": (d0 // 2, 0, c2_1, d3 // 2, d4 // 2, d5 // 2),
    }


def coords_to_index_for(coords, strides):
    idx = 0
    for a in range(DIM):
        idx += int(coords[a]) * int(strides[a])
    return int(idx)


def build_order_dst_for(dims, strides, seed=0):
    n_cells = math.prod(dims)
    table = np.empty((n_cells, NOFF), dtype=np.uint16)
    rng = np.random.default_rng(seed)
    offs = ALL_OFFS.astype(np.int64)
    dims_arr = np.asarray(dims, dtype=np.int64)
    strides_arr = np.asarray(strides, dtype=np.int64)
    for cell in range(n_cells):
        co = np.asarray(
            [(cell // int(strides_arr[a])) % int(dims_arr[a]) for a in range(DIM)],
            dtype=np.int64,
        )
        perm = rng.permutation(NOFF)
        table[cell] = (((co[None, :] + offs[perm]) % dims_arr) @ strides_arr).astype(np.uint16)
    return table


def build_axial_dst_for(dims, strides):
    n_cells = math.prod(dims)
    table = np.empty((n_cells, 2 * DIM), dtype=np.uint16)
    dims_arr = np.asarray(dims, dtype=np.int64)
    strides_arr = np.asarray(strides, dtype=np.int64)
    for cell in range(n_cells):
        co = [(cell // int(strides_arr[a])) % int(dims_arr[a]) for a in range(DIM)]
        pos = 0
        for a in range(DIM):
            for d in (-1, 1):
                nc = list(co)
                nc[a] = (nc[a] + d) % int(dims_arr[a])
                idx = 0
                for j in range(DIM):
                    idx += nc[j] * int(strides_arr[j])
                table[cell, pos] = np.uint16(idx)
                pos += 1
    return table


@njit
def build_adj_addr(order_dst, n_cells):
    adj = np.full((n_cells, n_cells), np.int16(-1), dtype=np.int16)
    noff = order_dst.shape[1]
    for cell in range(n_cells):
        for a in range(noff):
            dst = np.int32(order_dst[cell, a])
            if adj[cell, dst] < 0:
                adj[cell, dst] = np.int16(a)
    return adj


STRIDES = make_strides(DIMS)
TERMINALS = make_terminals(DIMS)
ORDER_DST_0 = build_order_dst_for(DIMS, STRIDES, seed=0)
AXIAL_DST_0 = build_axial_dst_for(DIMS, STRIDES)
ADJ_ADDR_0 = build_adj_addr(ORDER_DST_0, N_CELLS)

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


@njit
def busy_val(dst, snapshot, spike_trace):
    a = snapshot[dst]
    b = np.int32(spike_trace[dst])
    return b if b > a else a


@njit
def links_info(bits_row, snapshot, spike_trace, order_dst, cell, byte_shifts, byte_set_cnt, byte_set_offs):
    nwords = bits_row.shape[0]
    zero_u64 = np.uint64(0)
    mask_ff = np.uint64(0xFF)
    total = np.int64(0)
    cnt = 0
    cong_snap = True
    for wi in range(nwords):
        w = bits_row[wi]
        if w == zero_u64:
            continue
        base_addr = wi << 6
        for b in range(8):
            byte = np.int32((w >> byte_shifts[b]) & mask_ff)
            if byte == 0:
                continue
            b_base = base_addr + (b << 3)
            for m in range(byte_set_cnt[byte]):
                dst = np.int32(order_dst[cell, b_base + byte_set_offs[byte, m]])
                sv = snapshot[dst]
                total += np.int64(busy_val(dst, snapshot, spike_trace))
                if sv == 0:
                    cong_snap = False
                cnt += 1
    return cnt, total, cong_snap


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
def is_forbidden(cell, forb):
    for f in range(forb.shape[0]):
        if cell == forb[f]:
            return True
    return False


@njit
def step_kernel(
    potential,
    snapshot,
    exc_bits,
    inh_bits,
    next_addr,
    spike_trace,
    prev_spiking_buf,
    prev_spike_p,
    prev_nsp,
    inh_now,
    inh_next,
    lat_now,
    lat_next,
    prev_g_exc,
    prev_e_max,
    spiking_buf,
    spiked_flag,
    inh_blk_buf,
    max_in_buf,
    exc_sum_buf,
    active_buf,
    hpc_bits,
    hpc_pot,
    hpc_trace,
    hpc_ttl,
    h_snap,
    h_spiking_buf,
    h_spiked_flag,
    h_max_buf,
    h_sum_buf,
    order_dst,
    adj_addr,
    axial_dst,
    bit_mask,
    byte_shifts,
    byte_set_cnt,
    byte_set_offs,
    tick,
    growth_ops,
    leak_num,
    leak_shift,
    tr_num,
    tr_shift,
    max_potential,
    forb,
    in0_idx,
    in1_idx,
    out0_idx,
    out1_idx,
    ei_recip,
    lat_shift,
    post_fresh,
    hpc_enabled,
    hpc_ttl_init,
    hpc_ops,
    hpc_max_shift,
    quiet_ticks,
    mech_mode,
    k_shift,
    afford_mode,
):
    n = potential.shape[0]
    noff = order_dst.shape[1]
    nwords = exc_bits.shape[1]
    n_ax = axial_dst.shape[1]
    zero_u64 = np.uint64(0)
    mask_ff = np.uint64(0xFF)
    use_lat = lat_shift >= 0

    nactive = 0
    for cell in range(n):
        pi = np.int32(potential[cell])
        snapshot[cell] = pi
        spiked_flag[cell] = np.uint8(0)
        h_snap[cell] = np.int32(hpc_pot[cell])
        h_spiked_flag[cell] = np.uint8(0)
        if pi > 0:
            active_buf[nactive] = cell
            nactive += 1

    # Фаза 1: решение о спайке в коре + опциональная латеральная модуляция
    p0_eff = 0
    p1_eff = 0
    if out0_idx >= 0:
        p0_raw = snapshot[out0_idx]
        lat0 = (np.int64(lat_now[out0_idx]) >> lat_shift) if use_lat else np.int64(0)
        if np.int64(p0_raw) > np.int64(inh_now[out0_idx]) + lat0 and p0_raw > np.int32(spike_trace[out0_idx]):
            p0_eff = p0_raw
    if out1_idx >= 0:
        p1_raw = snapshot[out1_idx]
        lat1 = (np.int64(lat_now[out1_idx]) >> lat_shift) if use_lat else np.int64(0)
        if np.int64(p1_raw) > np.int64(inh_now[out1_idx]) + lat1 and p1_raw > np.int32(spike_trace[out1_idx]):
            p1_eff = p1_raw

    nsp = 0
    nblk = 0
    for k in range(nactive):
        cell = active_buf[k]
        pi = snapshot[cell]
        pi_64 = np.int64(pi)
        st_c = np.int32(spike_trace[cell])
        inh_c = np.int64(inh_now[cell])
        lat_c = (np.int64(lat_now[cell]) >> lat_shift) if use_lat else np.int64(0)

        if cell == out0_idx:
            spiking = (p0_eff > 0) and (p1_eff <= p0_eff)
        elif cell == out1_idx:
            spiking = (p1_eff > 0) and (p0_eff <= p1_eff)
        elif cell == in0_idx or cell == in1_idx:
            spiking = True
        else:
            spiking = (pi_64 > inh_c + lat_c) and (pi > st_c)

        if spiking:
            spiking_buf[nsp] = cell
            spiked_flag[cell] = np.uint8(1)
            nsp += 1
        elif ei_recip == 1 and cell != in0_idx and cell != in1_idx:
            if pi > st_c and inh_c >= pi_64 and inh_c > 0:
                inh_blk_buf[nblk] = cell
                nblk += 1

    # Фаза 2а: прорастание коры в пустую клетку
    for k in range(nsp):
        src = spiking_buf[k]
        if src == out0_idx or src == out1_idx:
            continue
        pi = snapshot[src]
        cnt_exc, s_exc, cong_snap = links_info(
            exc_bits[src], snapshot, spike_trace, order_dst, src,
            byte_shifts, byte_set_cnt, byte_set_offs,
        )
        if not ((cnt_exc == 0) or (cong_snap and np.int64(pi) > s_exc)):
            continue
        for _ in range(growth_ops):
            address = np.int32(next_addr[src])
            nxt = address + 1
            next_addr[src] = np.uint16(0 if nxt >= noff else nxt)
            dst = np.int32(order_dst[src, address])
            if dst == src or is_forbidden(dst, forb):
                continue
            if busy_val(dst, snapshot, spike_trace) != 0:
                continue
            can_addr = np.int32(adj_addr[src, dst])
            if can_addr < 0:
                continue
            wi = can_addr >> 6
            mask = bit_mask[can_addr & 63]
            if (exc_bits[src, wi] & mask) != zero_u64 or (inh_bits[src, wi] & mask) != zero_u64:
                continue
            exc_bits[src, wi] |= mask
            break

    # Фаза 2б.1: вперёд (exc)
    if prev_nsp > 0 and nsp > 0:
        for kp in range(prev_nsp):
            pre = prev_spiking_buf[kp]
            if pre == out0_idx or pre == out1_idx:
                continue
            p_pre = np.int32(prev_spike_p[pre])
            if p_pre <= 0:
                continue
            p_pre_64 = np.int64(p_pre)
            _, s_exc, _ = links_info(
                exc_bits[pre], snapshot, spike_trace, order_dst, pre,
                byte_shifts, byte_set_cnt, byte_set_offs,
            )
            if s_exc >= p_pre_64:
                continue
            added = 0
            start = (pre + tick) % nsp
            for off in range(nsp):
                post = spiking_buf[(start + off) % nsp]
                if post == pre or is_forbidden(post, forb):
                    continue
                if post_fresh == 1 and spike_trace[post] != 0:
                    continue
                if use_lat and np.int64(lat_now[post]) > np.int64(snapshot[post]):
                    continue
                cost = np.int64(busy_val(post, snapshot, spike_trace))
                if afford_mode > 0 and s_exc + cost > p_pre_64:
                    continue
                addr = np.int32(adj_addr[pre, post])
                if addr < 0:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[pre, wi] & mask) != zero_u64 or (inh_bits[pre, wi] & mask) != zero_u64:
                    continue
                exc_bits[pre, wi] |= mask
                s_exc += cost
                added += 1
                if added >= growth_ops or s_exc >= p_pre_64:
                    break

    # Фаза 2б.1р: взаимный E<->I
    if ei_recip == 1 and prev_nsp > 0 and nblk > 0:
        for kp in range(prev_nsp):
            pre = prev_spiking_buf[kp]
            if pre == out0_idx or pre == out1_idx:
                continue
            p_pre = np.int32(prev_spike_p[pre])
            if p_pre <= 0:
                continue
            p_pre_64 = np.int64(p_pre)
            _, s_exc, _ = links_info(
                exc_bits[pre], snapshot, spike_trace, order_dst, pre,
                byte_shifts, byte_set_cnt, byte_set_offs,
            )
            if s_exc >= p_pre_64:
                continue
            added = 0
            start = (pre + tick) % nblk
            for off in range(nblk):
                post = inh_blk_buf[(start + off) % nblk]
                if post == pre or is_forbidden(post, forb):
                    continue
                if use_lat and np.int64(lat_now[post]) > np.int64(snapshot[post]):
                    continue
                cost = np.int64(busy_val(post, snapshot, spike_trace))
                if afford_mode > 0 and s_exc + cost > p_pre_64:
                    continue
                addr = np.int32(adj_addr[pre, post])
                if addr < 0:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[pre, wi] & mask) != zero_u64 or (inh_bits[pre, wi] & mask) != zero_u64:
                    continue
                exc_bits[pre, wi] |= mask
                s_exc += cost
                added += 1
                if added >= growth_ops or s_exc >= p_pre_64:
                    break

    # Фаза 2б.2: назад (inh), ge > emx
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
            _, s_inh, _ = links_info(
                inh_bits[post], snapshot, spike_trace, order_dst, post,
                byte_shifts, byte_set_cnt, byte_set_offs,
            )
            if s_inh >= inh_lim:
                continue
            p_post = snapshot[post]
            added = 0
            start = (post + tick) % prev_nsp
            for off in range(prev_nsp):
                pre = prev_spiking_buf[(start + off) % prev_nsp]
                if pre == post or is_forbidden(pre, forb):
                    continue
                addr = np.int32(adj_addr[post, pre])
                if addr < 0:
                    continue
                if np.int32(prev_spike_p[pre]) <= p_post:
                    continue
                cost = np.int64(busy_val(pre, snapshot, spike_trace))
                if afford_mode == 2 and s_inh + cost > inh_lim:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[post, wi] & mask) != zero_u64 or (inh_bits[post, wi] & mask) != zero_u64:
                    continue
                inh_bits[post, wi] |= mask
                s_inh += cost
                added += 1
                if added >= growth_ops or s_inh >= inh_lim:
                    break

    # Фаза 2б.3: вбок (inh, co-spike), ge > emx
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
            _, s_inh, _ = links_info(
                inh_bits[a], snapshot, spike_trace, order_dst, a,
                byte_shifts, byte_set_cnt, byte_set_offs,
            )
            if s_inh >= inh_lim:
                continue
            p_a = snapshot[a]
            added = 0
            start = (a + tick) % nsp
            for off in range(nsp):
                b = spiking_buf[(start + off) % nsp]
                if b == a or is_forbidden(b, forb):
                    continue
                addr = np.int32(adj_addr[a, b])
                if addr < 0:
                    continue
                if p_a < snapshot[b]:
                    continue
                cost = np.int64(busy_val(b, snapshot, spike_trace))
                if afford_mode == 2 and s_inh + cost > inh_lim:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (exc_bits[a, wi] & mask) != zero_u64 or (inh_bits[a, wi] & mask) != zero_u64:
                    continue
                inh_bits[a, wi] |= mask
                s_inh += cost
                added += 1
                if added >= growth_ops or s_inh >= inh_lim:
                    break

    # Фаза 2г: опциональный разреженный гиппокамп (по ум. выкл.)
    if hpc_enabled == 1 and quiet_ticks <= HPC_REC_QUIET and prev_nsp > 0 and nsp > 0:
        ttl_val = np.uint16(hpc_ttl_init)
        for kp in range(prev_nsp):
            pre = prev_spiking_buf[kp]
            if pre == out0_idx or pre == out1_idx:
                continue
            h_pre = np.int64(prev_spike_p[pre]) >> 4
            if h_pre <= 0:
                continue
            _, s_hpc, _ = links_info(
                hpc_bits[pre], h_snap, hpc_trace, order_dst, pre,
                byte_shifts, byte_set_cnt, byte_set_offs,
            )
            if s_hpc >= h_pre:
                continue
            added_h = 0
            start = (pre + tick) % nsp
            for off in range(nsp):
                post = spiking_buf[(start + off) % nsp]
                if post == pre or is_forbidden(post, forb):
                    continue
                if hpc_trace[post] != 0:
                    continue
                addr = np.int32(adj_addr[pre, post])
                if addr < 0:
                    continue
                wi = addr >> 6
                mask = bit_mask[addr & 63]
                if (hpc_bits[pre, wi] & mask) == zero_u64:
                    hpc_bits[pre, wi] |= mask
                    hpc_ttl[pre] = ttl_val
                    s_hpc += np.int64(busy_val(post, h_snap, hpc_trace))
                    added_h += 1
                    if added_h >= hpc_ops or s_hpc >= h_pre:
                        break
                else:
                    hpc_ttl[pre] = ttl_val

    # Фаза 3: проводимость коры + латеральное поле
    for cell in range(n):
        max_in_buf[cell] = 0
        exc_sum_buf[cell] = np.int64(0)
        inh_next[cell] = np.int64(0)
        lat_next[cell] = np.int64(0)
        h_sum_buf[cell] = np.int64(0)
        h_max_buf[cell] = 0

    out0_spiked = (out0_idx >= 0) and (spiked_flag[out0_idx] != 0)
    out1_spiked = (out1_idx >= 0) and (spiked_flag[out1_idx] != 0)
    wta_reset0 = out1_spiked and (not out0_spiked)
    wta_reset1 = out0_spiked and (not out1_spiked)
    out0_emit = snapshot[out0_idx] if wta_reset1 else 0
    out1_emit = snapshot[out1_idx] if wta_reset0 else 0

    for k in range(nsp):
        src = spiking_buf[k]
        pulse = np.int64(snapshot[src])
        if use_lat:
            for j in range(n_ax):
                lat_next[np.int32(axial_dst[src, j])] += pulse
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
                        inh_next[np.int32(order_dst[src, b_base + byte_set_offs[byte, m]])] += pulse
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
                    dst = np.int32(order_dst[src, b_base + byte_set_offs[byte, m]])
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
                    inh_next[np.int32(order_dst[src, b_base + byte_set_offs[byte, m]])] += pulse

    # Фаза 3г: опциональный гиппокамп
    hnsp = 0
    if hpc_enabled == 1:
        for cell in range(n):
            hp = h_snap[cell]
            if hp <= 0 or hp <= np.int32(hpc_trace[cell]):
                continue
            inh_h = np.int64(inh_now[cell]) >> 4
            lat_h = (np.int64(lat_now[cell]) >> (lat_shift + 4)) if use_lat else np.int64(0)
            if np.int64(hp) > inh_h + lat_h:
                h_spiking_buf[hnsp] = cell
                h_spiked_flag[cell] = np.uint8(1)
                hnsp += 1

    do_push = (hpc_enabled == 1) and (quiet_ticks >= HPC_PUSH_QUIET)
    net_shift = (quiet_ticks >> 2) - 4
    if net_shift > hpc_max_shift:
        net_shift = hpc_max_shift
    if net_shift < -4:
        net_shift = -4

    max_p_64 = np.int64(max_potential)
    if hnsp > 0:
        for k in range(hnsp):
            hs = h_spiking_buf[k]
            hp = np.int64(h_snap[hs])
            if do_push and hs != in0_idx and hs != in1_idx:
                push = (hp >> (-net_shift)) if net_shift < 0 else (hp << net_shift)
                if push > max_p_64:
                    push = max_p_64
                if push > 0:
                    exc_sum_buf[hs] += push
                    push_i32 = np.int32(push)
                    if push_i32 > max_in_buf[hs]:
                        max_in_buf[hs] = push_i32
            if hs == out0_idx or hs == out1_idx:
                continue
            hp_i32 = np.int32(hp)
            for wi in range(nwords):
                w = hpc_bits[hs, wi]
                if w == zero_u64:
                    continue
                base_addr = wi << 6
                for b in range(8):
                    byte = np.int32((w >> byte_shifts[b]) & mask_ff)
                    if byte == 0:
                        continue
                    b_base = base_addr + (b << 3)
                    for m in range(byte_set_cnt[byte]):
                        dst = np.int32(order_dst[hs, b_base + byte_set_offs[byte, m]])
                        h_sum_buf[dst] += hp
                        if hp_i32 > h_max_buf[dst]:
                            h_max_buf[dst] = hp_i32

    l_num_64 = np.int64(leak_num)
    l_shift_64 = np.int64(leak_shift)
    tr_num_64 = np.int64(tr_num)
    tr_shift_64 = np.int64(tr_shift)
    htr_num_64 = np.int64(HPC_TR_NUM)
    htr_shift_64 = np.int64(HPC_TR_SHIFT)
    max_in_64 = np.int64(MAX_INH_NOW)
    k_sh_64 = np.int64(k_shift)
    can_seed_hpc = (hpc_enabled == 1) and (quiet_ticks <= HPC_REC_QUIET)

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
                em = np.int64(e_max)
                pd_64 = np.int64(pd)
                if not was_reset and pd_64 > em:
                    em = pd_64
                s_tot = g_exc if was_reset else (pd_64 + g_exc)

                if mech_mode == 0:
                    # v_cond (при ksh=0 бит-точен wah_v63)
                    k_val = em << k_sh_64
                    v_cond = (em * s_tot) // (s_tot + k_val + inh_cur)
                elif mech_mode == 1:
                    # Масштабно-инвариантный NMDA Hill-2 (без overflow int64)
                    k_val = em << k_sh_64
                    if k_val <= 0:
                        k_val = np.int64(1)
                    r = (s_tot << 8) // k_val
                    if r > np.int64(1024):
                        r = np.int64(1024)
                    r2 = r * r
                    inh_r = (inh_cur << 8) // k_val
                    if inh_r > np.int64(1048576):
                        inh_r = np.int64(1048576)
                    v_cond = (em * r2) // (r2 + np.int64(65536) + np.int64(256) * inh_r)
                else:
                    # Масштабно-инвариантный NMDA Hill-3 (по ум., без overflow int64)
                    k_val = em << k_sh_64
                    if k_val <= 0:
                        k_val = np.int64(1)
                    r = (s_tot << 8) // k_val
                    if r > np.int64(512):
                        r = np.int64(512)
                    r3 = r * r * r
                    inh_r = (inh_cur << 8) // k_val
                    if inh_r > np.int64(1048576):
                        inh_r = np.int64(1048576)
                    v_cond = (em * r3) // (r3 + np.int64(16777216) + np.int64(65536) * inh_r)

                if was_reset:
                    val_v = v_cond
                elif inh_cur > 0:
                    v_sh = (pd_64 * pd_64) // (pd_64 + inh_cur)
                    val_v = v_cond if v_cond > v_sh else v_sh
                else:
                    val_v = v_cond if v_cond > pd_64 else pd_64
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

        dec_st = (np.int64(spike_trace[cell]) * tr_num_64) >> tr_shift_64
        if spiked_flag[cell] != 0 and cell != in0_idx and cell != in1_idx:
            sv = np.int64(snapshot[cell])
            st = sv if sv > dec_st else dec_st
            spike_trace[cell] = np.uint16(max_potential if st > max_p_64 else st)
        else:
            spike_trace[cell] = np.uint16(0 if dec_st <= 0 else dec_st)

        in_val = inh_next[cell]
        inh_now[cell] = np.int32(max_in_64 if in_val > max_in_64 else in_val)
        ln_val = lat_next[cell]
        lat_now[cell] = np.int32(max_in_64 if ln_val > max_in_64 else ln_val)

        # Обновление опционального пространства гиппокампа
        hd = np.int64(h_snap[cell])
        h_g = h_sum_buf[cell]
        h_em = np.int64(h_max_buf[cell])
        hw_reset = h_spiked_flag[cell] != 0
        if h_g > 0 and h_em > 0:
            if hw_reset:
                hv = (h_em * h_g) // (h_g + h_em)
            else:
                em2 = hd if hd > h_em else h_em
                st2 = hd + h_g
                hc = (em2 * st2) // (st2 + em2)
                hv = hc if hc > hd else hd
        else:
            hv = np.int64(0) if hw_reset else hd

        if hv <= 0:
            hp_out = np.int64(0)
        else:
            if hv > max_p_64:
                hv = max_p_64
            hlv = (hv * l_num_64) >> l_shift_64
            hp_out = np.int64(0) if hlv <= 0 else (max_p_64 if hlv > max_p_64 else hlv)

        if can_seed_hpc and spiked_flag[cell] != 0:
            sd_v = np.int64(snapshot[cell]) >> 4
            if sd_v == 0 and snapshot[cell] > 0:
                sd_v = np.int64(1)
            if sd_v > hp_out:
                hp_out = sd_v
        hpc_pot[cell] = np.uint16(max_p_64 if hp_out > max_p_64 else hp_out)

        dec_ht = (np.int64(hpc_trace[cell]) * htr_num_64) >> htr_shift_64
        if hw_reset:
            hst = hd if hd > dec_ht else dec_ht
            hpc_trace[cell] = np.uint16(max_p_64 if hst > max_p_64 else hst)
        else:
            hpc_trace[cell] = np.uint16(0 if dec_ht <= 0 else dec_ht)

        ttl = np.int32(hpc_ttl[cell])
        if ttl > 0:
            ttl -= 1
            hpc_ttl[cell] = np.uint16(ttl)
            if ttl == 0:
                for wi in range(nwords):
                    hpc_bits[cell, wi] = zero_u64

    for k in range(nsp):
        c = spiking_buf[k]
        prev_spiking_buf[k] = c
        val = snapshot[c]
        prev_spike_p[c] = np.uint16(max_potential if val > max_potential else (0 if val < 0 else val))

    n_sub = nactive - nsp
    if n_sub < 0:
        n_sub = 0
    return nsp, n_sub, hnsp, out0_emit, out1_emit


class World:
    def __init__(
        self,
        growth_ops=DEFAULT_GROWTH_OPS,
        dims=DIMS,
        delay=DEFAULT_DELAY,
        seed=0,
        ei_recip=DEFAULT_EI_RECIP,
        lat_shift=DEFAULT_LAT_SHIFT,
        tr_shift=DEFAULT_TR_SHIFT,
        voice_shift=DEFAULT_VOICE_SHIFT,
        post_fresh=1,
        hpc_enabled=DEFAULT_HPC_ENABLED,
        hpc_ttl_init=DEFAULT_HPC_TTL,
        hpc_ops=DEFAULT_HPC_OPS,
        hpc_max_shift=DEFAULT_HPC_MAX_SHIFT,
        mech_mode=DEFAULT_MECH_MODE,
        k_shift=DEFAULT_K_SHIFT,
        afford_mode=DEFAULT_AFFORD_MODE,
    ):
        dims = tuple(int(d) for d in dims)
        if len(dims) != DIM or any(d < 2 for d in dims):
            raise ValueError(f"dims must be {DIM} integers >= 2, got {dims}")

        self.dims = dims
        self.n_cells = math.prod(dims)
        self.strides = make_strides(dims)
        self.terminals = make_terminals(dims)
        if len(set(self.terminals.values())) != 4:
            raise ValueError(f"dims {dims} collapse terminals")

        self.seed = int(seed)
        if dims == DIMS and self.seed == 0:
            self.order_dst = ORDER_DST_0
            self.axial_dst = AXIAL_DST_0
            self.adj_addr = ADJ_ADDR_0
        else:
            if self.n_cells > 65535:
                raise ValueError(f"uint16 cell index limit exceeded: {self.n_cells}")
            self.order_dst = build_order_dst_for(dims, self.strides, seed=self.seed)
            self.axial_dst = build_axial_dst_for(dims, self.strides)
            self.adj_addr = build_adj_addr(self.order_dst, self.n_cells)

        n = self.n_cells
        self.potential = np.zeros(n, dtype=np.uint16)
        self.exc_bits = np.zeros((n, NWORDS), dtype=np.uint64)
        self.inh_bits = np.zeros((n, NWORDS), dtype=np.uint64)
        self.next_addr = np.zeros(n, dtype=np.uint16)
        self.spike_trace = np.zeros(n, dtype=np.uint16)
        self.prev_spike_p = np.zeros(n, dtype=np.uint16)
        self.inh_now = np.zeros(n, dtype=np.int32)
        self.lat_now = np.zeros(n, dtype=np.int32)
        self.prev_g_exc = np.zeros(n, dtype=np.int32)
        self.prev_e_max = np.zeros(n, dtype=np.uint16)
        self.prev_nsp = 0

        self.hpc_bits = np.zeros((n, NWORDS), dtype=np.uint64)
        self.hpc_pot = np.zeros(n, dtype=np.uint16)
        self.hpc_trace = np.zeros(n, dtype=np.uint16)
        self.hpc_ttl = np.zeros(n, dtype=np.uint16)

        self._prev_spiking_buf = np.empty(n, dtype=np.int32)
        self._inh_next = np.empty(n, dtype=np.int64)
        self._lat_next = np.empty(n, dtype=np.int64)
        self._snapshot = np.empty(n, dtype=np.int32)
        self._max_in = np.empty(n, dtype=np.int32)
        self._exc_sum = np.empty(n, dtype=np.int64)
        self._spiking = np.empty(n, dtype=np.int32)
        self._spiked_flag = np.empty(n, dtype=np.uint8)
        self._inh_blk_buf = np.empty(n, dtype=np.int32)
        self._active = np.empty(n, dtype=np.int32)

        self._h_snap = np.empty(n, dtype=np.int32)
        self._h_spiking = np.empty(n, dtype=np.int32)
        self._h_spiked_flag = np.empty(n, dtype=np.uint8)
        self._h_max = np.empty(n, dtype=np.int32)
        self._h_sum = np.empty(n, dtype=np.int64)

        self.term_idx = {k: coords_to_index_for(v, self.strides) for k, v in self.terminals.items()}
        self.forb = np.asarray([self.term_idx["in0"], self.term_idx["in1"]], dtype=np.int32)

        self.leak_shift = LEAK_SHIFT
        self.leak_num = LEAK_NUM
        self.tr_shift = DEFAULT_TR_SHIFT
        self.tr_num = (1 << DEFAULT_TR_SHIFT) - 1
        self.set_tr_shift(tr_shift)
        self.growth_ops = DEFAULT_GROWTH_OPS
        self.set_growth_ops(growth_ops)
        self.delay = DEFAULT_DELAY
        self.q0 = [0] * self.delay
        self.q1 = [0] * self.delay
        self.set_delay(delay)
        self.ei_recip = int(ei_recip)
        self.lat_shift = int(lat_shift)
        self.voice_shift = int(voice_shift)
        self.post_fresh = int(post_fresh)
        self.hpc_enabled = int(hpc_enabled)
        self.hpc_ttl_init = int(hpc_ttl_init)
        self.hpc_ops = int(hpc_ops)
        self.hpc_max_shift = int(hpc_max_shift)
        self.mech_mode = DEFAULT_MECH_MODE
        self.set_mech_mode(mech_mode)
        self.k_shift = DEFAULT_K_SHIFT
        self.set_k_shift(k_shift)
        self.afford_mode = DEFAULT_AFFORD_MODE
        self.set_afford_mode(afford_mode)
        self.in_env = 0
        self.quiet_ticks = 0

        self.tick = 0
        self.last_nsp = 0
        self.last_sub = 0
        self.last_hnsp = 0
        self.last_hear = "."

    def clone(self):
        c = World(
            growth_ops=self.growth_ops,
            dims=self.dims,
            delay=self.delay,
            seed=self.seed,
            ei_recip=self.ei_recip,
            lat_shift=self.lat_shift,
            tr_shift=self.tr_shift,
            voice_shift=self.voice_shift,
            post_fresh=self.post_fresh,
            hpc_enabled=self.hpc_enabled,
            hpc_ttl_init=self.hpc_ttl_init,
            hpc_ops=self.hpc_ops,
            hpc_max_shift=self.hpc_max_shift,
            mech_mode=self.mech_mode,
            k_shift=self.k_shift,
            afford_mode=self.afford_mode,
        )
        c.order_dst = self.order_dst
        c.axial_dst = self.axial_dst
        c.adj_addr = self.adj_addr
        c.leak_shift = self.leak_shift
        c.leak_num = self.leak_num
        c.q0 = list(self.q0)
        c.q1 = list(self.q1)
        c.in_env = self.in_env
        c.quiet_ticks = self.quiet_ticks
        c.potential[:] = self.potential
        c.exc_bits[:] = self.exc_bits
        c.inh_bits[:] = self.inh_bits
        c.next_addr[:] = self.next_addr
        c.spike_trace[:] = self.spike_trace
        c.prev_spike_p[:] = self.prev_spike_p
        c.inh_now[:] = self.inh_now
        c.lat_now[:] = self.lat_now
        c.prev_g_exc[:] = self.prev_g_exc
        c.prev_e_max[:] = self.prev_e_max
        c.hpc_bits[:] = self.hpc_bits
        c.hpc_pot[:] = self.hpc_pot
        c.hpc_trace[:] = self.hpc_trace
        c.hpc_ttl[:] = self.hpc_ttl
        c.prev_nsp = self.prev_nsp
        if self.prev_nsp > 0:
            c._prev_spiking_buf[:self.prev_nsp] = self._prev_spiking_buf[:self.prev_nsp]
        c.tick = self.tick
        c.last_nsp = self.last_nsp
        c.last_sub = self.last_sub
        c.last_hnsp = self.last_hnsp
        c.last_hear = self.last_hear
        return c

    def set_delay(self, value):
        value = int(value)
        if value < 1 or value > 256:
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

    def set_tr_shift(self, value):
        value = int(value)
        if not 2 <= value <= 8:
            raise ValueError("tr shift must be in 2..8")
        self.tr_shift = value
        self.tr_num = (1 << value) - 1

    def set_growth_ops(self, value):
        value = int(value)
        if not 1 <= value <= MAX_GROWTH_OPS:
            raise ValueError(f"growth_ops must be in 1..{MAX_GROWTH_OPS}")
        self.growth_ops = value

    def set_mech_mode(self, value):
        value = int(value)
        if value not in (0, 1, 3):
            raise ValueError("mech must be 0 (v_cond), 1 (Hill-2) or 3 (Hill-3)")
        self.mech_mode = value

    def set_k_shift(self, value):
        value = int(value)
        if not 0 <= value <= 4:
            raise ValueError("ksh must be in 0..4")
        self.k_shift = value

    def set_afford_mode(self, value):
        value = int(value)
        if value not in (0, 1, 2):
            raise ValueError("aff must be 0, 1 or 2")
        self.afford_mode = value

    def input_bit(self, bit, amount=DEFAULT_AMOUNT):
        if bit == 0:
            rail = self.term_idx["in0"]
        elif bit == 1:
            rail = self.term_idx["in1"]
        else:
            raise ValueError(f"bit must be 0 or 1, got {bit!r}")
        amount = int(amount)
        if amount < 0:
            raise ValueError("amount must be non-negative")
        clamped = MAX_POTENTIAL if amount > MAX_POTENTIAL else amount
        if clamped > self.in_env:
            self.in_env = clamped
        self.quiet_ticks = 0
        nv = int(self.potential[rail]) + amount
        self.potential[rail] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv

    def step(self):
        arr0, arr1 = self.q0[0], self.q1[0]
        in0, in1 = self.term_idx["in0"], self.term_idx["in1"]
        if arr0 > 0:
            nv = int(self.potential[in0]) + arr0
            self.potential[in0] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv
        if arr1 > 0:
            nv = int(self.potential[in1]) + arr1
            self.potential[in1] = MAX_POTENTIAL if nv > MAX_POTENTIAL else nv
        if arr0 > 0 and arr1 == 0:
            self.last_hear = "0"
        elif arr1 > 0 and arr0 == 0:
            self.last_hear = "1"
        elif arr0 > 0 and arr1 > 0:
            self.last_hear = "?"
        else:
            self.last_hear = "."

        nsp, nsub, hnsp, emit0, emit1 = step_kernel(
            self.potential, self._snapshot, self.exc_bits, self.inh_bits,
            self.next_addr, self.spike_trace, self._prev_spiking_buf,
            self.prev_spike_p, self.prev_nsp, self.inh_now, self._inh_next,
            self.lat_now, self._lat_next, self.prev_g_exc, self.prev_e_max,
            self._spiking, self._spiked_flag, self._inh_blk_buf,
            self._max_in, self._exc_sum, self._active,
            self.hpc_bits, self.hpc_pot, self.hpc_trace, self.hpc_ttl,
            self._h_snap, self._h_spiking, self._h_spiked_flag,
            self._h_max, self._h_sum,
            self.order_dst, self.adj_addr, self.axial_dst,
            BIT_MASK, BYTE_SHIFTS, BYTE_SET_CNT, BYTE_SET_OFFS, self.tick,
            self.growth_ops, self.leak_num, self.leak_shift,
            self.tr_num, self.tr_shift, MAX_POTENTIAL,
            self.forb, in0, in1, self.term_idx["out0"], self.term_idx["out1"],
            self.ei_recip, self.lat_shift, self.post_fresh,
            self.hpc_enabled, self.hpc_ttl_init, self.hpc_ops,
            self.hpc_max_shift, self.quiet_ticks,
            self.mech_mode, self.k_shift, self.afford_mode,
        )
        self.prev_nsp = nsp
        self.last_nsp = nsp
        self.last_sub = nsub
        self.last_hnsp = hnsp
        self.tick += 1
        if self.quiet_ticks < 100000:
            self.quiet_ticks += 1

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

    def spiked_cells(self):
        return set(self._spiking[:self.last_nsp].tolist())

    def output_bit(self):
        sp = self._spiking[:self.last_nsp]
        o0 = np.any(sp == self.term_idx["out0"])
        o1 = np.any(sp == self.term_idx["out1"])
        if o0 and not o1:
            return 0
        if o1 and not o0:
            return 1
        if o0 and o1:
            return "?"
        return None

    def state_bytes(self):
        return (
            self.potential.nbytes
            + self.exc_bits.nbytes
            + self.inh_bits.nbytes
            + self.next_addr.nbytes
            + self.spike_trace.nbytes
            + self.prev_spike_p.nbytes
            + self.inh_now.nbytes
            + self.lat_now.nbytes
            + self.prev_g_exc.nbytes
            + self.prev_e_max.nbytes
            + self.hpc_bits.nbytes
            + self.hpc_pot.nbytes
            + self.hpc_trace.nbytes
            + self.hpc_ttl.nbytes
            + 2 * self.delay * 2
            + 9
        )


def _jaccard(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _in_degree(bits, adj_addr, dst):
    cnt = 0
    for src in range(bits.shape[0]):
        a = int(adj_addr[src, dst])
        if a >= 0 and (int(bits[src, a >> 6]) & (1 << (a & 63))):
            cnt += 1
    return cnt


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
    in_r, hr_r, out_r, hp_v, spk_v, sub_v, raw_o = [], [], [], [], [], [], []
    for ch in bits:
        o = w.run_bit(int(ch), amount=amount)
        in_r.append(ch)
        hr_r.append(w.last_hear)
        out_r.append("." if o is None else str(o))
        hp_v.append(w.last_hnsp)
        spk_v.append(w.last_nsp)
        sub_v.append(w.last_sub)
        raw_o.append(o)
    for _ in range(sil_ticks):
        w.step()
        o = w.output_bit()
        in_r.append(".")
        hr_r.append(w.last_hear)
        out_r.append("." if o is None else str(o))
        hp_v.append(w.last_hnsp)
        spk_v.append(w.last_nsp)
        sub_v.append(w.last_sub)
        raw_o.append(o)
    hs, hmx = sparkline(hp_v)
    ss, smx = sparkline(spk_v)
    bs, bmx = sparkline(sub_v)
    print(
        f"  [{label}]\n"
        f"    in  : {''.join(in_r)}\n"
        f"    hear: {''.join(hr_r)}\n"
        f"    hpc : {hs}  (max={hmx})\n"
        f"    spk : {ss}  (max={smx})\n"
        f"    sub : {bs}  (max={bmx})\n"
        f"    out : {''.join(out_r)}",
        flush=True,
    )
    st = safe_text(raw_o[:len(bits)])
    if st is not None:
        print(f"    rx_text={st!r}")


def print_diag(w):
    names = {v: k for k, v in w.term_idx.items()}
    inh_fo = np.zeros(w.n_cells, dtype=np.int32)
    exc_fo = np.zeros(w.n_cells, dtype=np.int32)
    for c in range(w.n_cells):
        se = si = 0
        for wi in range(NWORDS):
            we = int(w.exc_bits[c, wi])
            wib = int(w.inh_bits[c, wi])
            if we:
                se += we.bit_count()
            if wib:
                si += wib.bit_count()
        exc_fo[c] = se
        inh_fo[c] = si
    hc, hm, htch = connection_stats(w.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
    top_i = [(names.get(int(c), int(c)), int(inh_fo[c])) for c in np.argsort(inh_fo)[-5:][::-1]]
    top_e = [(names.get(int(c), int(c)), int(exc_fo[c])) for c in np.argsort(exc_fo)[-5:][::-1]]
    in_e0 = _in_degree(w.exc_bits, w.adj_addr, w.term_idx["out0"])
    in_e1 = _in_degree(w.exc_bits, w.adj_addr, w.term_idx["out1"])
    print(
        f"  touched_exc={int((exc_fo > 0).sum())}/{w.n_cells} | "
        f"mech={w.mech_mode} ksh={w.k_shift} aff={w.afford_mode} pf={w.post_fresh} tr={w.tr_shift} "
        f"leak={w.leak_shift} lat={'off' if w.lat_shift < 0 else w.lat_shift} eir={w.ei_recip}\n"
        f"  hpc={w.hpc_enabled} links={hc}(m{hm},tch={htch}) out_in_exc=({in_e0},{in_e1}) "
        f"quiet={w.quiet_ticks} in_env={w.in_env}\n"
        f"  top_exc={top_e} | top_inh={top_i}"
    )
    for nm in ("in0", "out0", "in1", "out1"):
        idx = w.term_idx[nm]
        print(
            f"  {nm:4s}({idx:4d}): pot={int(w.potential[idx]):5d} tr={int(w.spike_trace[idx]):5d} "
            f"inh={int(w.inh_now[idx]):5d} lat={int(w.lat_now[idx]):5d} "
            f"out_exc={int(exc_fo[idx]):3d} out_inh={int(inh_fo[idx]):3d}"
        )


def demo_movie(world_cfg, seed=0):
    pat = "0010110100"
    cfg = dict(world_cfg)
    ls = cfg.pop("leak_shift", LEAK_SHIFT)
    w = World(seed=seed, **cfg)
    w.set_leak_shift(ls)
    for _ in range(10):
        for ch in pat:
            w.run_bit(int(ch))
    print(
        f"\n=== Живое кино (wah_v65, seed={seed}, mech={w.mech_mode}, ksh={w.k_shift}, "
        f"aff={w.afford_mode}, lat={'off' if w.lat_shift < 0 else w.lat_shift}, "
        f"leak={w.leak_shift}, tr={w.tr_shift}, hpc={w.hpc_enabled}) ==="
    )
    record_movie(w, pat, 80, DEFAULT_AMOUNT, f"после 10x {pat} -> 80 тактов тишины")


def run_watch_trace(world_cfg, pairs, n_seeds=6, rounds=16, gap=16, cool=360, watch_ticks=8):
    def _empty():
        return {
            "js": [[] for _ in range(watch_ticks)],
            "jc": [[] for _ in range(watch_ticks)],
            "hs": [[] for _ in range(watch_ticks)],
            "hc": [[] for _ in range(watch_ticks)],
            "spk": [[] for _ in range(watch_ticks)],
            "oh": [0] * watch_ticks,
            "ot": [0] * watch_ticks,
            "bonly": [],
            "exc": [],
            "me": [],
            "inh": [],
            "mi": [],
            "inE": [],
        }

    res = {True: _empty(), False: _empty()}
    base_cfg = dict(world_cfg)
    ls = base_cfg.pop("leak_shift", LEAK_SHIFT)

    for s in range(n_seeds):
        seed = 900 + s
        for paired in (True, False):
            rng = np.random.default_rng(seed)
            w = World(seed=seed, **base_cfg)
            w.set_leak_shift(ls)
            terms = set(w.term_idx.values())
            for _ in range(rounds):
                if paired:
                    for idx in rng.permutation(len(pairs)):
                        cue, tgt = pairs[int(idx)]
                        for ch in cue + tgt:
                            w.run_bit(int(ch))
                        for _ in range(gap):
                            w.step()
                else:
                    items = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    for oi in rng.permutation(4):
                        pi, kind = items[int(oi)]
                        for ch in pairs[pi][kind]:
                            w.run_bit(int(ch))
                        for _ in range(gap):
                            w.step()
            for _ in range(cool):
                w.step()

            ec, me, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
            ic, mi, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
            ine = 0.5 * (
                _in_degree(w.exc_bits, w.adj_addr, w.term_idx["out0"])
                + _in_degree(w.exc_bits, w.adj_addr, w.term_idx["out1"])
            )
            res[paired]["exc"].append(ec)
            res[paired]["me"].append(me)
            res[paired]["inh"].append(ic)
            res[paired]["mi"].append(mi)
            res[paired]["inE"].append(ine)

            clusters = []
            for _, tgt in pairs:
                head = tgt[:4]
                wr = w.clone()
                cl = set()
                for t_r, ch in enumerate(head):
                    wr.run_bit(int(ch))
                    if t_r >= 1:
                        cl.update(wr.spiked_cells() - terms)
                wr.step()
                cl.update(wr.spiked_cells() - terms)
                clusters.append(cl)
            b_only = [clusters[0] - clusters[1], clusters[1] - clusters[0]]
            res[paired]["bonly"].append(0.5 * (len(b_only[0]) + len(b_only[1])))

            for i, (cue, tgt) in enumerate(pairs):
                wq = w.clone()
                for ch in cue:
                    wq.run_bit(int(ch))
                for t in range(watch_ticks):
                    wq.step()
                    sp = wq.spiked_cells() - terms
                    res[paired]["js"][t].append(_jaccard(sp, b_only[i]))
                    res[paired]["jc"][t].append(_jaccard(sp, b_only[1 - i]))
                    res[paired]["hs"][t].append(len(sp & b_only[i]))
                    res[paired]["hc"][t].append(len(sp & b_only[1 - i]))
                    res[paired]["spk"][t].append(len(sp))
                    o = wq.output_bit()
                    if o in (0, 1):
                        res[paired]["ot"][t] += 1
                        want = int(tgt[t]) if t < len(tgt) else int(tgt[-1])
                        if o == want:
                            res[paired]["oh"][t] += 1
    return res


def print_watch(title, res, watch_ticks=8, n_probes=12):
    p, u = res[True], res[False]
    bu = float(np.mean(p["bonly"]))
    ec = int(round(np.mean(p["exc"])))
    me = max(p["me"])
    ic = int(round(np.mean(p["inh"])))
    mi = max(p["mi"])
    ine = float(np.mean(p["inE"]))
    print(
        f"\n--- {title} (b_only={bu:.1f} кл., {n_probes} проб | exc={ec}(m{me}) inh={ic}(m{mi}) inE={ine:.1f}) ---",
        flush=True,
    )
    print(
        f"{'t':>2s} | {'p_js':>6s} {'p_jc':>6s} {'p-c':>7s} | {'u_js':>6s} {'u_jc':>6s} | {'d_js':>7s} "
        f"| {'hits(s/c)':>11s} | {'out(n)':>10s} | {'spk':>5s}",
        flush=True,
    )
    for t in range(watch_ticks):
        pjs = float(np.mean(p["js"][t]))
        pjc = float(np.mean(p["jc"][t]))
        ujs = float(np.mean(u["js"][t]))
        ujc = float(np.mean(u["jc"][t]))
        hs = float(np.mean(p["hs"][t]))
        hc = float(np.mean(p["hc"][t]))
        spk = float(np.mean(p["spk"][t]))
        ot = p["ot"][t]
        oh = p["oh"][t]
        out_s = f"{oh/ot:.2f}({ot:2d})" if ot > 0 else "  -.--( 0)"
        mark = " <--!" if (pjs - ujs >= 0.05 and pjs > pjc) else ("  *" if pjs - ujs >= 0.05 else "")
        print(
            f"{t:2d} | {pjs:6.3f} {pjc:6.3f} {pjs-pjc:+7.3f} | {ujs:6.3f} {ujc:6.3f} | {pjs-ujs:+7.3f} "
            f"| {hs:5.1f}/{hc:<5.1f} | {out_s:>10s} | {spk:5.1f}{mark}",
            flush=True,
        )


def run_watch(world_cfg, n_seeds=6, rounds=16):
    aa = [("0000", "1111"), ("1111", "0000")]
    block = [("00110011", "00001111"), ("11001100", "11110000")]
    t0 = time.perf_counter()
    print(
        f"\n=== watch (wah_v65, seeds={n_seeds}, rounds={rounds}, mech={world_cfg.get('mech_mode', DEFAULT_MECH_MODE)}, "
        f"ksh={world_cfg.get('k_shift', DEFAULT_K_SHIFT)}, aff={world_cfg.get('afford_mode', DEFAULT_AFFORD_MODE)}, "
        f"lat={'off' if world_cfg.get('lat_shift', DEFAULT_LAT_SHIFT) < 0 else world_cfg.get('lat_shift', DEFAULT_LAT_SHIFT)}, "
        f"leak={world_cfg.get('leak_shift', LEAK_SHIFT)}, tr={world_cfg.get('tr_shift', DEFAULT_TR_SHIFT)}, "
        f"hpc={world_cfg.get('hpc_enabled', DEFAULT_HPC_ENABLED)}) ===",
        flush=True,
    )
    r_aa = run_watch_trace(world_cfg, aa, n_seeds=n_seeds, rounds=rounds)
    print_watch("AA>>BB (0000->1111, 1111->0000)", r_aa, n_probes=2 * n_seeds)
    r_bl = run_watch_trace(world_cfg, block, n_seeds=n_seeds, rounds=rounds)
    print_watch("BLOCK (00110011->00001111 | t0..3)", r_bl, n_probes=2 * n_seeds)
    print(f"\nГотово за {time.perf_counter() - t0:.1f}s", flush=True)


# ======================================================================
# Тесты (28/28)
# ======================================================================

def micro_step(
    pots, order_dst, exc_conns, inh_conns,
    spike_trace=None, prev_sp=None, prev_spike_p=None, inh_now=None, lat_now=None,
    prev_g_exc=None, prev_e_max=None, axial_dst=None,
    growth_ops=DEFAULT_GROWTH_OPS, forb=(), in0=-1, in1=-1, out0=-1, out1=-1,
    ei_recip=DEFAULT_EI_RECIP, lat_shift=0,
    tr_shift=DEFAULT_TR_SHIFT, post_fresh=1,
    hpc_enabled=0, hpc_ttl_init=DEFAULT_HPC_TTL, hpc_ops=DEFAULT_HPC_OPS,
    hpc_max_shift=DEFAULT_HPC_MAX_SHIFT, quiet_ticks=0,
    mech_mode=0, k_shift=0, afford_mode=0,
):
    p = np.asarray(pots, dtype=np.uint16).copy()
    od = np.asarray(order_dst, dtype=np.uint16)
    n, noff = od.shape
    nw = (noff + 63) // 64
    eb = np.zeros((n, nw), dtype=np.uint64)
    ib = np.zeros((n, nw), dtype=np.uint64)
    for s, addrs in enumerate(exc_conns):
        for a in addrs:
            eb[s, a >> 6] |= BIT_MASK[a & 63]
    for s, addrs in enumerate(inh_conns):
        for a in addrs:
            ib[s, a >> 6] |= BIT_MASK[a & 63]
    st = np.zeros(n, dtype=np.uint16) if spike_trace is None else np.asarray(spike_trace, dtype=np.uint16).copy()
    psp = np.empty(0, dtype=np.int32) if prev_sp is None else np.asarray(prev_sp, dtype=np.int32).copy()
    psb = np.empty(n, dtype=np.int32)
    if len(psp) > 0:
        psb[:len(psp)] = psp
    pspp = np.zeros(n, dtype=np.uint16) if prev_spike_p is None else np.asarray(prev_spike_p, dtype=np.uint16).copy()
    inow = np.zeros(n, dtype=np.int32) if inh_now is None else np.asarray(inh_now, dtype=np.int32).copy()
    lnow = np.zeros(n, dtype=np.int32) if lat_now is None else np.asarray(lat_now, dtype=np.int32).copy()
    pge = np.zeros(n, dtype=np.int32) if prev_g_exc is None else np.asarray(prev_g_exc, dtype=np.int32).copy()
    pem = np.zeros(n, dtype=np.uint16) if prev_e_max is None else np.asarray(prev_e_max, dtype=np.uint16).copy()
    ax = np.zeros((n, 1), dtype=np.uint16) if axial_dst is None else np.asarray(axial_dst, dtype=np.uint16)
    hb = np.zeros((n, nw), dtype=np.uint64)
    hp = np.zeros(n, dtype=np.uint16)
    ht = np.zeros(n, dtype=np.uint16)
    httl = np.zeros(n, dtype=np.uint16)
    spb = np.empty(n, dtype=np.int32)
    adj = build_adj_addr(od, n)
    tr_num = (1 << tr_shift) - 1
    nsp, _, _, _, _ = step_kernel(
        p, np.empty(n, dtype=np.int32), eb, ib, np.zeros(n, dtype=np.uint16),
        st, psb, pspp, len(psp), inow, np.empty(n, dtype=np.int64),
        lnow, np.empty(n, dtype=np.int64), pge, pem,
        spb, np.empty(n, dtype=np.uint8), np.empty(n, dtype=np.int32),
        np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int32),
        hb, hp, ht, httl,
        np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32),
        np.empty(n, dtype=np.uint8), np.empty(n, dtype=np.int32),
        np.empty(n, dtype=np.int64),
        od, adj, ax, BIT_MASK[:nw * 64], BYTE_SHIFTS, BYTE_SET_CNT, BYTE_SET_OFFS,
        0, growth_ops, LEAK_NUM, LEAK_SHIFT, tr_num, tr_shift, MAX_POTENTIAL,
        np.asarray(forb, dtype=np.int32), in0, in1, out0, out1,
        ei_recip, lat_shift, post_fresh,
        hpc_enabled, hpc_ttl_init, hpc_ops, hpc_max_shift, quiet_ticks,
        mech_mode, k_shift, afford_mode,
    )
    return p, eb, ib, st, inow, lnow, set(spb[:nsp].tolist())


def has_bit(bits, cell, addr):
    return bool(bits[cell, addr >> 6] & BIT_MASK[addr & 63])


def test_no_telepathy_and_clean_state():
    w = World()
    for bad in ("prev_potential", "next_inh_addr", "inh_buf", "pav_tag", "theta", "exc_used", "inh_used"):
        assert not hasattr(w, bad), f"unexpected state: {bad}"
    assert w.mech_mode == 3 and w.k_shift == 1 and w.lat_shift == -1 and w.hpc_enabled == 0
    _, _, _, _, _, _, sp = micro_step([1000, 4000], [[1], [0]], [[0], []], [[], []], forb=(0, 1))
    assert 0 in sp and 1 in sp


def test_zero_duplicate_neighbors_6d():
    for c in (0, 243, 1174, N_CELLS - 1):
        assert len(set(ORDER_DST_0[c].tolist())) == NOFF
        assert len(set(AXIAL_DST_0[c].tolist())) == 2 * DIM


def test_equidistant_terminals_4way():
    w = World(seed=0)
    t = w.term_idx
    assert len(set(t.values())) == 4
    counts = []
    for ii in ("in0", "in1"):
        for oo in ("out0", "out1"):
            assert int(w.adj_addr[t[ii], t[oo]]) < 0
            cnt = sum(
                1 for c in range(w.n_cells)
                if w.adj_addr[t[ii], c] >= 0 and w.adj_addr[c, t[oo]] >= 0
            )
            counts.append(cnt)
    assert len(set(counts)) == 1 and counts[0] == 162, counts


def test_dimension_agnostic_6d_scaling():
    dims = (4, 4, 3, 3, 2, 2)
    w = World(dims=dims, seed=1)
    assert w.n_cells == math.prod(dims) and len(set(w.term_idx.values())) == 4
    for ch in "00110101" * 4:
        w.run_bit(int(ch))
    assert int(w.potential.max()) < MAX_POTENTIAL


def test_subthreshold_integration_and_hold():
    p1, _, _, st1, _, _, sp1 = micro_step([4000, 0], [[1], [0]], [[0], []], [[], []], forb=(0, 1))
    assert 0 in sp1 and p1[1] == ((2000 * LEAK_NUM) >> LEAK_SHIFT)
    p1[0] = 4000
    st1[0] = 0
    st1[1] = 3000
    p2, _, _, _, _, _, sp2 = micro_step(p1, [[1], [0]], [[0], []], [[], []], spike_trace=st1, forb=(0, 1))
    assert 1 not in sp2 and p2[1] == 2356
    p3, _, _, _, _, _, sp3 = micro_step(p1, [[1], [0]], [[0], []], [[], []], spike_trace=st1, inh_now=[0, 5000], forb=(0, 1))
    assert 1 not in sp3 and p3[1] == 1569


def test_hill3_coincidence_and_bounds():
    p_one, _, _, _, _, _, _ = micro_step(
        [4096, 0], [[1], [0]], [[0], []], [[], []],
        forb=(0, 1), mech_mode=3, k_shift=1, lat_shift=-1,
    )
    p_four, _, _, _, _, _, _ = micro_step(
        [4096, 4096, 4096, 4096, 0],
        [[4], [4], [4], [4], [0]],
        [[0], [0], [0], [0], []],
        [[], [], [], [], []],
        forb=(0, 1, 2, 3, 4), mech_mode=3, k_shift=1, lat_shift=-1,
    )
    p_inh, _, _, _, _, _, _ = micro_step(
        [4096, 4096, 4096, 4096, 0],
        [[4], [4], [4], [4], [0]],
        [[0], [0], [0], [0], []],
        [[], [], [], [], []],
        inh_now=[0, 0, 0, 0, 8192],
        forb=(0, 1, 2, 3, 4), mech_mode=3, k_shift=1, lat_shift=-1,
    )
    p_ovf, _, _, _, _, _, _ = micro_step(
        [65535, 65535, 65535, 65535, 0],
        [[4], [4], [4], [4], [0]],
        [[0], [0], [0], [0], []],
        [[], [], [], [], []],
        inh_now=[0, 0, 0, 0, MAX_INH_NOW],
        forb=(0, 1, 2, 3, 4), mech_mode=3, k_shift=1, lat_shift=-1,
    )
    assert int(p_one[1]) == 447
    assert int(p_four[4]) == 3583 and int(p_four[4]) > 7 * int(p_one[1]) and int(p_four[4]) < 4096
    assert int(p_inh[4]) == 3224 and int(p_inh[4]) < int(p_four[4])
    assert 0 <= int(p_ovf[4]) <= MAX_POTENTIAL


def test_hill3_scale_invariance():
    ratios = []
    for amp in (1024, 4096, 16384):
        p, _, _, _, _, _, _ = micro_step(
            [amp, 0], [[1], [0]], [[0], []], [[], []],
            forb=(0, 1), mech_mode=3, k_shift=1, lat_shift=-1,
        )
        ratios.append(int(p[1]) / float(amp))
    assert max(ratios) - min(ratios) < 0.005, ratios


def test_afford_mode_strict_budget():
    _, eb0, _, _, _, _, _ = micro_step(
        [0, 0, 2000], [[1, 2], [0, 2], [0, 1]], [[0], [], []], [[], [], []],
        spike_trace=[0, 3900, 0], prev_sp=[0], prev_spike_p=[4000, 0, 0],
        forb=(0,), post_fresh=1, lat_shift=-1, afford_mode=0,
    )
    _, eb1, _, _, _, _, _ = micro_step(
        [0, 0, 2000], [[1, 2], [0, 2], [0, 1]], [[0], [], []], [[], [], []],
        spike_trace=[0, 3900, 0], prev_sp=[0], prev_spike_p=[4000, 0, 0],
        forb=(0,), post_fresh=1, lat_shift=-1, afford_mode=1,
    )
    assert has_bit(eb0, 0, 1) and not has_bit(eb1, 0, 1)


def test_homeostasis_blocks_unloaded_inh():
    _, eb1, ib1, _, _, _, _ = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[1, 0], prev_sp=[0], prev_spike_p=[4000, 0],
        prev_g_exc=[0, 4000], prev_e_max=[0, 4000],
    )
    assert has_bit(eb1, 0, 0) and ib1[1, 0] == 0
    _, eb2, ib2, _, _, _, _ = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[1, 0], prev_sp=[0], prev_spike_p=[4000, 0],
        prev_g_exc=[0, 6000], prev_e_max=[0, 4000],
    )
    assert has_bit(eb2, 0, 0) and has_bit(ib2, 1, 0)


def test_ei_recip_grows_on_inh_block():
    _, eb_on, _, _, _, _, sp_on = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[0, 0], prev_sp=[0], prev_spike_p=[4000, 0],
        inh_now=[0, 3000], ei_recip=1, lat_shift=-1,
    )
    _, eb_off, _, _, _, _, _ = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[0, 0], prev_sp=[0], prev_spike_p=[4000, 0],
        inh_now=[0, 3000], ei_recip=0, lat_shift=-1,
    )
    assert 1 not in sp_on and has_bit(eb_on, 0, 0) and eb_off[0, 0] == 0


def test_axial_lateral_modulation_threshold_and_plasticity():
    _, _, _, _, _, _, sp_blk = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        lat_now=[0, 2500], lat_shift=0, ei_recip=0,
    )
    _, _, _, _, _, _, sp_ok = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        lat_now=[0, 2500], lat_shift=-1, ei_recip=0,
    )
    assert 1 not in sp_blk and 1 in sp_ok
    _, eb_g, _, _, _, _, sp_g = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        prev_sp=[0], prev_spike_p=[4000, 0],
        lat_now=[0, 2500], lat_shift=1, ei_recip=0,
    )
    assert 1 in sp_g and eb_g[0, 0] == 0


def test_time_causal_stdp_uphill_link():
    _, eb_t, _, _, _, _, _ = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[1, 0], prev_sp=[0], prev_spike_p=[500, 0],
    )
    assert has_bit(eb_t, 0, 0)


def test_post_fresh_protects_warm_cell():
    _, eb, _, _, _, _, _ = micro_step(
        [0, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[0, 100], prev_sp=[0], prev_spike_p=[4000, 0],
    )
    assert eb[0, 0] == 0


def test_cospike_inh_and_no_in_snipers():
    _, _, ib, _, _, _, _ = micro_step(
        [4096, 0, 0, 0, 2000],
        [[4], [4], [4], [4], [0]],
        [[], [], [], [], []],
        [[], [], [], [], []],
        spike_trace=[1, 1, 1, 1, 1],
        prev_g_exc=[0, 0, 0, 0, 6000],
        prev_e_max=[0, 0, 0, 0, 3000],
        forb=(0, 1),
        in0=0, in1=1, out0=2, out1=3,
    )
    assert ib[0, 0] == 0
    _, _, ib2, _, _, _, sp2 = micro_step(
        [2000, 2000], [[1], [0]], [[], []], [[], []],
        spike_trace=[1, 1],
        prev_g_exc=[6000, 6000], prev_e_max=[3000, 3000],
    )
    assert 0 in sp2 and 1 in sp2 and has_bit(ib2, 0, 0)


def test_fast_tr_shift_4_decays_to_exact_zero():
    _, _, _, st1, _, _, _ = micro_step([0], [[0]], [[]], [[]], spike_trace=[1600], forb=(0,), tr_shift=4)
    assert int(st1[0]) == 1500
    st = np.asarray([4000], dtype=np.uint16)
    for _ in range(120):
        _, _, _, st, _, _, _ = micro_step([0], [[0]], [[]], [[]], spike_trace=st, forb=(0,), tr_shift=4)
    assert int(st[0]) == 0


def test_gabaa_shunt_no_rebound():
    p, _, _, _, _, _, sp = micro_step([0, 1000], [[1], [0]], [[], []], [[], []], inh_now=[0, 4000], forb=(0, 1))
    assert 1 not in sp and p[1] == 196


def test_delayed_whisper_and_clone_preserves_all():
    w = World(delay=4, hpc_ttl_init=48, hpc_ops=1, hpc_max_shift=3, mech_mode=1, k_shift=2, afford_mode=2, lat_shift=0)
    w.potential[w.term_idx["out0"]] = 2000
    w.step()
    assert w.output_bit() == 0 and w.last_hear == "."
    for _ in range(3):
        w.step()
        assert w.last_hear == "."
    w.step()
    assert w.last_hear == "0"
    exp = 2000
    for _ in range(4):
        exp = (exp * LEAK_NUM) >> LEAK_SHIFT
    assert w.term_idx["in0"] in w.spiked_cells()
    assert int(w._snapshot[w.term_idx["in0"]]) == exp and exp < 2000
    wc = w.clone()
    assert wc.delay == 4 and len(wc.q0) == 4
    assert wc.mech_mode == 1 and wc.k_shift == 2 and wc.afford_mode == 2 and wc.lat_shift == 0
    assert wc.hpc_ttl_init == 48 and wc.hpc_ops == 1 and wc.hpc_max_shift == 3
    wc.step()


def test_in_resets_cleanly_no_stuck_keys():
    w = World()
    w.run_bit(0, amount=4096)
    assert w.potential[w.term_idx["in0"]] == 0
    w.step()
    assert w.term_idx["in0"] not in w.spiked_cells()


def test_symmetric_wta_no_index_bias():
    w1 = World()
    w1.potential[w1.term_idx["out0"]] = 3000
    w1.potential[w1.term_idx["out1"]] = 2000
    w1.step()
    assert w1.output_bit() == 0 and w1.potential[w1.term_idx["out1"]] == 0

    w2 = World()
    w2.potential[w2.term_idx["out0"]] = 2000
    w2.potential[w2.term_idx["out1"]] = 3000
    w2.step()
    assert w2.output_bit() == 1 and w2.potential[w2.term_idx["out0"]] == 0


def test_no_ltd_connections_monotonic():
    _, eb, _, _, _, _, _ = micro_step([100, 250], [[1], [0]], [[0], []], [[], []], spike_trace=[1000, 1000], forb=(0, 1))
    assert has_bit(eb, 0, 0)


def test_hpc_silent_during_input_and_replays_in_silence():
    w_off = World(seed=0, hpc_enabled=0, mech_mode=0, k_shift=0, lat_shift=0)
    w_on = World(seed=0, hpc_enabled=1, mech_mode=0, k_shift=0, lat_shift=0)
    stream = "10101101" * 3
    for ch in stream:
        w_off.run_bit(int(ch))
        w_on.run_bit(int(ch))
        assert w_off.last_nsp == w_on.last_nsp
    hc_before, _, _ = connection_stats(w_on.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert hc_before > 0, "hpc failed to record fast links"
    ec_before, _, _ = connection_stats(w_on.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
    h_spk_sil = c_spk_off = c_spk_on = max_h = max_c = 0
    for _ in range(96):
        w_off.step()
        c_spk_off += w_off.last_nsp
        w_on.step()
        c_spk_on += w_on.last_nsp
        h_spk_sil += w_on.last_hnsp
        if w_on.last_hnsp > max_h:
            max_h = w_on.last_hnsp
        if w_on.last_nsp > max_c:
            max_c = w_on.last_nsp
    assert h_spk_sil > 0 and c_spk_on > c_spk_off, (h_spk_sil, c_spk_off, c_spk_on)
    assert max_c < 1800, f"defibrillator strobe detected: max_c={max_c}, max_h={max_h}"
    ec_after, _, _ = connection_stats(w_on.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert ec_after >= ec_before
    for _ in range(300):
        w_on.step()
    hc_after, _, _ = connection_stats(w_on.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert hc_after == 0 and int(w_on.potential.sum()) == 0 and int(w_on.hpc_pot.sum()) == 0


def test_hpc_ttl_wipes_fast_links():
    w = World(seed=0, hpc_enabled=1, hpc_ttl_init=12)
    for ch in "101101":
        w.run_bit(int(ch))
    c0, _, _ = connection_stats(w.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert c0 > 0
    for _ in range(15):
        w.step()
    c1, _, _ = connection_stats(w.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
    assert c1 == 0, f"hpc links did not die after TTL: {c1}"


def test_finite_time_decay_to_exact_zero():
    w = World(delay=4)
    w.potential[100] = 4096
    w.spike_trace[100] = 4096
    w.inh_now[100] = 4000
    w.lat_now[100] = 4000
    w.hpc_pot[100] = 256
    w.hpc_trace[100] = 256
    w.hpc_ttl[100] = 20
    w.hpc_bits[100, 0] = np.uint64(1)
    w.in_env = 4096
    w.q0 = [2000] * 4
    for _ in range(500):
        w.step()
    assert int(w.potential.sum()) == 0
    assert int(w.spike_trace.sum()) == 0
    assert int(w.inh_now.sum()) == 0
    assert int(w.lat_now.sum()) == 0
    assert int(w.prev_g_exc.sum()) == 0
    assert int(w.prev_e_max.sum()) == 0
    assert int(w.hpc_pot.sum()) == 0
    assert int(w.hpc_trace.sum()) == 0
    assert int(w.hpc_ttl.sum()) == 0
    assert not np.any(w.hpc_bits)
    assert w.in_env == 0
    assert sum(w.q0) == 0 and sum(w.q1) == 0


def test_long_russian_phrase_5seeds_bounded():
    phrase = text_to_bits("ехехе, буковку-то ты угадывать умеешь уже, молодцом!") * 2
    max_p_all = max_e_all = max_i_all = 0
    outs_all = []
    for s in range(5):
        w = World(seed=s)
        oc = 0
        for ch in phrase:
            if w.run_bit(int(ch)) in (0, 1):
                oc += 1
            pv = int(w.potential.max())
            if pv > max_p_all:
                max_p_all = pv
        for _ in range(40):
            w.step()
            pv = int(w.potential.max())
            if pv > max_p_all:
                max_p_all = pv
        _, me, _ = connection_stats(w.exc_bits, POPCOUNT_8, BYTE_SHIFTS)
        _, mi, _ = connection_stats(w.inh_bits, POPCOUNT_8, BYTE_SHIFTS)
        max_e_all = max(max_e_all, me)
        max_i_all = max(max_i_all, mi)
        outs_all.append(oc)
    assert max_p_all < 15000, f"unbounded potential: {max_p_all}"
    assert max_e_all < 64, f"exc hub explosion: {max_e_all}"
    assert max_i_all < 96, f"inh hub explosion: {max_i_all}"
    assert np.mean(outs_all) > 5, f"outputs dead: {outs_all}"


def test_energy_motivation_moves_response():
    pat = "0010110100"
    ns, hs, s2 = [], [], []
    for s in range(3):
        w = World(seed=s)
        for _ in range(80):
            for ch in pat:
                w.run_bit(int(ch))
        for ch in pat:
            w.run_bit(int(ch), amount=1024)
        loc_n = []
        for c in pat:
            w.run_bit(int(c), amount=4096)
            loc_n.append(w.last_nsp)
        ns.append(float(np.mean(loc_n)))
        loc_h = []
        for c in pat:
            w.run_bit(int(c), amount=12288)
            loc_h.append(w.last_nsp)
        hs.append(float(np.mean(loc_h)))
        for ch in pat:
            w.run_bit(int(ch), amount=1024)
        for _ in range(300):
            w.step()
        loc_s = []
        for _ in range(10):
            w.step()
            loc_s.append(w.last_nsp)
        s2.append(float(np.mean(loc_s)))
    assert np.mean(hs) > 1.5 * np.mean(ns), (ns, hs)
    assert np.mean(s2) == 0.0, s2


def test_independent_silence_wave_no_in_env():
    pat = "0010110100"
    w = World(seed=0, voice_shift=-1, hpc_enabled=0)
    for _ in range(25):
        for ch in pat:
            w.run_bit(int(ch))
    alive = mp = 0
    for _ in range(80):
        w.step()
        if w.last_nsp > 0:
            alive += 1
        pv = int(w.potential.max())
        if pv > mp:
            mp = pv
    for _ in range(200):
        w.step()
    assert alive >= 5 and mp < 15000 and w.last_nsp == 0, (alive, mp, w.last_nsp)


def test_hill3_aa_flip_beats_unpaired():
    aa = [("0000", "1111"), ("1111", "0000")]
    res = run_watch_trace(
        dict(mech_mode=DEFAULT_MECH_MODE, k_shift=DEFAULT_K_SHIFT, lat_shift=DEFAULT_LAT_SHIFT, hpc_enabled=0),
        aa, n_seeds=3, rounds=16, gap=16, cool=360, watch_ticks=6,
    )
    pjs = 0.5 * (float(np.mean(res[True]["js"][3])) + float(np.mean(res[True]["js"][4])))
    pjc = 0.5 * (float(np.mean(res[True]["jc"][3])) + float(np.mean(res[True]["jc"][4])))
    ujs = 0.5 * (float(np.mean(res[False]["js"][3])) + float(np.mean(res[False]["js"][4])))
    assert pjs > pjc and (pjs - ujs) >= 0.04, (pjs, pjc, ujs)


def test_utf8_safe_codec():
    text = "Привет, wah_v65!"
    bits = text_to_bits(text)
    assert len(bits) == 8 * len(text.encode("utf-8")) and bits_to_text(bits) == text


def run_tests():
    tests = [
        test_no_telepathy_and_clean_state,
        test_zero_duplicate_neighbors_6d,
        test_equidistant_terminals_4way,
        test_dimension_agnostic_6d_scaling,
        test_subthreshold_integration_and_hold,
        test_hill3_coincidence_and_bounds,
        test_hill3_scale_invariance,
        test_afford_mode_strict_budget,
        test_homeostasis_blocks_unloaded_inh,
        test_ei_recip_grows_on_inh_block,
        test_axial_lateral_modulation_threshold_and_plasticity,
        test_time_causal_stdp_uphill_link,
        test_post_fresh_protects_warm_cell,
        test_cospike_inh_and_no_in_snipers,
        test_fast_tr_shift_4_decays_to_exact_zero,
        test_gabaa_shunt_no_rebound,
        test_delayed_whisper_and_clone_preserves_all,
        test_in_resets_cleanly_no_stuck_keys,
        test_symmetric_wta_no_index_bias,
        test_no_ltd_connections_monotonic,
        test_hpc_silent_during_input_and_replays_in_silence,
        test_hpc_ttl_wipes_fast_links,
        test_finite_time_decay_to_exact_zero,
        test_long_russian_phrase_5seeds_bounded,
        test_energy_motivation_moves_response,
        test_independent_silence_wave_no_in_env,
        test_hill3_aa_flip_beats_unpaired,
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


def _world_cfg(world):
    return dict(
        growth_ops=world.growth_ops,
        dims=world.dims,
        delay=world.delay,
        ei_recip=world.ei_recip,
        lat_shift=world.lat_shift,
        tr_shift=world.tr_shift,
        voice_shift=world.voice_shift,
        post_fresh=world.post_fresh,
        hpc_enabled=world.hpc_enabled,
        hpc_ttl_init=world.hpc_ttl_init,
        hpc_ops=world.hpc_ops,
        hpc_max_shift=world.hpc_max_shift,
        mech_mode=world.mech_mode,
        k_shift=world.k_shift,
        afford_mode=world.afford_mode,
        leak_shift=world.leak_shift,
    )


def repl():
    world = World()
    amount = DEFAULT_AMOUNT

    print(
        "commands:\n"
        "  amount [int]             энергия входа (0..65535)\n"
        "  delay [n]                задержка голоса out -> in (по ум. 2)\n"
        "  ops [1..14]              попыток роста/STDP за такт (по ум. 4)\n"
        "  leak [4..10]             утечка мембраны (по ум. 6 -> 63/64)\n"
        "  tr [2..8]                утечка рефрактерности (по ум. 4 -> 15/16)\n"
        "  mech [0|1|3]             0=v_cond, 1=Hill-2, 3=Hill-3 (по ум. 3)\n"
        "  ksh [0..4]               порог K = em << ksh (по ум. 1 -> 2*em)\n"
        "  aff [0|1|2]              бюджет STDP: 0=v63, 1=strict_E, 2=strict_EI (по ум. 0)\n"
        "  eir [0|1]                взаимный E<->I рост при задавлении inh (по ум. 1)\n"
        "  lat [off|0|1|2]          осевая латеральная модуляция lat >> s (по ум. off)\n"
        "  voice [off|0|1|2]        громкость выхода in_env >> s (по ум. 1 = 50%)\n"
        "  pf [0|1]                 post_fresh защита тёплых клеток (по ум. 1)\n"
        "  hpc [0|1]                опциональный гиппокамп (по ум. 0)\n"
        "  httl [1..1024] | hcap [0..5] | hops [1..8]\n"
        "  watch [seeds] [rounds]   потактовый зонд AA>>BB + BLOCK (по ум. 6 16)\n"
        "  dims [d0 d1 d2 d3 d4 d5] перестроить 6D-тор\n"
        "  bit <0|1>                один бит\n"
        "  feed <bits> [sil]        живое кино (in/hear/hpc/spk/sub/out)\n"
        "  chat <text>              UTF-8 текст -> живое кино\n"
        "  listen [n]               тишина n тактов -> живое кино\n"
        "  movie [seed]             демо реплея с текущими параметрами\n"
        "  encode <text> | decode <bits>\n"
        "  step [n] | bench [n] | stats | diag | reset [seed] | quit\n"
        f"\ndims={world.dims} (N={world.n_cells}) seed={world.seed} amp={amount} "
        f"D={world.delay} leak={world.leak_num}/{1 << world.leak_shift} "
        f"tr={world.tr_num}/{1 << world.tr_shift} mech={world.mech_mode} ksh={world.k_shift} "
        f"aff={world.afford_mode} lat={'off' if world.lat_shift < 0 else world.lat_shift} "
        f"hpc={world.hpc_enabled} (wah_v65, state={world.state_bytes() / 1024:.1f} KB)"
    )

    while True:
        try:
            line = input("v65> ").rstrip("\r\n")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line.strip():
            continue
        cmd, _, arg = line.lstrip().partition(" ")

        if cmd in ("quit", "exit", "q"):
            break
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
        elif cmd == "tr":
            if not arg.strip():
                print(f"tr={world.tr_num}/{1 << world.tr_shift}")
                continue
            try:
                world.set_tr_shift(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"tr={world.tr_num}/{1 << world.tr_shift}")
        elif cmd == "mech":
            if not arg.strip():
                print(f"mech={world.mech_mode}")
                continue
            try:
                world.set_mech_mode(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"mech={world.mech_mode}")
        elif cmd == "ksh":
            if not arg.strip():
                print(f"ksh={world.k_shift}")
                continue
            try:
                world.set_k_shift(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"ksh={world.k_shift}")
        elif cmd == "aff":
            if not arg.strip():
                print(f"aff={world.afford_mode}")
                continue
            try:
                world.set_afford_mode(int(arg))
            except ValueError as exc:
                print(exc)
            else:
                print(f"aff={world.afford_mode}")
        elif cmd == "eir":
            if not arg.strip():
                print(f"eir={world.ei_recip}")
                continue
            try:
                v = int(arg)
                if v not in (0, 1):
                    raise ValueError
            except ValueError:
                print("eir must be 0 or 1")
            else:
                world.ei_recip = v
                print(f"eir={world.ei_recip}")
        elif cmd == "lat":
            a = arg.strip().lower()
            if not a:
                print(f"lat={'off' if world.lat_shift < 0 else world.lat_shift}")
                continue
            if a == "off":
                world.lat_shift = -1
            elif a in ("0", "1", "2"):
                world.lat_shift = int(a)
            else:
                print("lat must be off, 0, 1 or 2")
                continue
            print(f"lat={'off' if world.lat_shift < 0 else world.lat_shift}")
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
        elif cmd == "pf":
            if not arg.strip():
                print(f"pf={world.post_fresh}")
                continue
            try:
                v = int(arg)
                if v not in (0, 1):
                    raise ValueError
            except ValueError:
                print("pf must be 0 or 1")
            else:
                world.post_fresh = v
                print(f"pf={world.post_fresh}")
        elif cmd == "hpc":
            if not arg.strip():
                print(f"hpc={world.hpc_enabled}")
                continue
            try:
                v = int(arg)
                if v not in (0, 1):
                    raise ValueError
            except ValueError:
                print("hpc must be 0 or 1")
            else:
                world.hpc_enabled = v
                print(f"hpc={world.hpc_enabled}")
        elif cmd == "httl":
            if not arg.strip():
                print(f"httl={world.hpc_ttl_init}")
                continue
            try:
                v = int(arg)
                if not 1 <= v <= 1024:
                    raise ValueError
            except ValueError:
                print("httl must be in 1..1024")
            else:
                world.hpc_ttl_init = v
                print(f"httl={world.hpc_ttl_init}")
        elif cmd == "hcap":
            if not arg.strip():
                print(f"hcap={world.hpc_max_shift}")
                continue
            try:
                v = int(arg)
                if not 0 <= v <= 5:
                    raise ValueError
            except ValueError:
                print("hcap must be in 0..5")
            else:
                world.hpc_max_shift = v
                print(f"hcap={world.hpc_max_shift}")
        elif cmd == "hops":
            if not arg.strip():
                print(f"hops={world.hpc_ops}")
                continue
            try:
                v = int(arg)
                if not 1 <= v <= 8:
                    raise ValueError
            except ValueError:
                print("hops must be in 1..8")
            else:
                world.hpc_ops = v
                print(f"hops={world.hpc_ops}")
        elif cmd == "watch":
            parts = arg.split()
            try:
                ns = int(parts[0]) if len(parts) > 0 else 6
                rd = int(parts[1]) if len(parts) > 1 else 16
                if ns < 1 or rd < 1:
                    raise ValueError
            except ValueError:
                print("usage: watch [seeds] [rounds]")
            else:
                run_watch(_world_cfg(world), n_seeds=ns, rounds=rd)
        elif cmd == "dims":
            if not arg.strip():
                print(f"dims={world.dims} N={world.n_cells}")
                continue
            try:
                cfg = _world_cfg(world)
                ls = cfg.pop("leak_shift")
                cfg["dims"] = tuple(int(x) for x in arg.split())
                nw = World(seed=world.seed, **cfg)
                nw.set_leak_shift(ls)
            except ValueError as exc:
                print(exc)
            else:
                world = nw
                print(f"rebuilt dims={world.dims} N={world.n_cells} state_kb={world.state_bytes() / 1024:.1f}")
        elif cmd == "bit":
            try:
                b = int(arg)
                if b not in (0, 1):
                    raise ValueError
            except ValueError:
                print(f"bad bit: {arg}")
                continue
            o = world.run_bit(b, amount=amount)
            print(f"out={o}  hear={world.last_hear}  hpc={world.last_hnsp}  spk={world.last_nsp}  sub={world.last_sub}  tick={world.tick}")
        elif cmd == "feed":
            parts = arg.split()
            if not parts or any(c not in "01" for c in parts[0]):
                print("usage: feed <bits> [silence_ticks]")
                continue
            sil = max(0, int(parts[1])) if len(parts) > 1 else 80
            record_movie(world, parts[0], sil, amount, f"t={world.tick}, mech={world.mech_mode}, ksh={world.k_shift}, lat={'off' if world.lat_shift < 0 else world.lat_shift}")
        elif cmd == "chat":
            if not arg:
                print("usage: chat <text>")
                continue
            bits = text_to_bits(arg)
            record_movie(world, bits, 80, amount, f"chat {arg!r} ({len(bits)}b, mech={world.mech_mode}, ksh={world.k_shift})")
        elif cmd == "listen":
            try:
                cnt = int(arg) if arg.strip() else 80
                if cnt < 0:
                    raise ValueError
            except ValueError:
                print("usage: listen <n>")
                continue
            record_movie(world, "", cnt, amount, f"тишина t={world.tick}, mech={world.mech_mode}, ksh={world.k_shift}")
        elif cmd == "movie":
            try:
                sd = int(arg) if arg.strip() else world.seed
            except ValueError:
                print("usage: movie [seed]")
                continue
            demo_movie(_world_cfg(world), seed=sd)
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
            print(f"tick={world.tick}  out={world.output_bit()}  hpc={world.last_hnsp}  spk={world.last_nsp}  sub={world.last_sub}")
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
            hc, hm, htch = connection_stats(world.hpc_bits, POPCOUNT_8, BYTE_SHIFTS)
            print(
                f"tick={world.tick}  seed={world.seed}  exc={ec}(m{me})  inh={ic}(m{mi})  "
                f"hpc={hc}(m{hm},tch={htch})  touched={tch}/{world.n_cells}  "
                f"mech={world.mech_mod
