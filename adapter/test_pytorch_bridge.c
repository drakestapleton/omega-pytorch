/* SPDX-License-Identifier: Apache-2.0
 * adapter/test_pytorch_bridge.c
 *
 * Native C ABI v2 qualification test for libomega_pytorch.so:
 *   1. omega2_ident_torch_omega_unit() + omega2_torch_omega_ident()
 *   2. EGP3 fusion proof checker (valid FMA cert + 4 tampered negative controls)
 *   3. Live Arboris MoE observe/predict + read-only table preservation + Trap 9 out-rollback
 *   4. Static zero-OOM workspace planner + Trap 9 budget overflow / invalid shape rollback
 *   5. ABI v2 OMEGA_BAD_ARG=32 (null, wrong fixed len, aliased result/out)
 *   6. FR-7 GNU symbol versioning probe (OMEGA_ABI_2.0 resolved, OMEGA_ABI_1.0 NULL, ombr_enter hidden)
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "omega_pytorch.h"

#define PT_MAGIC 0x4f4d505430303032ULL
#define PT_NONE  0xffffffffu
#define SENTINEL 0xDEADBEEFCAFEBABEULL

static void fail(const char *msg, uint64_t got, uint64_t want)
{
    fprintf(stderr, "C_BRIDGE_FAIL: %s (got=%llu want=%llu)\n",
            msg, (unsigned long long)got, (unsigned long long)want);
    exit(1);
}

static void put_u32(uint8_t *buf, size_t off, uint32_t v)
{
    buf[off + 0] = (uint8_t)(v & 0xffu);
    buf[off + 1] = (uint8_t)((v >> 8) & 0xffu);
    buf[off + 2] = (uint8_t)((v >> 16) & 0xffu);
    buf[off + 3] = (uint8_t)((v >> 24) & 0xffu);
}

static void put_node(uint8_t *buf, size_t idx, uint32_t op, uint32_t a,
                     uint32_t b, uint32_t c, uint32_t vlo, uint32_t vhi,
                     uint32_t width)
{
    size_t off = 36u + idx * 32u;
    put_u32(buf, off + 0,  op);
    put_u32(buf, off + 4,  a);
    put_u32(buf, off + 8,  b);
    put_u32(buf, off + 12, c);
    put_u32(buf, off + 16, vlo);
    put_u32(buf, off + 20, vhi);
    put_u32(buf, off + 24, width);
    put_u32(buf, off + 28, 0u);
}

/* Build valid 240-byte EGP3 cert: add(mul(r0, r1), r2) == fma(r0, r1, r2) via Rule 1 */
static size_t build_fma_cert(uint8_t *buf)
{
    memset(buf, 0, 240);
    buf[0] = 'E'; buf[1] = 'G'; buf[2] = 'P'; buf[3] = '3';
    put_u32(buf, 4,  1u);  /* cert_count */
    put_u32(buf, 8,  0u);  /* fn_idx */
    put_u32(buf, 12, 0u);  /* blk_idx */
    put_u32(buf, 16, 32u); /* width_bits */
    put_u32(buf, 20, 6u);  /* node_count */
    put_u32(buf, 24, 4u);  /* root_before = add(mul(r0,r1), r2) */
    put_u32(buf, 28, 5u);  /* root_after  = fma(r0,r1,r2) */
    put_u32(buf, 32, 1u);  /* trace_count */

    put_node(buf, 0, 2u, 0u, 0u, 0u, 0u, 0u, 32u); /* r0 */
    put_node(buf, 1, 2u, 0u, 0u, 0u, 1u, 0u, 32u); /* r1 */
    put_node(buf, 2, 2u, 0u, 0u, 0u, 2u, 0u, 32u); /* r2 */
    put_node(buf, 3, 5u, 0u, 1u, 0u, 0u, 0u, 32u); /* mul(r0, r1) */
    put_node(buf, 4, 3u, 3u, 2u, 0u, 0u, 0u, 32u); /* add(mul(r0,r1), r2) */
    put_node(buf, 5, 6u, 0u, 1u, 2u, 0u, 0u, 32u); /* fma(r0, r1, r2) */

    /* Trace step 0: rule 1, lhs=4, rhs=5 */
    put_u32(buf, 228, 1u);
    put_u32(buf, 232, 4u);
    put_u32(buf, 236, 5u);
    return 240u;
}

int main(int argc, char **argv)
{
    uint64_t res = SENTINEL;
    uint32_t st = 0;

    /* 1. Identity + capability metadata */
    const char *ident = omega2_ident_torch_omega_unit();
    if (!ident || strcmp(ident, OMEGA2_IDENT_torch_omega_unit) != 0)
        fail("omega2_ident_torch_omega_unit mismatch", 0, 1);
    if (!strstr(ident, "unit=torch_omega_unit abi=2 profile=OM-2"))
        fail("ident missing ABI v2 profile", 0, 1);

    uint64_t meta[6] = {0};
    st = omega2_torch_omega_ident(&res, meta);
    if (st != OMEGA_OK || res != PT_MAGIC)
        fail("torch_omega_ident failed", st, OMEGA_OK);
    if (meta[0] != PT_MAGIC || meta[1] != 2u || meta[2] != 2u ||
        meta[3] != 7u || meta[4] != 18u || meta[5] != 5u)
        fail("torch_omega_ident metadata mismatch", meta[4], 18u);

    /* 2. EGP3 fusion proof verification + negative controls */
    uint8_t orig_cert[240];
    uint8_t cert[240];
    size_t cert_len = build_fma_cert(orig_cert);
    memcpy(cert, orig_cert, cert_len);

    res = SENTINEL;
    st = omega2_torch_egp3_verify(&res, cert, (uint64_t)cert_len);
    if (st != OMEGA_OK || res != 0u)
        fail("valid EGP3 FMA cert refused", res, 0u);

    /* Tamper FMA operand c -> must return code 8 (rule structural mismatch) */
    cert[36 + 5 * 32 + 12] ^= 1u;
    st = omega2_torch_egp3_verify(&res, cert, (uint64_t)cert_len);
    if (st != OMEGA_OK || res != 8u)
        fail("tampered EGP3 operand must return 8", res, 8u);

    /* Invalid rule_id=19 -> must return code 7 */
    memcpy(cert, orig_cert, cert_len);
    put_u32(cert, 228, 19u);
    st = omega2_torch_egp3_verify(&res, cert, (uint64_t)cert_len);
    if (st != OMEGA_OK || res != 7u)
        fail("invalid EGP3 rule_id=19 must return 7", res, 7u);

    /* Disconnected root_before=0, root_after=1 -> must return code 11 */
    memcpy(cert, orig_cert, cert_len);
    put_u32(cert, 24, 0u);
    put_u32(cert, 28, 1u);
    st = omega2_torch_egp3_verify(&res, cert, (uint64_t)cert_len);
    if (st != OMEGA_OK || res != 11u)
        fail("disconnected EGP3 roots must return 11", res, 11u);

    /* Too short -> must return code 1 */
    st = omega2_torch_egp3_verify(&res, cert, 16u);
    if (st != OMEGA_OK || res != 1u)
        fail("short EGP3 cert must return 1", res, 1u);

    /* 3. Live Arboris MoE observe & predict */
    uint32_t table[128 * 8];
    uint32_t snapshot[128 * 8];
    memset(table, 0, sizeof(table));
    uint64_t cfg[4] = {128u, 8u, 4u, 60000u};
    uint32_t cur_a[2] = {17u, 42u};
    uint32_t cur_b[2] = {17u, 99u};

    st = omega2_torch_arboris_observe(&res, table, 1024u, cfg, 4u, 3u, cur_a, 2u);
    if (st != OMEGA_OK || res != 2u) fail("arboris observe #1", st, OMEGA_OK);
    st = omega2_torch_arboris_observe(&res, table, 1024u, cfg, 4u, 3u, cur_a, 2u);
    if (st != OMEGA_OK || res != 2u) fail("arboris observe #2", st, OMEGA_OK);
    st = omega2_torch_arboris_observe(&res, table, 1024u, cfg, 4u, 3u, cur_b, 2u);
    if (st != OMEGA_OK || res != 2u) fail("arboris observe #3", st, OMEGA_OK);

    memcpy(snapshot, table, sizeof(table));
    uint32_t query[1] = {3u};
    uint32_t pred[16];
    memset(pred, 0xaa, sizeof(pred));
    st = omega2_torch_arboris_predict(&res, table, 1024u, cfg, 4u, query, 1u, pred);
    if (st != OMEGA_OK || res != 3u) fail("arboris predict count", res, 3u);
    if (pred[0] != 17u || pred[1] != 42u || pred[2] != 99u || pred[3] != PT_NONE)
        fail("arboris predict ranking", pred[0], 17u);
    if (memcmp(table, snapshot, sizeof(table)) != 0)
        fail("arboris predict mutated read-only table", 1u, 0u);

    /* Out-buffer isolation on Trap 9 (top_k = 0) */
    uint64_t bad_cfg[4] = {128u, 8u, 0u, 60000u};
    uint32_t guard_pred[16];
    for (int i = 0; i < 16; i++) guard_pred[i] = 0x55555555u;
    res = SENTINEL;
    st = omega2_torch_arboris_predict(&res, table, 1024u, bad_cfg, 4u, query, 1u, guard_pred);
    if (st != 9u || res != SENTINEL) fail("arboris bad_cfg must trap 9", st, 9u);
    for (int i = 0; i < 16; i++) {
        if (guard_pred[i] != 0x55555555u)
            fail("arboris out buffer mutated on trap 9", guard_pred[i], 0x55555555u);
    }

    /* 4. Static zero-OOM workspace planner */
    /* 3 tensors: (1000 * 4B align 256 -> 4096B persistent), (512 * 2B align 256 -> 1024B scratch),
     * (100 * 4B align 64 -> 448B output). Total = 5568B, scratch = 1024B. */
    uint64_t shapes[12] = {
        1000u, 4u, 256u, 1u,
        512u,  2u, 256u, 2u,
        100u,  4u, 64u,  4u
    };
    uint64_t plan[4] = {0};
    st = omega2_torch_workspace_plan(&res, shapes, 12u, 3u, 8192u, plan);
    if (st != OMEGA_OK || res != 5568u) fail("workspace plan total", res, 5568u);
    if (plan[0] != 5568u || plan[1] != 1024u || plan[2] != 2624u || plan[3] != 3u)
        fail("workspace plan fields", plan[2], 2624u);

    /* Budget overflow -> Trap 9, plan & res untouched */
    uint64_t guard_plan[4] = {0x11u, 0x22u, 0x33u, 0x44u};
    res = SENTINEL;
    st = omega2_torch_workspace_plan(&res, shapes, 12u, 3u, 4096u, guard_plan);
    if (st != 9u || res != SENTINEL) fail("workspace budget overflow must trap 9", st, 9u);
    if (guard_plan[0] != 0x11u || guard_plan[3] != 0x44u)
        fail("workspace out buffer touched on trap 9", guard_plan[0], 0x11u);

    /* Invalid shape (numel == 0) -> Trap 9 */
    uint64_t bad_shape[4] = {0u, 4u, 256u, 1u};
    res = SENTINEL;
    st = omega2_torch_workspace_plan(&res, bad_shape, 4u, 1u, 8192u, guard_plan);
    if (st != 9u || res != SENTINEL) fail("workspace numel=0 must trap 9", st, 9u);

    /* Invalid elem_bytes == 3 -> Trap 9 */
    uint64_t bad_eb[4] = {64u, 3u, 256u, 1u};
    res = SENTINEL;
    st = omega2_torch_workspace_plan(&res, bad_eb, 4u, 1u, 8192u, guard_plan);
    if (st != 9u || res != SENTINEL) fail("workspace elem_bytes=3 must trap 9", st, 9u);

    /* 5. OMEGA_BAD_ARG=32 controls (null, wrong fixed len, aliased result/out) */
    if (omega2_torch_egp3_verify(NULL, cert, (uint64_t)cert_len) != OMEGA_BAD_ARG)
        fail("null result must return 32", 0, OMEGA_BAD_ARG);
    if (omega2_torch_egp3_verify(&res, NULL, 36u) != OMEGA_BAD_ARG)
        fail("null cert with nonzero len must return 32", 0, OMEGA_BAD_ARG);
    if (omega2_torch_omega_ident(&meta[0], meta) != OMEGA_BAD_ARG)
        fail("aliased result/out must return 32", 0, OMEGA_BAD_ARG);
    if (omega2_torch_workspace_plan(&plan[0], shapes, 12u, 3u, 8192u, plan) != OMEGA_BAD_ARG)
        fail("aliased result/plan must return 32", 0, OMEGA_BAD_ARG);
    if (omega2_torch_arboris_observe(&res, table, 1024u, cfg, 3u, 3u, cur_a, 2u) != OMEGA_BAD_ARG)
        fail("wrong fixed cfg len must return 32", 0, OMEGA_BAD_ARG);

    /* 6. Optional FR-7 GNU symbol versioning check when argv[1] is libomega_pytorch.so */
    if (argc >= 2) {
        void *h = dlopen(argv[1], RTLD_NOW);
        if (!h) {
            fprintf(stderr, "C_BRIDGE_FAIL: dlopen(%s): %s\n", argv[1], dlerror());
            return 1;
        }
        if (!dlvsym(h, "omega2_torch_egp3_verify", "OMEGA_ABI_2.0"))
            fail("dlvsym OMEGA_ABI_2.0 missing", 0, 1);
        if (dlvsym(h, "omega2_torch_egp3_verify", "OMEGA_ABI_1.0") != NULL)
            fail("dlvsym OMEGA_ABI_1.0 unexpectedly resolved", 1, 0);
        if (dlsym(h, "ombr_enter") != NULL)
            fail("internal symbol ombr_enter leaked", 1, 0);
        dlclose(h);
    }

    printf("C_PYTORCH_BRIDGE PASS ident=%s egp3=OK arboris=OK workspace=OK bad_arg=32 dlvsym=OMEGA_ABI_2.0\n",
           ident);
    return 0;
}
