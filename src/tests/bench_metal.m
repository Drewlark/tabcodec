// per-kernel GPU time of the Metal backend on a synthetic step (n blocks): build with `make bench_metal`
#include "../tc_metal.m"
static double run(mtl_be *B, void (^enc)(id<MTLComputeCommandEncoder>), int reps) {
    double t = 0;
    for (int r = 0; r < reps + 1; r++) {
        id<MTLCommandBuffer> cb = [B->q commandBuffer]; id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc(e); [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (r) t += cb.GPUEndTime - cb.GPUStartTime;
    }
    return t / reps * 1e3;
}
int main(int argc, char **argv) {
    tc_model m; char err[256]; if (tc_model_load(&m, argv[1], err, 256)) { fprintf(stderr, "%s\n", err); return 1; }
    int64_t n = argc > 2 ? atoll(argv[2]) : 3000;
    tc_backend *be = tc_backend_metal(&m, err, 256); if (!be) { fprintf(stderr, "%s\n", err); return 1; }
    mtl_be *B = (mtl_be *)be->self; ensure(B, n); ensure_tail(B, n);
    int reps = 10; __block int64_t nn = n;
    double t_tin = run(B, ^(id<MTLComputeCommandEncoder> e) {
        int a[4] = {(int)nn, 720, 0, 0}; [e setComputePipelineState:B->p_tin];
        [e setBuffer:B->ctx offset:0 atIndex:0]; [e setBuffer:B->fl offset:0 atIndex:1]; [e setBuffer:B->qb offset:0 atIndex:2]; [e setBuffer:B->qa offset:0 atIndex:3];
        [e setBuffer:B->Tl offset:0 atIndex:4]; [e setBuffer:B->T2 offset:0 atIndex:5]; [e setBuffer:B->X1h offset:0 atIndex:6]; [e setBuffer:B->X1l offset:0 atIndex:7];
        [e setBytes:a length:sizeof a atIndex:8]; [e dispatchThreads:MTLSizeMake(nn * 720, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }, reps);
    double t_l0 = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_lin(B, e, &B->t[0], nn, B->X1h, B->X1l, nil, nil, B->Y, 1, m.trunk, B->rs); }, reps);
    double t_l1 = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_lin(B, e, &B->t[1], nn, B->X1h, B->X1l, nil, nil, B->Y, 1, m.trunk, B->rs); }, reps);
    double t_ln = run(B, ^(id<MTLComputeCommandEncoder> e) {
        int nm[2] = {(int)nn, m.trunk}; [e setComputePipelineState:B->p_ln];
        [e setBuffer:B->Y offset:0 atIndex:0]; [e setBuffer:B->tn_g[0] offset:0 atIndex:1]; [e setBuffer:B->tn_b[0] offset:0 atIndex:2]; [e setBuffer:B->Tg offset:0 atIndex:3];
        [e setBuffer:B->X2h offset:0 atIndex:4]; [e setBuffer:B->X2l offset:0 atIndex:5]; [e setBuffer:B->rs offset:0 atIndex:6]; [e setBytes:nm length:sizeof nm atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake((nn + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }, reps);
    double t_hin = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_lin(B, e, &B->h_in[4], nn, B->X1h, B->X1l, B->X2h, B->X2l, nil, 7, m.head, B->rs); }, reps);
    double t_hmid = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_lin(B, e, &B->h_mid[4][0], nn, B->X1h, B->X1l, B->Zh, B->Zl, nil, 7, m.head, B->rs); }, reps);
    double t_hout = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_lin(B, e, &B->h_out[4], nn, B->Zh, B->Zl, nil, nil, B->lg, 0, B->h_out[4].out, B->rs); }, reps);
    double t_fq = run(B, ^(id<MTLComputeCommandEncoder> e) { enc_fq(B, e, B->lg, B->f1, nn * 36, 10); }, reps);
    double t_rs = run(B, ^(id<MTLComputeCommandEncoder> e) {
        int ra[4] = {(int)nn, 720, 713, 0}; [e setComputePipelineState:B->p_rs]; [e setBuffer:B->X1h offset:0 atIndex:0]; [e setBuffer:B->X1l offset:0 atIndex:1];
        [e setBuffer:B->rs offset:0 atIndex:2]; [e setBytes:ra length:sizeof ra atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((nn + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }, reps);
    printf("  rowsum (720 cols) %.2f ms\n", t_rs);
    double t_tinr = run(B, ^(id<MTLComputeCommandEncoder> e) {
        int a[4] = {(int)nn, 720, 0, 0}; [e setComputePipelineState:B->p_tinr];
        [e setBuffer:B->ctx offset:0 atIndex:0]; [e setBuffer:B->fl offset:0 atIndex:1]; [e setBuffer:B->qb offset:0 atIndex:2]; [e setBuffer:B->qa offset:0 atIndex:3];
        [e setBuffer:B->Tl offset:0 atIndex:4]; [e setBuffer:B->T2 offset:0 atIndex:5]; [e setBuffer:B->X1h offset:0 atIndex:6]; [e setBuffer:B->X1l offset:0 atIndex:7];
        [e setBuffer:B->rs offset:0 atIndex:8]; [e setBytes:a length:sizeof a atIndex:9];
        [e dispatchThreadgroups:MTLSizeMake(nn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; }, reps);
    printf("  trunk_in_rs (features + row sum, per-row threadgroups) %.2f ms  vs trunk_in + rowsum %.2f ms\n", t_tinr, t_tin + t_rs);
    double t_empty = run(B, ^(id<MTLComputeCommandEncoder> e) { }, reps);
    double fl0 = 2.0 * 4 * n * 720 * 256;
    printf("n = %lld\n  trunk_in %.2f ms\n  lin t0 (720->256) %.2f ms = %.2f TOPS (4 limb products, incl. rowsum)\n  lin t1 (256->256) %.2f ms\n  ln_gelu %.2f ms\n"
           "  lin h_in (456->128) %.2f ms\n  lin h_mid (128->128) %.2f ms\n  lin h_out g4 (128->360) %.2f ms\n  freqs g4 (%lld rows x 10) %.2f ms\n  empty command buffer %.3f ms\n",
           (long long)n, t_tin, t_l0, fl0 / t_l0 / 1e9, t_l1, t_ln, t_hin, t_hmid, t_hout, (long long)n * 36, t_fq, t_empty);
    return 0;
}
