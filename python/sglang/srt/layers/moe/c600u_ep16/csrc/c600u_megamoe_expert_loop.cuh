// Included in the kernel so MXCC retains the original register lifetimes.
// All three variants warm up W13 before interleaving W2.
#if MEGAMOE_MCTLASS_SHARED
    const int warmup = l1_warmup(c.pool_blocks, routed_ctas() - kDispatchCtas);
#else
    const int warmup = l1_warmup(c.pool_blocks, gridDim.x - kDispatchCtas);
#endif
    bool l1_pending = true;
    auto issue_l1 = [&]() {
        const Task task = claim<kLinear1Tiles>(b, &c.linear1, shared_task);
        l1_pending = task.block >= 0;
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_SEGMENTED
        assisted_up += l1_pending;
#endif
        return !l1_pending || linear1(b, task, storage, poll, ok, rows);
    };
    for (int step = 0; step < warmup && l1_pending; ++step)
        if (!issue_l1())
            return;
    while (true) {
        const Task task = claim<kLinear2Tiles>(b, &c.linear2, shared_task);
        if (task.block < 0)
            break;
#if MEGAMOE_MCTLASS_SHARED && !MEGAMOE_MCTLASS_SEGMENTED
        ++assisted_down;
#endif
        if (!linear2(b, task, storage, poll, epoch, ok, rows))
            return;
        if (l1_pending && !issue_l1())
            return;
    }
