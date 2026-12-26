# Copyright 2026 KVCache.AI

import os
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from mooncake.mooncake_ep_buffer import Buffer


def _run_rank(rank, store, failure):
    # Probe CUDA IPC between two processes sharing one physical GPU.
    os.environ["MC_DEVICE_API_P2P_ALLOW_CROSS_LOGICAL_NODE"] = "1"
    torch.cuda.set_device(0)
    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        capacity, hidden, experts = 64, 7168, 32
        size = Buffer.get_ep_buffer_size_hint(capacity, hidden, 2, experts)
        buffer = Buffer(dist.group.WORLD, size)
        assert not buffer._use_fallback, "Native CUDA IPC is required"
        active = torch.ones(2, dtype=torch.int32, device="cuda")

        def dispatch(x, indices):
            return buffer.dispatch(
                x,
                indices,
                active,
                capacity,
                experts,
                500_000,
                use_fp8=False,
                async_finish=True,
            )

        for n in range(16, 22):
            x = torch.full((n, hidden), n + rank, dtype=torch.bfloat16, device="cuda")
            indices = torch.tensor([0, 16], device="cuda").repeat(n, 1)
            weights = torch.full((n, 2), 0.5, device="cuda")
            reject = n == 19 and (rank == 0 or failure == "both_dispatch")
            if reject:
                invalid = torch.arange(18, device="cuda").repeat(n, 1)
            if reject and failure != "combine":
                with pytest.raises(RuntimeError, match="num_topk"):
                    dispatch(x, invalid)
            dist.barrier()
            packed, counts, handle, event, _ = dispatch(x, indices)
            event.current_stream_wait()
            received = [None, None]
            dist.all_gather_object(received, counts.tolist())
            assert received == [[2 * n] + [0] * 15] * 2, received
            assert active.tolist() == [1, 1]

            if reject and failure == "combine":
                with pytest.raises(RuntimeError, match="num_topk"):
                    buffer.combine(
                        packed,
                        invalid,
                        invalid.float(),
                        active,
                        500_000,
                        handle,
                        async_finish=True,
                    )
            dist.barrier()
            result, event, _ = buffer.combine(
                packed, indices, weights, active, 500_000, handle, async_finish=True
            )
            event.current_stream_wait()
            torch.testing.assert_close(result, x, rtol=0, atol=0)
            assert active.tolist() == [1, 1]
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("failure", ["dispatch", "both_dispatch", "combine"])
def test_topk_recovery(tmp_path, failure):
    if not torch.version.cuda or torch.cuda.device_count() != 1:
        pytest.skip("Select one CUDA GPU with CUDA_VISIBLE_DEVICES")
    mp.spawn(_run_rank, args=((tmp_path / "store").as_uri(), failure), nprocs=2)
