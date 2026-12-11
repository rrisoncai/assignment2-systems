import tempfile
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cs336_systems.sharded_optimizer import ShardedOptimizer


def worker(rank, store):
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    dist.init_process_group('nccl', init_method=store, rank=rank, world_size=2)
    try:
        params = [torch.nn.Parameter(torch.ones(2, device=device)) for _ in range(3)]
        refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
        optimizer = ShardedOptimizer([params[0]], torch.optim.SGD, lr=0.1, momentum=0.9)
        reference = torch.optim.SGD([refs[0]], lr=0.1, momentum=0.9)
        assert (optimizer.local_optimizer is None) == (rank == 1)
        for i in range(1, 3):
            options = {'lr': 0.1 * (i + 1)}
            optimizer.add_param_group({'params': [params[i]], **options})
            reference.add_param_group({'params': [refs[i]], **options})
        for step in range(5):
            optimizer.zero_grad()
            reference.zero_grad()
            assert all(p.grad is None for p in params)
            for p, q in zip(params, refs):
                p.grad = torch.ones_like(p) * (step + 1)
                q.grad = p.grad.clone()
            optimizer.step()
            reference.step()
            for p, q in zip(params, refs):
                torch.testing.assert_close(p, q)
        assert set(optimizer.local_optimizer.state) == {
            p for p in params if optimizer.param_to_rank[p] == rank
        }
        if rank == 0:
            print('PASS: added groups, initially empty rank, group learning rates, momentum state, full zero_grad, broadcasts', flush=True)

        from cs336_basics.optimizer import AdamW
        bf16_params = [torch.nn.Parameter(torch.ones(size, device=device, dtype=torch.bfloat16)) for size in (8, 4, 2)]
        bf16_refs = [torch.nn.Parameter(p.detach().clone()) for p in bf16_params]
        sharded = ShardedOptimizer(bf16_params, AdamW)
        reference = AdamW(bf16_refs)
        for step in range(5):
            for p, q in zip(bf16_params, bf16_refs):
                p.grad = torch.ones_like(p) * (step + 1)
                q.grad = p.grad.clone()
            sharded.step()
            reference.step()
            for p, q in zip(bf16_params, bf16_refs):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
        if rank == 0:
            print('PASS: BF16 custom AdamW matches unsharded reference exactly for 5 updates on both GPUs', flush=True)

        # A closure should execute even on a rank with no owned parameters.
        p = torch.nn.Parameter(torch.ones(1, device=device))
        optimizer = ShardedOptimizer([p], torch.optim.SGD, lr=0.1)
        calls = 0
        def closure():
            nonlocal calls
            calls += 1
            optimizer.zero_grad()
            loss = p.square().sum()
            loss.backward()
            return loss
        with torch.no_grad():
            loss = optimizer.step(closure)
        assert calls == 1
        assert loss is not None
        torch.testing.assert_close(loss.detach(), torch.tensor(1.0, device=device))
        torch.testing.assert_close(p.detach(), torch.tensor([0.8], device=device))
        observations = [None, None]
        dist.all_gather_object(observations, {'rank': rank, 'closure_calls': calls, 'returned_loss': loss is not None})
        if rank == 0:
            print('Empty-rank closure check:', observations, flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(worker, args=(Path(directory, 'store').as_uri(),), nprocs=2, join=True)
