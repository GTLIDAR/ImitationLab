"""Storage and CUDA graph parity for SequenceReplay's mapped fields."""

import pytest
import torch

from imitationlab.algorithms.common.model_based.replay import SequenceReplay


def test_host_mapped_replay_requires_cuda() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        SequenceReplay(2, 5, 4, 3, 0, torch.device("cpu"), host_mapped=True)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA host mapping")
@pytest.mark.parametrize("context_dim", [0, 7])
def test_host_mapped_replay_graph_across_wrap(context_dim: int) -> None:
    device = torch.device("cuda")
    env = torch.arange(2, device=device)

    def ring(mapped: bool) -> SequenceReplay:
        replay = SequenceReplay(
            2,
            5,
            4,
            3,
            context_dim,
            device,
            host_mapped=mapped,
            terminal_states=True,
        )
        replay.use_device_head(fill=True)
        return replay

    resident, mapped = ring(False), ring(True)
    host = mapped._host_mapping.host
    fields = (mapped.prev_action, mapped.policy_action, mapped.context)
    assert host.numel() == sum(field.numel() for field in fields)
    for field in fields:
        assert field.is_contiguous()
        assert field.untyped_storage().data_ptr() == host.data_ptr()
        assert field.device == mapped.state.device
        assert field.dtype == mapped.state.dtype

    def read(replay: SequenceReplay):
        latest = replay.steps_t - 1 + torch.zeros_like(env)
        return replay.window(latest - 2, env, 3), replay.history(latest, env, 3)

    graph = torch.cuda.CUDAGraph()
    for step in range(13):
        action = torch.arange(6, device=device).view(2, 3).float() + 10 * step
        for replay in (resident, mapped):
            replay.add(
                action.new_full((2, 4), step),
                action,
                -action,
                action.new_full((2, context_dim), step + 1),
                env,
                env + step,
                (env + step) % 4,
                env == 1,
                policy_action=action + 0.5 if step % 2 else None,
            )
        if step < 2:
            continue
        if step == 2:
            read(mapped)
            with torch.cuda.graph(graph):
                captured = read(mapped)
        graph.replay()
        torch.testing.assert_close(captured, read(resident), rtol=0, atol=0)
    graph.reset()
    expected = torch.cat(
        [
            v.flatten()
            for v in (
                resident.prev_action,
                resident.policy_action,
                resident.context,
            )
        ]
    ).cpu()
    assert torch.equal(host, expected)
