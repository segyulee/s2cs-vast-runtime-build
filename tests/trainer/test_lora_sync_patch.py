from types import SimpleNamespace

import torch
from verl.utils.fsdp_utils import collect_merged_lora_params


class _FakeLoraLayer(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((2, 2), value))
        self.calls = 0

    def get_base_layer(self):
        return self

    def get_delta_weight(self, adapter_name: str):
        assert adapter_name == "default"
        self.calls += 1
        return torch.ones_like(self.weight)


class _FakePeftModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = _FakeLoraLayer(1.0)
        self.second = _FakeLoraLayer(2.0)
        self.base_model = SimpleNamespace(model=self)
        self.active_adapters = ["default"]


def test_merged_lora_sync_is_lazy_and_does_not_mutate_actor_weights():
    model = _FakePeftModel()
    iterator = collect_merged_lora_params(model)

    assert model.first.calls == 0
    assert model.second.calls == 0

    first_name, first_weight = next(iterator)
    assert first_name == "first.weight"
    assert model.first.calls == 1
    assert model.second.calls == 0
    assert torch.equal(first_weight, torch.full((2, 2), 2.0))
    assert torch.equal(model.first.weight, torch.full((2, 2), 1.0))

    second_name, second_weight = next(iterator)
    assert second_name == "second.weight"
    assert model.second.calls == 1
    assert torch.equal(second_weight, torch.full((2, 2), 3.0))
