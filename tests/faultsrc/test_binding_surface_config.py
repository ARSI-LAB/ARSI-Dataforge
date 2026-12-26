"""Native-only packages must declare a native binding surface at publish time.

The Gym synth_env server pins its execution surface via binding_digest; a
surface-neutral faultsrc package never executes office/dynamics code, so its
generated config.yaml must scope the pin to the native answer path.
"""

from __future__ import annotations

from data_designer.integrations.gym import env_publish
from data_designer.pipelines.envsynth import gym_contract


def test_benchmark_config_emits_native_binding_surface():
    config = gym_contract.benchmark_config(
        "synth-x",
        data_name="synth-x.jsonl",
        prompt_name="synth-x",
        binding_surface="native",
    )
    node = config["synth_env"]["resources_servers"]["synth_env"]
    assert node["binding_surface"] == "native"


def test_benchmark_config_default_keeps_full_surface():
    config = gym_contract.benchmark_config(
        "synth-x", data_name="synth-x.jsonl", prompt_name="synth-x"
    )
    assert "synth_env" not in config


def test_public_faultsrc_manifest_selects_native_surface():
    assert env_publish._binding_surface_for(
        {"profile": "neutral", "result_contract": "faultsrc-diagnosis-v1"}
    ) == "native"
    assert (
        env_publish._binding_surface_for(
            {"profile": "neutral", "result_contract": "another-result-contract"}
        )
        is None
    )
    assert env_publish._binding_surface_for({"profile": "terminal"}) is None
    assert env_publish._binding_surface_for({"profile": "neutral"}) is None
