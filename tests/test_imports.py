import importlib

import pytest

MODULES = [
    "petal.checkpoints",
    "petal.chat",
    "petal.config",
    "petal.configuration_petal_llm",
    "petal.export",
    "petal.heldout",
    "petal.identity",
    "petal.math_data",
    "petal.midtrain",
    "petal.model",
    "petal.modeling_petal_llm",
    "petal.prep",
    "petal.pretrain",
    "petal.prompt",
    "petal.sft",
    "petal.system_prompts",
    "petal.teacher",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
