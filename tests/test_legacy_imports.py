def test_legacy_import_alias():
    import mini_llm
    import petal

    assert mini_llm is petal


def test_legacy_submodule_import():
    from mini_llm.config import ROOT as LEGACY_ROOT
    from petal.config import ROOT

    assert LEGACY_ROOT == ROOT
