import importlib


def _import_optional(module_name: str, builder_name: str, alias: str) -> None:
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError:
        return
    globals()[alias] = getattr(module, builder_name)


_import_optional("src.fdd.models.cnn1d", "build_cnn1d", "_build_cnn1d")
_import_optional("src.fdd.models.conv_patch_transformer", "build_conv_patch_transformer", "_build_conv_patch_transformer")
_import_optional("src.fdd.models.lstm", "build_lstm", "_build_lstm")
_import_optional("src.fdd.models.temporal_frequency_gcn", "build_temporal_frequency_gcn", "_build_temporal_frequency_gcn")
_import_optional("src.fdd.models.transformer", "build_transformer", "_build_transformer")


from src.fdd.models.registry import build_model, list_models

__all__ = ["build_model", "list_models"]
