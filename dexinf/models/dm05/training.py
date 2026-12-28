"""DM05 training entry contracts, checked before importing Torch."""

from dexinf.artifacts import ArtifactError


def selection(source):
    mode = source.definition.get("sampling", {}).get("method")
    return {
        "model_id": source.definition.get("model_id"),
        "variant": "snapflow1" if mode == "snapflow1" else "base",
    }


def validate_recipe(source, name, recipe):
    from dexinf.models.registry import get_adapter

    if name in get_adapter("dm05").recipe_resources and name.split("/")[0] != source.model_id:
        raise ArtifactError("Distillation recipe belongs to another model")


def run(source, recipe, data, run_dir, **kwargs):
    from dexinf.distill.runner import run_distillation

    return run_distillation(source, recipe, data, run_dir, **kwargs)


def prepare(source, **kwargs):
    from dexinf.distill.opendm_data import create_raw_manifest

    return create_raw_manifest(source, **kwargs)
