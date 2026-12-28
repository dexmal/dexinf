"""Model-dispatched deployment bundle assembly."""

from dexinf.models.registry import get_adapter


def assemble_candidate_bundle(source, result):
    return get_adapter(source.definition["family"]).call("assemble_bundle", source, result)
