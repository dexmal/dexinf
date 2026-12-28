"""SnapFlow training tools; importing this entry point does not import Torch."""


def run_distillation(source, recipe, data, run_dir, **kwargs):
    from dexinf.models import resolve_model
    from dexinf.models.registry import get_adapter

    source = source if hasattr(source, "definition") else resolve_model(source)
    adapter = get_adapter(source.definition["family"])
    adapter.require("distill", model_id=source.definition.get("model_id"))
    adapter.require("distill", **adapter.call("training_selection", source))
    return adapter.call("distill", source, recipe, data, run_dir, **kwargs)


def select_checkpoint(
    run_dir,
    selection_records,
    confirmation_record,
    baseline_record,
    out=None,
    protocol=None,
    through_step=None,
    candidate_steps=None,
):
    from .selection import select_checkpoint as select

    return select(
        run_dir,
        selection_records,
        confirmation_record,
        baseline_record,
        out,
        protocol=protocol,
        through_step=through_step,
        candidate_steps=candidate_steps,
    )


def export_selected(selection, out):
    from .selection import export_selected as export

    return export(selection, out)


__all__ = ["run_distillation", "select_checkpoint", "export_selected"]
