"""Protect captured projections whose packed weights are built after model loading."""


def require_live_update_support(model, target=None):
    """Reject before an iterator, checkpoint reload or transfer can change any tensor.

    A draft update can reach a target weight by a shared head or embedding.
    Storage identity also covers distinct Parameters viewing the same allocation.
    """
    if model is None:
        return
    protected = {
        layer._rtx_static_weight_projection for layer in model.modules()
        if getattr(layer, "_rtx_static_weight_projection", None)
    }
    if not protected and target is not None and target is not model:
        sources = {}
        for layer in target.modules():
            name = getattr(layer, "_rtx_static_weight_projection", None)
            if name:
                for param in layer.parameters(recurse=False):
                    if param.numel() and not param.is_meta:
                        sources[(param.device, param.untyped_storage().data_ptr())] = name
        if sources:
            for param in model.parameters():
                if param.numel() and not param.is_meta:
                    name = sources.get((param.device, param.untyped_storage().data_ptr()))
                    if name:
                        protected.add(name)
    if protected:
        options = ", ".join(sorted(protected))
        raise RuntimeError(f"Live weight updates with {options} require restarting the engine "
                           "with the new weights so it can rebuild the packed projections.")
