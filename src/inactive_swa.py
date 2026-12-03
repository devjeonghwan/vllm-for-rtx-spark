"""Omit DFlash-private pages while native MTP exclusively owns a drained worker."""

PRIVATE = {f"model.layers.{i}.self_attn.attn" for i in range(48, 53)}
NATIVE = {
    "mtp.layers.48.self_attn.attn",
    "mtp.layers.48.self_attn.indexer.compressed_key_cache",
    "mtp.layers.48.self_attn.indexer.raw_key_cache",
}
GROUP = 6


def _check_plan(config, owner):
    groups = config.kv_cache_groups
    if owner not in ("mtp", "dflash"):
        raise ValueError(f"Unknown dual owner {owner!r}")
    if (config.num_blocks != 129 or len(groups) != 7 or set(groups[GROUP].layer_names) != PRIVATE
            or any(PRIVATE.intersection(g.layer_names) for g in groups[:GROUP])
            or set.union(*(NATIVE.intersection(g.layer_names) for g in groups[4:6])) != NATIVE
            or any(NATIVE.intersection(g.layer_names) for g in groups[:4])
            or not all(g.is_eagle_group for g in groups[4:6])):
        raise ValueError("Unrecognized 129-block dual KV plan or private proposer layers")


def _project(coordinator, original, owner, cross_manager):
    managers, lookups, flags = original
    source = managers[GROUP]
    pool = coordinator.block_pool
    if (source.retains_longer_hit or coordinator.full_attention_group_id == GROUP
            or not {4, 5} <= flags or not managers[5].use_eagle
            or pool.num_gpu_blocks - pool.get_num_free_blocks() != 1
            or any(m.block_pool is not pool or any(m.req_to_blocks.values()) or m.num_cached_block
                   or m._partial_hit_reqs or m._pending_cow_copies or m.new_block_ids
                   or m._pending_boundary_state_offloads for m in (*managers, *coordinator.single_type_managers))):
        raise ValueError("Owner switch requires a drained pool with only the reserved null page")
    if owner == "dflash":
        return original

    class InactivePrivateManager(cross_manager):
        def get_num_blocks_to_allocate(self, *args, **kwargs):
            return 0

        def allocate_new_blocks(self, *args, **kwargs):
            return []

    empty = InactivePrivateManager(kv_cache_spec=source.kv_cache_spec, block_pool=pool, enable_caching=False,
                                   kv_cache_group_id=GROUP, scheduler_block_size=coordinator.scheduler_block_size)
    selected = tuple(empty if i == GROUP else manager for i, manager in enumerate(managers))
    active = [group._replace(group_ids=ids) for group in lookups
              if (ids := [i for i in group.group_ids if i != GROUP])]
    before = {i for group in lookups for i in group.group_ids}
    after = {i for group in active for i in group.group_ids}
    if GROUP not in before or after != before - {GROUP} or not any(g.use_eagle and 5 in g.group_ids for g in active):
        raise ValueError("Prefix lookup lost a participating native group")
    return selected, active, flags - {GROUP}


def core_switch(scheduler, owner):
    """Called by the serialized admission hook after draining and resetting prefix state."""
    from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager, SlidingWindowManager

    coord = scheduler.kv_cache_manager.coordinator
    _check_plan(coord.kv_cache_config, owner)
    if not hasattr(coord, "_dual_original_private_swa"):
        if not isinstance(coord.single_type_managers[GROUP], SlidingWindowManager):
            raise ValueError("Expected the physical SWA group before the first owner switch")
        coord._dual_original_private_swa = (coord.single_type_managers, coord.attention_groups, coord.eagle_group_ids)
    selected = _project(coord, coord._dual_original_private_swa, owner, CrossAttentionManager)
    coord.single_type_managers, coord.attention_groups, coord.eagle_group_ids = selected


def worker_switch(runner, owner):
    """Called at a drained worker handoff, after capture, with no scheduled batch."""
    import torch

    _check_plan(runner.kv_cache_config, owner)
    tables = runner.block_tables
    if (set(runner._cohort_dflash.draft_attn_layer_names) != PRIVATE
            or set(runner._cohort_mtp.draft_attn_layer_names) != NATIVE
            or len(tables.block_tables) != 7 or not tables._slot_mapping_enabled[GROUP]
            or runner.execute_model_state is not None or runner.req_states.req_id_to_index):
        raise ValueError("Expected original worker tables, no active requests and both proposer templates")
    skip = owner == "mtp"
    with torch.inference_mode():
        if skip or getattr(tables, "_dual_private_swa_inactive", False):
            tables.block_tables[GROUP].gpu.zero_()
            tables.input_block_tables[GROUP].zero_()
            tables.num_blocks.np[GROUP, :] = 0
            tables.num_blocks.copy_to_uva()
            tables.slot_mapping_enabled[GROUP] = not skip
        tables._dual_private_swa_inactive = skip
        torch.cuda.synchronize(runner.device)
