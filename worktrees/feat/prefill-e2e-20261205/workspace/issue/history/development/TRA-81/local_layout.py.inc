class _PCPMetadataLayout:
    """The exact rank-major row layout for one eager prefill metadata build."""

    def __init__(self, local_positions, global_batch, gather_idx, live_rows, segments):
        self.local_positions = local_positions
        self.positions = global_batch.positions
        self.request_indices = global_batch.idx_mapping
        self.gather_idx = gather_idx
        self.live_rows = live_rows
        self.segments = segments
        self.cache_positions = None
        self.ring_descriptors = {}

    def packed_ring_descriptors(self, num_rows):
        if num_rows not in self.ring_descriptors:
            # Each descriptor is (global end row, chunk length, global request
            # ordinal). A zero length denotes a compacted/padded chunk row.
            descriptors = np.zeros((len(self.segments) * num_rows, 3), dtype=np.int64)
            for rank, segments in enumerate(self.segments):
                for chunk, segment in enumerate(segments):
                    descriptors[rank * num_rows + chunk] = (
                        segment.global_batch_slice.stop,
                        segment.num_tokens,
                        segment.global_batch_req_idx,
                    )
            self.ring_descriptors[num_rows] = async_tensor_h2d(
                descriptors, device=self.positions.device
            )
        return self.ring_descriptors[num_rows]


def _set_local_pcp_metadata_layout(manager, batch, block_tables):
    segments = getattr(batch, "_local_pcp_metadata_segments", None)
    if segments is None or batch is not manager._local_batch:
        return
    layout = _PCPMetadataLayout(
        batch.positions, manager.global_batch, manager._padded_gather_idx,
        manager._gathered_kv_write_mask, segments,
    )
    # These are fresh forward-pass views. Keep the layout off persistent
    # tensors so dummy, draft and replay calls can never inherit a prior step.
    tables = manager._block_tables
    counts = tables.num_blocks.gpu
    for group, table in enumerate(block_tables):
        table._local_pcp_metadata = (layout, tables.block_tables[group].gpu, counts[group])
