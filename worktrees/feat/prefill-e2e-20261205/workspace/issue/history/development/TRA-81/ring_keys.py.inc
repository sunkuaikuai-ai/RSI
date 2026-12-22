def _local_pcp_ring_keys(packet, num_rows, capacity):
    layout, block_table, block_counts = packet
    ends, lengths, requests = layout.packed_ring_descriptors(num_rows).unbind(dim=1)
    request_slots = layout.request_indices.index_select(0, requests)
    blocks = block_table[:, 0].index_select(0, request_slots).long()
    has_block = (blocks != 0) & (block_counts.index_select(0, request_slots) > 0)
    offsets = torch.arange(-capacity, 0, device=ends.device)
    global_indices = (ends[:, None] + offsets).clamp_min_(0)
    positions = layout.positions[global_indices]
    valid = (lengths[:, None] + offsets >= 0) & has_block[:, None]
    return torch.where(valid, (blocks[:, None] << 32) | positions, -1).flatten()


