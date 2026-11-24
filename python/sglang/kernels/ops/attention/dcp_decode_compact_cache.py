"""Reuse immutable SWA/C128 compaction within one ordered decode forward.

Indexer-owned C1/C2/C4 tables must never use this cache. Advancing to a
new forward (layer order restarts), metadata, shape or capture context
invalidates entries. CUDA graph capture records the first producer once;
replay executes that producer every time with the current input buffers.
"""
class DCPDecodeCompactCache:
    def __init__(self):
        self.context = None
        self.last_layer = None
        self.entries = {}

    def begin_layer(self, layer_id, metadata, capture):
        context = (id(metadata), capture)
        if context != self.context or self.last_layer is None or layer_id <= self.last_layer:
            self.entries.clear()
        self.context = context
        self.last_layer = layer_id

    @staticmethod
    def tensor_key(tensor):
        if tensor is None:
            return None
        return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device)

    def compact_pair(self, ratio, swa, swa_lengths, extra, extra_lengths,
                     swa_shards, extra_shards, rank, compute):
        if ratio != 128:
            return compute(swa, swa_lengths, extra, extra_lengths,
                           swa_shards, extra_shards, rank)
        key = (ratio, swa_shards, extra_shards, rank,
               *(self.tensor_key(t) for t in (swa, swa_lengths, extra, extra_lengths)))
        if key not in self.entries:
            self.entries[key] = compute(swa, swa_lengths, extra, extra_lengths,
                                        swa_shards, extra_shards, rank)
        return self.entries[key]
