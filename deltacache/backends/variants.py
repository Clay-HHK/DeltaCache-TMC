"""Plain-backend variants: partition counts K in {10, 20, 40} and a GraphSAGE backbone.

Partitioning, initialization, retraining and output functions are those of the
plain backend. Each K carries its own backend identity.
"""
from deltacache.execution import cold_prefix_pool as native
from deltacache.core.capabilities import plain_descriptor_for_shard_count


class ParameterizedPlainGraphEraserAdapter(native.common.PlainGraphEraserAdapter):
    def _configured_backend_descriptor(self, config):
        return plain_descriptor_for_shard_count(config.num_shards)


class SagePlainGraphEraserAdapter(native.common.PlainGraphEraserAdapter):
    """Cold-retrain GraphSAGE on the unchanged plain rule.

    Only the model architecture differs from the S20 plain backend; training reads no old model,
    so the cold-prefix candidates of DeltaCache apply unchanged. Cached GCN normalization is a
    no-op for SAGE layers."""

    def _configured_backend_descriptor(self, config):
        from deltacache.core.capabilities import D3_PLAIN_SAGE_BACKEND
        if getattr(config, 'model_arch', 'gcn') != 'sage':
            raise ValueError('The plain-SAGE adapter requires model_arch="sage"')
        return D3_PLAIN_SAGE_BACKEND
