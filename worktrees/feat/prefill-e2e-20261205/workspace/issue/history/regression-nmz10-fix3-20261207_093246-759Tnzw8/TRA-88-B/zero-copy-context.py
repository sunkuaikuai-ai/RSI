from contextvars import ContextVar

ZERO_COPY_ROOT = ContextVar('hcu_mla_prefill_zero_copy_root', default=None)
