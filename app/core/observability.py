from langfuse import Langfuse, observe
from app.config import settings

langfuse_client = None

if settings.langfuse_enabled:
    langfuse_client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )


def trace(name, as_type="span"):
    def decorator(func):
        if not settings.langfuse_enabled:
            return func

        return observe(
            name=name, as_type=as_type, capture_input=False, capture_output=False
        )(func)

    return decorator


def update_metadata(**metadata):

    if langfuse_client is not None:
        langfuse_client.update_current_span(metadata=metadata)


def shutdown_observability():
    if langfuse_client is not None:
        langfuse_client.shutdown()
        print("Langfuse shutdown completed")
