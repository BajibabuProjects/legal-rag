class ApplicationError(Exception):

    def __init__(self, message: str, code: str, status_code: int = 500):
        super().__init__(message)

        self.message = message
        self.code = code
        self.status_code = status_code


class RetrievalError(ApplicationError):

    def __init__(self):
        super().__init__(
            message="Document retrieval is temporarily unavailable",
            code="RETRIEVAL_ERROR",
            status_code=503,
        )


class GenerationError(ApplicationError):

    def __init__(self):
        super().__init__(
            message="Answer generation failed", code="GENERATION_ERROR", status_code=502
        )


class ServiceTimeoutError(ApplicationError):

    def __init__(self):
        super().__init__(
            message="The upstream service timed out",
            code="SERVICE_TIMEOUT",
            status_code=504,
        )
