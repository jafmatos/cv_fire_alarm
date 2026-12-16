import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import requests

from sentinel.logger import Logger


class ActivationController:
    activation_url: str
    deactivation_url: str
    max_workers: int
    request_timeout: float
    on_exception: Callable[[Exception], None] | None
    logger: Logger | None
    _thread_pool_executor: ThreadPoolExecutor

    def __init__(
        self,
        activation_url: str,
        deactivation_url: str,
        max_workers: int,
        request_timeout: float,
        on_exception: Callable[[Exception], None] | None = None,
        logger: Logger | None = None,
    ):
        self.activation_url = activation_url
        self.deactivation_url = deactivation_url
        self.request_timeout = request_timeout
        self.on_exception = on_exception
        self.logger = logger
        self._thread_pool_executor = ThreadPoolExecutor(max_workers=max_workers)

    def _handle_request(self, url: str):
        try:
            response = requests.get(url, timeout=self.request_timeout)

            response.raise_for_status()

            if self.logger is not None:
                self.logger.info("Requisição enviada com sucesso")

        except Exception as exception:
            if self.logger is not None:
                self.logger.error(traceback.format_exc())
            if self.on_exception is not None:
                self.on_exception(exception)

    def _send_request(self, url: str):
        self._thread_pool_executor.submit(self._handle_request, url)

    def activate(self):
        self._send_request(self.activation_url)

    def deactivate(self):
        self._send_request(self.deactivation_url)

    def clear(self):
        self._thread_pool_executor.shutdown(wait=False)
