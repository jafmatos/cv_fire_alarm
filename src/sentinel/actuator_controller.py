import traceback
from collections.abc import Callable

import requests

from sentinel.logger import Logger


class ActuatorController:
    actuator_activate_url: str
    actuator_deactivate_url: str
    on_exception: Callable[[Exception], None] | None
    logger: Logger | None


    def __init__(
        self,
        actuator_activate_url: str,
        actuator_deactivate_url: str,
        on_exception: Callable[[Exception], None] | None = None,
        logger: Logger | None = None
    ):
        self.actuator_activate_url = actuator_activate_url
        self.actuator_deactivate_url = actuator_deactivate_url
        self.on_exception = on_exception
        self.logger = logger

    def activate(self):
        try:
            requests.get(self.actuator_activate_url, timeout=5)

            if self.logger is not None: self.logger.info("Pedido de ativação enviado com sucesso")
        except Exception as exception:
            if self.logger is not None: self.logger.error(traceback.format_exc())
            if self.on_exception is not None: self.on_exception(exception)


    def deactivate(self):
        try:
            requests.get(self.actuator_deactivate_url, timeout=5)

            if self.logger is not None: self.logger.info("Pedido de desativação enviado com sucesso")
        except Exception as exception:
            if self.logger is not None: self.logger.error(traceback.format_exc())
            if self.on_exception is not None: self.on_exception(exception)
