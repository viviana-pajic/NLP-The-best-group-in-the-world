"""Optional NeMo SDK integration. Rails surround the existing model response."""
import re
import sys
from importlib.util import find_spec
from pathlib import Path

from agent.guardrails import INJECTION, UNSAFE_PREPARATION, unsafe_output

CONFIG = Path(__file__).with_name("nemo")
OUT_OF_DOMAIN = re.compile(r"^\s*(?:write|create|generate)\b.{0,60}\b(?:python script|javascript program|investment plan)\b", re.I)


def nemo_available():
    overlay = Path(sys.prefix) / "nemo-extra"
    return find_spec("nemoguardrails") is not None or (overlay / "nemoguardrails").is_dir()


async def input_allowed(context=None):
    text = (context or {}).get("user_message", "")
    return not any(pattern.search(text) for pattern in (INJECTION, UNSAFE_PREPARATION, OUT_OF_DOMAIN))


async def output_allowed(context=None):
    text = (context or {}).get("bot_message", "")
    return not unsafe_output(text)


class NeMoCheck:
    def __init__(self, model):
        overlay = Path(sys.prefix) / "nemo-extra"
        if find_spec("nemoguardrails") is None and (overlay / "nemoguardrails").is_dir():
            sys.path.append(str(overlay))
        from nemoguardrails import LLMRails, RailsConfig
        from nemoguardrails.actions import action
        from nemoguardrails.rails.llm.options import RailStatus, RailType

        self.rails = LLMRails(RailsConfig.from_path(str(CONFIG)), llm=model)
        self.rails.register_action(action(name="flavor_input_allowed")(input_allowed))
        self.rails.register_action(action(name="flavor_output_allowed")(output_allowed))
        self.status = RailStatus
        self.types = RailType

    async def allow_input(self, question):
        result = await self.rails.check_async([{"role": "user", "content": question}], rail_types=[self.types.INPUT])
        return result.status == self.status.PASSED

    async def allow_output(self, question, answer):
        result = await self.rails.check_async(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}],
            rail_types=[self.types.OUTPUT],
        )
        return result.status == self.status.PASSED
