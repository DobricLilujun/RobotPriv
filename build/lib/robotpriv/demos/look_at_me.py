from __future__ import annotations

from robotpriv.interaction.agent import Go2InteractionAgent


def run_look_at_me_demo(agent: Go2InteractionAgent) -> None:
    agent.command_loop()
