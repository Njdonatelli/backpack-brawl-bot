"""MaaFramework Resource/Tasker wiring for the ranked-mode pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from maa.resource import Resource
from maa.tasker import Tasker

from backpack_brawl_bot.automation.actions import (
    BackpackMenuAction,
    BackpackShopTurnAction,
    BackpackStateRecognition,
)
from backpack_brawl_bot.automation.controller import MaaAdbController
from backpack_brawl_bot.models import Catalog
from backpack_brawl_bot.vision import BoardRecognizer, CalibrationConfig


@dataclass
class PipelineBundle:
    """Container holding an initialized Tasker, Resource, and registered handlers."""

    tasker: Tasker
    resource: Resource
    state_recognition: BackpackStateRecognition
    shop_action: BackpackShopTurnAction
    menu_action: BackpackMenuAction


def build_tasker(
    resource_dir: Path,
    controller: MaaAdbController,
    recognizer: BoardRecognizer,
    catalog: Catalog,
    calibration: CalibrationConfig,
) -> PipelineBundle:
    """Load MaaFramework resource bundle, register custom handlers, and bind Tasker."""
    resource = Resource()
    bundle_job = resource.post_bundle(resource_dir).wait()
    if not bundle_job.succeeded:
        raise RuntimeError(f"Failed to load MaaFramework resource bundle from {resource_dir}")

    state_recognition = BackpackStateRecognition(recognizer=recognizer)
    shop_action = BackpackShopTurnAction(
        recognizer=recognizer,
        catalog=catalog,
        calibration=calibration,
        controller=controller,
    )
    menu_action = BackpackMenuAction(
        calibration=calibration,
        controller=controller,
    )

    if not resource.register_custom_recognition("BackpackStateRecognition", state_recognition):
        raise RuntimeError("Failed to register BackpackStateRecognition")
    if not resource.register_custom_action("BackpackShopTurnAction", shop_action):
        raise RuntimeError("Failed to register BackpackShopTurnAction")
    if not resource.register_custom_action("BackpackMenuAction", menu_action):
        raise RuntimeError("Failed to register BackpackMenuAction")

    tasker = Tasker()
    if not tasker.bind(resource, controller.raw_controller):
        raise RuntimeError("Failed to bind Resource and AdbController to Tasker")

    return PipelineBundle(
        tasker=tasker,
        resource=resource,
        state_recognition=state_recognition,
        shop_action=shop_action,
        menu_action=menu_action,
    )
