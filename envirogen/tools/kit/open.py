"""Run inside Isaac Sim (isaac-sim.sh --exec open.py): open the stage ENVIROGEN_USD names and, if
ENVIROGEN_SKY names a dynamic sky, add it through omni.kit.environment.core as its Environment
window would. Merges trenchgen's and forestgen's isaac_open.py."""

import asyncio
import os

import carb
import omni.kit.app
import omni.usd


async def main():
    await omni.usd.get_context().open_stage_async(os.environ["ENVIROGEN_USD"])
    sky = os.environ.get("ENVIROGEN_SKY", "")
    if not sky:
        return
    try:
        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
            "omni.kit.environment.core", True
        )
        from omni.kit.environment.core.actions import import_environment
        from omni.kit.environment.core.constants import SkyType

        import_environment(SkyType.DYNAMIC, sky)
    except Exception as e:  # no environment extension: the stage still opens
        carb.log_warn(f"envirogen: could not add the sky {sky}: {e}")


asyncio.ensure_future(main())
