"""Window lights that follow the sun, in any Kit app with this extension on.

envirogen.window_lights makes the lights (a grid of small coloured lights inside each stained-glass pane,
since RTX does not carry the sun through glass) and writes what they need. This keeps them right as the
sun moves (the environment extension's time of day, a sky switched, the sun light rotated or dimmed):

- each frame: the sun's direction and brightness (one transform), compared with the last: nothing more
  while the sun is still;
- when it has changed: every window's lights aimed along the sun's rays and set as bright as the sun
  times how squarely it meets the glass, or dark when the sun is behind the wall or down (plain trig:
  envirogen.window_lights.Follower), at most THROTTLE s apart while the sun moves, once more when it stops;
- written to the session layer: the scene file is never changed by it.

Anything going wrong turns it off for that stage with one warning; it never stops the app.
"""

import sys
import time
from pathlib import Path

import carb
import omni.ext
import omni.kit.app
import omni.usd


def _window_lights():
    """envirogen.window_lights: the envirogen this extension is part of (exts/<this>/<package>/ -> the repo),
    unless a working envirogen is importable already. (Kit's working directory may hold an `envirogen`
    folder that Python would take for an empty package: that one is put aside.)"""
    try:
        from envirogen import window_lights

        return window_lights
    except ImportError:
        pass
    for name in [n for n in sys.modules if n == "envirogen" or n.startswith("envirogen.")]:
        del sys.modules[name]
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from envirogen import window_lights

    return window_lights


class Extension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self._wl = _window_lights()
        self._ctx = omni.usd.get_context()
        self._follower, self._stage, self._off = None, None, False
        stream = omni.kit.app.get_app().get_update_event_stream()
        self._sub = stream.create_subscription_to_pop(self._on_update, name="envirogen.window_lights")

    def on_shutdown(self):
        self._sub = None
        self._follower = None

    def _on_update(self, _event):
        stage_id = self._ctx.get_stage_id()
        if not stage_id:
            self._follower, self._stage = None, None
            return
        if stage_id != self._stage:  # a stage opened: its windows, read once
            self._stage, self._off, self._follower = stage_id, False, None
            try:
                self._follower = self._wl.Follower(self._ctx.get_stage())
                if self._follower.windows:
                    lights = sum(len(w.lights) for w in self._follower.windows)
                    carb.log_info(f"envirogen.window_lights: {len(self._follower.windows)} windows, {lights} lights")
            except Exception as exc:  # never the app's problem
                self._off = True
                carb.log_warn(f"envirogen.window_lights: off for this stage: {exc}")
        if self._off or self._follower is None:
            return
        try:
            self._follower.tick(time.monotonic())
        except Exception as exc:
            self._off = True
            carb.log_warn(f"envirogen.window_lights: off for this stage: {exc}")
