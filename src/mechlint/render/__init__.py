"""Pictures of the robot, for the human. Needs the ``[render]`` extra (matplotlib)."""

from mechlint.render.pose import (
    DEFAULT_FILENAME,
    RenderResult,
    RenderUnavailable,
    render_pose,
)

__all__ = ["DEFAULT_FILENAME", "RenderResult", "RenderUnavailable", "render_pose"]
