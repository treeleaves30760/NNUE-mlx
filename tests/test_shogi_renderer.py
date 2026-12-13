"""Board markings should not depend on the player's orientation."""

from unittest.mock import patch

import pygame
import pytest

from src.gui.shogi_gui import ShogiRenderer
from src.gui.themes import DEFAULT_SHOGI_THEME


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("size", [20, 37])
def test_hoshi_are_at_the_four_interior_thirds(flipped, size):
    # No piece fonts or display are needed to draw the bare board.
    with patch("src.gui.shogi_gui.PieceRenderer"):
        renderer = ShogiRenderer(DEFAULT_SHOGI_THEME, square_size=size)
    renderer.set_flipped(flipped)
    board = pygame.Surface((size * 9, size * 9))
    with patch.object(pygame.draw, "circle") as draw:
        renderer._draw_squares(board)
    centers = [call.args[2] for call in draw.call_args_list]
    assert len(centers) == 4
    assert set(centers) == {(x * size, y * size) for x in (3, 6) for y in (3, 6)}
