"""segment.py --progres: the lines read by the Segmentator app (no model run).

    segmentation/.venv/bin/python -I tests/test_segment_progress.py
"""

import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "segmentation"))
import segment  # noqa: E402


def lines(run):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run()
    return [json.loads(line[len("PROGRES "):]) for line in out.getvalue().splitlines() if line.startswith("PROGRES ")]


def test_silent_without_the_flag():
    progress = segment.Progress()
    assert lines(lambda: progress.step("lecture")) == []


def test_steps_and_tiles():
    progress = segment.Progress()
    progress.on = True

    def run():
        progress.step("lecture")
        progress.step("preparation")
        progress.start_tiles(4)
        for _ in range(4):
            progress.tile()
        progress.step("ecriture")
        progress.step("termine", remaining=0, sortie="/x_segmentation.seg.nrrd")
    got = lines(run)
    fractions = [line["fraction"] for line in got]
    assert fractions == sorted(fractions) and fractions[0] == 0 and fractions[-1] == 1, fractions
    tiles = [line for line in got if line["etape"] == "segmentation"]
    assert tiles[-1]["restant_s"] >= segment.AFTER_TILES_S        # what follows the tiles is still to come
    assert got[-1]["sortie"].endswith(".seg.nrrd")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
