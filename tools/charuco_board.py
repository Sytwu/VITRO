"""Writes the board a capture stands on, as a PDF to print at its exact size.

    python tools/charuco_board.py A4 board.pdf

The board is a ChArUco board whose rows are left blank but for two at the top and two at the bottom: the container
stands there, with no texture under the glass. tools/capture_to_scene.py finds the scale and the up direction of a
capture from it. Every board carries different markers, so that several may lie in one scene. A4, A3 and B4 have 6 x 9
squares, and A4-fine has 10 x 15 smaller ones, for a blank part of 180 x 198 mm instead of A4's 180 x 150.
"""

import argparse

import cv2
import numpy as np
from PIL import Image

from vitro import HelpFormatter

DICTIONARY = cv2.aruco.DICT_5X5_250  # its first 100 markers are those of DICT_5X5_100, which A4 and A3 were made with
# width, height, square in mm, id of the first marker, columns (even), rows
PAGES = {
    "A4": (210, 297, 30, 0, 6, 9),
    "A3": (297, 420, 42, 27, 6, 9),
    "B4": (257, 364, 36, 54, 6, 9),  # JIS B4, the board fits ISO B4 too
    "A4-fine": (210, 297, 18, 81, 10, 15),
}
PIXELS_PER_MM = 20  # 508 dpi: every length above is a whole number of pixels


def marker_ids(page: str) -> np.ndarray:
    """The ids of the markers of the page's board, blank rows included."""
    _, _, _, first, columns, rows = PAGES[page]
    return np.arange(first, first + columns * rows // 2)


def board(page: str, unit: float = 1.0) -> cv2.aruco.CharucoBoard:
    """The board of the page, its lengths in millimetres times `unit`. A marker is two thirds of a square."""
    _, _, square, _, columns, rows = PAGES[page]
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY)
    return cv2.aruco.CharucoBoard((columns, rows), square * unit, square * unit * 2 / 3, dictionary, marker_ids(page))


def blank_rows(page: str) -> range:
    return range(2, PAGES[page][5] - 2)


def draw(page: str) -> np.ndarray:
    """The page with its board, PIXELS_PER_MM pixels a millimetre, as a uint8 image."""
    width, height, square, _, columns, rows = PAGES[page]
    blank = blank_rows(page)
    side = square * PIXELS_PER_MM
    image = board(page).generateImage((columns * side, rows * side))
    image[blank.start * side : blank.stop * side] = 255
    sheet = np.full((height * PIXELS_PER_MM, width * PIXELS_PER_MM), 255, np.uint8)
    top, left = (sheet.shape[0] - image.shape[0]) // 2, (sheet.shape[1] - image.shape[1]) // 2
    sheet[top : top + image.shape[0], left : left + image.shape[1]] = image
    return sheet


def read_back(sheet: np.ndarray, page: str) -> int:
    """Check that a drawn page shows the markers of its board at their size. Returns how many it shows."""
    _, _, square, first, columns, rows = PAGES[page]
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTIONARY))
    corners, ids, _ = detector.detectMarkers(sheet)
    per_row, blank = columns // 2, blank_rows(page)
    want = [first + per_row * row + i for row in range(rows) if row not in blank for i in range(per_row)]
    if ids is None or sorted(ids.flatten()) != want:
        raise RuntimeError(f"the {page} board does not read back as its markers")
    marker = np.mean([np.linalg.norm(c[0][0] - c[0][1]) for c in corners]) / PIXELS_PER_MM
    if abs(marker - square * 2 / 3) >= 0.1:
        raise RuntimeError(f"the markers of the {page} board are {marker:.2f} mm wide")
    return len(want)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=HelpFormatter)
    parser.add_argument("page", choices=PAGES)
    parser.add_argument("out", help="the PDF to write")
    args = parser.parse_args()

    sheet = draw(args.page)
    count = read_back(sheet, args.page)  # what is printed must read back as what was asked for
    Image.fromarray(sheet).convert("1").save(args.out, resolution=PIXELS_PER_MM * 25.4)
    square = PAGES[args.page][2]
    print(f"{args.out}: {args.page}, squares of {square} mm, {count} markers. Print it at 100%, not fit to the page.")


if __name__ == "__main__":
    main()
