"""Draw a proposed line as an SVG map, in the style of an MBTA map."""

import base64
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

from util import lineLength

BASEMAP_MARGIN_KM = 0.3  # data/basemap.png covers the tracts plus this margin

LINE_COLOR = "#FFC72C"
LINE_WIDTH = 8
STATION_RADIUS = 3.2
TERMINAL_RADIUS = 4.6
TERMINAL_END_RADIUS = 7.5
INK = "#1f2424"
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"

MARGIN = 32
MAP_SIZE = 490
CHAR_WIDTH = 7.6  # approximate px per subtitle character


def write_line_svg(path, tracts, line, score, score_label="person-hours/day saved",
                   neighborhoods=None, basemap=None):
    """Draw `line` over the extent of `tracts` and save it as an SVG at `path`."""
    neighborhoods = neighborhoods or {}
    min_x = min(tract.x for tract in tracts)
    max_x = max(tract.x for tract in tracts)
    min_y = min(tract.y for tract in tracts)
    max_y = max(tract.y for tract in tracts)
    scale = MAP_SIZE / max(max_x - min_x, max_y - min_y, 1)
    pad = BASEMAP_MARGIN_KM * scale
    map_width = (max_x - min_x) * scale + 2 * pad
    map_height = (max_y - min_y) * scale + 2 * pad
    width = map_width + 2 * MARGIN
    subtitle = textwrap.wrap(f"{score:,.0f} {score_label} · {lineLength(line):.2f} km of track",
                             int(map_width / CHAR_WIDTH))
    top = 66 + 20 * len(subtitle)
    height = top + map_height + 36

    def position(x, y):
        return MARGIN + pad + (x - min_x) * scale, top + pad + (max_y - y) * scale

    def label_side(index):
        """Unit vector to the right of the line's direction at a station."""
        before, after = line[max(0, index - 1)], line[min(len(line) - 1, index + 1)]
        dx, dy = after.x - before.x, before.y - after.y
        length = (dx * dx + dy * dy) ** 0.5 or 1.0
        return -dy / length, dx / length

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" role="img">',
        '<title>Proposed Boston subway line</title>',
        '<desc>North is up. The yellow line shows the proposed stations in order.</desc>',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    if basemap:
        picture = base64.b64encode(Path(basemap).read_bytes()).decode("ascii")
        elements.append(f'<image x="{MARGIN}" y="{top:.2f}" width="{map_width:.2f}" '
                        f'height="{map_height:.2f}" preserveAspectRatio="none" '
                        f'href="data:image/png;base64,{picture}"/>')
    elements += [
        f'<g font-family="{FONT}" fill="{INK}">',
        f'<text x="{MARGIN}" y="45" font-size="27" font-weight="700">Proposed Boston subway line</text>',
        *(f'<text x="{MARGIN}" y="{72 + 20 * i}" font-size="15">{escape(text)}</text>'
          for i, text in enumerate(subtitle)),
        f'<text x="{MARGIN + map_width - 8:.2f}" y="{top + 20:.2f}" font-size="13" '
        'text-anchor="end">↑ N</text>',
    ]
    if basemap:
        elements.append(f'<text x="{MARGIN}" y="{top + map_height + 22:.2f}" font-size="10" '
                        'fill="#6b7575">Basemap: U.S. Census Bureau TIGER/Line '
                        '(areal hydrography)</text>')
    points = " ".join("%.2f,%.2f" % position(s.x, s.y) for s in line)
    elements.append(f'<polyline points="{points}" fill="none" stroke="{LINE_COLOR}" '
                    f'stroke-width="{LINE_WIDTH}" stroke-linejoin="round" stroke-linecap="round"/>')

    for index, station in enumerate(line):
        x, y = position(station.x, station.y)
        terminal = index in (0, len(line) - 1)
        side_x, side_y = label_side(index)
        offset = (TERMINAL_END_RADIUS if terminal else LINE_WIDTH / 2) + 5
        if abs(side_x) >= 0.5:
            anchor = "start" if side_x > 0 else "end"
        else:  # center labels above or below so they don't run along the line
            anchor, offset = "middle", offset + 4
        elements.extend([
            f'<g><title>{index + 1}. {escape(station.name)} (#{station.id})</title>',
            *([f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{TERMINAL_END_RADIUS}" fill="{LINE_COLOR}"/>']
              if terminal else []),
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{TERMINAL_RADIUS if terminal else STATION_RADIUS}" '
            'fill="#fff"/>',
            f'<text x="{x + side_x * offset:.2f}" y="{y + side_y * offset:.2f}" '
            f'dominant-baseline="central" text-anchor="{anchor}" '
            f'font-size="{12 if terminal else 11}" font-weight="700" '
            'stroke="#fff" stroke-width="3.5" stroke-linejoin="round" paint-order="stroke">'
            f'{escape(neighborhoods.get(station.id) or station.name)}</text></g>',
        ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([*elements, "</g></svg>"]) + "\n", encoding="utf-8")
