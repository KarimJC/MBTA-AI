"""Render a proposed alignment in the tract data's east/north coordinates."""

from xml.sax.saxutils import escape

from util import lineLength


def write_line_svg(path, tracts, line, score, score_label="person-hours/day saved",
                   neighborhoods=None):
    """
    Draw `line` over all `tracts` and save it as an SVG at `path`.

      neighborhoods: optional dict tract id -> neighborhood name. When given,
                     the station list shows it after each station's number.
    """
    neighborhoods = neighborhoods or {}

    def station_label(number, station):
        place = neighborhoods.get(station.id)
        prefix = f"{number}. {place} · " if place else f"{number}. "
        return f"{prefix}{station.name} (#{station.id})"

    min_x = min(tract.x for tract in tracts)
    max_x = max(tract.x for tract in tracts)
    min_y = min(tract.y for tract in tracts)
    max_y = max(tract.y for tract in tracts)
    scale = 490 / max(max_x - min_x, max_y - min_y, 1)
    height = max(640, 160 + 26 * len(line))
    # Widen the image so the longest station label fits (about 8 px per character).
    width = max(920, 600 + 8 * max((len(station_label(n, s)) for n, s in enumerate(line, 1)),
                                   default=0))

    def position(tract):
        return 38 + (tract.x - min_x) * scale, 100 + (max_y - tract.y) * scale

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        '<title>Proposed Boston subway line</title>',
        '<desc>North is up. Gray dots mark candidate tracts. The numbered line shows station order.</desc>',
        '<rect width="100%" height="100%" fill="#f7f6f0"/>',
        '<g font-family="system-ui, sans-serif" fill="#202b2b">',
        '<text x="32" y="45" font-size="27" font-weight="700">Proposed Boston subway line</text>',
        f'<text x="32" y="72" font-size="15">{score:,.0f} {escape(score_label)}'
        f' · {lineLength(line):.2f} km straight-line length</text>',
        '<text x="528" y="100" font-size="13">↑ N</text>',
        '<text x="32" y="620" font-size="13">Gray dots show candidate census tracts</text>',
        '<text x="570" y="110" font-size="18" font-weight="700">Station order</text>',
    ]
    for tract in tracts:
        x, y = position(tract)
        elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.4" fill="#879494"/>')
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in map(position, line))
    elements.append(
        f'<polyline points="{points}" fill="none" stroke="#933657" stroke-width="5" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for number, station in enumerate(line, 1):
        x, y = position(station)
        name = escape(station_label(number, station))
        elements.extend([
            f'<g><title>{name}</title>',
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="9" fill="#fff" stroke="#933657" stroke-width="2"/>',
            f'<text x="{x:.2f}" y="{y:.2f}" dominant-baseline="central" text-anchor="middle" '
            f'font-size="9" font-weight="700">{number}</text></g>',
            f'<text x="570" y="{115 + 26 * number}" font-size="14">{name}</text>',
        ])
    path.parent.mkdir(parents=True, exist_ok=True)  # e.g. create output/ on first run
    path.write_text("\n".join([*elements, "</g></svg>"]) + "\n", encoding="utf-8")
