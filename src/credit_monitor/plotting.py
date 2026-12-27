from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine

INK = "#191919"
MUTED_INK = "#666666"
GRID = "#e6e6e6"
NEUTRAL_MARK = "#b3b3b3"
BLUE = "#257de0"
ORANGE = "#f47230"
SHADE = "#efefef"


def new_figure(width: float, height: float) -> Figure:
    figure = Figure(figsize=(width, height))
    FigureCanvasAgg(figure)
    return figure


def add_title(figure: Figure, title: str, subtitle: str) -> None:
    height = figure.get_figheight()
    top = 1 - (0.95 + 0.2 * subtitle.count("\n")) / height
    figure.set_layout_engine(
        ConstrainedLayoutEngine(rect=(0.01, 0.01, 0.96, top - 0.01), h_pad=0.1, w_pad=0.12)
    )
    figure.text(0.02, 1 - 0.18 / height, title, fontsize=15, weight="bold", color=INK, va="top")
    figure.text(0.02, 1 - 0.52 / height, subtitle, fontsize=10, color=MUTED_INK, va="top")


def add_panel_title(axis: Axes, name: str, unit: str | None) -> None:
    axis.set_title(name, loc="left", fontsize=11, weight="bold", color=INK)
    if unit is not None:
        axis.set_title(unit, loc="right", fontsize=9, color=MUTED_INK)


def style_axis(axis: Axes) -> None:
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis="y", color=GRID, lw=1)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelsize=9, labelcolor=MUTED_INK)


def format_decimal(value: float, places: int) -> str:
    return f"{value:.{places}f}".replace(".", ",")
