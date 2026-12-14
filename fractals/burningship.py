# The draggable point corresponds to z0. The plot is the instability of z --> (|Re(z)|+i|Im(z)|)^2 + c where c = x-iy

import numpy as np
from numba import njit, prange

import matplotlib.pyplot as plt
from matplotlib import colors as mpc
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, State, callback
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc

import io
import logging
import warnings
from inspect import currentframe

THREADSPERBLK = 32

log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)

try:
    from numba import cuda

    enable_cuda = cuda.is_available()
    if enable_cuda:
        print(f"CUDA found! Using {cuda.get_current_device().name}")
        print(
            f"To disable CUDA and fall back to CPU, hardcode `enable_cuda = False` on line {currentframe().f_lineno}"
        )


except ModuleNotFoundError:
    enable_cuda = False
    warnings.warn("CUDA not found, falling back to CPU")

if not enable_cuda:
    from numba import njit, prange


def plotly_to_mpl(plotly_scale, name="plotly_cmap", n_samples=256):
    samples = px.colors.sample_colorscale(plotly_scale, n_samples)
    rgb_tuples = [
        px.colors.unconvert_from_RGB_255(px.colors.unlabel_rgb(c)) for c in samples
    ]

    return mpc.ListedColormap(rgb_tuples, name=name)


plotly_cmaps = px.colors.named_colorscales()
cmaps = {name: plotly_to_mpl(name, name) for name in plotly_cmaps}


@njit
def iter_pt(z: complex, c: complex) -> complex:
    return (abs(z.real) + 1j * abs(z.imag)) ** 2 + c


@(njit if not enable_cuda else cuda.jit(device=True))
def loop_pt(
    z0: complex, c: complex, Nmax: int, R_escape: float, eps: float = 1e-10
) -> int:
    x = z0
    for i in range(Nmax):
        xnew = iter_pt(x, c)
        dx = abs(x - xnew)
        x = xnew
        if abs(x) > R_escape:
            return i
        if dx < eps:
            return -1

    return -1


if enable_cuda:

    @cuda.jit
    def loop_pts_cuda(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        z0: complex,
        Nmax: int,
        R_escape: float,
    ):
        assert out.shape == grid.shape

        i, j = cuda.grid(2)
        if i < out.shape[0] and j < out.shape[1]:
            out[i, j] = loop_pt(z0, grid[i, j], Nmax, R_escape)

else:

    @njit
    def loop_pts(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        z0: complex,
        Nmax: int,
        R_escape: float,
    ):
        assert out.shape == grid.shape

        for i in prange(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = loop_pt(z0, grid[i, j], Nmax, R_escape)


def run_grid_func(
    Ngrid: int,
    z0: complex,
    Nmax: int,
    R_escape: float,
    rangeRe: tuple[float, float] = (-2.5, 1.0),
    rangeIm: tuple[float, float] = (-1.75, 1.75),
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if Ngrid is None or Nmax is None or z0 is None or R_escape is None or R_escape <= 0:
        raise PreventUpdate

    rangeRe = (float(rangeRe[0]), float(rangeRe[1]))
    rangeIm = (float(rangeIm[0]), float(rangeIm[1]))
    Nmax = int(Nmax)
    Re, Im = np.meshgrid(np.linspace(*rangeRe, Ngrid), np.linspace(*rangeIm, Ngrid))
    grid = Re - 1j * Im
    out = np.empty((Ngrid, Ngrid), np.int64)

    if enable_cuda:
        threadsperblock = (THREADSPERBLK, THREADSPERBLK)
        blockspergrid_x = np.ceil(Ngrid / threadsperblock[0])
        blockspergrid_y = np.ceil(Ngrid / threadsperblock[1])
        blockspergrid = (int(blockspergrid_x), int(blockspergrid_y))

        d_grid = cuda.to_device(grid)
        d_out = cuda.device_array_like(out)

        loop_pts_cuda[blockspergrid, threadsperblock](d_grid, d_out, z0, Nmax, R_escape)
        out = d_out.copy_to_host()
    else:
        loop_pts(grid, out, z0, Nmax, R_escape)

    out = out.astype(np.float64)
    out[out < 0] = np.nan

    return out


def gui(debug: bool = False, port: int = 8000, jupyter_mode: str = "inline"):
    NGRID0 = 500
    MAXITER0 = 150
    ESCAPE0 = 2.0
    CONST0 = 0
    CONST0 = (CONST0.real, CONST0.imag)

    img = go.Heatmap(
        z=np.zeros((2, 2)),
        x=[-1, 1],
        y=[-1, 1],
        colorscale="Viridis",
        showscale=False,
        hovertemplate="%{x:.4f}+%{y:.4f}<i>i</i> <extra></extra>",
    )

    fig_fractal = go.Figure(data=[img])

    fig_fractal.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=0),
        plot_bgcolor="#000000",
        paper_bgcolor="#000000",
    )

    fig_fractal.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, range=(-2, 2), constrain="domain"),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            range=(-2, 2),
            ticksuffix="i",
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    fig_const = go.Figure(data=[])
    fig_const.add_annotation(
        x=CONST0[0],
        y=CONST0[1],
        text="●",
        showarrow=False,
        font=dict(size=20, color="red"),
    )

    fig_const.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=0),
        plot_bgcolor="#000000",
        paper_bgcolor="#000000",
    )
    fig_const.update_layout(
        xaxis=dict(showgrid=True, zeroline=True, range=(-2.5, 1.0), autorange=False),
        yaxis=dict(
            showgrid=True,
            zeroline=True,
            range=(-1.75, 1.75),
            autorange=False,
            ticksuffix="i",
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.themes.CYBORG])

    #fmt: off
    app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(
            html.Div([dbc.FormText("Resolution"), dbc.Input(value=NGRID0, type='number',step=1, min=100,id="NGRID", debounce=True)]),
            width=2
        ),
        dbc.Col(
            html.Div([dbc.FormText("Max Iterations"), dbc.Input(value=MAXITER0, type='number',step=1, min=10,id="MAXITER", debounce=True)]),
            width=2
        ),
        dbc.Col(
            html.Div([dbc.FormText("Escape Radius"), dbc.Input(value=ESCAPE0, type='number',step=None, min=1,id="ESCAPER", debounce=True)]),
            width=2
        ),
        dbc.Col(
            html.Div([
                dbc.FormText("Colormap"),
                dbc.Select(plotly_cmaps, "viridis", id="cmap-dropdown")
            ]),
            width=2
        ),
        dbc.Col(html.Div([dbc.FormText("Export"), dbc.Button("Save", id="export-btn"), dcc.Download(id="download-image"),
            html.Div(id="output-container", className="mt-3"),
            dbc.Modal([dbc.ModalHeader(dbc.ModalTitle("Enter Details")),
                dbc.ModalBody(
                    [dbc.Label("Filename", html_for="export-filename"),
                    dbc.Input(id="export-filename", type="text",value='out.png'),
                    dbc.Label("Resolution", html_for="export-resolution"),
                    dbc.Input(id="export-resolution", type="number", step=1, value=2500, className="mb-3",),
                    dbc.Label("Maximum Number of Iterations", html_for="export-MAXITERs"),
                    dbc.Input(id="export-MAXITERs", type="number",step=1,value=500),
                    dbc.Label("Escape Range", html_for="export-ESCAPER"),
                    dbc.Input(id="export-ESCAPER", type="number",value=2)]
                ),
                dbc.ModalFooter([
                    dbc.Button("Cancel", id="cancel-btn", color="secondary", className="me-2"),
                    dbc.Button("Submit", id="submit-btn", color="primary")]
                ),
            ],
            id="input-modal",is_open=False,centered=True)]),
            width=1
        ),
    ]),
    
    dbc.Row([
        dbc.Col(
            html.Div([dcc.Graph(figure=fig_fractal, id="display", style={"height": "80vh"}, config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",], "displaylogo": False})]), width=7),
        dbc.Col([html.Div([
            dcc.Graph(figure=fig_const, id="gui-const", style={"height": "80vh"},config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",], "displaylogo": False, "edits": {"annotationPosition": True}} )
            ]),
            html.Div(
                dcc.Markdown(f"$$z_0=0$$", mathjax=True, id='z0-disp',
                style={"position": "absolute", "top": "10%","left": "10%","zIndex": 10, "pointerEvents": "none"}
                ))
            ], width=4, style={"position": "relative"}),
    ]),

    
    html.Div([
        dcc.Store(id="data-store", storage_type="memory"),
        dcc.Store(id="z0-store", storage_type="memory", data=CONST0),
    ])
    ], fluid=False)
    # fmt: on

    @callback(
        Output("display", "figure"),
        Input("data-store", "data"),
        Input("cmap-dropdown", "value"),
        State("display", "figure"),
        State("NGRID", "value"),
    )
    def replot(data: list, cmap: str, fig: dict, NGRID: int):
        if NGRID is None or data is None or cmap is None:
            raise PreventUpdate
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        data_plot = np.array(data, dtype=np.float64)
        data_plot[data_plot < 0] = np.nan

        fig["data"][0]["z"] = data_plot
        # fig["data"][0]["hoverinfo"] = 1+3j
        fig["data"][0]["x"] = np.linspace(*rangeRe, int(NGRID))
        fig["data"][0]["y"] = np.linspace(*rangeIm, int(NGRID))

        fig["data"][0]["colorscale"] = px.colors.get_colorscale(cmap)

        return fig

    @callback(
        Output("z0-store", "data"),
        Output("z0-disp", "children"),
        Input("gui-const", "relayoutData"),
        State("z0-store", "data"),
    )
    def update_const(relayout_data: dict, const: tuple[float, float]):
        if relayout_data is None:
            raise PreventUpdate

        keys = relayout_data.keys()
        if not ("annotations[0].x" in keys and "annotations[0].y" in keys):
            raise PreventUpdate
        const = (relayout_data["annotations[0].x"], relayout_data["annotations[0].y"])
        eq = f"$$z_0={const[0]:+.5f}{const[1]:+.5f}i$$"

        return const, eq

    @callback(
        Output("data-store", "data"),
        Input("display", "figure"),
        Input("NGRID", "value"),
        Input("MAXITER", "value"),
        Input("ESCAPER", "value"),
        Input("z0-store", "data"),
    )
    def recompute(
        fig: dict, NGRID: int, MAXITER: int, R_ESCAPE: float, const: tuple[float, float]
    ):
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        c = const[0] + 1j * const[1]

        data = run_grid_func(NGRID, c, MAXITER, R_ESCAPE, rangeRe, rangeIm)

        return data

    @callback(
        Output("input-modal", "is_open"),
        Input("export-btn", "n_clicks"),
        Input("cancel-btn", "n_clicks"),
        Input("submit-btn", "n_clicks"),
        State("input-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_modal(_, cancel_clicks, submit_clicks, is_open):
        return not is_open

    @callback(
        Output("download-image", "data"),
        Input("submit-btn", "n_clicks"),
        State("export-resolution", "value"),
        State("export-MAXITERs", "value"),
        State("export-ESCAPER", "value"),
        State("export-filename", "value"),
        State("z0-store", "data"),
        State("cmap-dropdown", "value"),
        State("display", "figure"),
        prevent_initial_call=True,
    )
    def save_image(
        _,
        NGRID: int,
        MAXITER: int,
        ESCAPER: float,
        filename: str,
        const: tuple[float, float],
        cmap_name: str,
        fig: dict,
    ):
        buf = io.BytesIO()
        cmap = cmaps[cmap_name]

        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        if not (filename.endswith(".png") or filename.endswith(".jpg")):
            print("Filename must end with .png or .jpg")
            raise PreventUpdate

        c = const[0] + const[1] * 1j

        print("Running computation...", end=" ", flush=True)
        data = run_grid_func(NGRID, c, MAXITER, ESCAPER, rangeRe, rangeIm)
        data -= np.nanmin(data)
        data = data / np.nanmax(data)

        print("Applying colormap...", end=" ", flush=True)
        rgba_image = cmap(data)
        rgba_image[:, :, -1] = 1

        print("Applying mpl save...", end=" ", flush=True)
        plt.imsave(buf, rgba_image, origin="lower")
        buf.seek(0)
        print("Done!")

        return dcc.send_bytes(buf.getvalue(), filename)

    app.run(debug=debug, use_reloader=False, jupyter_mode=jupyter_mode, port=port)


out = gui(jupyter_mode="external")
