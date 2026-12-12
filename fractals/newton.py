# The draggable points correspond to roots of a complex polynomial. The plot corresponds to which root each point lands on after many Newton iterations looking for roots of p(z)

import numpy as np
from numba import njit, prange
import re

import matplotlib.pyplot as plt
from matplotlib import colors as mpc
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, State, callback, Patch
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
    import math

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
def iter_pt(
    x: complex, coefs: np.ndarray[tuple[int], np.dtype[np.complex128]]
) -> tuple[complex, float]:
    f = 0.0
    df = 0.0
    for i, coef in enumerate(coefs):
        f += coef * x**i
    for i, coef in enumerate(coefs[1:]):
        df += (i + 1) * coef * x**i

    corr = f / df
    return x - corr, abs(corr)


@(njit if not enable_cuda else cuda.jit(device=True))
def loop_pt(
    x0: complex,
    N: int,
    coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
    eps: float,
) -> complex:
    x = x0
    prem_term = False
    for i in range(N):
        x, absdx = iter_pt(x, coefs)
        if i >= 3 and absdx < eps:
            if prem_term:
                return x
            else:
                prem_term = True
        elif prem_term:
            prem_term = False

    return x


if enable_cuda:

    @cuda.jit
    def loop_pts_cuda(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
        N: int,
        eps: float = 1e-6,
    ):
        assert out.shape == grid.shape

        i, j = cuda.grid(2)
        if i < out.shape[0] and j < out.shape[1]:
            out[i, j] = loop_pt(grid[i, j], N, coefs, eps)

else:

    @njit
    def loop_pts(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
        N: int,
        eps: float = 1e-6,
    ):
        assert out.shape == grid.shape

        for i in prange(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = loop_pt(grid[i, j], N, coefs, eps)


def run_grid_func(
    Ngrid: int,
    Niters: int,
    roots: np.ndarray[tuple[int], np.dtype[np.complex128]] | tuple[complex, ...],
    rangeRe: tuple[float, float] = (-3.0, 3.0),
    rangeIm: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray[tuple[int, int], np.dtype[np.int64]]:
    if Ngrid is None or Niters is None or roots is None:
        raise PreventUpdate

    coefs = np.polynomial.polynomial.polyfromroots(roots)
    Nroots = len(roots)

    rangeRe = (float(rangeRe[0]), float(rangeRe[1]))
    rangeIm = (float(rangeIm[0]), float(rangeIm[1]))
    Niters = int(Niters)
    Re, Im = np.meshgrid(np.linspace(*rangeRe, Ngrid), np.linspace(*rangeIm, Ngrid))
    grid = Re + 1j * Im
    out = np.empty_like(grid)

    # come up with a good convergence range
    # the size of one pixel
    eps1 = min(rangeRe[1] - rangeRe[0], rangeIm[1] - rangeIm[0]) / Ngrid
    # the closest distance beween two roots
    eps2 = np.min([abs(roots[i] - roots[j]) for i in range(Nroots) for j in range(i)])
    # eps floor of 1e-14. Otherwise, use the min of 10% of root distance and 10 pixels width
    eps = max(min(10 * eps1, eps2 / 10.0), 1e-14)

    if enable_cuda:
        threadsperblock = (THREADSPERBLK, THREADSPERBLK)
        blockspergrid_x = np.ceil(Ngrid / threadsperblock[0])
        blockspergrid_y = np.ceil(Ngrid / threadsperblock[1])
        blockspergrid = (int(blockspergrid_x), int(blockspergrid_y))

        d_coefs = cuda.to_device(coefs)
        d_grid = cuda.to_device(grid)
        d_out = cuda.device_array_like(out)

        loop_pts_cuda[blockspergrid, threadsperblock](
            d_grid, d_out, d_coefs, Niters, eps
        )
        out = d_out.copy_to_host()
    else:
        loop_pts(grid, out, coefs, Niters, eps)

    dsts = np.array([np.abs(out - rt) for rt in roots])
    closest = np.argmin(dsts, axis=0)

    return closest


def gui(debug: bool = False, port: int = 8000, jupyter_mode: str = "inline"):
    NGRID0 = 500
    NLOOP0 = 75

    DEFAULT_ROOTS = [[1, -1, 0, 0], [0, 0, -1, 1]]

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
        xaxis=dict(showgrid=False, zeroline=False, range=(-2, 2), autorange=False),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            range=(-2, 2),
            autorange=False,
            ticksuffix="i",
        ),
    )

    # origin = go.Scatter(x=[0], y=[0], color="black")
    fig_roots = go.Figure(data=[])

    annots = []

    for i, root in enumerate(zip(*DEFAULT_ROOTS)):
        real, imag = root
        annot = dict(
            x=real,
            y=imag,
            text="●",
            showarrow=False,
            font=dict(size=20, color="red"),
            name=f"Root {i}",
        )
        annots.append(annot)

    fig_roots.update_layout(
        template="plotly_dark",
        showlegend=False,
        annotations=annots,
        margin=dict(l=0, r=0, b=0, t=0),
        plot_bgcolor="#000000",
        paper_bgcolor="#000000",
    )

    fig_roots.update_layout(
        xaxis=dict(showgrid=True, zeroline=True, range=(-3, 3), autorange=False),
        yaxis=dict(
            showgrid=True, zeroline=True, range=(-3, 3), autorange=False, ticksuffix="i"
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
            html.Div([dbc.FormText("Iteration Count"), dbc.Input(value=NLOOP0, type='number',step=1, min=0,id="NLOOP", debounce=True)]),
            width=2
        ),
        dbc.Col(
            html.Div([
                dbc.FormText("Colormap"),
                dbc.Select(plotly_cmaps, "viridis", id="cmap-dropdown")
            ]),
            width=2
        ),
        dbc.Col(
            html.Div([
                dbc.FormText("Number of roots"),
                dbc.Input(id="num-roots",type="number",min=3,max=10,step=1,value=4),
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
                    dbc.Label("Number of Iterations", html_for="export-nloops"),
                    dbc.Input(id="export-nloops", type="number",step=1,value=500)]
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
            html.Div([dcc.Graph(figure=fig_fractal, id="display", style={"height": "80vh"}, config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",], "displaylogo": False})]), width=7
        ),
        dbc.Col(html.Div([
            dcc.Graph(figure=fig_roots, id="gui-roots", style={"height": "80vh"},config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",], "displaylogo": False, "edits": {"annotationPosition": True}} ),
        ]), width=4),
    ]),
    
    html.Div([
        dcc.Store(id="data-store", storage_type="memory"),
        dcc.Store(id="roots-store", storage_type="memory", data=DEFAULT_ROOTS),
    ])
    ], fluid=False)
    # fmt: on

    @callback(
        Output("roots-store", "data"),
        Output("gui-roots", "figure"),
        Input("num-roots", "value"),
        State("roots-store", "data"),
        State("cmap-dropdown", "value"),
        # prevent_initial_call=True,
    )
    def change_num_roots(nroots: int, roots: list[list[float]], cmap: str):
        if nroots is None or roots is None:
            raise PreventUpdate

        patch = Patch()
        if len(roots[0]) >= nroots:
            roots[0] = roots[0][:nroots]
            roots[1] = roots[1][:nroots]

        else:
            angs = np.linspace(0, 2 * np.pi, nroots, False)
            roots[0] = list(np.cos(angs))
            roots[1] = list(np.sin(angs))

        annots = []
        colors = px.colors.sample_colorscale(cmap, np.linspace(0, 1, nroots))

        for i, root in enumerate(zip(*roots)):
            real, imag = root
            annot = dict(
                x=real,
                y=imag,
                text="●",
                showarrow=False,
                font=dict(size=20, color=colors[i]),
                name=f"Root {i}",
            )
            annots.append(annot)
        patch["layout"]["annotations"] = annots

        return roots, patch

    @callback(
        Output("roots-store", "data"),
        Input("gui-roots", "relayoutData"),
        State("roots-store", "data"),
        # prevent_initial_call=True,
    )
    def update_roots(relayout_data: dict, roots: list[list[float]]):
        if relayout_data is None:
            raise PreventUpdate

        keys = relayout_data.keys()
        annot_nums = [
            int(k.split("[")[1].split("]")[0]) for k in keys if "annotations" in k
        ]
        for n in set(tuple(annot_nums)):
            roots[0][n] = relayout_data[f"annotations[{n}].x"]
            roots[1][n] = relayout_data[f"annotations[{n}].y"]

        if len(annot_nums) == 0:
            raise PreventUpdate

        return roots

    @callback(
        Output("data-store", "data"),
        Input("display", "figure"),
        Input("NGRID", "value"),
        Input("NLOOP", "value"),
        Input("roots-store", "data"),
        prevent_initial_call=True,
    )
    def recompute(fig: dict, NGRID: int, NLOOP: int, roots_sep: tuple[tuple, tuple]):
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        roots = [r + 1j * i for (r, i) in zip(*roots_sep)]

        data = run_grid_func(NGRID, NLOOP, roots, rangeRe, rangeIm)

        return data

    @callback(
        Output("display", "figure"),
        Output("gui-roots", "figure"),
        Input("data-store", "data"),
        Input("cmap-dropdown", "value"),
        State("display", "figure"),
        State("NGRID", "value"),
        State("gui-roots", "figure"),
    )
    def replot(data: list, cmap: str, fig: dict, NGRID: int, fig_roots: dict):
        if NGRID is None or data is None or cmap is None:
            raise PreventUpdate
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        data_plot = np.array(data, dtype=np.int64)
        data_plot[np.isnan(data_plot)] = 0.0

        fig["data"][0]["z"] = data_plot
        # fig["data"][0]["hoverinfo"] = 1+3j
        fig["data"][0]["x"] = np.linspace(*rangeRe, int(NGRID))
        fig["data"][0]["y"] = np.linspace(*rangeIm, int(NGRID))

        fig["data"][0]["colorscale"] = px.colors.get_colorscale(cmap)

        # print(fig_roots)
        n_annot = len(fig_roots["layout"]["annotations"])
        colors = px.colors.sample_colorscale(cmap, np.linspace(0, 1, n_annot))
        for i in range(n_annot):
            fig_roots["layout"]["annotations"][i]["font"]["color"] = colors[i]

        return fig, fig_roots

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
        State("export-nloops", "value"),
        State("export-filename", "value"),
        State("roots-store", "data"),
        State("cmap-dropdown", "value"),
        State("display", "figure"),
        prevent_initial_call=True,
    )
    def save_image(
        _,
        NGRID: int,
        NLOOP: int,
        filename: str,
        roots_sep: list[bool],
        cmap_name: str,
        fig: dict,
    ):
        buf = io.BytesIO()
        cmap = cmaps[cmap_name]

        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        roots = [r + 1j * i for (r, i) in zip(*roots_sep)]

        if not (filename.endswith(".png") or filename.endswith(".jpg")):
            print("Filename must end with .png or .jpg")
            raise PreventUpdate

        print("Running computation...", end=" ", flush=True)
        data = run_grid_func(NGRID, NLOOP, roots, rangeRe, rangeIm)
        data -= np.min(data)
        data = data / np.max(data)

        print("Applying colormap...", end=" ", flush=True)
        rgba_image = cmap(data.T)

        print("Applying mpl save...", end=" ", flush=True)
        plt.imsave(
            buf,
            rgba_image,
            origin="lower",
            dpi=300,
        )
        buf.seek(0)
        print("Done!")

        return dcc.send_bytes(buf.getvalue(), filename)

    app.run(debug=debug, use_reloader=False, jupyter_mode=jupyter_mode, port=port)


out = gui(jupyter_mode="external")
