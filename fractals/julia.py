# The draggable points corresponds to roots of a polynomial. The plot is the escape time of z --> p(z) where z0 = x+iy

import numpy as np
from numba import njit, prange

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
) -> complex:
    out = 0.0
    for i, coef in enumerate(coefs):
        out += coef * x**i

    return out


@(njit if not enable_cuda else cuda.jit(device=True))
def loop_pt(
    x0: complex,
    Nmax: int,
    coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
    R_escape: float,
    eps: float,
) -> complex:
    x = x0
    for i in range(Nmax):
        xnew = iter_pt(x, coefs)
        dx = abs(x - xnew)
        x = xnew
        if abs(x) > R_escape:
            return i + 1
        if dx < eps:
            return -1
    return -1


if enable_cuda:

    @cuda.jit
    def loop_pts_cuda(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
        Nmax: int,
        R_escape: float,
        eps: float = 1e-6,
    ):
        assert out.shape == grid.shape

        i, j = cuda.grid(2)
        if i < out.shape[0] and j < out.shape[1]:
            out[i, j] = loop_pt(grid[i, j], Nmax, coefs, R_escape, eps)

else:

    @njit
    def loop_pts(
        grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
        out: np.ndarray[tuple[int, int], np.dtype[np.int64]],
        coefs: np.ndarray[tuple[int], np.dtype[np.complex128]],
        Nmax: int,
        R_escape: float,
        eps: float = 1e-6,
    ):
        assert out.shape == grid.shape

        for i in prange(out.shape[0]):
            for j in range(out.shape[1]):
                out[i, j] = loop_pt(grid[i, j], Nmax, coefs, R_escape, eps)


def run_grid_func(
    Ngrid: int,
    roots: np.ndarray[tuple[int], np.dtype[np.complex128]] | tuple[complex, ...],
    Nmax: int,
    R_escape: float,
    rangeRe: tuple[float, float] = (-3.0, 3.0),
    rangeIm: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if Ngrid is None or Nmax is None or roots is None or R_escape is None:
        raise PreventUpdate

    coefs = np.polynomial.polynomial.polyfromroots(roots)

    rangeRe = (float(rangeRe[0]), float(rangeRe[1]))
    rangeIm = (float(rangeIm[0]), float(rangeIm[1]))
    Nmax = int(Nmax)
    Re, Im = np.meshgrid(np.linspace(*rangeRe, Ngrid), np.linspace(*rangeIm, Ngrid))
    grid = Re + 1j * Im
    out = np.empty((Ngrid, Ngrid), np.int64)
    eps = 1e-10

    if enable_cuda:
        threadsperblock = (THREADSPERBLK, THREADSPERBLK)
        blockspergrid_x = np.ceil(Ngrid / threadsperblock[0])
        blockspergrid_y = np.ceil(Ngrid / threadsperblock[1])
        blockspergrid = (int(blockspergrid_x), int(blockspergrid_y))

        d_coefs = cuda.to_device(coefs)
        d_grid = cuda.to_device(grid)
        d_out = cuda.device_array_like(out)

        loop_pts_cuda[blockspergrid, threadsperblock](
            d_grid, d_out, d_coefs, Nmax, R_escape, eps
        )
        out = d_out.copy_to_host()
    else:
        loop_pts(grid, out, coefs, Nmax, R_escape, eps)

    out = out.astype(np.float64)
    out[out < 0] = np.nan

    return out


def gui(debug: bool = False, port: int = 8000, jupyter_mode: str = "inline"):
    NGRID0 = 500
    MAXITER0 = 75
    ESCAPE0 = 1000.0
    ROOTS0 = [[-1, 1], [0, 0]]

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

    # origin = go.Scatter(x=[0], y=[0], color="black")
    fig_roots = go.Figure(data=[])

    annots = []

    for i, root in enumerate(zip(*ROOTS0)):
        real, imag = root
        annot = dict(
            x=real,
            y=imag,
            text="●",
            showarrow=False,
            font=dict(size=20, color="white"),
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
        xaxis=dict(showgrid=True, zeroline=True, range=(-2, 2)),
        yaxis=dict(
            showgrid=True,
            zeroline=True,
            range=(-2, 2),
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
            html.Div([dbc.FormText("Escape Radius"), dbc.Input(value=ESCAPE0, type='number',step=None, min=100,id="ESCAPER", debounce=True)]),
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
                dbc.Input(id="num-roots",type="number",min=2,max=10,step=1,value=len(ROOTS0[0])),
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
                    dbc.Input(id="export-ESCAPER", type="number",value=5000)]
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
    
    dbc.Row([
            dbc.Col(
                html.Div(dcc.Markdown(f"$$f(z)=(z-1)(z+1)$$", mathjax=True, id='eq-disp',style={"textAlign": "center"}))
                , width=11)
        ]),
    
    
    html.Div([
        dcc.Store(id="data-store", storage_type="memory"),
        dcc.Store(id="roots-store", storage_type="memory", data=ROOTS0),
    ])
    ], fluid=False)
    # fmt: on

    @callback(
        Output("roots-store", "data"),
        Output("gui-roots", "figure"),
        Input("num-roots", "value"),
        State("roots-store", "data"),
    )
    def change_num_roots(nroots: int, roots: list[list[float]]):
        if nroots is None or roots is None:
            raise PreventUpdate

        patch = Patch()
        roots = list(roots)
        if len(roots[0]) >= nroots:
            roots[0] = roots[0][:nroots]
            roots[1] = roots[1][:nroots]
        else:
            angs = np.linspace(0, 2 * np.pi, nroots, False)
            roots[0] = list(np.cos(angs))
            roots[1] = list(np.sin(angs))

        annots = []
        for i, root in enumerate(zip(*roots)):
            real, imag = root
            annot = dict(
                x=real,
                y=imag,
                text="●",
                showarrow=False,
                font=dict(size=20, color="white"),
                name=f"Root {i}",
            )
            annots.append(annot)
        patch["layout"]["annotations"] = annots

        return roots, patch

    @callback(
        Output("roots-store", "data"),
        Output("eq-disp", "children"),
        Input("gui-roots", "relayoutData"),
        State("roots-store", "data"),
    )
    def update_roots(relayout_data: dict, roots: list[list[float]]):
        if relayout_data is None or roots is None:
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

        eq = "$$f(z)="
        for re, im in zip(*roots):
            eq += f"(z-({re:.4f}+{im:.4f}i))"
        eq += "$$"

        return roots, eq

    @callback(
        Output("data-store", "data"),
        Input("display", "figure"),
        Input("NGRID", "value"),
        Input("MAXITER", "value"),
        Input("ESCAPER", "value"),
        Input("roots-store", "data"),
        prevent_initial_call=True,
    )
    def recompute(
        fig: dict,
        NGRID: int,
        MAXITER: int,
        R_ESCAPE: float,
        roots_sep: list[list[float]],
    ):
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        roots = np.array([r + 1j * i for (r, i) in zip(*roots_sep)])

        data = run_grid_func(NGRID, roots, MAXITER, R_ESCAPE, rangeRe, rangeIm)

        return data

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
        fig["data"][0]["x"] = np.linspace(*rangeRe, int(NGRID))
        fig["data"][0]["y"] = np.linspace(*rangeIm, int(NGRID))

        fig["data"][0]["colorscale"] = px.colors.get_colorscale(cmap)

        return fig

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
        State("roots-store", "data"),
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
        roots_sep: tuple[tuple, tuple],
        cmap_name: str,
        fig: dict,
    ):
        buf = io.BytesIO()
        cmap = cmaps[cmap_name]

        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        roots = np.array([r + 1j * i for (r, i) in zip(*roots_sep)])

        if not (filename.endswith(".png") or filename.endswith(".jpg")):
            print("Filename must end with .png or .jpg")
            raise PreventUpdate

        print("Running computation...", end=" ", flush=True)
        data = run_grid_func(NGRID, roots, MAXITER, ESCAPER, rangeRe, rangeIm)
        data -= np.nanmin(data)
        data = data / np.nanmax(data)

        print("Applying colormap...", end=" ", flush=True)
        rgba_image = cmap(data)
        rgba_image[:, :, -1] = 1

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
