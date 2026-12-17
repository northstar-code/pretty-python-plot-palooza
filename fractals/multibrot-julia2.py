# Combined mandelbrot and Julia set.
# Mandelbrot is z^p + c where c=x+iy and z0 = 0.
# The Julia set is z^p+c where c is determined by a point on the Mandelrbot set, and z0 = x+iy
# The draggable point on the Mandelbrot corresponds to c for the Julia

import numpy as np
from numba import njit

import matplotlib.pyplot as plt
from matplotlib import colors as mpc
import plotly.graph_objects as go
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, State, callback, Patch
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
from math import log as ln

import logging

THREADSPERBLK = 32

log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)
from numba import cuda

print(f"CUDA found for {cuda.get_current_device().name}")


def plotly_to_mpl(plotly_scale, name="plotly_cmap", n_samples=256):
    samples = px.colors.sample_colorscale(plotly_scale, n_samples)
    rgb_tuples = [
        px.colors.unconvert_from_RGB_255(px.colors.unlabel_rgb(c)) for c in samples
    ]

    return mpc.ListedColormap(rgb_tuples, name=name)


plotly_cmaps = px.colors.named_colorscales()
cmaps = {name: plotly_to_mpl(name, name) for name in plotly_cmaps}


@njit
def iter_pt(z: complex, p: float, c: complex) -> complex:
    return z**p + c


# TODO: option for conjugate? option for z0?


@cuda.jit(device=True)
def loop_pt(
    z0: complex, p: float, c: complex, Nmax: int, R_escape: float, eps: float = 1e-9
) -> tuple[float, int]:
    x = z0
    for i in range(Nmax):
        xnew = iter_pt(x, p, c)
        dx = abs(x - xnew)
        x = xnew
        # if abs(x) > R_escape:
        #     return abs(x), i + 1
        if dx < eps and i > 5:
            return abs(x), i + 1

    return abs(x), Nmax


@cuda.jit
def loop_pts_multibrot(
    grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
    out: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    p: float,
    z0: complex,
    Nmax: int,
    R_escape: float,
):
    assert out.shape == grid.shape

    i, j = cuda.grid(2)
    if i < out.shape[0] and j < out.shape[1]:
        norm, N = loop_pt(z0, p, grid[i, j], Nmax, R_escape)
        out[i, j] = ln(norm) / N


@cuda.jit
def loop_pts_julia(
    grid: np.ndarray[tuple[int, int], np.dtype[np.complex128]],
    out: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    p: float,
    c: complex,
    Nmax: int,
    R_escape: float,
):
    assert out.shape == grid.shape

    i, j = cuda.grid(2)
    if i < out.shape[0] and j < out.shape[1]:
        norm, N = loop_pt(grid[i, j], p, c, Nmax, R_escape)
        out[i, j] = ln(norm) / N


def multibrot_func(
    Ngrid: int,
    # z0: complex,
    p: float,
    Nmax: int,
    rangeRe: tuple[float, float] = (-3.0, 3.0),
    rangeIm: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if Ngrid is None or Nmax is None or p is None:
        raise PreventUpdate

    z0 = 1.0

    rangeRe = (float(rangeRe[0]), float(rangeRe[1]))
    rangeIm = (float(rangeIm[0]), float(rangeIm[1]))
    Nmax = int(Nmax)
    Re, Im = np.meshgrid(np.linspace(*rangeRe, Ngrid), np.linspace(*rangeIm, Ngrid))
    grid = Re + 1j * Im
    out = np.empty((Ngrid, Ngrid), np.float64)

    threadsperblock = (THREADSPERBLK, THREADSPERBLK)
    blockspergrid_x = np.ceil(Ngrid / threadsperblock[0])
    blockspergrid_y = np.ceil(Ngrid / threadsperblock[1])
    blockspergrid = (int(blockspergrid_x), int(blockspergrid_y))

    d_grid = cuda.to_device(grid)
    d_out = cuda.device_array_like(out)

    R_escape = 0.51 + np.sqrt(0.25 + abs(p))

    loop_pts_multibrot[blockspergrid, threadsperblock](
        d_grid, d_out, p, z0, Nmax, R_escape
    )
    out = d_out.copy_to_host()

    # out = out.astype(np.float64)
    # out[out < 0] = np.nan

    return out


def julia_func(
    Ngrid: int,
    c: complex,
    p: float,
    Nmax: int,
    rangeRe: tuple[float, float] = (-3.0, 3.0),
    rangeIm: tuple[float, float] = (-3.0, 3.0),
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    if Ngrid is None or Nmax is None or c is None or p is None:
        raise PreventUpdate

    z0 = 1.0
    R_escape = 0.51 + np.sqrt(0.25 + abs(p))

    rangeRe = (float(rangeRe[0]), float(rangeRe[1]))
    rangeIm = (float(rangeIm[0]), float(rangeIm[1]))
    Nmax = int(Nmax)
    p = float(p)
    Re, Im = np.meshgrid(np.linspace(*rangeRe, Ngrid), np.linspace(*rangeIm, Ngrid))
    grid = Re + 1j * Im
    out = np.empty((Ngrid, Ngrid), np.float64)

    threadsperblock = (THREADSPERBLK, THREADSPERBLK)
    blockspergrid_x = np.ceil(Ngrid / threadsperblock[0])
    blockspergrid_y = np.ceil(Ngrid / threadsperblock[1])
    blockspergrid = (int(blockspergrid_x), int(blockspergrid_y))

    d_grid = cuda.to_device(grid)
    d_out = cuda.device_array_like(out)

    loop_pts_julia[blockspergrid, threadsperblock](d_grid, d_out, p, c, Nmax, R_escape)
    out = d_out.copy_to_host()

    # out = out.astype(np.float64)
    # out[out < 0] = np.nan

    return out


def gui(debug: bool = False, port: int = 8000, jupyter_mode: str = "inline"):
    NGRID0 = 500
    MAXITER0 = 150
    C0 = 0
    C0 = (C0.real, C0.imag)
    P0 = 2

    img_brot = go.Heatmap(
        z=np.zeros((2, 2)),
        x=[-1, 1],
        y=[-1, 1],
        colorscale="Viridis",
        showscale=False,
        hovertemplate="%{x:.4f}+%{y:.4f}<i>i</i> <extra></extra>",
    )

    fig_brot = go.Figure(data=[img_brot])

    fig_brot.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=0),
        plot_bgcolor="#000000",
        paper_bgcolor="#000000",
    )

    fig_brot.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, range=(-2, 1), constrain="domain"),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            range=(-1.5, 1.5),
            ticksuffix="i",
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    img_julia = go.Heatmap(
        z=np.zeros((2, 2)),
        x=[-1, 1],
        y=[-1, 1],
        colorscale="Viridis",
        showscale=False,
        hovertemplate="%{x:.4f}+%{y:.4f}<i>i</i> <extra></extra>",
    )

    fig_julia = go.Figure(data=[img_julia])

    fig_julia.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=0, r=0, b=0, t=0),
        plot_bgcolor="#000000",
        paper_bgcolor="#000000",
    )

    fig_julia.update_layout(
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

    fig_brot.add_annotation(
        x=C0[0],
        y=C0[1],
        text="●",
        showarrow=False,
        font=dict(size=20, color="white"),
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
            html.Div([dbc.FormText("Polynomial Degree"), dbc.Input(value=P0, type='number',step="any",id="POLYVAL", debounce=True)]),
            width=2
        ),
        dbc.Col(
            html.Div([
                dbc.FormText("Colormap"),
                dbc.Select(plotly_cmaps, "viridis", id="cmap-dropdown")
            ]),
            width=2
        ),
    ]),
    

    dbc.Row([
        dbc.Col(
            html.Div([
            dcc.Graph(figure=fig_brot, id="display-brot", style={"height": "80vh"},
                      config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",],
                              "displaylogo": False,
                              "edits": {"annotationPosition": True}
                              }
                      )
            ])
        ),
        dbc.Col(
            html.Div([
            dcc.Graph(figure=fig_julia, id="display-julia", style={"height": "80vh"},
                      config={"modeBarButtonsToRemove": ["autoScale2d","toImage","sendChartToCloud",],
                              "displaylogo": False}
                      )
            ])
    )]),

    
    html.Div([
        dcc.Store(id="brot-store", storage_type="memory"),
        dcc.Store(id="julia-store", storage_type="memory"),
        dcc.Store(id="p-store", storage_type="memory", data=P0),
        dcc.Store(id="c-store", storage_type="memory", data=C0),
    ])
    ], fluid=False)
    # fmt: on

    @callback(
        Output("display-brot", "figure"),
        Input("brot-store", "data"),
        Input("cmap-dropdown", "value"),
        State("display-brot", "figure"),
        State("NGRID", "value"),
    )
    def replot_brot(data: list, cmap: str, fig: dict, NGRID: int):
        if NGRID is None or data is None or cmap is None:
            raise PreventUpdate

        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        data_plot = np.array(data, dtype=np.float64)
        print(np.nanmean(data_plot), np.nanmax(data_plot), np.nanmin(data_plot))
        # data_plot[data_plot < 0] = np.nan

        fig["data"][0]["z"] = data_plot
        # fig["data"][0]["hoverinfo"] = 1+3j
        fig["data"][0]["x"] = np.linspace(*rangeRe, int(NGRID))
        fig["data"][0]["y"] = np.linspace(*rangeIm, int(NGRID))

        fig["data"][0]["colorscale"] = px.colors.get_colorscale(cmap)

        return fig

    @callback(
        Output("display-julia", "figure"),
        Input("julia-store", "data"),
        Input("cmap-dropdown", "value"),
        State("display-julia", "figure"),
        State("NGRID", "value"),
    )
    def replot_julia(data: list, cmap: str, fig: dict, NGRID: int):
        if NGRID is None or data is None or cmap is None:
            raise PreventUpdate

        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        data_plot = np.array(data, dtype=np.float64)
        # data_plot[data_plot < 0] = np.nan

        fig["data"][0]["z"] = data_plot
        # fig["data"][0]["hoverinfo"] = 1+3j
        fig["data"][0]["x"] = np.linspace(*rangeRe, int(NGRID))
        fig["data"][0]["y"] = np.linspace(*rangeIm, int(NGRID))

        fig["data"][0]["colorscale"] = px.colors.get_colorscale(cmap)

        return fig

    @callback(
        Output("c-store", "data"),
        Input("display-brot", "relayoutData"),
        State("c-store", "data"),
    )
    def update_const(relayout_data: dict, const: tuple[float, float]):
        if relayout_data is None:
            raise PreventUpdate

        keys = relayout_data.keys()
        if not ("annotations[0].x" in keys and "annotations[0].y" in keys):
            raise PreventUpdate
        const = (relayout_data["annotations[0].x"], relayout_data["annotations[0].y"])
        # eq = f"$$z_0={const[0]:+.5f}{const[1]:+.5f}i$$"

        return const

    @callback(
        Output("brot-store", "data"),
        Input("display-brot", "figure"),
        Input("NGRID", "value"),
        Input("MAXITER", "value"),
        Input("POLYVAL", "value"),
    )
    def recompute_brot(fig: dict, NGRID: int, MAXITER: int, P: float):
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        data = multibrot_func(NGRID, P, MAXITER, rangeRe, rangeIm)

        return data

    @callback(
        Output("julia-store", "data"),
        Input("display-julia", "figure"),
        Input("NGRID", "value"),
        Input("MAXITER", "value"),
        Input("POLYVAL", "value"),
        Input("c-store", "data"),
    )
    def recompute_julia(
        fig: dict,
        NGRID: int,
        MAXITER: int,
        P: float,
        const: tuple[float, float],
    ):
        rangeRe = fig["layout"]["xaxis"]["range"]
        rangeIm = fig["layout"]["yaxis"]["range"]

        c = const[0] + 1j * const[1]

        data = julia_func(NGRID, c, P, MAXITER, rangeRe, rangeIm)

        return data

    # @callback(
    #     Output("input-modal", "is_open"),
    #     Input("export-btn", "n_clicks"),
    #     Input("cancel-btn", "n_clicks"),
    #     Input("submit-btn", "n_clicks"),
    #     State("input-modal", "is_open"),
    #     prevent_initial_call=True,
    # )
    # def toggle_modal(_, cancel_clicks, submit_clicks, is_open):
    #     return not is_open

    # @callback(
    #     Output("download-image", "data"),
    #     Input("submit-btn", "n_clicks"),
    #     State("export-resolution", "value"),
    #     State("export-MAXITERs", "value"),
    #     State("export-ESCAPER", "value"),
    #     State("export-filename", "value"),
    #     State("c-store", "data"),
    #     State("cmap-dropdown", "value"),
    #     State("display-brot", "figure"),
    #     prevent_initial_call=True,
    # )
    # def save_image(
    #     _,
    #     NGRID: int,
    #     MAXITER: int,
    #     ESCAPER: float,
    #     filename: str,
    #     const: tuple[float, float],
    #     cmap_name: str,
    #     fig: dict,
    # ):
    #     buf = io.BytesIO()
    #     cmap = cmaps[cmap_name]

    #     rangeRe = fig["layout"]["xaxis"]["range"]
    #     rangeIm = fig["layout"]["yaxis"]["range"]

    #     if not (filename.endswith(".png") or filename.endswith(".jpg")):
    #         print("Filename must end with .png or .jpg")
    #         raise PreventUpdate

    #     c = const[0] + const[1] * 1j

    #     print("Running computation...", end=" ", flush=True)
    #     data = multibrot_func(NGRID, c, MAXITER, ESCAPER, rangeRe, rangeIm)
    #     data -= np.nanmin(data)
    #     data = data / np.nanmax(data)

    #     print("Applying colormap...", end=" ", flush=True)
    #     rgba_image = cmap(data)
    #     rgba_image[:, :, -1] = 1

    #     print("Applying mpl save...", end=" ", flush=True)
    #     plt.imsave(buf, rgba_image, origin="lower")
    #     buf.seek(0)
    #     print("Done!")

    #     return dcc.send_bytes(buf.getvalue(), filename)

    app.run(debug=debug, use_reloader=False, jupyter_mode=jupyter_mode, port=port)


out = gui(jupyter_mode="external")
