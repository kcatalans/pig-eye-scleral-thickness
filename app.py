import io

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage import exposure, measure, morphology


# ============================================================
# Streamlit configuration
# ============================================================

st.set_page_config(
    page_title="Automatic Tissue Boundary and Thickness Analysis",
    page_icon="📏",
    layout="wide",
)

st.title("Automatic Tissue Boundary and Thickness Analysis")

st.markdown(
    """
Upload a cross-sectional tissue image. The program will:

1. Detect several possible tissue boundaries.
2. Label the detected boundaries.
3. Allow you to select two boundaries.
4. Calculate the average distance between the selected lines.
5. Display the thickness profile and summary statistics.

For scleral images, select the two boundaries that represent the outer and
inner limits of the scleral tissue you want to include.
"""
)


# ============================================================
# Helper functions
# ============================================================

def load_uploaded_image(uploaded_file):
    """
    Load an uploaded image and return:
    - RGB image
    - grayscale image
    """

    image = Image.open(uploaded_file)

    # Correct orientation if EXIF information is available
    try:
        from PIL import ImageOps
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass

    rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return rgb, gray


def normalise_image(gray):
    """
    Convert image to uint8 and normalize its intensity.
    """

    gray = np.asarray(gray)

    if gray.dtype != np.uint8:
        gray_float = gray.astype(np.float32)

        minimum = np.nanmin(gray_float)
        maximum = np.nanmax(gray_float)

        if maximum > minimum:
            gray_float = (
                (gray_float - minimum)
                / (maximum - minimum)
                * 255.0
            )

        gray = np.clip(gray_float, 0, 255).astype(np.uint8)

    return gray


def preprocess_image(
    gray,
    blur_sigma,
    clahe_clip_limit,
    clahe_grid_size,
):
    """
    Improve contrast and reduce noise before boundary detection.
    """

    gray = normalise_image(gray)

    grid_size = max(2, int(clahe_grid_size))

    clahe = cv2.createCLAHE(
        clipLimit=float(clahe_clip_limit),
        tileGridSize=(grid_size, grid_size),
    )

    enhanced = clahe.apply(gray)

    if blur_sigma > 0:
        kernel_size = int(round(blur_sigma * 6 + 1))

        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel_size = max(3, kernel_size)

        enhanced = cv2.GaussianBlur(
            enhanced,
            (kernel_size, kernel_size),
            blur_sigma,
        )

    return enhanced


def create_edge_map(
    processed,
    low_threshold,
    high_threshold,
    closing_radius,
    remove_small_objects,
):
    """
    Create an edge map using Canny edge detection.
    """

    edges = cv2.Canny(
        processed,
        int(low_threshold),
        int(high_threshold),
    )

    edge_binary = edges > 0

    if closing_radius > 0:
        footprint = morphology.disk(int(closing_radius))
        edge_binary = morphology.binary_closing(
            edge_binary,
            footprint=footprint,
        )

    if remove_small_objects > 0:
        edge_binary = morphology.remove_small_objects(
            edge_binary,
            min_size=int(remove_small_objects),
        )

    return edge_binary


def contour_to_boundary(
    contour,
    image_width,
    smoothing_sigma,
):
    """
    Convert a contour returned by skimage into a single-valued boundary
    y(x).

    For every x coordinate, the median y value is used. The resulting line
    is then interpolated and smoothed.

    Output columns:
    - x
    - y
    """

    if contour is None or len(contour) < 2:
        return None

    y_coordinates = contour[:, 0]
    x_coordinates = contour[:, 1]

    valid = (
        np.isfinite(x_coordinates)
        & np.isfinite(y_coordinates)
    )

    x_coordinates = x_coordinates[valid]
    y_coordinates = y_coordinates[valid]

    if len(x_coordinates) < 2:
        return None

    x_integer = np.round(x_coordinates).astype(int)

    valid = (
        (x_integer >= 0)
        & (x_integer < image_width)
    )

    x_integer = x_integer[valid]
    y_coordinates = y_coordinates[valid]

    if len(x_integer) < 2:
        return None

    contour_table = pd.DataFrame(
        {
            "x": x_integer,
            "y": y_coordinates,
        }
    )

    # If the contour has several y values at the same x position,
    # use the median.
    contour_table = (
        contour_table
        .groupby("x", as_index=False)["y"]
        .median()
        .sort_values("x")
    )

    existing_x = contour_table["x"].to_numpy(dtype=float)
    existing_y = contour_table["y"].to_numpy(dtype=float)

    if len(existing_x) < 2:
        return None

    x_start = int(np.ceil(existing_x.min()))
    x_end = int(np.floor(existing_x.max()))

    if x_end <= x_start:
        return None

    continuous_x = np.arange(
        x_start,
        x_end + 1,
        dtype=float,
    )

    continuous_y = np.interp(
        continuous_x,
        existing_x,
        existing_y,
    )

    if smoothing_sigma > 0 and len(continuous_y) > 3:
        continuous_y = gaussian_filter1d(
            continuous_y,
            sigma=float(smoothing_sigma),
            mode="nearest",
        )

    return np.column_stack(
        [continuous_x, continuous_y]
    )


def calculate_boundary_score(
    boundary,
    gradient_magnitude,
):
    """
    Score a boundary according to:
    - horizontal coverage
    - length
    - image-gradient strength
    """

    x = np.round(boundary[:, 0]).astype(int)
    y = np.round(boundary[:, 1]).astype(int)

    height, width = gradient_magnitude.shape

    valid = (
        (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )

    x = x[valid]
    y = y[valid]

    if len(x) == 0:
        return 0.0

    gradient_score = float(
        np.mean(gradient_magnitude[y, x])
    )

    coverage = (
        boundary[:, 0].max()
        - boundary[:, 0].min()
        + 1
    ) / width

    length_score = len(boundary) / width

    score = (
        gradient_score
        * max(coverage, 0.001)
        * max(length_score, 0.001)
    )

    return float(score)


def boundaries_are_similar(
    boundary_a,
    boundary_b,
    minimum_overlap_fraction,
    maximum_mean_distance,
):
    """
    Check whether two boundaries are probably duplicate detections.
    """

    x_a = boundary_a[:, 0]
    y_a = boundary_a[:, 1]

    x_b = boundary_b[:, 0]
    y_b = boundary_b[:, 1]

    overlap_start = max(x_a.min(), x_b.min())
    overlap_end = min(x_a.max(), x_b.max())

    if overlap_end <= overlap_start:
        return False

    overlap_width = overlap_end - overlap_start

    smaller_width = min(
        x_a.max() - x_a.min(),
        x_b.max() - x_b.min(),
    )

    if smaller_width <= 0:
        return False

    overlap_fraction = overlap_width / smaller_width

    if overlap_fraction < minimum_overlap_fraction:
        return False

    common_x = np.arange(
        int(np.ceil(overlap_start)),
        int(np.floor(overlap_end)) + 1,
        dtype=float,
    )

    if len(common_x) < 2:
        return False

    interpolated_a = np.interp(
        common_x,
        x_a,
        y_a,
    )

    interpolated_b = np.interp(
        common_x,
        x_b,
        y_b,
    )

    mean_distance = float(
        np.mean(np.abs(interpolated_a - interpolated_b))
    )

    return mean_distance <= maximum_mean_distance


def detect_boundaries(
    edge_binary,
    processed,
    minimum_boundary_length,
    minimum_horizontal_coverage,
    smoothing_sigma,
    maximum_boundaries,
    duplicate_distance,
):
    """
    Detect, filter, rank, and deduplicate boundary candidates.
    """

    height, width = processed.shape

    contours = measure.find_contours(
        edge_binary.astype(float),
        level=0.5,
    )

    gradient_x = cv2.Sobel(
        processed,
        cv2.CV_64F,
        1,
        0,
        ksize=3,
    )

    gradient_y = cv2.Sobel(
        processed,
        cv2.CV_64F,
        0,
        1,
        ksize=3,
    )

    gradient_magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    candidates = []

    for contour in contours:
        if len(contour) < minimum_boundary_length:
            continue

        boundary = contour_to_boundary(
            contour=contour,
            image_width=width,
            smoothing_sigma=smoothing_sigma,
        )

        if boundary is None:
            continue

        horizontal_span = (
            boundary[:, 0].max()
            - boundary[:, 0].min()
            + 1
        )

        coverage = horizontal_span / width

        if coverage < minimum_horizontal_coverage:
            continue

        if len(boundary) < minimum_boundary_length:
            continue

        score = calculate_boundary_score(
            boundary=boundary,
            gradient_magnitude=gradient_magnitude,
        )

        candidates.append(
            {
                "boundary": boundary,
                "score": score,
                "coverage": coverage,
                "mean_y": float(
                    np.mean(boundary[:, 1])
                ),
            }
        )

    candidates = sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True,
    )

    selected_candidates = []

    for candidate in candidates:
        is_duplicate = False

        for accepted in selected_candidates:
            if boundaries_are_similar(
                candidate["boundary"],
                accepted["boundary"],
                minimum_overlap_fraction=0.60,
                maximum_mean_distance=duplicate_distance,
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            selected_candidates.append(candidate)

        if len(selected_candidates) >= maximum_boundaries:
            break

    # Sort the final boundaries from top to bottom
    selected_candidates = sorted(
        selected_candidates,
        key=lambda item: item["mean_y"],
    )

    final_boundaries = []

    for index, candidate in enumerate(
        selected_candidates,
        start=1,
    ):
        final_boundaries.append(
            {
                "id": index,
                "name": f"Boundary {index}",
                "boundary": candidate["boundary"],
                "score": candidate["score"],
                "coverage": candidate["coverage"],
                "mean_y": candidate["mean_y"],
            }
        )

    return final_boundaries


def crop_boundary_to_range(
    boundary,
    x_start,
    x_end,
):
    """
    Crop a boundary to a selected x range.
    """

    mask = (
        (boundary[:, 0] >= x_start)
        & (boundary[:, 0] <= x_end)
    )

    return boundary[mask]


def calculate_vertical_thickness(
    boundary_1,
    boundary_2,
    x_start=None,
    x_end=None,
    measurement_spacing=1,
):
    """
    Calculate vertical thickness.

    Both boundaries are interpolated at the same x positions, and the
    absolute vertical difference is calculated:

        thickness(x) = abs(y2(x) - y1(x))

    This method is intuitive and gives one measurement per image column.
    """

    first_x_min = boundary_1[:, 0].min()
    first_x_max = boundary_1[:, 0].max()

    second_x_min = boundary_2[:, 0].min()
    second_x_max = boundary_2[:, 0].max()

    overlap_start = max(
        first_x_min,
        second_x_min,
    )

    overlap_end = min(
        first_x_max,
        second_x_max,
    )

    if x_start is not None:
        overlap_start = max(
            overlap_start,
            float(x_start),
        )

    if x_end is not None:
        overlap_end = min(
            overlap_end,
            float(x_end),
        )

    if overlap_end <= overlap_start:
        return None

    common_x = np.arange(
        int(np.ceil(overlap_start)),
        int(np.floor(overlap_end)) + 1,
        max(1, int(measurement_spacing)),
        dtype=float,
    )

    if len(common_x) < 2:
        return None

    y_1 = np.interp(
        common_x,
        boundary_1[:, 0],
        boundary_1[:, 1],
    )

    y_2 = np.interp(
        common_x,
        boundary_2[:, 0],
        boundary_2[:, 1],
    )

    thickness = np.abs(y_2 - y_1)

    valid = (
        np.isfinite(common_x)
        & np.isfinite(y_1)
        & np.isfinite(y_2)
        & np.isfinite(thickness)
    )

    result = pd.DataFrame(
        {
            "x_pixel": common_x[valid],
            "boundary_1_y_pixel": y_1[valid],
            "boundary_2_y_pixel": y_2[valid],
            "vertical_thickness_pixel": thickness[valid],
        }
    )

    return result


def calculate_nearest_distance(
    source_boundary,
    target_boundary,
    x_start=None,
    x_end=None,
    measurement_spacing=1,
):
    """
    Calculate the shortest Euclidean distance from each sampled point on
    the first boundary to the second boundary.

    This is useful when the tissue boundaries are strongly curved.
    """

    source = source_boundary.copy()
    target = target_boundary.copy()

    if x_start is not None:
        source = source[source[:, 0] >= x_start]
        target = target[target[:, 0] >= x_start]

    if x_end is not None:
        source = source[source[:, 0] <= x_end]
        target = target[target[:, 0] <= x_end]

    if len(source) < 2 or len(target) < 2:
        return None

    spacing = max(1, int(measurement_spacing))
    source = source[::spacing]

    tree = cKDTree(target)

    distances, indices = tree.query(
        source,
        k=1,
    )

    nearest_points = target[indices]

    result = pd.DataFrame(
        {
            "x_pixel": source[:, 0],
            "boundary_1_y_pixel": source[:, 1],
            "nearest_boundary_2_x_pixel": nearest_points[:, 0],
            "nearest_boundary_2_y_pixel": nearest_points[:, 1],
            "nearest_distance_pixel": distances,
        }
    )

    return result


def apply_calibration(
    results_table,
    pixels_per_unit,
    unit_name,
):
    """
    Add calibrated distance columns.
    """

    calibrated = results_table.copy()

    distance_columns = [
        column
        for column in calibrated.columns
        if column.endswith("_pixel")
        and "x_pixel" not in column
        and "y_pixel" not in column
    ]

    for column in distance_columns:
        new_name = column.replace(
            "_pixel",
            f"_{unit_name}",
        )

        calibrated[new_name] = (
            calibrated[column]
            / pixels_per_unit
        )

    return calibrated


def calculate_statistics(values):
    """
    Calculate summary statistics for a one-dimensional array.
    """

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

    standard_deviation = (
        float(np.std(values, ddof=1))
        if len(values) > 1
        else 0.0
    )

    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "sd": standard_deviation,
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
    }


def create_boundary_figure(
    rgb,
    boundaries,
    selected_ids=None,
    x_start=None,
    x_end=None,
    thickness_table=None,
    measurement_method="Vertical distance",
    display_measurement_lines=True,
    maximum_measurement_lines=40,
):
    """
    Display the image and detected boundaries with Plotly.
    """

    selected_ids = selected_ids or []

    figure = go.Figure()

    figure.add_trace(
        go.Image(z=rgb)
    )

    color_list = [
        "#00FF00",
        "#FF2D55",
        "#00BFFF",
        "#FFD700",
        "#FF00FF",
        "#00FFFF",
        "#FF8C00",
        "#7FFF00",
        "#FFFFFF",
        "#9D6CFF",
        "#FF69B4",
        "#1E90FF",
    ]

    for index, information in enumerate(boundaries):
        boundary = information["boundary"]
        boundary_id = information["id"]

        is_selected = boundary_id in selected_ids

        if is_selected:
            line_color = "#FF0000"
            line_width = 4
        else:
            line_color = color_list[index % len(color_list)]
            line_width = 2

        figure.add_trace(
            go.Scatter(
                x=boundary[:, 0],
                y=boundary[:, 1],
                mode="lines",
                name=information["name"],
                line=dict(
                    color=line_color,
                    width=line_width,
                ),
                hovertemplate=(
                    f"{information['name']}"
                    "<br>x: %{x:.1f} px"
                    "<br>y: %{y:.1f} px"
                    "<extra></extra>"
                ),
            )
        )

        middle_index = len(boundary) // 2

        figure.add_annotation(
            x=float(boundary[middle_index, 0]),
            y=float(boundary[middle_index, 1]),
            text=str(boundary_id),
            showarrow=False,
            font=dict(
                color="white",
                size=13,
            ),
            bgcolor=line_color,
            bordercolor="black",
            borderwidth=1,
            borderpad=3,
        )

    if x_start is not None:
        figure.add_vline(
            x=x_start,
            line_color="yellow",
            line_width=2,
            line_dash="dash",
        )

    if x_end is not None:
        figure.add_vline(
            x=x_end,
            line_color="yellow",
            line_width=2,
            line_dash="dash",
        )

    if (
        display_measurement_lines
        and thickness_table is not None
        and len(thickness_table) > 0
        and len(selected_ids) == 2
    ):
        number_of_lines = min(
            maximum_measurement_lines,
            len(thickness_table),
        )

        line_indices = np.linspace(
            0,
            len(thickness_table) - 1,
            number_of_lines,
        ).astype(int)

        subset = thickness_table.iloc[line_indices]

        if measurement_method == "Vertical distance":
            for _, row in subset.iterrows():
                figure.add_trace(
                    go.Scatter(
                        x=[
                            row["x_pixel"],
                            row["x_pixel"],
                        ],
                        y=[
                            row["boundary_1_y_pixel"],
                            row["boundary_2_y_pixel"],
                        ],
                        mode="lines",
                        line=dict(
                            color="yellow",
                            width=1,
                        ),
                        opacity=0.7,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

        else:
            for _, row in subset.iterrows():
                figure.add_trace(
                    go.Scatter(
                        x=[
                            row["x_pixel"],
                            row[
                                "nearest_boundary_2_x_pixel"
                            ],
                        ],
                        y=[
                            row["boundary_1_y_pixel"],
                            row[
                                "nearest_boundary_2_y_pixel"
                            ],
                        ],
                        mode="lines",
                        line=dict(
                            color="yellow",
                            width=1,
                        ),
                        opacity=0.7,
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )

    figure.update_layout(
        title="Detected boundaries",
        height=700,
        margin=dict(
            l=10,
            r=10,
            t=50,
            b=10,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
        ),
    )

    figure.update_xaxes(
        title="x position (pixels)",
        range=[0, rgb.shape[1]],
        constrain="domain",
    )

    figure.update_yaxes(
        title="y position (pixels)",
        range=[rgb.shape[0], 0],
        scaleanchor="x",
        scaleratio=1,
    )

    return figure


def create_thickness_plot(
    results,
    x_column,
    thickness_column,
    unit_name,
):
    """
    Create the thickness-profile graph.
    """

    statistics = calculate_statistics(
        results[thickness_column]
    )

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=results[x_column],
            y=results[thickness_column],
            mode="lines",
            name="Thickness",
            line=dict(
                color="#1F77B4",
                width=2,
            ),
            hovertemplate=(
                "x: %{x:.1f} px"
                f"<br>Thickness: %{{y:.3f}} {unit_name}"
                "<extra></extra>"
            ),
        )
    )

    if statistics is not None:
        figure.add_hline(
            y=statistics["mean"],
            line_color="red",
            line_width=2,
            line_dash="dash",
            annotation_text=(
                f"Mean = {statistics['mean']:.3f} "
                f"{unit_name}"
            ),
            annotation_position="top left",
        )

        figure.add_hrect(
            y0=max(
                0,
                statistics["mean"] - statistics["sd"],
            ),
            y1=statistics["mean"] + statistics["sd"],
            fillcolor="red",
            opacity=0.10,
            line_width=0,
            annotation_text="Mean ± SD",
            annotation_position="top right",
        )

    figure.update_layout(
        title="Thickness profile",
        xaxis_title="Image x position (pixels)",
        yaxis_title=f"Thickness ({unit_name})",
        height=450,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20,
        ),
    )

    return figure


def dataframe_to_csv_bytes(dataframe):
    """
    Convert a dataframe to UTF-8 CSV bytes.
    """

    return dataframe.to_csv(
        index=False
    ).encode("utf-8")


# ============================================================
# Sidebar controls
# ============================================================

st.sidebar.header("1. Upload image")

uploaded_file = st.sidebar.file_uploader(
    "Upload a cross-sectional tissue image",
    type=[
        "png",
        "jpg",
        "jpeg",
        "tif",
        "tiff",
        "bmp",
    ],
)

st.sidebar.header("2. Image preprocessing")

blur_sigma = st.sidebar.slider(
    "Gaussian blur",
    min_value=0.0,
    max_value=10.0,
    value=2.0,
    step=0.25,
    help=(
        "Higher values reduce noise but can remove small boundaries."
    ),
)

clahe_clip_limit = st.sidebar.slider(
    "Local contrast enhancement",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5,
)

clahe_grid_size = st.sidebar.slider(
    "Local contrast grid size",
    min_value=2,
    max_value=32,
    value=8,
    step=1,
)

st.sidebar.header("3. Boundary detection")

low_threshold = st.sidebar.slider(
    "Canny low threshold",
    min_value=0,
    max_value=255,
    value=25,
    step=1,
)

high_threshold = st.sidebar.slider(
    "Canny high threshold",
    min_value=0,
    max_value=255,
    value=80,
    step=1,
)

if high_threshold <= low_threshold:
    st.sidebar.warning(
        "The high threshold must be larger than the low threshold."
    )

closing_radius = st.sidebar.slider(
    "Join nearby edge segments",
    min_value=0,
    max_value=10,
    value=2,
    step=1,
    help=(
        "Connects small discontinuities in detected boundaries."
    ),
)

remove_small_objects = st.sidebar.slider(
    "Remove small edge fragments",
    min_value=0,
    max_value=2000,
    value=100,
    step=25,
)

minimum_boundary_length = st.sidebar.slider(
    "Minimum boundary length",
    min_value=10,
    max_value=2000,
    value=100,
    step=10,
)

minimum_horizontal_coverage = st.sidebar.slider(
    "Minimum horizontal image coverage",
    min_value=0.05,
    max_value=1.00,
    value=0.20,
    step=0.05,
    help=(
        "A value of 0.20 means that a boundary must cover at least "
        "20% of the image width."
    ),
)

boundary_smoothing = st.sidebar.slider(
    "Boundary smoothing",
    min_value=0.0,
    max_value=20.0,
    value=3.0,
    step=0.5,
)

maximum_boundaries = st.sidebar.slider(
    "Maximum number of boundaries",
    min_value=2,
    max_value=30,
    value=12,
    step=1,
)

duplicate_distance = st.sidebar.slider(
    "Duplicate-boundary distance",
    min_value=1.0,
    max_value=30.0,
    value=6.0,
    step=1.0,
    help=(
        "Boundaries closer than this value may be treated as duplicate "
        "detections."
    ),
)

st.sidebar.header("4. Thickness settings")

measurement_method = st.sidebar.radio(
    "Distance calculation",
    options=[
        "Vertical distance",
        "Nearest Euclidean distance",
    ],
    index=0,
    help=(
        "Vertical distance compares the lines at the same x position. "
        "Nearest Euclidean distance measures the shortest distance from "
        "each point on Boundary 1 to Boundary 2."
    ),
)

measurement_spacing = st.sidebar.slider(
    "Measurement spacing",
    min_value=1,
    max_value=50,
    value=5,
    step=1,
    help=(
        "A value of 5 measures approximately every fifth image column."
    ),
)

display_measurement_lines = st.sidebar.checkbox(
    "Show measurement lines",
    value=True,
)

st.sidebar.header("5. Calibration")

use_calibration = st.sidebar.checkbox(
    "Convert pixels to physical units",
    value=False,
)

if use_calibration:
    calibration_method = st.sidebar.radio(
        "Calibration format",
        options=[
            "Pixels per unit",
            "Known distance",
        ],
    )

    unit_name = st.sidebar.text_input(
        "Unit",
        value="µm",
    )

    if calibration_method == "Pixels per unit":
        pixels_per_unit = st.sidebar.number_input(
            f"Pixels per {unit_name}",
            min_value=0.000001,
            value=1.0,
            format="%.6f",
        )

    else:
        known_pixels = st.sidebar.number_input(
            "Known length in pixels",
            min_value=0.000001,
            value=100.0,
            format="%.3f",
        )

        known_distance = st.sidebar.number_input(
            f"Corresponding length in {unit_name}",
            min_value=0.000001,
            value=100.0,
            format="%.3f",
        )

        pixels_per_unit = known_pixels / known_distance

        st.sidebar.info(
            f"Calculated calibration: "
            f"{pixels_per_unit:.6f} pixels per {unit_name}"
        )

else:
    unit_name = "pixels"
    pixels_per_unit = 1.0


# ============================================================
# Main application
# ============================================================

if uploaded_file is None:
    st.info(
        "Upload a PNG, JPG, TIFF, or BMP image using the sidebar."
    )

    st.stop()


try:
    rgb, gray = load_uploaded_image(uploaded_file)

except Exception as error:
    st.error(
        f"The image could not be opened: {error}"
    )
    st.stop()


image_height, image_width = gray.shape

st.success(
    f"Image loaded: {image_width} × {image_height} pixels"
)

processed = preprocess_image(
    gray=gray,
    blur_sigma=blur_sigma,
    clahe_clip_limit=clahe_clip_limit,
    clahe_grid_size=clahe_grid_size,
)

if high_threshold <= low_threshold:
    st.error(
        "Increase the Canny high threshold so that it is larger than "
        "the low threshold."
    )
    st.stop()

edge_binary = create_edge_map(
    processed=processed,
    low_threshold=low_threshold,
    high_threshold=high_threshold,
    closing_radius=closing_radius,
    remove_small_objects=remove_small_objects,
)

boundaries = detect_boundaries(
    edge_binary=edge_binary,
    processed=processed,
    minimum_boundary_length=minimum_boundary_length,
    minimum_horizontal_coverage=minimum_horizontal_coverage,
    smoothing_sigma=boundary_smoothing,
    maximum_boundaries=maximum_boundaries,
    duplicate_distance=duplicate_distance,
)


# ============================================================
# Image-processing preview
# ============================================================

with st.expander(
    "Show preprocessing and edge-detection images",
    expanded=False,
):
    preview_column_1, preview_column_2, preview_column_3 = (
        st.columns(3)
    )

    with preview_column_1:
        st.image(
            rgb,
            caption="Original image",
            use_container_width=True,
        )

    with preview_column_2:
        st.image(
            processed,
            caption="Contrast-enhanced image",
            use_container_width=True,
            clamp=True,
        )

    with preview_column_3:
        st.image(
            edge_binary.astype(np.uint8) * 255,
            caption="Detected edges",
            use_container_width=True,
            clamp=True,
        )


# ============================================================
# Boundary selection
# ============================================================

st.header("Detected boundaries")

if len(boundaries) < 2:
    st.error(
        "Fewer than two suitable boundaries were detected."
    )

    st.markdown(
        """
Try the following:

- Reduce the **minimum boundary length**.
- Reduce the **minimum horizontal image coverage**.
- Lower the Canny thresholds.
- Increase **join nearby edge segments** slightly.
- Reduce Gaussian blur if fine boundaries are disappearing.
- Improve image contrast or crop the image around the tissue.
"""
    )

    empty_figure = create_boundary_figure(
        rgb=rgb,
        boundaries=boundaries,
    )

    st.plotly_chart(
        empty_figure,
        use_container_width=True,
    )

    st.stop()


st.write(
    f"Detected **{len(boundaries)} boundary candidates**. "
    "The candidates are numbered from top to bottom."
)

boundary_options = {
    information["name"]: information["id"]
    for information in boundaries
}

selection_column_1, selection_column_2 = st.columns(2)

with selection_column_1:
    selected_boundary_1_name = st.selectbox(
        "First boundary",
        options=list(boundary_options.keys()),
        index=0,
    )

with selection_column_2:
    default_second_index = min(
        1,
        len(boundary_options) - 1,
    )

    selected_boundary_2_name = st.selectbox(
        "Second boundary",
        options=list(boundary_options.keys()),
        index=default_second_index,
    )

selected_id_1 = boundary_options[
    selected_boundary_1_name
]

selected_id_2 = boundary_options[
    selected_boundary_2_name
]

if selected_id_1 == selected_id_2:
    st.warning(
        "Select two different boundaries."
    )

selected_boundary_1 = next(
    information["boundary"]
    for information in boundaries
    if information["id"] == selected_id_1
)

selected_boundary_2 = next(
    information["boundary"]
    for information in boundaries
    if information["id"] == selected_id_2
)


# ============================================================
# Measurement-region selection
# ============================================================

common_x_min = int(
    np.ceil(
        max(
            selected_boundary_1[:, 0].min(),
            selected_boundary_2[:, 0].min(),
        )
    )
)

common_x_max = int(
    np.floor(
        min(
            selected_boundary_1[:, 0].max(),
            selected_boundary_2[:, 0].max(),
        )
    )
)

if common_x_max <= common_x_min:
    st.error(
        "The selected boundaries do not overlap horizontally."
    )
    st.stop()

st.subheader("Measurement region")

st.write(
    "Select the x range over which the average thickness should be "
    "calculated. Exclude damaged edges or regions where the boundary "
    "detection is visibly incorrect."
)

selected_x_range = st.slider(
    "Horizontal measurement range",
    min_value=common_x_min,
    max_value=common_x_max,
    value=(common_x_min, common_x_max),
    step=1,
)

x_start, x_end = selected_x_range


# ============================================================
# Thickness calculation
# ============================================================

results_table = None

if selected_id_1 != selected_id_2:
    if measurement_method == "Vertical distance":
        results_table = calculate_vertical_thickness(
            boundary_1=selected_boundary_1,
            boundary_2=selected_boundary_2,
            x_start=x_start,
            x_end=x_end,
            measurement_spacing=measurement_spacing,
        )

        pixel_thickness_column = (
            "vertical_thickness_pixel"
        )

    else:
        results_table = calculate_nearest_distance(
            source_boundary=selected_boundary_1,
            target_boundary=selected_boundary_2,
            x_start=x_start,
            x_end=x_end,
            measurement_spacing=measurement_spacing,
        )

        pixel_thickness_column = (
            "nearest_distance_pixel"
        )


boundary_figure = create_boundary_figure(
    rgb=rgb,
    boundaries=boundaries,
    selected_ids=[
        selected_id_1,
        selected_id_2,
    ],
    x_start=x_start,
    x_end=x_end,
    thickness_table=results_table,
    measurement_method=measurement_method,
    display_measurement_lines=(
        display_measurement_lines
        and selected_id_1 != selected_id_2
    ),
)

st.plotly_chart(
    boundary_figure,
    use_container_width=True,
)


# ============================================================
# Boundary information table
# ============================================================

with st.expander(
    "Show information about detected boundaries",
    expanded=False,
):
    boundary_summary = []

    for information in boundaries:
        boundary = information["boundary"]

        boundary_summary.append(
            {
                "Boundary": information["name"],
                "Mean y position (pixels)": (
                    information["mean_y"]
                ),
                "Start x (pixels)": float(
                    boundary[:, 0].min()
                ),
                "End x (pixels)": float(
                    boundary[:, 0].max()
                ),
                "Horizontal coverage (%)": (
                    information["coverage"] * 100
                ),
                "Detection score": information["score"],
            }
        )

    boundary_summary_table = pd.DataFrame(
        boundary_summary
    )

    st.dataframe(
        boundary_summary_table.style.format(
            {
                "Mean y position (pixels)": "{:.1f}",
                "Start x (pixels)": "{:.1f}",
                "End x (pixels)": "{:.1f}",
                "Horizontal coverage (%)": "{:.1f}",
                "Detection score": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# Results
# ============================================================

if selected_id_1 == selected_id_2:
    st.stop()

if results_table is None or len(results_table) == 0:
    st.error(
        "No valid thickness measurements could be calculated for the "
        "selected boundaries and x range."
    )
    st.stop()

if use_calibration:
    results_table = apply_calibration(
        results_table=results_table,
        pixels_per_unit=pixels_per_unit,
        unit_name=unit_name,
    )

    if measurement_method == "Vertical distance":
        thickness_column = (
            f"vertical_thickness_{unit_name}"
        )
    else:
        thickness_column = (
            f"nearest_distance_{unit_name}"
        )

    display_unit = unit_name

else:
    thickness_column = pixel_thickness_column
    display_unit = "pixels"


statistics = calculate_statistics(
    results_table[thickness_column]
)

if statistics is None:
    st.error(
        "The calculated thickness values are invalid."
    )
    st.stop()


st.header("Thickness results")

metric_column_1, metric_column_2, metric_column_3 = (
    st.columns(3)
)

with metric_column_1:
    st.metric(
        "Mean thickness",
        f"{statistics['mean']:.3f} {display_unit}",
    )

    st.metric(
        "Median thickness",
        f"{statistics['median']:.3f} {display_unit}",
    )

with metric_column_2:
    st.metric(
        "Standard deviation",
        f"{statistics['sd']:.3f} {display_unit}",
    )

    st.metric(
        "Number of measurements",
        f"{statistics['n']}",
    )

with metric_column_3:
    st.metric(
        "Minimum thickness",
        f"{statistics['minimum']:.3f} {display_unit}",
    )

    st.metric(
        "Maximum thickness",
        f"{statistics['maximum']:.3f} {display_unit}",
    )


st.markdown(
    f"""
### Result interpretation

- Selected boundaries: **{selected_boundary_1_name}** and
  **{selected_boundary_2_name}**
- Measurement method: **{measurement_method}**
- Measurement range: **x = {x_start} to {x_end} pixels**
- Average thickness:
  **{statistics['mean']:.3f} ± {statistics['sd']:.3f}
  {display_unit}**
- Median thickness:
  **{statistics['median']:.3f} {display_unit}**
- Interquartile range:
  **{statistics['q1']:.3f} to {statistics['q3']:.3f}
  {display_unit}**
"""
)


# ============================================================
# Thickness profile
# ============================================================

thickness_figure = create_thickness_plot(
    results=results_table,
    x_column="x_pixel",
    thickness_column=thickness_column,
    unit_name=display_unit,
)

st.plotly_chart(
    thickness_figure,
    use_container_width=True,
)


# ============================================================
# Results table and download
# ============================================================

with st.expander(
    "Show individual thickness measurements",
    expanded=False,
):
    st.dataframe(
        results_table,
        use_container_width=True,
        hide_index=True,
    )


summary_table = pd.DataFrame(
    [
        {
            "First boundary": selected_boundary_1_name,
            "Second boundary": selected_boundary_2_name,
            "Measurement method": measurement_method,
            "Measurement start x": x_start,
            "Measurement end x": x_end,
            "Measurement spacing": measurement_spacing,
            "Unit": display_unit,
            "Number of measurements": statistics["n"],
            "Mean thickness": statistics["mean"],
            "Standard deviation": statistics["sd"],
            "Median thickness": statistics["median"],
            "Minimum thickness": statistics["minimum"],
            "Maximum thickness": statistics["maximum"],
            "First quartile": statistics["q1"],
            "Third quartile": statistics["q3"],
        }
    ]
)

download_column_1, download_column_2 = st.columns(2)

with download_column_1:
    st.download_button(
        label="Download thickness measurements",
        data=dataframe_to_csv_bytes(results_table),
        file_name="thickness_measurements.csv",
        mime="text/csv",
    )

with download_column_2:
    st.download_button(
        label="Download summary",
        data=dataframe_to_csv_bytes(summary_table),
        file_name="thickness_summary.csv",
        mime="text/csv",
    )


# ============================================================
# Methodological note
# ============================================================

with st.expander(
    "Important information about the two distance methods",
    expanded=False,
):
    st.markdown(
        """
### Vertical distance

For each x position, the program calculates:

**Thickness(x) = |y₂(x) − y₁(x)|**

This method is easy to interpret and is generally suitable when the two
boundaries are approximately horizontal and follow each other.

### Nearest Euclidean distance

For each point on the first boundary, the program finds the nearest point
on the second boundary.

This can be more appropriate for strongly curved tissue, but it is not
exactly the same as measuring along the perpendicular normal of the tissue
surface. It may also underestimate thickness if one line contains loops,
branches, or incorrect detections.

### Recommended approach for scleral profiles

Start with **Vertical distance** when the scleral profile is oriented
approximately horizontally. Use the yellow measurement lines to confirm
that the program is measuring the intended tissue region.

The reported mean should only be accepted after visually checking:

- both selected boundaries;
- the selected x range;
- the yellow measurement lines;
- regions containing tears, folds, shadows, or detached tissue.
"""
    )
