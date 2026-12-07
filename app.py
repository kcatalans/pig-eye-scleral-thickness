import io
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw
from scipy.interpolate import splprep, splev
from streamlit_drawable_canvas import st_canvas


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sclera Boundary Thickness Analysis",
    page_icon="🔬",
    layout="wide",
)


# ============================================================
# CONSTANTS
# ============================================================

OUTER_COLOR = "#FFFF00"
INNER_COLOR = "#FF00FF"
NORMAL_COLOR = "#00BFFF"

MAX_CANVAS_WIDTH = 900
MAX_CANVAS_HEIGHT = 750


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_image(uploaded_file):
    """
    Load an uploaded image and convert it to RGB.
    """
    return Image.open(uploaded_file).convert("RGB")


def crop_pil_image(image, x_start, x_end, y_start, y_end):
    """
    Crop a PIL image using pixel coordinates.
    """
    return image.crop(
        (
            int(x_start),
            int(y_start),
            int(x_end),
            int(y_end),
        )
    )


def calculate_display_size(image_width, image_height):
    """
    Scale an image for display while preserving aspect ratio.
    """
    width_scale = MAX_CANVAS_WIDTH / image_width
    height_scale = MAX_CANVAS_HEIGHT / image_height

    scale = min(
        width_scale,
        height_scale,
        1.0,
    )

    display_width = max(
        1,
        int(round(image_width * scale)),
    )

    display_height = max(
        1,
        int(round(image_height * scale)),
    )

    return display_width, display_height, scale


def pil_image_to_png_bytes(image):
    """
    Convert a PIL image to downloadable PNG bytes.
    """
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# ============================================================
# FABRIC.JS / CANVAS PATH EXTRACTION
# ============================================================

def extract_points_from_fabric_path(path_data):
    """
    Extract visible path points from a Fabric.js path.

    A freehand line can contain commands such as:
    M, L, Q and C.

    For Q and C commands, the final endpoint is retained.
    """
    points = []

    if path_data is None:
        return points

    for command in path_data:
        if not command:
            continue

        command_type = str(command[0]).upper()

        try:
            if command_type in ["M", "L"]:
                if len(command) >= 3:
                    points.append(
                        (
                            float(command[-2]),
                            float(command[-1]),
                        )
                    )

            elif command_type == "Q":
                if len(command) >= 5:
                    points.append(
                        (
                            float(command[-2]),
                            float(command[-1]),
                        )
                    )

            elif command_type == "C":
                if len(command) >= 7:
                    points.append(
                        (
                            float(command[-2]),
                            float(command[-1]),
                        )
                    )

        except (TypeError, ValueError):
            continue

    return points


def transform_fabric_points(
    points,
    fabric_object,
):
    """
    Apply the Fabric.js object's translation and scale.

    Freehand paths normally have pathOffset, left, top,
    scaleX and scaleY properties.
    """
    if len(points) == 0:
        return np.empty((0, 2), dtype=float)

    left = float(
        fabric_object.get("left", 0.0)
    )

    top = float(
        fabric_object.get("top", 0.0)
    )

    scale_x = float(
        fabric_object.get("scaleX", 1.0)
    )

    scale_y = float(
        fabric_object.get("scaleY", 1.0)
    )

    path_offset = fabric_object.get(
        "pathOffset",
        {
            "x": 0.0,
            "y": 0.0,
        },
    )

    offset_x = float(
        path_offset.get("x", 0.0)
    )

    offset_y = float(
        path_offset.get("y", 0.0)
    )

    transformed = []

    for x_value, y_value in points:
        transformed_x = (
            left
            + (x_value - offset_x) * scale_x
        )

        transformed_y = (
            top
            + (y_value - offset_y) * scale_y
        )

        transformed.append(
            (
                transformed_x,
                transformed_y,
            )
        )

    return np.asarray(
        transformed,
        dtype=float,
    )


def remove_consecutive_duplicate_points(points):
    """
    Remove sequential duplicate or nearly duplicate points.
    """
    if points is None or len(points) == 0:
        return np.empty((0, 2), dtype=float)

    cleaned = [points[0]]

    for point in points[1:]:
        distance = np.linalg.norm(
            point - cleaned[-1]
        )

        if distance > 0.25:
            cleaned.append(point)

    return np.asarray(
        cleaned,
        dtype=float,
    )


def extract_boundary_from_canvas(
    canvas_json,
    display_to_original_scale_x,
    display_to_original_scale_y,
):
    """
    Extract a boundary from all freehand paths on one canvas.

    Multiple strokes are permitted. Strokes are ordered and connected
    according to their nearest endpoints.
    """
    if canvas_json is None:
        return np.empty((0, 2), dtype=float)

    objects = canvas_json.get(
        "objects",
        [],
    )

    path_segments = []

    for fabric_object in objects:
        if fabric_object.get("type") != "path":
            continue

        raw_points = extract_points_from_fabric_path(
            fabric_object.get("path")
        )

        transformed_points = transform_fabric_points(
            raw_points,
            fabric_object,
        )

        transformed_points = (
            remove_consecutive_duplicate_points(
                transformed_points
            )
        )

        if len(transformed_points) >= 2:
            path_segments.append(
                transformed_points
            )

    if len(path_segments) == 0:
        return np.empty((0, 2), dtype=float)

    ordered_points = path_segments.pop(0)

    while len(path_segments) > 0:
        current_end = ordered_points[-1]

        best_index = None
        best_reverse = False
        best_distance = np.inf

        for index, segment in enumerate(
            path_segments
        ):
            distance_to_start = np.linalg.norm(
                current_end - segment[0]
            )

            distance_to_end = np.linalg.norm(
                current_end - segment[-1]
            )

            if distance_to_start < best_distance:
                best_distance = distance_to_start
                best_index = index
                best_reverse = False

            if distance_to_end < best_distance:
                best_distance = distance_to_end
                best_index = index
                best_reverse = True

        next_segment = path_segments.pop(
            best_index
        )

        if best_reverse:
            next_segment = next_segment[::-1]

        ordered_points = np.vstack(
            [
                ordered_points,
                next_segment,
            ]
        )

    ordered_points = (
        remove_consecutive_duplicate_points(
            ordered_points
        )
    )

    original_points = ordered_points.copy()

    original_points[:, 0] *= (
        display_to_original_scale_x
    )

    original_points[:, 1] *= (
        display_to_original_scale_y
    )

    return original_points


# ============================================================
# BOUNDARY PROCESSING
# ============================================================

def cumulative_arc_length(points):
    """
    Calculate cumulative distance along a polyline.
    """
    if len(points) < 2:
        return np.zeros(len(points))

    segment_lengths = np.linalg.norm(
        np.diff(points, axis=0),
        axis=1,
    )

    return np.concatenate(
        [
            [0.0],
            np.cumsum(segment_lengths),
        ]
    )


def resample_polyline(points, number_of_points):
    """
    Resample a polyline uniformly by arc length.
    """
    if len(points) < 2:
        return points.copy()

    arc_length = cumulative_arc_length(points)

    total_length = arc_length[-1]

    if total_length <= 0:
        return points.copy()

    target_distances = np.linspace(
        0,
        total_length,
        number_of_points,
    )

    resampled_x = np.interp(
        target_distances,
        arc_length,
        points[:, 0],
    )

    resampled_y = np.interp(
        target_distances,
        arc_length,
        points[:, 1],
    )

    return np.column_stack(
        [
            resampled_x,
            resampled_y,
        ]
    )


def smooth_boundary(
    points,
    smoothing_strength,
    number_of_output_points=1500,
):
    """
    Fit a smooth parametric B-spline to a manually drawn boundary.

    The curve is parameterized by cumulative arc length, so the method
    does not assume the boundary can be expressed as x(y) or y(x).
    """
    points = remove_consecutive_duplicate_points(
        points
    )

    if len(points) < 4:
        raise ValueError(
            "At least four distinct boundary points are required."
        )

    resampled_input = resample_polyline(
        points,
        min(
            max(len(points), 80),
            500,
        ),
    )

    if len(resampled_input) < 4:
        raise ValueError(
            "The boundary does not contain enough distinct points."
        )

    spline_degree = min(
        3,
        len(resampled_input) - 1,
    )

    smoothing_parameter = (
        float(smoothing_strength)
        * len(resampled_input)
    )

    spline, parameter = splprep(
        [
            resampled_input[:, 0],
            resampled_input[:, 1],
        ],
        s=smoothing_parameter,
        k=spline_degree,
    )

    dense_parameter = np.linspace(
        0.0,
        1.0,
        number_of_output_points,
    )

    x_smooth, y_smooth = splev(
        dense_parameter,
        spline,
    )

    dx, dy = splev(
        dense_parameter,
        spline,
        der=1,
    )

    curve = np.column_stack(
        [
            x_smooth,
            y_smooth,
        ]
    )

    derivatives = np.column_stack(
        [
            dx,
            dy,
        ]
    )

    return curve, derivatives


def normalize_vectors(vectors):
    """
    Normalize a collection of two-dimensional vectors.
    """
    magnitudes = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    magnitudes[
        magnitudes < 1e-12
    ] = 1.0

    return vectors / magnitudes


def calculate_normals(derivatives):
    """
    Calculate local normal vectors from curve derivatives.

    For tangent (dx, dy), a normal is (-dy, dx).
    """
    normals = np.column_stack(
        [
            -derivatives[:, 1],
            derivatives[:, 0],
        ]
    )

    return normalize_vectors(normals)


# ============================================================
# LINE AND CURVE INTERSECTION
# ============================================================

def cross_product_2d(vector_a, vector_b):
    """
    Two-dimensional scalar cross product.
    """
    return (
        vector_a[0] * vector_b[1]
        - vector_a[1] * vector_b[0]
    )


def intersect_infinite_line_with_segment(
    line_origin,
    line_direction,
    segment_start,
    segment_end,
):
    """
    Intersect an infinite line with a finite line segment.

    Infinite line:
        line_origin + t * line_direction

    Segment:
        segment_start + u * (segment_end - segment_start)

    Returns:
        t, u, intersection point

    or None when no valid segment intersection exists.
    """
    segment_direction = (
        segment_end - segment_start
    )

    denominator = cross_product_2d(
        line_direction,
        segment_direction,
    )

    if abs(denominator) < 1e-12:
        return None

    difference = (
        segment_start - line_origin
    )

    t_value = (
        cross_product_2d(
            difference,
            segment_direction,
        )
        / denominator
    )

    u_value = (
        cross_product_2d(
            difference,
            line_direction,
        )
        / denominator
    )

    if (
        u_value < -1e-9
        or u_value > 1.0 + 1e-9
    ):
        return None

    intersection_point = (
        line_origin
        + t_value * line_direction
    )

    return (
        float(t_value),
        float(u_value),
        intersection_point,
    )


def find_closest_curve_intersection(
    line_origin,
    normal_direction,
    target_curve,
    maximum_distance_pixels,
):
    """
    Find the closest intersection between a local normal line
    and the target boundary.

    Both normal directions are allowed. This prevents the user from
    needing to draw the boundaries in a specific left-to-right order.
    """
    best_result = None
    best_absolute_distance = np.inf

    for segment_index in range(
        len(target_curve) - 1
    ):
        result = (
            intersect_infinite_line_with_segment(
                line_origin,
                normal_direction,
                target_curve[segment_index],
                target_curve[
                    segment_index + 1
                ],
            )
        )

        if result is None:
            continue

        t_value, _, intersection_point = result

        absolute_distance = abs(t_value)

        if absolute_distance < 1e-6:
            continue

        if (
            absolute_distance
            > maximum_distance_pixels
        ):
            continue

        if (
            absolute_distance
            < best_absolute_distance
        ):
            best_absolute_distance = (
                absolute_distance
            )

            best_result = {
                "signed_distance_px": (
                    float(t_value)
                ),
                "distance_px": float(
                    absolute_distance
                ),
                "intersection": (
                    intersection_point
                ),
                "target_segment_index": (
                    segment_index
                ),
            }

    return best_result


# ============================================================
# THICKNESS CALCULATION
# ============================================================

def calculate_normal_thickness(
    reference_curve,
    reference_derivatives,
    target_curve,
    micrometres_per_pixel,
    measurement_spacing_pixels,
    start_exclusion_fraction,
    end_exclusion_fraction,
    maximum_distance_pixels,
    maximum_normal_angle_deviation,
):
    """
    Measure the distance from the reference boundary to the target
    boundary along local normals to the reference boundary.
    """
    reference_arc_length = cumulative_arc_length(
        reference_curve
    )

    total_reference_length = (
        reference_arc_length[-1]
    )

    if total_reference_length <= 0:
        return pd.DataFrame()

    start_distance = (
        total_reference_length
        * start_exclusion_fraction
    )

    end_distance = (
        total_reference_length
        * (
            1.0
            - end_exclusion_fraction
        )
    )

    if end_distance <= start_distance:
        return pd.DataFrame()

    measurement_distances = np.arange(
        start_distance,
        end_distance
        + measurement_spacing_pixels * 0.5,
        measurement_spacing_pixels,
    )

    normals = calculate_normals(
        reference_derivatives
    )

    rows = []

    previous_normal = None

    for measurement_number, arc_position in enumerate(
        measurement_distances,
        start=1,
    ):
        curve_index = int(
            np.argmin(
                np.abs(
                    reference_arc_length
                    - arc_position
                )
            )
        )

        reference_point = (
            reference_curve[curve_index]
        )

        normal_vector = normals[curve_index]

        if previous_normal is not None:
            dot_product = float(
                np.clip(
                    np.dot(
                        previous_normal,
                        normal_vector,
                    ),
                    -1.0,
                    1.0,
                )
            )

            angle_change = math.degrees(
                math.acos(
                    abs(dot_product)
                )
            )

            if (
                angle_change
                > maximum_normal_angle_deviation
            ):
                continue

        intersection = (
            find_closest_curve_intersection(
                reference_point,
                normal_vector,
                target_curve,
                maximum_distance_pixels,
            )
        )

        if intersection is None:
            continue

        target_point = intersection[
            "intersection"
        ]

        distance_pixels = intersection[
            "distance_px"
        ]

        distance_micrometres = (
            distance_pixels
            * micrometres_per_pixel
        )

        signed_distance = intersection[
            "signed_distance_px"
        ]

        directed_normal = normal_vector.copy()

        if signed_distance < 0:
            directed_normal *= -1.0

        tangent_vector = (
            reference_derivatives[
                curve_index
            ]
        )

        tangent_norm = np.linalg.norm(
            tangent_vector
        )

        if tangent_norm > 0:
            tangent_vector = (
                tangent_vector
                / tangent_norm
            )

        normal_tangent_angle = math.degrees(
            math.acos(
                np.clip(
                    abs(
                        np.dot(
                            tangent_vector,
                            directed_normal,
                        )
                    ),
                    -1.0,
                    1.0,
                )
            )
        )

        rows.append(
            {
                "measurement_number": (
                    measurement_number
                ),
                "arc_position_px": float(
                    arc_position
                ),
                "reference_x_px": float(
                    reference_point[0]
                ),
                "reference_y_px": float(
                    reference_point[1]
                ),
                "target_x_px": float(
                    target_point[0]
                ),
                "target_y_px": float(
                    target_point[1]
                ),
                "normal_x": float(
                    directed_normal[0]
                ),
                "normal_y": float(
                    directed_normal[1]
                ),
                "normal_tangent_angle_deg": (
                    float(
                        normal_tangent_angle
                    )
                ),
                "thickness_px": float(
                    distance_pixels
                ),
                "thickness_um": float(
                    distance_micrometres
                ),
            }
        )

        previous_normal = normal_vector

    return pd.DataFrame(rows)


def filter_measurements_by_percentile(
    measurements,
    lower_percentile,
    upper_percentile,
):
    """
    Optionally remove extreme thickness values.
    """
    if measurements.empty:
        return measurements.copy(), np.nan, np.nan

    lower_limit = np.percentile(
        measurements["thickness_um"],
        lower_percentile,
    )

    upper_limit = np.percentile(
        measurements["thickness_um"],
        upper_percentile,
    )

    filtered = measurements[
        (
            measurements["thickness_um"]
            >= lower_limit
        )
        &
        (
            measurements["thickness_um"]
            <= upper_limit
        )
    ].copy()

    return (
        filtered,
        float(lower_limit),
        float(upper_limit),
    )


# ============================================================
# ANNOTATED IMAGE
# ============================================================

def convert_array_points_to_tuples(points):
    """
    Convert NumPy points to integer tuples for Pillow drawing.
    """
    return [
        (
            int(round(point[0])),
            int(round(point[1])),
        )
        for point in points
    ]


def create_annotated_image(
    cropped_image,
    outer_curve,
    inner_curve,
    measurements,
    display_every,
):
    """
    Draw boundaries and normal measurements on the cropped image.
    """
    annotated = cropped_image.copy()

    draw = ImageDraw.Draw(
        annotated
    )

    if len(outer_curve) >= 2:
        draw.line(
            convert_array_points_to_tuples(
                outer_curve
            ),
            fill=(255, 255, 0),
            width=3,
        )

    if len(inner_curve) >= 2:
        draw.line(
            convert_array_points_to_tuples(
                inner_curve
            ),
            fill=(255, 0, 255),
            width=3,
        )

    if not measurements.empty:
        display_rows = measurements.iloc[
            ::display_every
        ]

        for _, row in display_rows.iterrows():
            reference_point = (
                int(
                    round(
                        row[
                            "reference_x_px"
                        ]
                    )
                ),
                int(
                    round(
                        row[
                            "reference_y_px"
                        ]
                    )
                ),
            )

            target_point = (
                int(
                    round(
                        row[
                            "target_x_px"
                        ]
                    )
                ),
                int(
                    round(
                        row[
                            "target_y_px"
                        ]
                    )
                ),
            )

            draw.line(
                [
                    reference_point,
                    target_point,
                ],
                fill=(0, 191, 255),
                width=2,
            )

            radius = 3

            draw.ellipse(
                [
                    (
                        reference_point[0]
                        - radius,
                        reference_point[1]
                        - radius,
                    ),
                    (
                        reference_point[0]
                        + radius,
                        reference_point[1]
                        + radius,
                    ),
                ],
                fill=(255, 255, 0),
            )

            draw.ellipse(
                [
                    (
                        target_point[0]
                        - radius,
                        target_point[1]
                        - radius,
                    ),
                    (
                        target_point[0]
                        + radius,
                        target_point[1]
                        + radius,
                    ),
                ],
                fill=(255, 0, 255),
            )

    return annotated


# ============================================================
# PLOTS
# ============================================================

def create_thickness_profile_plot(measurements):
    """
    Plot thickness against distance along the reference boundary.
    """
    figure, axis = plt.subplots(
        figsize=(8, 4.5)
    )

    if not measurements.empty:
        axis.plot(
            measurements[
                "arc_position_px"
            ],
            measurements[
                "thickness_um"
            ],
            marker="o",
            markersize=3,
            linewidth=1.2,
        )

        mean_value = measurements[
            "thickness_um"
        ].mean()

        axis.axhline(
            mean_value,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Mean = "
                f"{mean_value:.1f} µm"
            ),
        )

        axis.legend()

    axis.set_xlabel(
        "Position along reference boundary (pixels)"
    )

    axis.set_ylabel(
        "Normal thickness (µm)"
    )

    axis.set_title(
        "Scleral thickness profile"
    )

    axis.grid(
        alpha=0.25
    )

    figure.tight_layout()

    return figure


def create_distribution_plot(measurements):
    """
    Create thickness histogram.
    """
    figure, axis = plt.subplots(
        figsize=(7, 4.5)
    )

    if not measurements.empty:
        number_of_bins = min(
            20,
            max(
                5,
                int(
                    np.sqrt(
                        len(measurements)
                    )
                ),
            ),
        )

        axis.hist(
            measurements[
                "thickness_um"
            ],
            bins=number_of_bins,
            edgecolor="black",
            alpha=0.8,
        )

        mean_value = measurements[
            "thickness_um"
        ].mean()

        median_value = measurements[
            "thickness_um"
        ].median()

        axis.axvline(
            mean_value,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Mean = "
                f"{mean_value:.1f} µm"
            ),
        )

        axis.axvline(
            median_value,
            linestyle=":",
            linewidth=1.5,
            label=(
                f"Median = "
                f"{median_value:.1f} µm"
            ),
        )

        axis.legend()

    axis.set_xlabel(
        "Normal thickness (µm)"
    )

    axis.set_ylabel(
        "Number of measurements"
    )

    axis.set_title(
        "Thickness distribution"
    )

    figure.tight_layout()

    return figure


# ============================================================
# APPLICATION TITLE
# ============================================================

st.title(
    "Sclera Boundary Thickness Analysis"
)

st.write(
    """
    Draw the two tissue boundaries manually. The application measures
    the distance between the boundaries along lines that are locally
    **normal, or 90°, to the selected reference boundary**.
    """
)

st.info(
    """
    This method does not use brightness to decide the tissue thickness.
    The yellow and magenta boundaries drawn by the user define exactly
    what is measured.
    """
)


# ============================================================
# SIDEBAR: IMAGE
# ============================================================

st.sidebar.header(
    "1. Upload image"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload TIFF, TIF, PNG, JPG or JPEG",
    type=[
        "tif",
        "tiff",
        "png",
        "jpg",
        "jpeg",
    ],
)

if uploaded_file is None:
    st.info(
        "Upload an image using the sidebar."
    )

    st.stop()


original_image = load_image(
    uploaded_file
)

original_width, original_height = (
    original_image.size
)

st.sidebar.write(
    f"Original image: "
    f"{original_width} × "
    f"{original_height} pixels"
)


# ============================================================
# SIDEBAR: CROP
# ============================================================

st.sidebar.header(
    "2. Crop analysis region"
)

use_full_image = st.sidebar.checkbox(
    "Use full image",
    value=False,
)

if use_full_image:
    x_start = 0
    x_end = original_width
    y_start = 0
    y_end = original_height

else:
    default_x_end = min(
        original_width,
        max(
            1,
            int(
                original_width * 0.62
            ),
        ),
    )

    default_y_end = min(
        original_height,
        max(
            1,
            int(
                original_height * 0.62
            ),
        ),
    )

    x_start, x_end = st.sidebar.slider(
        "Horizontal crop, x",
        min_value=0,
        max_value=original_width,
        value=(
            0,
            default_x_end,
        ),
        step=1,
    )

    y_start, y_end = st.sidebar.slider(
        "Vertical crop, y",
        min_value=0,
        max_value=original_height,
        value=(
            0,
            default_y_end,
        ),
        step=1,
    )

if (
    x_end <= x_start
    or y_end <= y_start
):
    st.error(
        "The selected crop has no area."
    )

    st.stop()


cropped_image = crop_pil_image(
    original_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_width, crop_height = (
    cropped_image.size
)

display_width, display_height, _ = (
    calculate_display_size(
        crop_width,
        crop_height,
    )
)

canvas_background = cropped_image.resize(
    (
        display_width,
        display_height,
    ),
    Image.Resampling.LANCZOS,
)

display_to_original_scale_x = (
    crop_width / display_width
)

display_to_original_scale_y = (
    crop_height / display_height
)


# ============================================================
# SIDEBAR: CALIBRATION
# ============================================================

st.sidebar.header(
    "3. Calibration"
)

calibration_method = st.sidebar.radio(
    "Calibration method",
    options=[
        "Scale bar",
        "Enter µm per pixel",
    ],
)

if calibration_method == "Scale bar":
    scale_bar_micrometres = (
        st.sidebar.number_input(
            "Scale-bar value (µm)",
            min_value=0.001,
            value=300.0,
            step=1.0,
            format="%.3f",
        )
    )

    scale_bar_pixels = (
        st.sidebar.number_input(
            "Scale-bar length (pixels)",
            min_value=0.001,
            value=95.0,
            step=1.0,
            format="%.3f",
            help=(
                "Measure this in the original image, "
                "not from a screenshot."
            ),
        )
    )

    micrometres_per_pixel = (
        scale_bar_micrometres
        / scale_bar_pixels
    )

else:
    micrometres_per_pixel = (
        st.sidebar.number_input(
            "Calibration (µm/pixel)",
            min_value=0.000001,
            value=1.0,
            step=0.01,
            format="%.6f",
        )
    )

st.sidebar.metric(
    "Current calibration",
    (
        f"{micrometres_per_pixel:.6f} "
        "µm/pixel"
    ),
)


# ============================================================
# SIDEBAR: CURVE SETTINGS
# ============================================================

st.sidebar.header(
    "4. Boundary settings"
)

drawing_width = st.sidebar.slider(
    "Drawing-line width",
    min_value=1,
    max_value=10,
    value=3,
    step=1,
)

smoothing_strength = st.sidebar.slider(
    "Boundary smoothing",
    min_value=0.0,
    max_value=100.0,
    value=8.0,
    step=0.5,
    help=(
        "Increase slightly if the normal lines jump because "
        "of small hand-drawing irregularities."
    ),
)

reference_boundary = st.sidebar.selectbox(
    "Boundary defining the 90° normal",
    options=[
        "Outer boundary",
        "Inner boundary",
    ],
)


# ============================================================
# SIDEBAR: MEASUREMENT SETTINGS
# ============================================================

st.sidebar.header(
    "5. Measurement settings"
)

measurement_spacing_pixels = (
    st.sidebar.slider(
        "Spacing along reference boundary (pixels)",
        min_value=1.0,
        max_value=50.0,
        value=8.0,
        step=1.0,
    )
)

start_exclusion_percent = (
    st.sidebar.slider(
        "Exclude start of boundary (%)",
        min_value=0,
        max_value=40,
        value=5,
        step=1,
    )
)

end_exclusion_percent = (
    st.sidebar.slider(
        "Exclude end of boundary (%)",
        min_value=0,
        max_value=40,
        value=5,
        step=1,
    )
)

maximum_distance_pixels = (
    st.sidebar.number_input(
        "Maximum plausible thickness (pixels)",
        min_value=1.0,
        value=float(
            max(
                crop_width,
                crop_height,
            )
        ),
        step=10.0,
        help=(
            "Intersections farther than this value are rejected."
        ),
    )
)

maximum_normal_angle_deviation = (
    st.sidebar.slider(
        "Maximum change between neighboring normals (degrees)",
        min_value=1.0,
        max_value=90.0,
        value=60.0,
        step=1.0,
        help=(
            "This rejects unstable normals caused by sharp "
            "drawing irregularities."
        ),
    )
)

display_every = st.sidebar.slider(
    "Display every nth normal",
    min_value=1,
    max_value=20,
    value=2,
    step=1,
)


# ============================================================
# SIDEBAR: FILTERING
# ============================================================

st.sidebar.header(
    "6. Optional filtering"
)

remove_outliers = st.sidebar.checkbox(
    "Remove extreme percentile values",
    value=False,
)

if remove_outliers:
    lower_percentile = st.sidebar.slider(
        "Lower percentile",
        min_value=0.0,
        max_value=20.0,
        value=2.5,
        step=0.5,
    )

    upper_percentile = st.sidebar.slider(
        "Upper percentile",
        min_value=80.0,
        max_value=100.0,
        value=97.5,
        step=0.5,
    )

else:
    lower_percentile = 0.0
    upper_percentile = 100.0


# ============================================================
# DRAW BOUNDARIES
# ============================================================

st.header(
    "Draw the two tissue boundaries"
)

st.markdown(
    """
    1. Draw **one continuous yellow line** along the outer tissue edge.
    2. Draw **one continuous magenta line** along the corresponding
       inner tissue edge.
    3. Draw both boundaries in approximately the same direction,
       for example from top to bottom.
    4. Do not follow the white horizontal or vertical frame lines.
    5. Use the canvas undo control if a line is incorrect.
    """
)

drawing_column_1, drawing_column_2 = st.columns(
    2
)

with drawing_column_1:
    st.subheader(
        "Outer boundary"
    )

    st.caption(
        "Draw the outer edge in yellow."
    )

    outer_canvas = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=drawing_width,
        stroke_color=OUTER_COLOR,
        background_image=canvas_background,
        update_streamlit=True,
        height=display_height,
        width=display_width,
        drawing_mode="freedraw",
        display_toolbar=True,
        key="outer_boundary_canvas",
    )

with drawing_column_2:
    st.subheader(
        "Inner boundary"
    )

    st.caption(
        "Draw the inner edge in magenta."
    )

    inner_canvas = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=drawing_width,
        stroke_color=INNER_COLOR,
        background_image=canvas_background,
        update_streamlit=True,
        height=display_height,
        width=display_width,
        drawing_mode="freedraw",
        display_toolbar=True,
        key="inner_boundary_canvas",
    )


# ============================================================
# EXTRACT DRAWINGS
# ============================================================

outer_points = extract_boundary_from_canvas(
    outer_canvas.json_data,
    display_to_original_scale_x,
    display_to_original_scale_y,
)

inner_points = extract_boundary_from_canvas(
    inner_canvas.json_data,
    display_to_original_scale_x,
    display_to_original_scale_y,
)


# ============================================================
# VALIDATION
# ============================================================

if len(outer_points) < 4:
    st.warning(
        "Draw the yellow outer boundary to calculate thickness."
    )

if len(inner_points) < 4:
    st.warning(
        "Draw the magenta inner boundary to calculate thickness."
    )

if (
    len(outer_points) < 4
    or len(inner_points) < 4
):
    st.stop()


# ============================================================
# SMOOTH CURVES
# ============================================================

try:
    outer_curve, outer_derivatives = (
        smooth_boundary(
            outer_points,
            smoothing_strength,
        )
    )

    inner_curve, inner_derivatives = (
        smooth_boundary(
            inner_points,
            smoothing_strength,
        )
    )

except Exception as error:
    st.error(
        f"Boundary fitting failed: {error}"
    )

    st.info(
        """
        Clear the affected canvas and redraw each boundary as one
        smooth, continuous line.
        """
    )

    st.stop()


# ============================================================
# SELECT REFERENCE AND TARGET
# ============================================================

if reference_boundary == "Outer boundary":
    reference_curve = outer_curve
    reference_derivatives = (
        outer_derivatives
    )
    target_curve = inner_curve

else:
    reference_curve = inner_curve
    reference_derivatives = (
        inner_derivatives
    )
    target_curve = outer_curve


# ============================================================
# CALCULATE THICKNESS
# ============================================================

raw_measurements = calculate_normal_thickness(
    reference_curve=reference_curve,
    reference_derivatives=reference_derivatives,
    target_curve=target_curve,
    micrometres_per_pixel=micrometres_per_pixel,
    measurement_spacing_pixels=measurement_spacing_pixels,
    start_exclusion_fraction=(
        start_exclusion_percent / 100.0
    ),
    end_exclusion_fraction=(
        end_exclusion_percent / 100.0
    ),
    maximum_distance_pixels=maximum_distance_pixels,
    maximum_normal_angle_deviation=(
        maximum_normal_angle_deviation
    ),
)

if (
    remove_outliers
    and not raw_measurements.empty
):
    measurements, lower_limit, upper_limit = (
        filter_measurements_by_percentile(
            raw_measurements,
            lower_percentile,
            upper_percentile,
        )
    )

else:
    measurements = (
        raw_measurements.copy()
    )

    lower_limit = np.nan
    upper_limit = np.nan


# ============================================================
# CREATE OUTPUT IMAGE
# ============================================================

annotated_image = create_annotated_image(
    cropped_image=cropped_image,
    outer_curve=outer_curve,
    inner_curve=inner_curve,
    measurements=measurements,
    display_every=display_every,
)


# ============================================================
# RESULTS TABS
# ============================================================

results_tab, validation_tab, data_tab, method_tab = st.tabs(
    [
        "Results",
        "Boundary validation",
        "Measurements",
        "Method",
    ]
)


# ============================================================
# RESULTS TAB
# ============================================================

with results_tab:
    st.header(
        "Normal thickness result"
    )

    if measurements.empty:
        st.error(
            """
            No valid intersections were found between the normal
            lines and the opposite boundary.
            """
        )

        st.markdown(
            """
            Try the following:

            - redraw both boundaries over the same tissue length;
            - increase the maximum plausible thickness;
            - increase boundary smoothing slightly;
            - reduce start/end exclusions;
            - make sure the two boundaries do not cross.
            """
        )

    else:
        mean_thickness = measurements[
            "thickness_um"
        ].mean()

        standard_deviation = measurements[
            "thickness_um"
        ].std(ddof=1)

        median_thickness = measurements[
            "thickness_um"
        ].median()

        minimum_thickness = measurements[
            "thickness_um"
        ].min()

        maximum_thickness = measurements[
            "thickness_um"
        ].max()

        number_of_measurements = len(
            measurements
        )

        coefficient_of_variation = (
            standard_deviation
            / mean_thickness
            * 100.0
            if mean_thickness != 0
            else np.nan
        )

        average_normal_angle = (
            measurements[
                "normal_tangent_angle_deg"
            ].mean()
        )

        metric_columns = st.columns(
            5
        )

        metric_columns[0].metric(
            "Mean thickness",
            f"{mean_thickness:.1f} µm",
        )

        metric_columns[1].metric(
            "SD",
            f"{standard_deviation:.1f} µm",
        )

        metric_columns[2].metric(
            "Median",
            f"{median_thickness:.1f} µm",
        )

        metric_columns[3].metric(
            "Valid normals",
            str(number_of_measurements),
        )

        metric_columns[4].metric(
            "Mean angle",
            f"{average_normal_angle:.1f}°",
        )

        st.success(
            f"""
            **Average scleral thickness:
            {mean_thickness:.1f} ±
            {standard_deviation:.1f} µm
            (mean ± SD, n = {number_of_measurements}).**
            """
        )

        st.caption(
            f"""
            Thickness was measured along local normals to the
            **{reference_boundary.lower()}**. The calculated
            normal-to-tangent angle should be approximately 90°.
            """
        )

        result_column_1, result_column_2 = (
            st.columns(
                [
                    1.35,
                    1.0,
                ]
            )
        )

        with result_column_1:
            st.image(
                annotated_image,
                caption=(
                    "Yellow = outer boundary; "
                    "magenta = inner boundary; "
                    "blue = normal thickness measurements"
                ),
                use_container_width=True,
            )

        with result_column_2:
            profile_figure = (
                create_thickness_profile_plot(
                    measurements
                )
            )

            st.pyplot(
                profile_figure
            )

            plt.close(
                profile_figure
            )

        distribution_figure = (
            create_distribution_plot(
                measurements
            )
        )

        st.pyplot(
            distribution_figure
        )

        plt.close(
            distribution_figure
        )

        summary_table = pd.DataFrame(
            {
                "Parameter": [
                    "Reference boundary",
                    "Mean thickness",
                    "Standard deviation",
                    "Median thickness",
                    "Minimum thickness",
                    "Maximum thickness",
                    "Coefficient of variation",
                    "Valid measurements",
                    "Mean normal-to-tangent angle",
                    "Calibration",
                    "Measurement spacing",
                ],
                "Value": [
                    reference_boundary,
                    f"{mean_thickness:.3f} µm",
                    (
                        f"{standard_deviation:.3f} "
                        "µm"
                    ),
                    f"{median_thickness:.3f} µm",
                    f"{minimum_thickness:.3f} µm",
                    f"{maximum_thickness:.3f} µm",
                    (
                        f"{coefficient_of_variation:.2f} "
                        "%"
                    ),
                    str(number_of_measurements),
                    (
                        f"{average_normal_angle:.3f}°"
                    ),
                    (
                        f"{micrometres_per_pixel:.6f} "
                        "µm/pixel"
                    ),
                    (
                        f"{measurement_spacing_pixels:.1f} "
                        "pixels"
                    ),
                ],
            }
        )

        st.dataframe(
            summary_table,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# VALIDATION TAB
# ============================================================

with validation_tab:
    st.header(
        "Check the fitted boundaries"
    )

    st.image(
        annotated_image,
        caption=(
            "Verify that both fitted curves follow the intended "
            "tissue edges and that the blue lines cross the tissue "
            "in a sensible direction."
        ),
        use_container_width=True,
    )

    st.markdown(
        """
        Accept the result only when:

        - the yellow curve follows the outer tissue edge;
        - the magenta curve follows the inner tissue edge;
        - the blue lines connect the corresponding tissue surfaces;
        - the blue lines do not jump to unrelated structures;
        - the blue lines are locally perpendicular to the selected
          reference boundary;
        - the boundaries do not follow the white frame lines.
        """
    )

    validation_columns = st.columns(
        3
    )

    validation_columns[0].metric(
        "Outer drawn points",
        str(len(outer_points)),
    )

    validation_columns[1].metric(
        "Inner drawn points",
        str(len(inner_points)),
    )

    validation_columns[2].metric(
        "Valid intersections",
        str(len(measurements)),
    )

    if (
        len(raw_measurements) > 0
        and len(measurements)
        < len(raw_measurements)
    ):
        st.info(
            f"""
            {len(raw_measurements) - len(measurements)}
            measurements were removed by percentile filtering.
            """
        )


# ============================================================
# DATA TAB
# ============================================================

with data_tab:
    st.header(
        "Individual normal measurements"
    )

    if measurements.empty:
        st.info(
            "No measurements are available."
        )

    else:
        display_measurements = (
            measurements.copy()
        )

        numeric_columns = [
            "arc_position_px",
            "reference_x_px",
            "reference_y_px",
            "target_x_px",
            "target_y_px",
            "normal_x",
            "normal_y",
            "normal_tangent_angle_deg",
            "thickness_px",
            "thickness_um",
        ]

        display_measurements[
            numeric_columns
        ] = display_measurements[
            numeric_columns
        ].round(4)

        st.dataframe(
            display_measurements,
            use_container_width=True,
            hide_index=True,
        )

        measurement_csv = (
            display_measurements
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            label="Download measurements CSV",
            data=measurement_csv,
            file_name=(
                "sclera_normal_thickness_measurements.csv"
            ),
            mime="text/csv",
        )

        summary_csv = (
            summary_table
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            label="Download summary CSV",
            data=summary_csv,
            file_name=(
                "sclera_normal_thickness_summary.csv"
            ),
            mime="text/csv",
        )

        annotated_png = (
            pil_image_to_png_bytes(
                annotated_image
            )
        )

        st.download_button(
            label="Download annotated image",
            data=annotated_png,
            file_name=(
                "sclera_normal_thickness_overlay.png"
            ),
            mime="image/png",
        )

        outer_boundary_table = pd.DataFrame(
            {
                "outer_x_px": (
                    outer_curve[:, 0]
                ),
                "outer_y_px": (
                    outer_curve[:, 1]
                ),
            }
        )

        inner_boundary_table = pd.DataFrame(
            {
                "inner_x_px": (
                    inner_curve[:, 0]
                ),
                "inner_y_px": (
                    inner_curve[:, 1]
                ),
            }
        )

        boundary_table = pd.concat(
            [
                outer_boundary_table,
                inner_boundary_table,
            ],
            axis=1,
        )

        boundary_csv = (
            boundary_table
            .to_csv(index=False)
            .encode("utf-8")
        )

        st.download_button(
            label="Download fitted boundaries CSV",
            data=boundary_csv,
            file_name=(
                "sclera_fitted_boundaries.csv"
            ),
            mime="text/csv",
        )

        if remove_outliers:
            st.caption(
                f"""
                Percentile filtering retained thicknesses from
                {lower_limit:.2f} to {upper_limit:.2f} µm.
                """
            )


# ============================================================
# METHOD TAB
# ============================================================

with method_tab:
    st.header(
        "Measurement definition"
    )

    st.write(
        """
        The application measures the distance between two manually
        defined tissue boundaries. The measurement direction is set by
        the local normal of the selected reference boundary.
        """
    )

    st.latex(
        r"""
        \mathbf{n}(s)=
        \frac{(-y'(s),x'(s))}
        {\sqrt{x'(s)^2+y'(s)^2}}
        """
    )

    st.write(
        """
        The local tangent and local normal are perpendicular:
        """
    )

    st.latex(
        r"""
        \mathbf{t}(s)\cdot\mathbf{n}(s)=0
        """
    )

    st.write(
        """
        The thickness is the distance from a point on the reference
        boundary to the closest intersection of its normal line with
        the opposite boundary:
        """
    )

    st.latex(
        r"""
        T(s)=
        \left\|
        \mathbf{q}(s)-\mathbf{r}(s)
        \right\|
        """
    )

    st.subheader(
        "Important interpretation"
    )

    st.markdown(
        """
        - Selecting **Outer boundary** means every blue measurement is
          90° to the local tangent of the outer boundary.
        - Selecting **Inner boundary** means every blue measurement is
          90° to the local tangent of the inner boundary.
        - A measurement line will not generally be exactly 90° to both
          boundaries unless the boundaries are locally parallel.
        - The result depends on which anatomical limits are traced.
        - Use the same tracing definition for every sclera sample.
        """
    )

    st.subheader(
        "Recommended workflow"
    )

    st.markdown(
        """
        1. Use the original TIFF whenever possible.
        2. Crop to one profile view.
        3. Enter the verified microscope calibration.
        4. Draw both boundaries over the same tissue length.
        5. Begin with the outer boundary as the normal reference.
        6. Use approximately 5–10 pixels between normal measurements.
        7. Exclude about 5% from each end to reduce end effects.
        8. Adjust smoothing only enough to remove hand-drawing noise.
        9. Visually inspect every blue normal before accepting the mean.
        10. Apply identical settings and boundary definitions across
            samples intended for comparison.
        """
    )

    st.warning(
        """
        Do not use the default 95-pixel scale-bar value as a verified
        calibration. Measure the scale bar in the original exported
        image or enter the microscope's known µm/pixel calibration.
        """
    )
