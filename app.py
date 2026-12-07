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

MAX_CANVAS_WIDTH = 800
MAX_CANVAS_HEIGHT = 750


# ============================================================
# IMAGE FUNCTIONS
# ============================================================

def load_image(uploaded_file):
    """
    Load an uploaded image and convert it to RGB.
    """
    return Image.open(uploaded_file).convert("RGB")


def crop_image(
    image,
    x_start,
    x_end,
    y_start,
    y_end,
):
    """
    Crop an image using original-image pixel coordinates.
    """
    return image.crop(
        (
            int(x_start),
            int(y_start),
            int(x_end),
            int(y_end),
        )
    )


def determine_canvas_size(
    image_width,
    image_height,
):
    """
    Resize the image for the drawing canvas while preserving
    its aspect ratio.
    """
    width_scale = (
        MAX_CANVAS_WIDTH / image_width
    )

    height_scale = (
        MAX_CANVAS_HEIGHT / image_height
    )

    scale = min(
        width_scale,
        height_scale,
        1.0,
    )

    canvas_width = max(
        1,
        int(round(image_width * scale)),
    )

    canvas_height = max(
        1,
        int(round(image_height * scale)),
    )

    return (
        canvas_width,
        canvas_height,
    )


def image_to_png_bytes(image):
    """
    Convert a PIL image into downloadable PNG bytes.
    """
    output = io.BytesIO()

    image.save(
        output,
        format="PNG",
    )

    return output.getvalue()


# ============================================================
# CANVAS PATH EXTRACTION
# ============================================================

def extract_path_coordinates(path_commands):
    """
    Extract visible endpoints from a Fabric.js path.

    Freehand paths normally contain:
    M = move
    L = line
    Q = quadratic curve
    C = cubic curve
    """
    points = []

    if path_commands is None:
        return points

    for command in path_commands:

        if not command:
            continue

        command_type = str(
            command[0]
        ).upper()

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

        except (
            TypeError,
            ValueError,
        ):
            continue

    return points


def apply_fabric_transform(
    points,
    fabric_object,
):
    """
    Convert Fabric.js path coordinates into canvas coordinates.
    """
    if len(points) == 0:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    left = float(
        fabric_object.get(
            "left",
            0.0,
        )
    )

    top = float(
        fabric_object.get(
            "top",
            0.0,
        )
    )

    scale_x = float(
        fabric_object.get(
            "scaleX",
            1.0,
        )
    )

    scale_y = float(
        fabric_object.get(
            "scaleY",
            1.0,
        )
    )

    path_offset = fabric_object.get(
        "pathOffset",
        {
            "x": 0.0,
            "y": 0.0,
        },
    )

    offset_x = float(
        path_offset.get(
            "x",
            0.0,
        )
    )

    offset_y = float(
        path_offset.get(
            "y",
            0.0,
        )
    )

    transformed_points = []

    for x_value, y_value in points:

        transformed_x = (
            left
            + (
                x_value
                - offset_x
            )
            * scale_x
        )

        transformed_y = (
            top
            + (
                y_value
                - offset_y
            )
            * scale_y
        )

        transformed_points.append(
            (
                transformed_x,
                transformed_y,
            )
        )

    return np.asarray(
        transformed_points,
        dtype=float,
    )


def remove_duplicate_points(
    points,
    minimum_distance=0.25,
):
    """
    Remove sequential duplicate or nearly duplicate points.
    """
    if points is None:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    if len(points) == 0:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    cleaned_points = [
        points[0]
    ]

    for point in points[1:]:

        distance = np.linalg.norm(
            point
            - cleaned_points[-1]
        )

        if distance > minimum_distance:
            cleaned_points.append(
                point
            )

    return np.asarray(
        cleaned_points,
        dtype=float,
    )


def join_path_segments(path_segments):
    """
    Join multiple drawing strokes according to the closest endpoints.

    Drawing one continuous line is still recommended.
    """
    if len(path_segments) == 0:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    ordered_points = (
        path_segments.pop(0)
    )

    while len(path_segments) > 0:

        current_endpoint = (
            ordered_points[-1]
        )

        best_index = None
        best_reverse = False
        best_distance = np.inf

        for index, segment in enumerate(
            path_segments
        ):

            distance_to_start = (
                np.linalg.norm(
                    current_endpoint
                    - segment[0]
                )
            )

            distance_to_end = (
                np.linalg.norm(
                    current_endpoint
                    - segment[-1]
                )
            )

            if (
                distance_to_start
                < best_distance
            ):
                best_distance = (
                    distance_to_start
                )

                best_index = index
                best_reverse = False

            if (
                distance_to_end
                < best_distance
            ):
                best_distance = (
                    distance_to_end
                )

                best_index = index
                best_reverse = True

        next_segment = (
            path_segments.pop(
                best_index
            )
        )

        if best_reverse:
            next_segment = (
                next_segment[::-1]
            )

        ordered_points = np.vstack(
            [
                ordered_points,
                next_segment,
            ]
        )

    return remove_duplicate_points(
        ordered_points
    )


def extract_boundary_from_canvas(
    canvas_json,
    scale_x,
    scale_y,
):
    """
    Extract a complete boundary from a drawable canvas and convert
    display coordinates back to original crop coordinates.
    """
    if canvas_json is None:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    canvas_objects = canvas_json.get(
        "objects",
        [],
    )

    path_segments = []

    for fabric_object in canvas_objects:

        if (
            fabric_object.get("type")
            != "path"
        ):
            continue

        raw_points = (
            extract_path_coordinates(
                fabric_object.get(
                    "path"
                )
            )
        )

        transformed_points = (
            apply_fabric_transform(
                raw_points,
                fabric_object,
            )
        )

        transformed_points = (
            remove_duplicate_points(
                transformed_points
            )
        )

        if len(transformed_points) >= 2:
            path_segments.append(
                transformed_points
            )

    if len(path_segments) == 0:
        return np.empty(
            (0, 2),
            dtype=float,
        )

    combined_points = (
        join_path_segments(
            path_segments
        )
    )

    combined_points[
        :,
        0,
    ] *= scale_x

    combined_points[
        :,
        1,
    ] *= scale_y

    return combined_points


# ============================================================
# CURVE PROCESSING
# ============================================================

def cumulative_arc_length(points):
    """
    Calculate cumulative distance along a polyline.
    """
    if len(points) < 2:
        return np.zeros(
            len(points)
        )

    segment_lengths = np.linalg.norm(
        np.diff(
            points,
            axis=0,
        ),
        axis=1,
    )

    return np.concatenate(
        [
            [0.0],
            np.cumsum(
                segment_lengths
            ),
        ]
    )


def resample_polyline(
    points,
    number_of_points,
):
    """
    Resample a polyline uniformly according to arc length.
    """
    if len(points) < 2:
        return points.copy()

    arc_length = (
        cumulative_arc_length(
            points
        )
    )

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


def fit_smooth_boundary(
    points,
    smoothing_strength,
    output_points=1200,
):
    """
    Fit a smooth two-dimensional B-spline through a drawn boundary.

    The curve is parametric, so it can contain vertical portions.
    """
    points = remove_duplicate_points(
        points
    )

    if len(points) < 4:
        raise ValueError(
            "At least four distinct points are required."
        )

    resampled_points = (
        resample_polyline(
            points,
            number_of_points=min(
                max(
                    len(points),
                    80,
                ),
                500,
            ),
        )
    )

    if len(resampled_points) < 4:
        raise ValueError(
            "The boundary does not contain enough distinct points."
        )

    spline_degree = min(
        3,
        len(resampled_points) - 1,
    )

    smoothing_parameter = (
        float(smoothing_strength)
        * len(resampled_points)
    )

    spline, _ = splprep(
        [
            resampled_points[:, 0],
            resampled_points[:, 1],
        ],
        s=smoothing_parameter,
        k=spline_degree,
    )

    spline_parameter = np.linspace(
        0.0,
        1.0,
        output_points,
    )

    smooth_x, smooth_y = splev(
        spline_parameter,
        spline,
    )

    derivative_x, derivative_y = (
        splev(
            spline_parameter,
            spline,
            der=1,
        )
    )

    smooth_curve = np.column_stack(
        [
            smooth_x,
            smooth_y,
        ]
    )

    derivatives = np.column_stack(
        [
            derivative_x,
            derivative_y,
        ]
    )

    return (
        smooth_curve,
        derivatives,
    )


def normalize_vectors(vectors):
    """
    Normalize a set of two-dimensional vectors.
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


def calculate_normals(
    derivatives,
):
    """
    Calculate local normal vectors.

    For tangent (dx, dy), a normal is (-dy, dx).
    """
    normals = np.column_stack(
        [
            -derivatives[:, 1],
            derivatives[:, 0],
        ]
    )

    return normalize_vectors(
        normals
    )


# ============================================================
# LINE INTERSECTIONS
# ============================================================

def cross_product_2d(
    vector_a,
    vector_b,
):
    """
    Return the scalar 2D cross product.
    """
    return (
        vector_a[0]
        * vector_b[1]
        - vector_a[1]
        * vector_b[0]
    )


def intersect_line_with_segment(
    line_origin,
    line_direction,
    segment_start,
    segment_end,
):
    """
    Intersect an infinite line with one finite line segment.

    Infinite line:
        origin + t * direction

    Segment:
        start + u * (end - start)

    A valid segment intersection requires 0 <= u <= 1.
    """
    segment_direction = (
        segment_end
        - segment_start
    )

    denominator = cross_product_2d(
        line_direction,
        segment_direction,
    )

    if abs(denominator) < 1e-12:
        return None

    difference = (
        segment_start
        - line_origin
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
        u_value < 0.0
        or u_value > 1.0
    ):
        return None

    intersection_point = (
        line_origin
        + t_value
        * line_direction
    )

    return (
        float(t_value),
        intersection_point,
    )


def find_closest_intersection(
    line_origin,
    normal_direction,
    target_curve,
    maximum_distance_pixels,
):
    """
    Find the closest valid intersection between a normal line and
    the opposite boundary.
    """
    best_result = None
    best_distance = np.inf

    for segment_index in range(
        len(target_curve) - 1
    ):

        intersection = (
            intersect_line_with_segment(
                line_origin,
                normal_direction,
                target_curve[
                    segment_index
                ],
                target_curve[
                    segment_index + 1
                ],
            )
        )

        if intersection is None:
            continue

        (
            signed_distance,
            intersection_point,
        ) = intersection

        absolute_distance = abs(
            signed_distance
        )

        if absolute_distance < 1e-6:
            continue

        if (
            absolute_distance
            > maximum_distance_pixels
        ):
            continue

        if (
            absolute_distance
            < best_distance
        ):
            best_distance = (
                absolute_distance
            )

            best_result = {
                "signed_distance_px": (
                    signed_distance
                ),
                "distance_px": (
                    absolute_distance
                ),
                "intersection": (
                    intersection_point
                ),
            }

    return best_result


# ============================================================
# THICKNESS MEASUREMENT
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
):
    """
    Measure the distance from the selected reference boundary to the
    opposite boundary along local normals to the reference boundary.
    """
    reference_arc_length = (
        cumulative_arc_length(
            reference_curve
        )
    )

    total_length = (
        reference_arc_length[-1]
    )

    if total_length <= 0:
        return pd.DataFrame()

    start_position = (
        total_length
        * start_exclusion_fraction
    )

    end_position = (
        total_length
        * (
            1.0
            - end_exclusion_fraction
        )
    )

    if end_position <= start_position:
        return pd.DataFrame()

    measurement_positions = np.arange(
        start_position,
        end_position
        + measurement_spacing_pixels
        * 0.5,
        measurement_spacing_pixels,
    )

    normals = calculate_normals(
        reference_derivatives
    )

    measurement_rows = []

    for (
        measurement_number,
        arc_position,
    ) in enumerate(
        measurement_positions,
        start=1,
    ):

        reference_index = int(
            np.argmin(
                np.abs(
                    reference_arc_length
                    - arc_position
                )
            )
        )

        reference_point = (
            reference_curve[
                reference_index
            ]
        )

        normal_vector = (
            normals[
                reference_index
            ]
        )

        intersection = (
            find_closest_intersection(
                line_origin=reference_point,
                normal_direction=normal_vector,
                target_curve=target_curve,
                maximum_distance_pixels=(
                    maximum_distance_pixels
                ),
            )
        )

        if intersection is None:
            continue

        target_point = intersection[
            "intersection"
        ]

        thickness_pixels = intersection[
            "distance_px"
        ]

        thickness_micrometres = (
            thickness_pixels
            * micrometres_per_pixel
        )

        directed_normal = (
            normal_vector.copy()
        )

        if (
            intersection[
                "signed_distance_px"
            ]
            < 0
        ):
            directed_normal *= -1.0

        tangent_vector = (
            reference_derivatives[
                reference_index
            ]
        )

        tangent_magnitude = (
            np.linalg.norm(
                tangent_vector
            )
        )

        if tangent_magnitude > 0:
            tangent_vector = (
                tangent_vector
                / tangent_magnitude
            )

        angle_radians = math.acos(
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

        angle_degrees = math.degrees(
            angle_radians
        )

        measurement_rows.append(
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
                        angle_degrees
                    )
                ),
                "thickness_px": float(
                    thickness_pixels
                ),
                "thickness_um": float(
                    thickness_micrometres
                ),
            }
        )

    return pd.DataFrame(
        measurement_rows
    )


def filter_measurements(
    measurements,
    lower_percentile,
    upper_percentile,
):
    """
    Optionally remove percentile extremes.
    """
    if measurements.empty:
        return (
            measurements.copy(),
            np.nan,
            np.nan,
        )

    lower_limit = np.percentile(
        measurements[
            "thickness_um"
        ],
        lower_percentile,
    )

    upper_limit = np.percentile(
        measurements[
            "thickness_um"
        ],
        upper_percentile,
    )

    filtered_measurements = (
        measurements[
            (
                measurements[
                    "thickness_um"
                ]
                >= lower_limit
            )
            &
            (
                measurements[
                    "thickness_um"
                ]
                <= upper_limit
            )
        ]
        .copy()
    )

    return (
        filtered_measurements,
        float(lower_limit),
        float(upper_limit),
    )


# ============================================================
# ANNOTATED IMAGE
# ============================================================

def points_to_integer_tuples(
    points,
):
    """
    Convert NumPy coordinates into points usable by Pillow.
    """
    return [
        (
            int(round(point[0])),
            int(round(point[1])),
        )
        for point in points
    ]


def create_annotated_image(
    image,
    outer_curve,
    inner_curve,
    measurements,
    display_every,
):
    """
    Draw boundaries and normal measurements over the original crop.
    """
    annotated_image = image.copy()

    drawing = ImageDraw.Draw(
        annotated_image
    )

    if len(outer_curve) >= 2:

        drawing.line(
            points_to_integer_tuples(
                outer_curve
            ),
            fill=(255, 255, 0),
            width=3,
        )

    if len(inner_curve) >= 2:

        drawing.line(
            points_to_integer_tuples(
                inner_curve
            ),
            fill=(255, 0, 255),
            width=3,
        )

    if not measurements.empty:

        displayed_measurements = (
            measurements.iloc[
                ::display_every
            ]
        )

        for _, row in (
            displayed_measurements.iterrows()
        ):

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

            drawing.line(
                [
                    reference_point,
                    target_point,
                ],
                fill=(0, 191, 255),
                width=2,
            )

            radius = 3

            drawing.ellipse(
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

            drawing.ellipse(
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

    return annotated_image


# ============================================================
# PLOTS
# ============================================================

def create_profile_plot(
    measurements,
):
    """
    Plot thickness against the position along the reference boundary.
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


def create_histogram(
    measurements,
):
    """
    Plot the distribution of measured thicknesses.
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
# APP HEADING
# ============================================================

st.title(
    "Sclera Boundary Thickness Analysis"
)

st.write(
    """
    Draw the two tissue boundaries manually. The application measures
    the distance between them along lines that are locally **normal,
    meaning 90°, to the selected reference boundary**.
    """
)

st.info(
    """
    The yellow and magenta boundaries define exactly what is measured.
    Image brightness is not used to determine the tissue thickness.
    """
)


# ============================================================
# SIDEBAR: IMAGE
# ============================================================

st.sidebar.header(
    "1. Upload image"
)

uploaded_file = (
    st.sidebar.file_uploader(
        "Upload TIFF, TIF, PNG, JPG or JPEG",
        type=[
            "tif",
            "tiff",
            "png",
            "jpg",
            "jpeg",
        ],
    )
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

    x_start, x_end = (
        st.sidebar.slider(
            "Horizontal crop, x",
            min_value=0,
            max_value=original_width,
            value=(
                0,
                default_x_end,
            ),
            step=1,
        )
    )

    y_start, y_end = (
        st.sidebar.slider(
            "Vertical crop, y",
            min_value=0,
            max_value=original_height,
            value=(
                0,
                default_y_end,
            ),
            step=1,
        )
    )


if (
    x_end <= x_start
    or y_end <= y_start
):

    st.error(
        "The crop has no area."
    )

    st.stop()


cropped_image = crop_image(
    original_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_width, crop_height = (
    cropped_image.size
)

canvas_width, canvas_height = (
    determine_canvas_size(
        crop_width,
        crop_height,
    )
)

canvas_background = cropped_image.resize(
    (
        canvas_width,
        canvas_height,
    ),
    Image.Resampling.LANCZOS,
)

canvas_to_original_x = (
    crop_width
    / canvas_width
)

canvas_to_original_y = (
    crop_height
    / canvas_height
)


# ============================================================
# SIDEBAR: CALIBRATION
# ============================================================

st.sidebar.header(
    "3. Calibration"
)

calibration_method = (
    st.sidebar.radio(
        "Calibration method",
        [
            "Scale bar",
            "Enter µm per pixel",
        ],
    )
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
            "Scale-bar length in original pixels",
            min_value=0.001,
            value=95.0,
            step=1.0,
            format="%.3f",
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
# SIDEBAR: DRAWING AND CURVES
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

smoothing_strength = (
    st.sidebar.slider(
        "Boundary smoothing",
        min_value=0.0,
        max_value=100.0,
        value=8.0,
        step=0.5,
        help=(
            "Increase slightly if the fitted boundary "
            "or normal lines are too irregular."
        ),
    )
)

reference_boundary = (
    st.sidebar.selectbox(
        "Boundary defining the 90° normal",
        [
            "Outer boundary",
            "Inner boundary",
        ],
    )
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
# SIDEBAR: OUTLIER FILTER
# ============================================================

st.sidebar.header(
    "6. Optional filtering"
)

remove_outliers = (
    st.sidebar.checkbox(
        "Remove extreme percentile values",
        value=False,
    )
)

if remove_outliers:

    lower_percentile = (
        st.sidebar.slider(
            "Lower percentile",
            min_value=0.0,
            max_value=20.0,
            value=2.5,
            step=0.5,
        )
    )

    upper_percentile = (
        st.sidebar.slider(
            "Upper percentile",
            min_value=80.0,
            max_value=100.0,
            value=97.5,
            step=0.5,
        )
    )

else:

    lower_percentile = 0.0
    upper_percentile = 100.0


# ============================================================
# DRAWING CANVASES
# ============================================================

st.header(
    "Draw the two tissue boundaries"
)

st.markdown(
    """
    1. Draw one continuous **yellow line** along the outer tissue edge.
    2. Draw one continuous **magenta line** along the inner tissue edge.
    3. Draw both boundaries in approximately the same direction.
    4. Draw over the same section length on both canvases.
    5. Avoid the white frame/reference lines.
    """
)

outer_column, inner_column = (
    st.columns(2)
)

with outer_column:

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
        height=canvas_height,
        width=canvas_width,
        drawing_mode="freedraw",
        key="outer_boundary_canvas",
    )


with inner_column:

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
        height=canvas_height,
        width=canvas_width,
        drawing_mode="freedraw",
        key="inner_boundary_canvas",
    )


# ============================================================
# EXTRACT BOUNDARIES
# ============================================================

outer_points = (
    extract_boundary_from_canvas(
        outer_canvas.json_data,
        canvas_to_original_x,
        canvas_to_original_y,
    )
)

inner_points = (
    extract_boundary_from_canvas(
        inner_canvas.json_data,
        canvas_to_original_x,
        canvas_to_original_y,
    )
)


if len(outer_points) < 4:

    st.warning(
        "Draw the yellow outer boundary."
    )


if len(inner_points) < 4:

    st.warning(
        "Draw the magenta inner boundary."
    )


if (
    len(outer_points) < 4
    or len(inner_points) < 4
):

    st.stop()


# ============================================================
# FIT BOUNDARIES
# ============================================================

try:

    (
        outer_curve,
        outer_derivatives,
    ) = fit_smooth_boundary(
        outer_points,
        smoothing_strength,
    )

    (
        inner_curve,
        inner_derivatives,
    ) = fit_smooth_boundary(
        inner_points,
        smoothing_strength,
    )

except Exception as error:

    st.error(
        f"Boundary fitting failed: {error}"
    )

    st.info(
        """
        Clear the affected canvas and redraw each boundary
        as one smooth continuous line.
        """
    )

    st.stop()


# ============================================================
# SELECT REFERENCE BOUNDARY
# ============================================================

if (
    reference_boundary
    == "Outer boundary"
):

    reference_curve = (
        outer_curve
    )

    reference_derivatives = (
        outer_derivatives
    )

    target_curve = (
        inner_curve
    )

else:

    reference_curve = (
        inner_curve
    )

    reference_derivatives = (
        inner_derivatives
    )

    target_curve = (
        outer_curve
    )


# ============================================================
# CALCULATE THICKNESS
# ============================================================

raw_measurements = (
    calculate_normal_thickness(
        reference_curve=(
            reference_curve
        ),
        reference_derivatives=(
            reference_derivatives
        ),
        target_curve=(
            target_curve
        ),
        micrometres_per_pixel=(
            micrometres_per_pixel
        ),
        measurement_spacing_pixels=(
            measurement_spacing_pixels
        ),
        start_exclusion_fraction=(
            start_exclusion_percent
            / 100.0
        ),
        end_exclusion_fraction=(
            end_exclusion_percent
            / 100.0
        ),
        maximum_distance_pixels=(
            maximum_distance_pixels
        ),
    )
)


if (
    remove_outliers
    and not raw_measurements.empty
):

    (
        measurements,
        lower_limit,
        upper_limit,
    ) = filter_measurements(
        raw_measurements,
        lower_percentile,
        upper_percentile,
    )

else:

    measurements = (
        raw_measurements.copy()
    )

    lower_limit = np.nan
    upper_limit = np.nan


annotated_image = (
    create_annotated_image(
        image=cropped_image,
        outer_curve=outer_curve,
        inner_curve=inner_curve,
        measurements=measurements,
        display_every=display_every,
    )
)


# ============================================================
# RESULTS TABS
# ============================================================

results_tab, validation_tab, data_tab, method_tab = (
    st.tabs(
        [
            "Results",
            "Boundary validation",
            "Measurements",
            "Method",
        ]
    )
)


# ============================================================
# RESULTS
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
            Try:

            - drawing both boundaries over the same tissue length;
            - increasing the maximum plausible thickness;
            - increasing boundary smoothing slightly;
            - reducing the start and end exclusions;
            - checking that the two boundaries do not cross.
            """
        )

    else:

        mean_thickness = (
            measurements[
                "thickness_um"
            ].mean()
        )

        standard_deviation = (
            measurements[
                "thickness_um"
            ].std(ddof=1)
        )

        median_thickness = (
            measurements[
                "thickness_um"
            ].median()
        )

        minimum_thickness = (
            measurements[
                "thickness_um"
            ].min()
        )

        maximum_thickness = (
            measurements[
                "thickness_um"
            ].max()
        )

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

        mean_angle = measurements[
            "normal_tangent_angle_deg"
        ].mean()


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
            f"{mean_angle:.1f}°",
        )


        st.success(
            f"""
            **Average scleral thickness:
            {mean_thickness:.1f} ±
            {standard_deviation:.1f} µm
            (mean ± SD, n = {number_of_measurements}).**
            """
        )


        result_image_column, plot_column = (
            st.columns(
                [
                    1.3,
                    1.0,
                ]
            )
        )


        with result_image_column:

            st.image(
                annotated_image,
                caption=(
                    "Yellow = outer boundary; "
                    "magenta = inner boundary; "
                    "blue = normal measurements"
                ),
                use_container_width=True,
            )


        with plot_column:

            profile_figure = (
                create_profile_plot(
                    measurements
                )
            )

            st.pyplot(
                profile_figure
            )

            plt.close(
                profile_figure
            )


        histogram_figure = (
            create_histogram(
                measurements
            )
        )

        st.pyplot(
            histogram_figure
        )

        plt.close(
            histogram_figure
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
                    (
                        f"{mean_thickness:.3f} "
                        "µm"
                    ),
                    (
                        f"{standard_deviation:.3f} "
                        "µm"
                    ),
                    (
                        f"{median_thickness:.3f} "
                        "µm"
                    ),
                    (
                        f"{minimum_thickness:.3f} "
                        "µm"
                    ),
                    (
                        f"{maximum_thickness:.3f} "
                        "µm"
                    ),
                    (
                        f"{coefficient_of_variation:.2f} "
                        "%"
                    ),
                    str(
                        number_of_measurements
                    ),
                    (
                        f"{mean_angle:.3f}°"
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
# VALIDATION
# ============================================================

with validation_tab:

    st.header(
        "Check the fitted boundaries"
    )

    st.image(
        annotated_image,
        caption=(
            "Check both fitted boundaries and every "
            "displayed normal measurement."
        ),
        use_container_width=True,
    )

    st.markdown(
        """
        Accept the result only when:

        - the yellow curve follows the intended outer tissue edge;
        - the magenta curve follows the intended inner tissue edge;
        - the blue lines cross the intended tissue region;
        - the blue lines do not jump to a different structure;
        - both boundaries represent the same section length;
        - neither boundary follows the white frame lines.
        """
    )

    validation_columns = st.columns(
        3
    )

    validation_columns[0].metric(
        "Outer drawn points",
        str(
            len(
                outer_points
            )
        ),
    )

    validation_columns[1].metric(
        "Inner drawn points",
        str(
            len(
                inner_points
            )
        ),
    )

    validation_columns[2].metric(
        "Valid intersections",
        str(
            len(
                measurements
            )
        ),
    )


# ============================================================
# DATA
# ============================================================

with data_tab:

    st.header(
        "Individual measurements"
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
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )

        st.download_button(
            label=(
                "Download measurements CSV"
            ),
            data=measurement_csv,
            file_name=(
                "sclera_normal_thickness_measurements.csv"
            ),
            mime="text/csv",
        )


        summary_csv = (
            summary_table
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )

        st.download_button(
            label=(
                "Download summary CSV"
            ),
            data=summary_csv,
            file_name=(
                "sclera_normal_thickness_summary.csv"
            ),
            mime="text/csv",
        )


        annotated_png = (
            image_to_png_bytes(
                annotated_image
            )
        )

        st.download_button(
            label=(
                "Download annotated image"
            ),
            data=annotated_png,
            file_name=(
                "sclera_normal_thickness_overlay.png"
            ),
            mime="image/png",
        )


        outer_boundary_data = (
            pd.DataFrame(
                {
                    "outer_x_px": (
                        outer_curve[:, 0]
                    ),
                    "outer_y_px": (
                        outer_curve[:, 1]
                    ),
                }
            )
        )

        inner_boundary_data = (
            pd.DataFrame(
                {
                    "inner_x_px": (
                        inner_curve[:, 0]
                    ),
                    "inner_y_px": (
                        inner_curve[:, 1]
                    ),
                }
            )
        )

        boundary_data = pd.concat(
            [
                outer_boundary_data,
                inner_boundary_data,
            ],
            axis=1,
        )

        boundary_csv = (
            boundary_data
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )

        st.download_button(
            label=(
                "Download fitted boundaries CSV"
            ),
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
# METHOD
# ============================================================

with method_tab:

    st.header(
        "Measurement method"
    )

    st.write(
        """
        The two manually traced curves define the anatomical limits
        included in the measurement. One curve is selected as the
        reference boundary.
        """
    )

    st.write(
        """
        At each measurement location, the program calculates the local
        tangent to the reference boundary. A normal vector is then
        calculated at 90° to that tangent.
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
        The normal is extended until it intersects the opposite
        boundary. The distance between the reference point and that
        intersection is the local tissue thickness.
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
        "Interpretation"
    )

    st.markdown(
        """
        - With **Outer boundary** selected, measurements are normal
          to the local outer boundary.
        - With **Inner boundary** selected, measurements are normal
          to the local inner boundary.
        - A measurement cannot generally be exactly normal to both
          boundaries unless the two boundaries are locally parallel.
        - The result describes the distance between the two boundaries
          that you trace.
        """
    )

    st.subheader(
        "Recommended settings"
    )

    st.markdown(
        """
        - Measurement spacing: **5–10 pixels**
        - Start exclusion: **5%**
        - End exclusion: **5%**
        - Boundary smoothing: begin around **8**
        - Reference boundary: begin with **Outer boundary**
        - Draw both boundaries in the same direction and across the
          same tissue section
        """
    )

    st.warning(
        """
        The default scale-bar values are placeholders. Measure the
        300 µm scale bar in the original image or enter the verified
        microscope calibration in µm/pixel.
        """
    )
