import io
import math

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Automatic Sclera Boundary Analysis",
    page_icon="🔬",
    layout="wide",
)


# ============================================================
# CONSTANTS
# ============================================================

BOUNDARY_COLORS = [
    (255, 215, 0),
    (0, 255, 255),
    (255, 0, 255),
    (0, 255, 0),
    (255, 100, 0),
    (100, 150, 255),
    (255, 80, 120),
    (180, 80, 255),
]


# ============================================================
# IMAGE FUNCTIONS
# ============================================================

def load_image(uploaded_file):
    """
    Load an image and return RGB and grayscale NumPy arrays.
    """
    pil_image = Image.open(
        uploaded_file
    ).convert("RGB")

    rgb = np.asarray(
        pil_image
    )

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY,
    )

    return rgb, gray


def crop_image(
    image,
    x0,
    x1,
    y0,
    y1,
):
    """
    Crop an image using its original pixel coordinates.
    """
    return image[
        int(y0):int(y1),
        int(x0):int(x1),
    ]


def image_to_png_bytes(rgb):
    """
    Convert an RGB NumPy array to PNG bytes.
    """
    buffer = io.BytesIO()

    Image.fromarray(
        rgb.astype(np.uint8)
    ).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


def odd_at_most(
    value,
    maximum,
    minimum=3,
):
    """
    Return an odd integer that does not exceed the maximum.
    """
    maximum = int(maximum)

    if maximum < minimum:
        return maximum

    value = int(
        max(
            minimum,
            min(
                value,
                maximum,
            ),
        )
    )

    if value % 2 == 0:
        value -= 1

    return max(
        minimum,
        value,
    )


# ============================================================
# BRIGHT FRAME-LINE REMOVAL
# ============================================================

def group_consecutive(indices):
    """
    Group consecutive integer indices.
    """
    indices = [
        int(value)
        for value in indices
    ]

    if not indices:
        return []

    groups = [
        [indices[0]]
    ]

    for value in indices[1:]:

        if (
            value
            == groups[-1][-1] + 1
        ):
            groups[-1].append(
                value
            )

        else:
            groups.append(
                [value]
            )

    return groups


def remove_bright_frame_lines(
    gray,
    remove_horizontal,
    remove_vertical,
    brightness_threshold,
    minimum_fraction,
    margin,
):
    """
    Detect very bright horizontal and vertical frame or crosshair lines.

    Detected lines are replaced using neighboring pixel intensities.
    """
    cleaned = gray.astype(
        np.float32
    ).copy()

    height, width = (
        cleaned.shape
    )

    horizontal_groups = []
    vertical_groups = []

    if remove_horizontal:

        fractions = np.mean(
            cleaned
            >= brightness_threshold,
            axis=1,
        )

        horizontal_indices = np.where(
            fractions
            >= minimum_fraction
        )[0]

        horizontal_groups = (
            group_consecutive(
                horizontal_indices
            )
        )

        for group in horizontal_groups:

            start = min(group)
            end = max(group)

            samples = []

            upper_start = max(
                0,
                start - margin - 3,
            )

            upper_end = max(
                0,
                start - margin,
            )

            lower_start = min(
                height,
                end + margin + 1,
            )

            lower_end = min(
                height,
                end + margin + 4,
            )

            if upper_end > upper_start:
                samples.append(
                    cleaned[
                        upper_start:upper_end,
                        :
                    ]
                )

            if lower_end > lower_start:
                samples.append(
                    cleaned[
                        lower_start:lower_end,
                        :
                    ]
                )

            if samples:

                replacement = np.median(
                    np.concatenate(
                        samples,
                        axis=0,
                    ),
                    axis=0,
                )

                replace_start = max(
                    0,
                    start - margin,
                )

                replace_end = min(
                    height,
                    end + margin + 1,
                )

                cleaned[
                    replace_start:replace_end,
                    :
                ] = replacement[None, :]

    if remove_vertical:

        fractions = np.mean(
            cleaned
            >= brightness_threshold,
            axis=0,
        )

        vertical_indices = np.where(
            fractions
            >= minimum_fraction
        )[0]

        vertical_groups = (
            group_consecutive(
                vertical_indices
            )
        )

        for group in vertical_groups:

            start = min(group)
            end = max(group)

            samples = []

            left_start = max(
                0,
                start - margin - 3,
            )

            left_end = max(
                0,
                start - margin,
            )

            right_start = min(
                width,
                end + margin + 1,
            )

            right_end = min(
                width,
                end + margin + 4,
            )

            if left_end > left_start:
                samples.append(
                    cleaned[
                        :,
                        left_start:left_end
                    ]
                )

            if right_end > right_start:
                samples.append(
                    cleaned[
                        :,
                        right_start:right_end
                    ]
                )

            if samples:

                replacement = np.median(
                    np.concatenate(
                        samples,
                        axis=1,
                    ),
                    axis=1,
                )

                replace_start = max(
                    0,
                    start - margin,
                )

                replace_end = min(
                    width,
                    end + margin + 1,
                )

                cleaned[
                    :,
                    replace_start:replace_end
                ] = replacement[:, None]

    cleaned = np.clip(
        cleaned,
        0,
        255,
    ).astype(
        np.uint8
    )

    return (
        cleaned,
        horizontal_groups,
        vertical_groups,
    )


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess(
    gray,
    gaussian_kernel,
    clahe_clip,
    clahe_grid,
):
    """
    Apply Gaussian noise reduction and CLAHE contrast enhancement.
    """
    kernel = int(
        gaussian_kernel
    )

    if kernel % 2 == 0:
        kernel += 1

    if kernel > 1:

        blurred = cv2.GaussianBlur(
            gray,
            (
                kernel,
                kernel,
            ),
            0,
        )

    else:
        blurred = gray.copy()

    clahe = cv2.createCLAHE(
        clipLimit=float(
            clahe_clip
        ),
        tileGridSize=(
            int(clahe_grid),
            int(clahe_grid),
        ),
    )

    enhanced = clahe.apply(
        blurred
    )

    return enhanced


def boundary_score(
    processed,
    sobel_kernel,
    vertical_averaging,
    transition_mode,
):
    """
    Calculate a score image for approximately vertical interfaces.

    A horizontal Sobel derivative detects intensity changes from
    left to right.
    """
    gradient_x = cv2.Sobel(
        processed,
        cv2.CV_32F,
        1,
        0,
        ksize=int(
            sobel_kernel
        ),
    )

    if transition_mode == "Dark to bright":

        score = np.maximum(
            gradient_x,
            0,
        )

    elif transition_mode == "Bright to dark":

        score = np.maximum(
            -gradient_x,
            0,
        )

    else:

        score = np.abs(
            gradient_x
        )

    if vertical_averaging > 1:

        score = cv2.blur(
            score,
            (
                1,
                int(vertical_averaging),
            ),
        )

    minimum = float(
        np.min(score)
    )

    maximum = float(
        np.max(score)
    )

    if maximum <= minimum:

        return np.zeros_like(
            score,
            dtype=np.float32,
        )

    normalized = (
        score - minimum
    ) / (
        maximum - minimum
    )

    normalized = np.nan_to_num(
        normalized,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return normalized.astype(
        np.float32
    )


# ============================================================
# ONE-DIMENSIONAL PATH SMOOTHING
# ============================================================

def rolling_median(
    values,
    window,
):
    """
    Apply a one-dimensional rolling median using NumPy.

    This avoids cv2.medianBlur on a one-column floating-point array.
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    number_of_values = len(
        values
    )

    window = odd_at_most(
        window,
        number_of_values,
    )

    if (
        number_of_values < 3
        or window < 3
    ):
        return values.copy()

    padding = window // 2

    padded = np.pad(
        values,
        padding,
        mode="edge",
    )

    result = np.array(
        [
            np.median(
                padded[
                    index:index + window
                ]
            )
            for index in range(
                number_of_values
            )
        ],
        dtype=np.float64,
    )

    return result


def moving_average(
    values,
    window,
):
    """
    Apply a centered one-dimensional moving average.
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    number_of_values = len(
        values
    )

    window = odd_at_most(
        window,
        number_of_values,
    )

    if (
        number_of_values < 3
        or window < 3
    ):
        return values.copy()

    kernel = np.ones(
        window,
        dtype=np.float64,
    )

    kernel /= window

    padding = window // 2

    padded = np.pad(
        values,
        padding,
        mode="edge",
    )

    result = np.convolve(
        padded,
        kernel,
        mode="valid",
    )

    return result


def smooth_path(
    path_x,
    smoothing_window,
):
    """
    Smooth a detected x(y) boundary.

    A rolling median removes isolated jumps. A moving average then
    produces a smooth path for tangent and normal calculations.
    """
    path_x = np.asarray(
        path_x,
        dtype=np.float64,
    )

    if len(path_x) < 5:
        return path_x.astype(
            np.float32
        )

    median_window = min(
        31,
        odd_at_most(
            smoothing_window,
            len(path_x),
        ),
    )

    average_window = odd_at_most(
        max(
            3,
            int(smoothing_window) // 2,
        ),
        len(path_x),
    )

    median_smoothed = rolling_median(
        path_x,
        median_window,
    )

    final_smoothed = moving_average(
        median_smoothed,
        average_window,
    )

    final_smoothed = np.nan_to_num(
        final_smoothed,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return final_smoothed.astype(
        np.float32
    )


# ============================================================
# DYNAMIC-PROGRAMMING BOUNDARY DETECTION
# ============================================================

def trace_vertical_boundary(
    score,
    smoothness_penalty,
    maximum_step,
    x_min,
    x_max,
):
    """
    Trace one approximately vertical boundary through the score image.

    Strong edge values increase the path score. Sideways movements
    between neighboring rows receive a penalty.
    """
    height, width = (
        score.shape
    )

    x_min = int(
        np.clip(
            x_min,
            0,
            width - 1,
        )
    )

    x_max = int(
        np.clip(
            x_max,
            0,
            width - 1,
        )
    )

    if x_max <= x_min:
        return None, -np.inf

    local_score = score[
        :,
        x_min:x_max + 1,
    ]

    local_width = (
        local_score.shape[1]
    )

    accumulated = np.full(
        (
            height,
            local_width,
        ),
        -np.inf,
        dtype=np.float32,
    )

    back_pointer = np.zeros(
        (
            height,
            local_width,
        ),
        dtype=np.int32,
    )

    accumulated[0] = (
        local_score[0]
    )

    offsets = np.arange(
        -int(maximum_step),
        int(maximum_step) + 1,
        dtype=np.int32,
    )

    penalties = (
        float(smoothness_penalty)
        * np.abs(offsets)
    )

    for row in range(
        1,
        height,
    ):

        previous_scores = accumulated[
            row - 1
        ]

        for current_x in range(
            local_width
        ):

            candidate_x = (
                current_x
                + offsets
            )

            valid = (
                (candidate_x >= 0)
                &
                (
                    candidate_x
                    < local_width
                )
            )

            candidate_x = (
                candidate_x[valid]
            )

            candidate_scores = (
                previous_scores[
                    candidate_x
                ]
                - penalties[valid]
            )

            best_index = int(
                np.argmax(
                    candidate_scores
                )
            )

            best_previous_x = int(
                candidate_x[
                    best_index
                ]
            )

            accumulated[
                row,
                current_x,
            ] = (
                local_score[
                    row,
                    current_x
                ]
                + candidate_scores[
                    best_index
                ]
            )

            back_pointer[
                row,
                current_x,
            ] = best_previous_x

    end_x = int(
        np.argmax(
            accumulated[-1]
        )
    )

    path_score = float(
        accumulated[
            -1,
            end_x,
        ]
        / max(
            height,
            1,
        )
    )

    path = np.zeros(
        height,
        dtype=np.float32,
    )

    current_x = end_x

    path[-1] = (
        current_x
        + x_min
    )

    for row in range(
        height - 1,
        0,
        -1,
    ):

        current_x = int(
            back_pointer[
                row,
                current_x,
            ]
        )

        path[
            row - 1
        ] = (
            current_x
            + x_min
        )

    return (
        path,
        path_score,
    )


def suppress_path(
    score,
    path_x,
    radius,
):
    """
    Suppress scores around an already detected path.
    """
    suppressed = score.copy()

    height, width = (
        suppressed.shape
    )

    for row in range(
        height
    ):

        center = int(
            round(
                path_x[row]
            )
        )

        start = max(
            0,
            center - radius,
        )

        end = min(
            width,
            center + radius + 1,
        )

        suppressed[
            row,
            start:end
        ] = 0.0

    return suppressed


def path_quality(
    score,
    path_x,
    strong_threshold,
):
    """
    Calculate edge-strength statistics along a detected boundary.
    """
    rows = np.arange(
        score.shape[0]
    )

    columns = np.clip(
        np.round(
            path_x
        ).astype(int),
        0,
        score.shape[1] - 1,
    )

    values = score[
        rows,
        columns,
    ]

    return {
        "mean_score": float(
            np.mean(values)
        ),
        "median_score": float(
            np.median(values)
        ),
        "strong_fraction": float(
            np.mean(
                values
                >= strong_threshold
            )
        ),
    }


def detect_candidates(
    score,
    requested,
    smoothness_penalty,
    maximum_step,
    separation,
    x_min_fraction,
    x_max_fraction,
    smoothing_window,
    minimum_mean_score,
    minimum_strong_fraction,
    strong_threshold,
):
    """
    Detect several candidate boundaries.

    Candidates are accepted when their mean edge score and fraction of
    strong-edge pixels meet the selected quality criteria.
    """
    height, width = (
        score.shape
    )

    x_min = int(
        width
        * x_min_fraction
    )

    x_max = int(
        width
        * x_max_fraction
    ) - 1

    x_min = int(
        np.clip(
            x_min,
            0,
            width - 2,
        )
    )

    x_max = int(
        np.clip(
            x_max,
            x_min + 1,
            width - 1,
        )
    )

    working_score = score.copy()

    accepted = []

    maximum_attempts = max(
        requested * 3,
        requested,
    )

    for _ in range(
        maximum_attempts
    ):

        if (
            len(accepted)
            >= requested
        ):
            break

        raw_path, dynamic_score = (
            trace_vertical_boundary(
                working_score,
                smoothness_penalty,
                maximum_step,
                x_min,
                x_max,
            )
        )

        if raw_path is None:
            break

        smoothed_path = smooth_path(
            raw_path,
            smoothing_window,
        )

        smoothed_path = np.clip(
            smoothed_path,
            0,
            width - 1,
        )

        quality = path_quality(
            score,
            smoothed_path,
            strong_threshold,
        )

        accepted_candidate = (
            quality["mean_score"]
            >= minimum_mean_score
            and
            quality["strong_fraction"]
            >= minimum_strong_fraction
        )

        if accepted_candidate:

            accepted.append(
                {
                    "x": smoothed_path,
                    "dynamic_score": (
                        dynamic_score
                    ),
                    "quality": quality,
                }
            )

        working_score = suppress_path(
            working_score,
            smoothed_path,
            int(separation),
        )

    accepted.sort(
        key=lambda item: float(
            np.median(
                item["x"]
            )
        )
    )

    for index, item in enumerate(
        accepted,
        start=1,
    ):

        item["index"] = index

        item["name"] = (
            f"Boundary {index}"
        )

        item["median_x"] = float(
            np.median(
                item["x"]
            )
        )

        item["color"] = (
            BOUNDARY_COLORS[
                (index - 1)
                % len(
                    BOUNDARY_COLORS
                )
            ]
        )

    return accepted


# ============================================================
# BOUNDARY GEOMETRY
# ============================================================

def boundary_points(
    boundary_x,
):
    """
    Convert an x(y) boundary into x, y coordinates.
    """
    return np.column_stack(
        [
            np.asarray(
                boundary_x,
                dtype=np.float64,
            ),
            np.arange(
                len(boundary_x),
                dtype=np.float64,
            ),
        ]
    )


def tangents_and_normals(
    points,
):
    """
    Calculate normalized tangent and normal vectors.
    """
    derivative_x = np.gradient(
        points[:, 0]
    )

    derivative_y = np.gradient(
        points[:, 1]
    )

    tangents = np.column_stack(
        [
            derivative_x,
            derivative_y,
        ]
    )

    tangent_magnitude = np.linalg.norm(
        tangents,
        axis=1,
        keepdims=True,
    )

    tangent_magnitude[
        tangent_magnitude < 1e-12
    ] = 1.0

    tangents = (
        tangents
        / tangent_magnitude
    )

    normals = np.column_stack(
        [
            -tangents[:, 1],
            tangents[:, 0],
        ]
    )

    normal_magnitude = np.linalg.norm(
        normals,
        axis=1,
        keepdims=True,
    )

    normal_magnitude[
        normal_magnitude < 1e-12
    ] = 1.0

    normals = (
        normals
        / normal_magnitude
    )

    return (
        tangents,
        normals,
    )


def cross_2d(
    vector_a,
    vector_b,
):
    """
    Calculate a two-dimensional scalar cross product.
    """
    return (
        vector_a[0]
        * vector_b[1]
        - vector_a[1]
        * vector_b[0]
    )


def intersect_line_segment(
    origin,
    direction,
    segment_start,
    segment_end,
):
    """
    Intersect an infinite line with a finite line segment.
    """
    segment_direction = (
        segment_end
        - segment_start
    )

    denominator = cross_2d(
        direction,
        segment_direction,
    )

    if abs(
        denominator
    ) < 1e-12:
        return None

    difference = (
        segment_start
        - origin
    )

    line_parameter = (
        cross_2d(
            difference,
            segment_direction,
        )
        / denominator
    )

    segment_parameter = (
        cross_2d(
            difference,
            direction,
        )
        / denominator
    )

    if not (
        0.0
        <= segment_parameter
        <= 1.0
    ):
        return None

    intersection = (
        origin
        + line_parameter
        * direction
    )

    return (
        float(line_parameter),
        intersection,
    )


def closest_intersection(
    origin,
    normal,
    target_points,
    maximum_distance,
    required_sign,
):
    """
    Find the closest valid intersection with the target boundary.
    """
    best_result = None
    best_distance = np.inf

    for index in range(
        len(target_points) - 1
    ):

        result = intersect_line_segment(
            origin,
            normal,
            target_points[index],
            target_points[
                index + 1
            ],
        )

        if result is None:
            continue

        signed_distance, point = (
            result
        )

        if (
            required_sign > 0
            and signed_distance <= 0
        ):
            continue

        if (
            required_sign < 0
            and signed_distance >= 0
        ):
            continue

        distance = abs(
            signed_distance
        )

        if (
            0.5
            <= distance
            <= maximum_distance
            and distance
            < best_distance
        ):

            best_distance = distance

            best_result = (
                signed_distance,
                point,
            )

    return best_result


def calculate_distances(
    reference_x,
    target_x,
    micrometres_per_pixel,
    spacing_rows,
    top_exclusion,
    bottom_exclusion,
    maximum_distance,
):
    """
    Measure distances along local normals to the reference boundary.
    """
    reference_points = (
        boundary_points(
            reference_x
        )
    )

    target_points = (
        boundary_points(
            target_x
        )
    )

    tangents, normals = (
        tangents_and_normals(
            reference_points
        )
    )

    height = len(
        reference_x
    )

    start = int(
        np.clip(
            height
            * top_exclusion,
            0,
            height - 1,
        )
    )

    end = int(
        np.clip(
            height
            * (
                1.0
                - bottom_exclusion
            ),
            start + 1,
            height,
        )
    )

    if (
        float(
            np.median(
                target_x
            )
        )
        >= float(
            np.median(
                reference_x
            )
        )
    ):
        required_sign = 1

    else:
        required_sign = -1

    measurement_rows = []

    measurement_positions = range(
        start,
        end,
        int(spacing_rows),
    )

    for measurement_number, row in enumerate(
        measurement_positions,
        start=1,
    ):

        origin = (
            reference_points[row]
        )

        normal = (
            normals[row].copy()
        )

        result = closest_intersection(
            origin,
            normal,
            target_points,
            maximum_distance,
            required_sign,
        )

        if result is None:

            result = closest_intersection(
                origin,
                -normal,
                target_points,
                maximum_distance,
                -required_sign,
            )

            if result is None:
                continue

            normal = -normal

        signed_distance, point = (
            result
        )

        if signed_distance < 0:
            normal = -normal

        distance_pixels = abs(
            signed_distance
        )

        dot_product = float(
            np.clip(
                abs(
                    np.dot(
                        tangents[row],
                        normal,
                    )
                ),
                -1.0,
                1.0,
            )
        )

        normal_angle = math.degrees(
            math.acos(
                dot_product
            )
        )

        measurement_rows.append(
            {
                "measurement_number": (
                    measurement_number
                ),
                "reference_y_px": float(
                    origin[1]
                ),
                "reference_x_px": float(
                    origin[0]
                ),
                "target_y_px": float(
                    point[1]
                ),
                "target_x_px": float(
                    point[0]
                ),
                "normal_x": float(
                    normal[0]
                ),
                "normal_y": float(
                    normal[1]
                ),
                "normal_to_tangent_angle_deg": (
                    normal_angle
                ),
                "distance_px": (
                    distance_pixels
                ),
                "distance_um": (
                    distance_pixels
                    * micrometres_per_pixel
                ),
            }
        )

    return pd.DataFrame(
        measurement_rows
    )


# ============================================================
# OPTIONAL RESULT FILTERING
# ============================================================

def percentile_filter(
    measurements,
    lower,
    upper,
):
    """
    Remove optional lower and upper percentile extremes.
    """
    if measurements.empty:

        return (
            measurements.copy(),
            np.nan,
            np.nan,
        )

    lower_limit = float(
        np.percentile(
            measurements[
                "distance_um"
            ],
            lower,
        )
    )

    upper_limit = float(
        np.percentile(
            measurements[
                "distance_um"
            ],
            upper,
        )
    )

    filtered = measurements[
        (
            measurements[
                "distance_um"
            ]
            >= lower_limit
        )
        &
        (
            measurements[
                "distance_um"
            ]
            <= upper_limit
        )
    ].copy()

    return (
        filtered,
        lower_limit,
        upper_limit,
    )


# ============================================================
# VISUALIZATION
# ============================================================

def draw_boundary(
    image,
    boundary_x,
    color,
    thickness=2,
):
    """
    Draw a detected boundary onto an RGB image.
    """
    points = np.column_stack(
        [
            np.round(
                boundary_x
            ).astype(
                np.int32
            ),
            np.arange(
                len(boundary_x),
                dtype=np.int32,
            ),
        ]
    )

    points = points.reshape(
        -1,
        1,
        2,
    )

    cv2.polylines(
        image,
        [points],
        False,
        color,
        int(thickness),
        cv2.LINE_AA,
    )


def candidate_overlay(
    rgb,
    candidates,
):
    """
    Overlay all candidate boundaries.
    """
    overlay = rgb.copy()

    height, width = (
        overlay.shape[:2]
    )

    for item in candidates:

        draw_boundary(
            overlay,
            item["x"],
            item["color"],
            2,
        )

        label_y = int(
            np.clip(
                25
                + (
                    item["index"] - 1
                )
                * 28,
                20,
                height - 10,
            )
        )

        path_index = min(
            label_y,
            len(
                item["x"]
            ) - 1,
        )

        label_x = int(
            np.clip(
                item["x"][
                    path_index
                ] + 5,
                5,
                max(
                    5,
                    width - 120,
                ),
            )
        )

        cv2.putText(
            overlay,
            item["name"],
            (
                label_x,
                label_y,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            item["color"],
            2,
            cv2.LINE_AA,
        )

    return overlay


def selected_overlay(
    rgb,
    reference,
    target,
    measurements,
    display_every,
):
    """
    Overlay the selected boundaries and normal measurement lines.
    """
    overlay = rgb.copy()

    reference_color = (
        255,
        215,
        0,
    )

    target_color = (
        255,
        0,
        255,
    )

    measurement_color = (
        0,
        191,
        255,
    )

    draw_boundary(
        overlay,
        reference["x"],
        reference_color,
        3,
    )

    draw_boundary(
        overlay,
        target["x"],
        target_color,
        3,
    )

    if not measurements.empty:

        displayed = measurements.iloc[
            ::int(display_every)
        ]

        for _, row in displayed.iterrows():

            start = (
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

            end = (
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

            cv2.line(
                overlay,
                start,
                end,
                measurement_color,
                1,
                cv2.LINE_AA,
            )

            cv2.circle(
                overlay,
                start,
                3,
                reference_color,
                -1,
            )

            cv2.circle(
                overlay,
                end,
                3,
                target_color,
                -1,
            )

    return overlay


def score_heatmap(
    score,
):
    """
    Convert a score image into an RGB heatmap.
    """
    score_uint8 = np.clip(
        score * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )

    heatmap_bgr = cv2.applyColorMap(
        score_uint8,
        cv2.COLORMAP_TURBO,
    )

    heatmap_rgb = cv2.cvtColor(
        heatmap_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return heatmap_rgb


def profile_plot(
    measurements,
):
    """
    Plot local distance against vertical position.
    """
    figure, axis = plt.subplots(
        figsize=(
            8,
            4.5,
        )
    )

    if not measurements.empty:

        axis.plot(
            measurements[
                "reference_y_px"
            ],
            measurements[
                "distance_um"
            ],
            marker="o",
            markersize=3,
        )

        mean_value = measurements[
            "distance_um"
        ].mean()

        axis.axhline(
            mean_value,
            linestyle="--",
            label=(
                f"Mean = "
                f"{mean_value:.1f} µm"
            ),
        )

        axis.legend()

    axis.set_xlabel(
        "Vertical image position (pixels)"
    )

    axis.set_ylabel(
        "Normal distance (µm)"
    )

    axis.set_title(
        "Distance between selected boundaries"
    )

    axis.grid(
        alpha=0.25
    )

    figure.tight_layout()

    return figure


def histogram_plot(
    measurements,
):
    """
    Plot the distance distribution.
    """
    figure, axis = plt.subplots(
        figsize=(
            7,
            4.5,
        )
    )

    if not measurements.empty:

        number_of_bins = min(
            25,
            max(
                5,
                int(
                    np.sqrt(
                        len(
                            measurements
                        )
                    )
                ),
            ),
        )

        axis.hist(
            measurements[
                "distance_um"
            ],
            bins=number_of_bins,
            edgecolor="black",
            alpha=0.8,
        )

        mean_value = measurements[
            "distance_um"
        ].mean()

        median_value = measurements[
            "distance_um"
        ].median()

        axis.axvline(
            mean_value,
            linestyle="--",
            label=(
                f"Mean = "
                f"{mean_value:.1f} µm"
            ),
        )

        axis.axvline(
            median_value,
            linestyle=":",
            label=(
                f"Median = "
                f"{median_value:.1f} µm"
            ),
        )

        axis.legend()

    axis.set_xlabel(
        "Normal distance (µm)"
    )

    axis.set_ylabel(
        "Number of measurements"
    )

    axis.set_title(
        "Distance distribution"
    )

    figure.tight_layout()

    return figure


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title(
    "Automatic Sclera Boundary Analysis"
)

st.write(
    """
    This application automatically detects long candidate boundaries
    in a scleral profile. Select two detected boundaries to calculate
    their average normal distance.
    """
)

st.info(
    """
    Detected boundaries are image-intensity transitions, not automatic
    anatomical labels. Validate the overlaid lines before accepting a
    result.
    """
)


# ============================================================
# IMAGE UPLOAD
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


rgb_image, gray_image = load_image(
    uploaded_file
)

original_height, original_width = (
    gray_image.shape
)

st.sidebar.write(
    f"Original image: "
    f"{original_width} × "
    f"{original_height} pixels"
)


# ============================================================
# CROP
# ============================================================

st.sidebar.header(
    "2. Select profile region"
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

    default_x_end = max(
        1,
        int(
            original_width
            * 0.62
        ),
    )

    default_y_end = max(
        1,
        int(
            original_height
            * 0.62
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
        "The selected crop has no area."
    )

    st.stop()


crop_rgb = crop_image(
    rgb_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_gray = crop_image(
    gray_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_height, crop_width = (
    crop_gray.shape
)

if (
    crop_width < 20
    or crop_height < 20
):

    st.error(
        """
        The selected crop is too small for boundary detection.
        """
    )

    st.stop()


# ============================================================
# CALIBRATION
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

    scale_value = (
        st.sidebar.number_input(
            "Scale-bar value (µm)",
            min_value=0.001,
            value=300.0,
            step=1.0,
        )
    )

    scale_pixels = (
        st.sidebar.number_input(
            "Scale-bar length in original pixels",
            min_value=0.001,
            value=95.0,
            step=1.0,
            help=(
                "Measure this in the original image. "
                "The default is only a placeholder."
            ),
        )
    )

    micrometres_per_pixel = (
        scale_value
        / scale_pixels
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
    "Calibration",
    (
        f"{micrometres_per_pixel:.6f} "
        "µm/pixel"
    ),
)


# ============================================================
# FRAME-LINE SETTINGS
# ============================================================

st.sidebar.header(
    "4. Remove image overlays"
)

remove_horizontal = (
    st.sidebar.checkbox(
        "Remove bright horizontal lines",
        value=True,
    )
)

remove_vertical = (
    st.sidebar.checkbox(
        "Remove bright vertical lines",
        value=True,
    )
)

frame_threshold = (
    st.sidebar.slider(
        "Frame-line brightness threshold",
        min_value=150,
        max_value=255,
        value=225,
        step=1,
    )
)

minimum_frame_fraction = (
    st.sidebar.slider(
        "Minimum fraction occupied by line",
        min_value=0.20,
        max_value=1.00,
        value=0.60,
        step=0.05,
    )
)

frame_margin = st.sidebar.slider(
    "Frame-line replacement margin",
    min_value=0,
    max_value=10,
    value=2,
    step=1,
)


# ============================================================
# AUTOMATIC DETECTION SETTINGS
# ============================================================

st.sidebar.header(
    "5. Automatic boundary detection"
)

gaussian_kernel = st.sidebar.slider(
    "Noise reduction",
    min_value=1,
    max_value=21,
    value=5,
    step=2,
)

clahe_clip = st.sidebar.slider(
    "Local contrast enhancement",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.1,
)

clahe_grid = st.sidebar.slider(
    "Local contrast grid",
    min_value=2,
    max_value=32,
    value=8,
    step=1,
)

sobel_kernel = st.sidebar.selectbox(
    "Edge-detection scale",
    options=[
        1,
        3,
        5,
        7,
    ],
    index=1,
)

vertical_averaging = (
    st.sidebar.slider(
        "Vertical edge averaging",
        min_value=1,
        max_value=51,
        value=7,
        step=2,
    )
)

transition_mode = (
    st.sidebar.selectbox(
        "Brightness-transition direction",
        options=[
            "Both directions",
            "Dark to bright",
            "Bright to dark",
        ],
    )
)

number_of_boundaries = (
    st.sidebar.slider(
        "Maximum candidate boundaries",
        min_value=2,
        max_value=8,
        value=5,
        step=1,
    )
)

smoothness_penalty = (
    st.sidebar.slider(
        "Boundary smoothness penalty",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.01,
    )
)

maximum_step = st.sidebar.slider(
    "Maximum sideways movement per row",
    min_value=1,
    max_value=20,
    value=5,
    step=1,
)

separation_max = max(
    2,
    min(
        100,
        crop_width // 2,
    ),
)

separation_default = min(
    15,
    separation_max,
)

candidate_separation = (
    st.sidebar.slider(
        "Minimum candidate separation",
        min_value=2,
        max_value=separation_max,
        value=separation_default,
        step=1,
    )
)

smoothing_max = odd_at_most(
    min(
        101,
        crop_height,
    ),
    crop_height,
)

smoothing_default = min(
    21,
    smoothing_max,
)

path_smoothing = st.sidebar.slider(
    "Final boundary smoothing",
    min_value=3,
    max_value=smoothing_max,
    value=smoothing_default,
    step=2,
)

search_start, search_end = (
    st.sidebar.slider(
        "Horizontal search range (%)",
        min_value=0,
        max_value=100,
        value=(
            0,
            100,
        ),
        step=1,
    )
)


st.sidebar.subheader(
    "Candidate-quality limits"
)

strong_threshold = (
    st.sidebar.slider(
        "Strong-edge score threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.01,
    )
)

minimum_mean_score = (
    st.sidebar.slider(
        "Minimum mean edge score",
        min_value=0.0,
        max_value=1.0,
        value=0.08,
        step=0.01,
    )
)

minimum_strong_fraction = (
    st.sidebar.slider(
        "Minimum strong-edge fraction",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.01,
    )
)


# ============================================================
# RUN AUTOMATIC BOUNDARY DETECTION
# ============================================================

(
    frame_cleaned,
    horizontal_groups,
    vertical_groups,
) = remove_bright_frame_lines(
    crop_gray,
    remove_horizontal,
    remove_vertical,
    frame_threshold,
    minimum_frame_fraction,
    frame_margin,
)

processed = preprocess(
    frame_cleaned,
    gaussian_kernel,
    clahe_clip,
    clahe_grid,
)

score = boundary_score(
    processed,
    sobel_kernel,
    vertical_averaging,
    transition_mode,
)

candidates = detect_candidates(
    score,
    number_of_boundaries,
    smoothness_penalty,
    maximum_step,
    candidate_separation,
    search_start / 100.0,
    search_end / 100.0,
    path_smoothing,
    minimum_mean_score,
    minimum_strong_fraction,
    strong_threshold,
)


if len(candidates) < 2:

    st.error(
        """
        Fewer than two acceptable boundaries were detected. Lower the
        quality limits, reduce candidate separation, increase local
        contrast, or narrow the search range.
        """
    )

    diagnostic_columns = (
        st.columns(3)
    )

    with diagnostic_columns[0]:

        st.image(
            crop_rgb,
            caption="Original crop",
            use_container_width=True,
        )

    with diagnostic_columns[1]:

        st.image(
            processed,
            caption="Processed image",
            use_container_width=True,
            clamp=True,
        )

    with diagnostic_columns[2]:

        st.image(
            score_heatmap(
                score
            ),
            caption="Boundary-score heatmap",
            use_container_width=True,
        )

    st.stop()


# ============================================================
# SELECT BOUNDARIES
# ============================================================

candidate_names = [
    item["name"]
    for item in candidates
]

st.sidebar.header(
    "6. Select boundaries"
)

reference_name = (
    st.sidebar.selectbox(
        "Reference boundary",
        candidate_names,
        index=0,
        help=(
            "Normal measurement lines are calculated "
            "at 90° to this boundary."
        ),
    )
)

target_name = (
    st.sidebar.selectbox(
        "Target boundary",
        candidate_names,
        index=min(
            1,
            len(
                candidate_names
            ) - 1,
        ),
    )
)

reference = next(
    item
    for item in candidates
    if item["name"]
    == reference_name
)

target = next(
    item
    for item in candidates
    if item["name"]
    == target_name
)


# ============================================================
# MEASUREMENT SETTINGS
# ============================================================

st.sidebar.header(
    "7. Distance measurement"
)

spacing_rows = st.sidebar.slider(
    "Measurement spacing (rows)",
    min_value=1,
    max_value=50,
    value=8,
    step=1,
)

top_exclusion = st.sidebar.slider(
    "Exclude top (%)",
    min_value=0,
    max_value=40,
    value=5,
    step=1,
)

bottom_exclusion = (
    st.sidebar.slider(
        "Exclude bottom (%)",
        min_value=0,
        max_value=40,
        value=5,
        step=1,
    )
)

maximum_distance = (
    st.sidebar.number_input(
        "Maximum plausible distance (pixels)",
        min_value=1.0,
        value=float(
            crop_width
        ),
        step=10.0,
    )
)

display_every = st.sidebar.slider(
    "Display every nth measurement",
    min_value=1,
    max_value=20,
    value=2,
    step=1,
)

remove_outliers = (
    st.sidebar.checkbox(
        "Remove percentile extremes",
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
# CALCULATE DISTANCES
# ============================================================

if (
    reference_name
    == target_name
):

    raw_measurements = (
        pd.DataFrame()
    )

else:

    raw_measurements = (
        calculate_distances(
            reference["x"],
            target["x"],
            micrometres_per_pixel,
            spacing_rows,
            top_exclusion / 100.0,
            bottom_exclusion / 100.0,
            maximum_distance,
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
    ) = percentile_filter(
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


# ============================================================
# CREATE OUTPUT IMAGES
# ============================================================

all_overlay = candidate_overlay(
    crop_rgb,
    candidates,
)

measurement_overlay = (
    selected_overlay(
        crop_rgb,
        reference,
        target,
        measurements,
        display_every,
    )
)

heatmap = score_heatmap(
    score
)


# ============================================================
# CANDIDATE TABLE
# ============================================================

candidate_table = pd.DataFrame(
    [
        {
            "Boundary": (
                item["name"]
            ),
            "Median x (px)": (
                item["median_x"]
            ),
            "Mean edge score": (
                item[
                    "quality"
                ][
                    "mean_score"
                ]
            ),
            "Median edge score": (
                item[
                    "quality"
                ][
                    "median_score"
                ]
            ),
            "Strong-edge fraction": (
                item[
                    "quality"
                ][
                    "strong_fraction"
                ]
            ),
        }
        for item in candidates
    ]
).round(4)


# ============================================================
# APPLICATION TABS
# ============================================================

(
    boundaries_tab,
    results_tab,
    diagnostics_tab,
    data_tab,
    method_tab,
) = st.tabs(
    [
        "Boundary selection",
        "Results",
        "Detection diagnostics",
        "Data",
        "Method",
    ]
)


# ============================================================
# BOUNDARY-SELECTION TAB
# ============================================================

with boundaries_tab:

    st.header(
        "Automatically detected boundaries"
    )

    st.write(
        """
        Boundaries are numbered from left to right according to their
        median horizontal position.
        """
    )

    st.image(
        all_overlay,
        caption="Candidate boundaries",
        use_container_width=True,
    )

    st.dataframe(
        candidate_table,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        """
        Boundary numbers are not anatomical labels. Select lines that
        visually follow the intended tissue interfaces.
        """
    )


# ============================================================
# RESULTS TAB
# ============================================================

summary_table = None

with results_tab:

    st.header(
        "Distance between selected boundaries"
    )

    st.write(
        f"""
        **Reference:** {reference_name}  
        **Target:** {target_name}
        """
    )

    if (
        reference_name
        == target_name
    ):

        st.error(
            "Select two different boundaries."
        )

    elif measurements.empty:

        st.error(
            """
            No valid normal intersections were found between the
            selected boundaries.
            """
        )

        st.image(
            measurement_overlay,
            caption="Selected boundaries",
            use_container_width=True,
        )

    else:

        mean_value = measurements[
            "distance_um"
        ].mean()

        if len(measurements) > 1:

            sd_value = measurements[
                "distance_um"
            ].std(
                ddof=1
            )

        else:
            sd_value = 0.0

        median_value = measurements[
            "distance_um"
        ].median()

        minimum_value = measurements[
            "distance_um"
        ].min()

        maximum_value = measurements[
            "distance_um"
        ].max()

        number_of_measurements = (
            len(
                measurements
            )
        )

        if mean_value != 0:

            coefficient_of_variation = (
                sd_value
                / mean_value
                * 100.0
            )

        else:
            coefficient_of_variation = (
                np.nan
            )

        average_angle = measurements[
            "normal_to_tangent_angle_deg"
        ].mean()

        metric_columns = st.columns(
            5
        )

        metric_columns[0].metric(
            "Mean distance",
            f"{mean_value:.1f} µm",
        )

        metric_columns[1].metric(
            "SD",
            f"{sd_value:.1f} µm",
        )

        metric_columns[2].metric(
            "Median",
            f"{median_value:.1f} µm",
        )

        metric_columns[3].metric(
            "Measurements",
            str(
                number_of_measurements
            ),
        )

        metric_columns[4].metric(
            "Normal angle",
            f"{average_angle:.1f}°",
        )

        st.success(
            f"""
            **Average distance:
            {mean_value:.1f} ±
            {sd_value:.1f} µm
            (mean ± SD,
            n = {number_of_measurements}).**
            """
        )

        image_column, plot_column = (
            st.columns(
                [
                    1.3,
                    1.0,
                ]
            )
        )

        with image_column:

            st.image(
                measurement_overlay,
                caption=(
                    "Gold = reference; magenta = target; "
                    "blue = normal measurements"
                ),
                use_container_width=True,
            )

        with plot_column:

            profile_figure = (
                profile_plot(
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
            histogram_plot(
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
                    "Target boundary",
                    "Mean distance",
                    "Standard deviation",
                    "Median distance",
                    "Minimum distance",
                    "Maximum distance",
                    "Coefficient of variation",
                    "Valid measurements",
                    "Mean normal-to-tangent angle",
                    "Calibration",
                ],
                "Value": [
                    reference_name,
                    target_name,
                    (
                        f"{mean_value:.3f} "
                        "µm"
                    ),
                    (
                        f"{sd_value:.3f} "
                        "µm"
                    ),
                    (
                        f"{median_value:.3f} "
                        "µm"
                    ),
                    (
                        f"{minimum_value:.3f} "
                        "µm"
                    ),
                    (
                        f"{maximum_value:.3f} "
                        "µm"
                    ),
                    (
                        f"{coefficient_of_variation:.2f}%"
                    ),
                    str(
                        number_of_measurements
                    ),
                    (
                        f"{average_angle:.3f}°"
                    ),
                    (
                        f"{micrometres_per_pixel:.6f} "
                        "µm/pixel"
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
# DIAGNOSTICS TAB
# ============================================================

with diagnostics_tab:

    st.header(
        "Boundary-detection diagnostics"
    )

    first_row = st.columns(
        2
    )

    with first_row[0]:

        st.image(
            crop_rgb,
            caption="Original crop",
            use_container_width=True,
        )

    with first_row[1]:

        st.image(
            frame_cleaned,
            caption=(
                "After frame-line removal"
            ),
            use_container_width=True,
            clamp=True,
        )

    second_row = st.columns(
        2
    )

    with second_row[0]:

        st.image(
            processed,
            caption=(
                "Denoised and contrast-enhanced"
            ),
            use_container_width=True,
            clamp=True,
        )

    with second_row[1]:

        st.image(
            heatmap,
            caption=(
                "Boundary-score heatmap"
            ),
            use_container_width=True,
        )

    st.image(
        all_overlay,
        caption=(
            "Detected candidate boundaries"
        ),
        use_container_width=True,
    )

    diagnostic_metrics = st.columns(
        3
    )

    diagnostic_metrics[0].metric(
        "Accepted candidates",
        str(
            len(
                candidates
            )
        ),
    )

    diagnostic_metrics[1].metric(
        "Horizontal line groups removed",
        str(
            len(
                horizontal_groups
            )
        ),
    )

    diagnostic_metrics[2].metric(
        "Vertical line groups removed",
        str(
            len(
                vertical_groups
            )
        ),
    )

    st.markdown(
        """
        - If boundaries jump sideways, increase **Boundary smoothness
          penalty** or **Final boundary smoothing**.
        - If two candidates follow the same interface, increase
          **Minimum candidate separation**.
        - If weak interfaces are missing, lower **Minimum mean edge
          score** and **Minimum strong-edge fraction**.
        - If irrelevant structures are detected, narrow the
          **Horizontal search range**.
        """
    )


# ============================================================
# DATA TAB
# ============================================================

with data_tab:

    st.header(
        "Export"
    )

    if (
        measurements.empty
        or summary_table is None
    ):

        st.info(
            """
            No valid measurements are available for export.
            """
        )

    else:

        display_data = (
            measurements
            .copy()
            .round(4)
        )

        st.dataframe(
            display_data,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            label="Download measurements CSV",
            data=(
                display_data
                .to_csv(
                    index=False
                )
                .encode(
                    "utf-8"
                )
            ),
            file_name=(
                "sclera_boundary_distances.csv"
            ),
            mime="text/csv",
        )

        st.download_button(
            label="Download summary CSV",
            data=(
                summary_table
                .to_csv(
                    index=False
                )
                .encode(
                    "utf-8  "utf-8"
                )
            ),
            file_name=(
                "sclera_boundary_summary.csv"
            ),
            mime="text/csv",
        )

        st.download_button(
            label=(
                "Download selected-boundary overlay"
            ),
            data=image_to_png_bytes(
                measurement_overlay
            ),
            file_name=(
                "sclera_selected_boundaries.png"
            ),
            mime="image/png",
                 ),
            data=image_to_png_bytes(
                all_overlay
            ),
            file_name=(
                "sclera_candidate_boundaries.png"
            ),
            mime="image/png",
        )

        coordinate_data = pd.DataFrame(
            {
                "y_px": np.arange(
                    crop_height
                )
            }
        )

        for item in candidates:

            column_name = (
                item["name"]
                .lower()
                .replace(
                    " ",
                    "_",
                )
                + "_x_px"
            )

            coordinate_data[
                column_name
            ] = item["x"]

        st.download_button(
            label=(
                "Download candidate coordinates CSV"
            ),
            data=(
                coordinate_data
                .to_csv(
                    index=False
                )
                .encode(
                    "utf-8"
                )
            ),
            file_name=(
                "sclera_candidate_boundary_coordinates.csv"
            ),
            mime="text/csv",
        )

        if remove_outliers:

            st.caption(
                f"""
                Retained distances from
                {lower_limit:.2f} to
                {upper_limit:.2f} µm.
                """
            )


# ============================================================
# METHOD TAB
# ============================================================

with method_tab:

    st.header(
        "Method"
    )

    st.markdown(
        """
        1. Crop one scleral profile panel.
        2. Optionally suppress bright frame or crosshair lines.
        3. Apply Gaussian denoising and CLAHE local contrast enhancement.
        4. Use a horizontal Sobel derivative to score approximately
           vertical intensity transitions.
        5. Use dynamic programming to trace continuous candidate
           boundaries.
        6. Smooth each `x(y)` boundary using a NumPy rolling median and
           moving average.
        7. Select one reference boundary and one target boundary.
        8. Measure intersections along local normals to the reference
           boundary.
        """
    )

    st.latex(
        r"""
        \mathbf{n}(s)=
        \frac{(-y'(s),x'(s))}
        {\sqrt{x'(s)^2+y'(s)^2}}
        """
    )

    st.warning(
        """
        The default 300 µm / 95 pixel calibration is a placeholder.
        Enter the verified microscope calibration or measure the scale
        bar in the original image.
        """
    )
