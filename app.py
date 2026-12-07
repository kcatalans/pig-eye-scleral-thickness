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
    (255, 215, 0),      # Gold
    (0, 255, 255),      # Cyan
    (255, 0, 255),      # Magenta
    (0, 255, 0),        # Green
    (255, 100, 0),      # Orange
    (100, 150, 255),    # Light blue
    (255, 80, 120),     # Pink
    (180, 80, 255),     # Purple
]


# ============================================================
# IMAGE FUNCTIONS
# ============================================================

def load_image(uploaded_file):
    """
    Load an image and return RGB and grayscale NumPy arrays.
    """
    pil_image = Image.open(uploaded_file).convert("RGB")
    rgb_image = np.asarray(pil_image)
    gray_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY,
    )

    return rgb_image, gray_image


def crop_image(
    image,
    x_start,
    x_end,
    y_start,
    y_end,
):
    """
    Crop a NumPy image using pixel coordinates.
    """
    return image[
        int(y_start):int(y_end),
        int(x_start):int(x_end),
    ]


def image_to_png_bytes(rgb_image):
    """
    Convert an RGB NumPy array into PNG bytes.
    """
    buffer = io.BytesIO()

    Image.fromarray(
        rgb_image.astype(np.uint8)
    ).save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


# ============================================================
# FRAME-LINE REMOVAL
# ============================================================

def group_consecutive_indices(indices):
    """
    Group consecutive integer indices.
    """
    if len(indices) == 0:
        return []

    groups = []
    current_group = [int(indices[0])]

    for index in indices[1:]:
        index = int(index)

        if index == current_group[-1] + 1:
            current_group.append(index)
        else:
            groups.append(current_group)
            current_group = [index]

    groups.append(current_group)

    return groups


def remove_bright_frame_lines(
    gray_image,
    remove_horizontal,
    remove_vertical,
    brightness_threshold,
    minimum_bright_fraction,
    replacement_margin,
):
    """
    Find unusually bright horizontal and vertical lines and replace
    them using neighboring intensities.

    This is intended to suppress image crosshairs and frame lines.
    """
    cleaned = gray_image.astype(np.float32).copy()

    height, width = cleaned.shape

    horizontal_groups = []
    vertical_groups = []

    if remove_horizontal:
        bright_fraction_rows = np.mean(
            cleaned >= brightness_threshold,
            axis=1,
        )

        horizontal_indices = np.where(
            bright_fraction_rows >= minimum_bright_fraction
        )[0]

        horizontal_groups = group_consecutive_indices(
            horizontal_indices
        )

        for group in horizontal_groups:
            group_start = min(group)
            group_end = max(group)

            upper_start = max(
                0,
                group_start - replacement_margin - 3,
            )

            upper_end = max(
                0,
                group_start - replacement_margin,
            )

            lower_start = min(
                height,
                group_end + replacement_margin + 1,
            )

            lower_end = min(
                height,
                group_end + replacement_margin + 4,
            )

            neighboring_data = []

            if upper_end > upper_start:
                neighboring_data.append(
                    cleaned[upper_start:upper_end, :]
                )

            if lower_end > lower_start:
                neighboring_data.append(
                    cleaned[lower_start:lower_end, :]
                )

            if neighboring_data:
                replacement = np.median(
                    np.concatenate(
                        neighboring_data,
                        axis=0,
                    ),
                    axis=0,
                )

                replace_start = max(
                    0,
                    group_start - replacement_margin,
                )

                replace_end = min(
                    height,
                    group_end + replacement_margin + 1,
                )

                cleaned[
                    replace_start:replace_end,
                    :
                ] = replacement[None, :]

    if remove_vertical:
        bright_fraction_columns = np.mean(
            cleaned >= brightness_threshold,
            axis=0,
        )

        vertical_indices = np.where(
            bright_fraction_columns >= minimum_bright_fraction
        )[0]

        vertical_groups = group_consecutive_indices(
            vertical_indices
        )

        for group in vertical_groups:
            group_start = min(group)
            group_end = max(group)

            left_start = max(
                0,
                group_start - replacement_margin - 3,
            )

            left_end = max(
                0,
                group_start - replacement_margin,
            )

            right_start = min(
                width,
                group_end + replacement_margin + 1,
            )

            right_end = min(
                width,
                group_end + replacement_margin + 4,
            )

            neighboring_data = []

            if left_end > left_start:
                neighboring_data.append(
                    cleaned[:, left_start:left_end]
                )

            if right_end > right_start:
                neighboring_data.append(
                    cleaned[:, right_start:right_end]
                )

            if neighboring_data:
                replacement = np.median(
                    np.concatenate(
                        neighboring_data,
                        axis=1,
                    ),
                    axis=1,
                )

                replace_start = max(
                    0,
                    group_start - replacement_margin,
                )

                replace_end = min(
                    width,
                    group_end + replacement_margin + 1,
                )

                cleaned[
                    :,
                    replace_start:replace_end
                ] = replacement[:, None]

    cleaned = np.clip(
        cleaned,
        0,
        255,
    ).astype(np.uint8)

    return (
        cleaned,
        horizontal_groups,
        vertical_groups,
    )


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(
    gray_image,
    gaussian_kernel_size,
    clahe_clip_limit,
    clahe_grid_size,
):
    """
    Reduce noise and enhance local contrast.
    """
    gaussian_kernel_size = int(
        gaussian_kernel_size
    )

    if gaussian_kernel_size % 2 == 0:
        gaussian_kernel_size += 1

    if gaussian_kernel_size > 1:
        blurred = cv2.GaussianBlur(
            gray_image,
            (
                gaussian_kernel_size,
                gaussian_kernel_size,
            ),
            0,
        )
    else:
        blurred = gray_image.copy()

    clahe = cv2.createCLAHE(
        clipLimit=float(
            clahe_clip_limit
        ),
        tileGridSize=(
            int(clahe_grid_size),
            int(clahe_grid_size),
        ),
    )

    enhanced = clahe.apply(
        blurred
    )

    return enhanced


def create_boundary_score(
    processed_image,
    sobel_kernel_size,
    vertical_averaging,
    transition_mode,
):
    """
    Create an edge score for approximately vertical boundaries.

    A horizontal Sobel derivative detects changes in intensity from
    left to right.
    """
    gradient_x = cv2.Sobel(
        processed_image,
        cv2.CV_32F,
        1,
        0,
        ksize=int(sobel_kernel_size),
    )

    if transition_mode == "Both directions":
        score = np.abs(
            gradient_x
        )

    elif transition_mode == "Dark to bright":
        score = np.maximum(
            gradient_x,
            0,
        )

    else:
        score = np.maximum(
            -gradient_x,
            0,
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

    if maximum > minimum:
        normalized = (
            score - minimum
        ) / (
            maximum - minimum
        )
    else:
        normalized = np.zeros_like(
            score,
            dtype=np.float32,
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
    window_size,
):
    """
    Apply a one-dimensional rolling median using NumPy.

    This replaces cv2.medianBlur(), which caused the Streamlit Cloud
    error when applied to a one-column floating-point array.
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    number_of_values = len(
        values
    )

    if number_of_values < 3:
        return values.copy()

    window_size = int(
        window_size
    )

    if window_size < 3:
        window_size = 3

    if window_size % 2 == 0:
        window_size += 1

    if window_size > number_of_values:
        window_size = (
            number_of_values
            if number_of_values % 2 == 1
            else number_of_values - 1
        )

    if window_size < 3:
        return values.copy()

    padding = window_size // 2

    padded = np.pad(
        values,
        padding,
        mode="edge",
    )

    result = np.empty_like(
        values
    )

    for index in range(
        number_of_values
    ):
        result[index] = np.median(
            padded[
                index:index + window_size
            ]
        )

    return result


def moving_average(
    values,
    window_size,
):
    """
    Apply a centered moving average using NumPy convolution.
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    number_of_values = len(
        values
    )

    if number_of_values < 3:
        return values.copy()

    window_size = int(
        window_size
    )

    if window_size < 3:
        window_size = 3

    if window_size % 2 == 0:
        window_size += 1

    if window_size > number_of_values:
        window_size = (
            number_of_values
            if number_of_values % 2 == 1
            else number_of_values - 1
        )

    if window_size < 3:
        return values.copy()

    kernel = np.ones(
        window_size,
        dtype=np.float64,
    )

    kernel /= np.sum(
        kernel
    )

    padding = window_size // 2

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
    polynomial_order=2,
):
    """
    Smooth a detected boundary represented as x(y).

    Step 1:
        Rolling median removes isolated sideways jumps.

    Step 2:
        Moving average produces a smooth boundary suitable for
        tangent and normal calculations.

    polynomial_order is retained for compatibility with earlier calls.
    """
    del polynomial_order

    path_x = np.asarray(
        path_x,
        dtype=np.float64,
    )

    if len(path_x) < 5:
        return path_x.astype(
            np.float32
        )

    smoothing_window = int(
        smoothing_window
    )

    if smoothing_window % 2 == 0:
        smoothing_window += 1

    smoothing_window = max(
        3,
        smoothing_window,
    )

    median_window = min(
        smoothing_window,
        31,
    )

    if median_window % 2 == 0:
        median_window -= 1

    median_smoothed = rolling_median(
        path_x,
        median_window,
    )

    average_window = max(
        3,
        smoothing_window // 2,
    )

    if average_window % 2 == 0:
        average_window += 1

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
# DYNAMIC-PROGRAMMING PATH TRACING
# ============================================================

def trace_vertical_boundary(
    score_image,
    smoothness_penalty,
    maximum_horizontal_step,
    x_min,
    x_max,
):
    """
    Find one continuous approximately vertical path.

    Strong image transitions increase the score. Sideways jumps
    decrease the score.
    """
    height, width = score_image.shape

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

    local_score = score_image[
        :,
        x_min:x_max + 1,
    ]

    local_width = local_score.shape[1]

    accumulated = np.full(
        (
            height,
            local_width,
        ),
        -np.inf,
        dtype=np.float32,
    )

    previous_x = np.zeros(
        (
            height,
            local_width,
        ),
        dtype=np.int32,
    )

    accumulated[0, :] = (
        local_score[0, :]
    )

    offsets = np.arange(
        -int(maximum_horizontal_step),
        int(maximum_horizontal_step) + 1,
        dtype=np.int32,
    )

    penalties = (
        float(smoothness_penalty)
        * np.abs(
            offsets
        )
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
                current_x + offsets
            )

            valid = (
                (candidate_x >= 0)
                &
                (candidate_x < local_width)
            )

            candidate_x = candidate_x[
                valid
            ]

            candidate_penalties = penalties[
                valid
            ]

            candidate_scores = (
                previous_scores[
                    candidate_x
                ]
                - candidate_penalties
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
                    current_x,
                ]
                + candidate_scores[
                    best_index
                ]
            )

            previous_x[
                row,
                current_x,
            ] = best_previous_x

    final_x = int(
        np.argmax(
            accumulated[-1, :]
        )
    )

    normalized_path_score = float(
        accumulated[
            -1,
            final_x,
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

    current_x = final_x

    path[-1] = float(
        current_x + x_min
    )

    for row in range(
        height - 1,
        0,
        -1,
    ):
        current_x = int(
            previous_x[
                row,
                current_x,
            ]
        )

        path[
            row - 1
        ] = float(
            current_x + x_min
        )

    return (
        path,
        normalized_path_score,
    )


def suppress_path(
    score_image,
    path_x,
    suppression_radius,
):
    """
    Remove the score around a detected path before detecting the
    next candidate.
    """
    suppressed = score_image.copy()

    height, width = suppressed.shape

    for row in range(
        height
    ):
        center_x = int(
            round(
                path_x[row]
            )
        )

        start_x = max(
            0,
            center_x - int(suppression_radius),
        )

        end_x = min(
            width,
            center_x + int(suppression_radius) + 1,
        )

        suppressed[
            row,
            start_x:end_x
        ] = 0.0

    return suppressed


def calculate_path_quality(
    score_image,
    path_x,
    strong_edge_threshold,
):
    """
    Calculate edge-strength statistics along a candidate path.
    """
    height, width = score_image.shape

    rows = np.arange(
        height,
        dtype=np.int32,
    )

    columns = np.clip(
        np.round(
            path_x
        ).astype(
            np.int32
        ),
        0,
        width - 1,
    )

    scores = score_image[
        rows,
        columns,
    ]

    return {
        "mean_score": float(
            np.mean(
                scores
            )
        ),
        "median_score": float(
            np.median(
                scores
            )
        ),
        "minimum_score": float(
            np.min(
                scores
            )
        ),
        "strong_fraction": float(
            np.mean(
                scores
                >= strong_edge_threshold
            )
        ),
    }


def detect_candidate_boundaries(
    score_image,
    number_of_boundaries,
    smoothness_penalty,
    maximum_horizontal_step,
    suppression_radius,
    x_min_fraction,
    x_max_fraction,
    smoothing_window,
    minimum_mean_edge_score,
    minimum_strong_fraction,
    strong_edge_threshold,
):
    """
    Detect multiple candidate boundaries.

    Candidates that do not meet the selected quality criteria remain
    excluded from the final list.
    """
    height, width = score_image.shape

    x_min = int(
        width * x_min_fraction
    )

    x_max = int(
        width * x_max_fraction
    ) - 1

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
            x_min + 1,
            width - 1,
        )
    )

    working_score = score_image.copy()

    detected = []

    maximum_attempts = max(
        int(number_of_boundaries) * 3,
        int(number_of_boundaries),
    )

    for _ in range(
        maximum_attempts
    ):
        if len(detected) >= number_of_boundaries:
            break

        raw_path, path_score = trace_vertical_boundary(
            score_image=working_score,
            smoothness_penalty=smoothness_penalty,
            maximum_horizontal_step=maximum_horizontal_step,
            x_min=x_min,
            x_max=x_max,
        )

        if raw_path is None:
            break

        smoothed_path = smooth_path(
            raw_path,
            smoothing_window=smoothing_window,
            polynomial_order=2,
        )

        smoothed_path = np.clip(
            smoothed_path,
            0,
            width - 1,
        )

        quality = calculate_path_quality(
            score_image=score_image,
            path_x=smoothed_path,
            strong_edge_threshold=(
                strong_edge_threshold
            ),
        )

        accepted = (
            quality["mean_score"]
            >= minimum_mean_edge_score
            and
            quality["strong_fraction"]
            >= minimum_strong_fraction
        )

        if accepted:
            detected.append(
                {
                    "x": smoothed_path,
                    "raw_x": raw_path,
                    "dynamic_score": float(
                        path_score
                    ),
                    "quality": quality,
                }
            )

        working_score = suppress_path(
            score_image=working_score,
            path_x=smoothed_path,
            suppression_radius=suppression_radius,
        )

    detected = sorted(
        detected,
        key=lambda item: float(
            np.median(
                item["x"]
            )
        ),
    )

    for index, candidate in enumerate(
        detected,
        start=1,
    ):
        candidate["index"] = index
        candidate["name"] = (
            f"Boundary {index}"
        )

        candidate["median_x"] = float(
            np.median(
                candidate["x"]
            )
        )

        candidate["color"] = (
            BOUNDARY_COLORS[
                (index - 1)
                % len(BOUNDARY_COLORS)
            ]
        )

    return detected


# ============================================================
# BOUNDARY GEOMETRY
# ============================================================

def boundary_to_points(
    boundary_x,
):
    """
    Convert x(y) representation to an array of x, y coordinates.
    """
    y_values = np.arange(
        len(boundary_x),
        dtype=np.float64,
    )

    return np.column_stack(
        [
            boundary_x.astype(
                np.float64
            ),
            y_values,
        ]
    )


def calculate_tangents(
    boundary_points,
):
    """
    Calculate normalized local tangent vectors.
    """
    derivative_x = np.gradient(
        boundary_points[:, 0]
    )

    derivative_y = np.gradient(
        boundary_points[:, 1]
    )

    tangents = np.column_stack(
        [
            derivative_x,
            derivative_y,
        ]
    )

    magnitudes = np.linalg.norm(
        tangents,
        axis=1,
        keepdims=True,
    )

    magnitudes[
        magnitudes < 1e-12
    ] = 1.0

    return tangents / magnitudes


def calculate_normals(
    boundary_points,
):
    """
    Calculate normalized vectors perpendicular to the boundary.
    """
    tangents = calculate_tangents(
        boundary_points
    )

    normals = np.column_stack(
        [
            -tangents[:, 1],
            tangents[:, 0],
        ]
    )

    magnitudes = np.linalg.norm(
        normals,
        axis=1,
        keepdims=True,
    )

    magnitudes[
        magnitudes < 1e-12
    ] = 1.0

    return normals / magnitudes


def cross_product_2d(
    vector_a,
    vector_b,
):
    """
    Return the scalar cross product in two dimensions.
    """
    return (
        vector_a[0] * vector_b[1]
        - vector_a[1] * vector_b[0]
    )


def intersect_line_and_segment(
    line_origin,
    line_direction,
    segment_start,
    segment_end,
):
    """
    Intersect an infinite line with a finite segment.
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

    line_parameter = (
        cross_product_2d(
            difference,
            segment_direction,
        )
        / denominator
    )

    segment_parameter = (
        cross_product_2d(
            difference,
            line_direction,
        )
        / denominator
    )

    if (
        segment_parameter < 0.0
        or segment_parameter > 1.0
    ):
        return None

    intersection = (
        line_origin
        + line_parameter
        * line_direction
    )

    return (
        float(line_parameter),
        intersection,
    )


def find_closest_intersection(
    line_origin,
    normal_direction,
    target_points,
    maximum_distance_pixels,
):
    """
    Find the closest intersection of a normal line with the target
    boundary.
    """
    best_result = None
    best_distance = np.inf

    for segment_index in range(
        len(target_points) - 1
    ):
        result = intersect_line_and_segment(
            line_origin=line_origin,
            line_direction=normal_direction,
            segment_start=target_points[
                segment_index
            ],
            segment_end=target_points[
                segment_index + 1
            ],
        )

        if result is None:
            continue

        signed_distance, intersection = result

        absolute_distance = abs(
            signed_distance
        )

        if absolute_distance < 0.5:
            continue

        if absolute_distance > maximum_distance_pixels:
            continue

        if absolute_distance < best_distance:
            best_distance = absolute_distance

            best_result = {
                "signed_distance_px": float(
                    signed_distance
                ),
                "distance_px": float(
                    absolute_distance
                ),
                "intersection": intersection,
                "target_segment_index": int(
                    segment_index
                ),
            }

    return best_result


def calculate_normal_distances(
    reference_boundary_x,
    target_boundary_x,
    micrometres_per_pixel,
    measurement_spacing_rows,
    top_exclusion_fraction,
    bottom_exclusion_fraction,
    maximum_distance_pixels,
):
    """
    Measure distance from the reference boundary to the target boundary
    along local normals to the reference boundary.
    """
    reference_points = boundary_to_points(
        reference_boundary_x
    )

    target_points = boundary_to_points(
        target_boundary_x
    )

    tangents = calculate_tangents(
        reference_points
    )

    normals = calculate_normals(
        reference_points
    )

    height = len(
        reference_boundary_x
    )

    start_row = int(
        height * top_exclusion_fraction
    )

    end_row = int(
        height
        * (
            1.0
            - bottom_exclusion_fraction
        )
    )

    start_row = int(
        np.clip(
            start_row,
            0,
            height - 1,
        )
    )

    end_row = int(
        np.clip(
            end_row,
            start_row + 1,
            height,
        )
    )

    measurement_rows = []

    measurement_number = 0

    for row_index in range(
        start_row,
        end_row,
        int(measurement_spacing_rows),
    ):
        reference_point = reference_points[
            row_index
        ]

        normal = normals[
            row_index
        ].copy()

        tangent = tangents[
            row_index
        ].copy()

        intersection_result = (
            find_closest_intersection(
                line_origin=reference_point,
                normal_direction=normal,
                target_points=target_points,
                maximum_distance_pixels=(
                    maximum_distance_pixels
                ),
            )
        )

        if intersection_result is None:
            continue

        if (
            intersection_result[
                "signed_distance_px"
            ]
            < 0
        ):
            normal *= -1.0

        intersection_point = (
            intersection_result[
                "intersection"
            ]
        )

        thickness_pixels = (
            intersection_result[
                "distance_px"
            ]
        )

        thickness_micrometres = (
            thickness_pixels
            * micrometres_per_pixel
        )

        dot_product = float(
            np.clip(
                abs(
                    np.dot(
                        tangent,
                        normal,
                    )
                ),
                -1.0,
                1.0,
            )
        )

        normal_angle_degrees = (
            math.degrees(
                math.acos(
                    dot_product
                )
            )
        )

        measurement_number += 1

        measurement_rows.append(
            {
                "measurement_number": (
                    measurement_number
                ),
                "reference_row_px": int(
                    row_index
                ),
                "reference_x_px": float(
                    reference_point[0]
                ),
                "reference_y_px": float(
                    reference_point[1]
                ),
                "target_x_px": float(
                    intersection_point[0]
                ),
                "target_y_px": float(
                    intersection_point[1]
                ),
                "normal_x": float(
                    normal[0]
                ),
                "normal_y": float(
                    normal[1]
                ),
                "normal_to_tangent_angle_deg": float(
                    normal_angle_degrees
                ),
                "distance_px": float(
                    thickness_pixels
                ),
                "distance_um": float(
                    thickness_micrometres
                ),
            }
        )

    return pd.DataFrame(
        measurement_rows
    )


# ============================================================
# RESULT FILTERING
# ============================================================

def filter_distance_outliers(
    measurements,
    lower_percentile,
    upper_percentile,
):
    """
    Filter optional percentile extremes.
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
            lower_percentile,
        )
    )

    upper_limit = float(
        np.percentile(
            measurements[
                "distance_um"
            ],
            upper_percentile,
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
# VISUALIZATION FUNCTIONS
# ============================================================

def draw_boundary(
    image,
    boundary_x,
    color,
    thickness=2,
):
    """
    Draw a boundary onto an RGB image.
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
        isClosed=False,
        color=color,
        thickness=int(thickness),
        lineType=cv2.LINE_AA,
    )


def create_candidate_overlay(
    rgb_image,
    candidates,
):
    """
    Overlay all candidate boundaries and labels.
    """
    overlay = rgb_image.copy()

    height, width = overlay.shape[:2]

    for candidate in candidates:
        draw_boundary(
            overlay,
            candidate["x"],
            candidate["color"],
            thickness=2,
        )

        label_row = int(
            np.clip(
                25
                + (
                    candidate["index"] - 1
                )
                * 30,
                20,
                height - 10,
            )
        )

        boundary_column = int(
            np.clip(
                candidate["x"][
                    min(
                        label_row,
                        len(
                            candidate["x"]
                        ) - 1,
                    )
                ],
                5,
                width - 130,
            )
        )

        cv2.putText(
            overlay,
            candidate["name"],
            (
                boundary_column + 5,
                label_row,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            candidate["color"],
            2,
            cv2.LINE_AA,
        )

    return overlay


def create_selected_overlay(
    rgb_image,
    reference_candidate,
    target_candidate,
    measurements,
    display_every,
):
    """
    Show selected boundaries and local normal measurements.
    """
    overlay = rgb_image.copy()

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
        reference_candidate["x"],
        reference_color,
        thickness=3,
    )

    draw_boundary(
        overlay,
        target_candidate["x"],
        target_color,
        thickness=3,
    )

    if not measurements.empty:
        displayed_measurements = (
            measurements.iloc[
                ::int(display_every)
            ]
        )

        for _, row in displayed_measurements.iterrows():
            start_point = (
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

            end_point = (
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
                start_point,
                end_point,
                measurement_color,
                1,
                cv2.LINE_AA,
            )

            cv2.circle(
                overlay,
                start_point,
                3,
                reference_color,
                -1,
            )

            cv2.circle(
                overlay,
                end_point,
                3,
                target_color,
                -1,
            )

    return overlay


def create_score_heatmap(
    score_image,
):
    """
    Convert the edge-score image into an RGB heatmap.
    """
    score_uint8 = np.clip(
        score_image * 255.0,
        0,
        255,
    ).astype(
        np.uint8
    )

    heatmap_bgr = cv2.applyColorMap(
        score_uint8,
        cv2.COLORMAP_TURBO,
    )

    return cv2.cvtColor(
        heatmap_bgr,
        cv2.COLOR_BGR2RGB,
    )


def create_distance_profile_plot(
    measurements,
):
    """
    Plot distance against image position.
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
            linewidth=1.2,
        )

        mean_distance = measurements[
            "distance_um"
        ].mean()

        axis.axhline(
            mean_distance,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Mean = "
                f"{mean_distance:.1f} µm"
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


def create_distance_histogram(
    measurements,
):
    """
    Plot the distribution of measured distances.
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

        mean_distance = measurements[
            "distance_um"
        ].mean()

        median_distance = measurements[
            "distance_um"
        ].median()

        axis.axvline(
            mean_distance,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Mean = "
                f"{mean_distance:.1f} µm"
            ),
        )

        axis.axvline(
            median_distance,
            linestyle=":",
            linewidth=1.5,
            label=(
                f"Median = "
                f"{median_distance:.1f} µm"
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
    This application automatically detects several long candidate
    boundaries in a scleral profile. Select the two candidate boundaries
    that define the tissue region you want to measure.
    """
)

st.info(
    """
    Candidate boundaries represent image-intensity transitions, not
    automatically identified anatomical layers. Visually inspect each
    detected line before selecting the measurement pair.
    """
)


# ============================================================
# IMAGE UPLOAD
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
            original_width * 0.62
        ),
    )

    default_y_end = max(
        1,
        int(
            original_height * 0.62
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
        "The selected crop is too small for boundary detection."
    )

    st.stop()


# ============================================================
# CALIBRATION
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
    scale_bar_value_um = (
        st.sidebar.number_input(
            "Scale-bar value (µm)",
            min_value=0.001,
            value=300.0,
            step=1.0,
            format="%.3f",
        )
    )

    scale_bar_length_pixels = (
        st.sidebar.number_input(
            "Scale-bar length in original pixels",
            min_value=0.001,
            value=95.0,
            step=1.0,
            format="%.3f",
            help=(
                "Measure this in the original exported image. "
                "The default value is only a placeholder."
            ),
        )
    )

    micrometres_per_pixel = (
        scale_bar_value_um
        / scale_bar_length_pixels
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
# FRAME-LINE SETTINGS
# ============================================================

st.sidebar.header(
    "4. Remove image overlays"
)

remove_horizontal_lines = (
    st.sidebar.checkbox(
        "Remove bright horizontal lines",
        value=True,
    )
)

remove_vertical_lines = (
    st.sidebar.checkbox(
        "Remove bright vertical lines",
        value=True,
    )
)

frame_brightness_threshold = (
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

frame_replacement_margin = (
    st.sidebar.slider(
        "Frame-line replacement margin",
        min_value=0,
        max_value=10,
        value=2,
        step=1,
    )
)


# ============================================================
# AUTOMATIC DETECTION SETTINGS
# ============================================================

st.sidebar.header(
    "5. Automatic boundary detection"
)

gaussian_kernel_size = (
    st.sidebar.slider(
        "Noise reduction",
        min_value=1,
        max_value=21,
        value=5,
        step=2,
    )
)

clahe_clip_limit = (
    st.sidebar.slider(
        "Local contrast enhancement",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.1,
    )
)

clahe_grid_size = (
    st.sidebar.slider(
        "Local contrast grid",
        min_value=2,
        max_value=32,
        value=8,
        step=1,
    )
)

sobel_kernel_size = (
    st.sidebar.selectbox(
        "Edge-detection scale",
        options=[
            1,
            3,
            5,
            7,
        ],
        index=1,
    )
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
        index=0,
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
        help=(
            "Increase this if boundaries jump sideways. "
            "Decrease it if true boundaries curve strongly."
        ),
    )
)

maximum_horizontal_step = (
    st.sidebar.slider(
        "Maximum sideways movement per row",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
    )
)

candidate_separation = (
    st.sidebar.slider(
        "Minimum candidate separation",
        min_value=2,
        max_value=max(
            2,
            min(
                100,
                crop_width // 2,
            ),
        ),
        value=min(
            15,
            max(
                2,
                crop_width // 4,
            ),
        ),
        step=1,
    )
)

path_smoothing_window = (
    st.sidebar.slider(
        "Final boundary smoothing",
        min_value=3,
        max_value=max(
            3,
            min(
                101,
                crop_height
                if crop_height % 2 == 1
                else crop_height - 1,
            ),
        ),
        value=min(
            21,
            max(
                3,
                crop_height
                if crop_height % 2 == 1
                else crop_height - 1,
            ),
        ),
        step=2,
    )
)

search_start_percent, search_end_percent = (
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

strong_edge_threshold = (
    st.sidebar.slider(
        "Strong-edge score threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.01,
    )
)

minimum_mean_edge_score = (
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
# RUN AUTOMATIC DETECTION
# ============================================================

(
    frame_cleaned,
    horizontal_line_groups,
    vertical_line_groups,
) = remove_bright_frame_lines(
    gray_image=crop_gray,
    remove_horizontal=(
        remove_horizontal_lines
    ),
    remove_vertical=(
        remove_vertical_lines
    ),
    brightness_threshold=(
        frame_brightness_threshold
    ),
    minimum_bright_fraction=(
        minimum_frame_fraction
    ),
    replacement_margin=(
        frame_replacement_margin
    ),
)

processed_image = preprocess_image(
    gray_image=frame_cleaned,
    gaussian_kernel_size=(
        gaussian_kernel_size
    ),
    clahe_clip_limit=(
        clahe_clip_limit
    ),
    clahe_grid_size=(
        clahe_grid_size
    ),
)

score_image = create_boundary_score(
    processed_image=processed_image,
    sobel_kernel_size=(
        sobel_kernel_size
    ),
    vertical_averaging=(
        vertical_averaging
    ),
    transition_mode=(
        transition_mode
    ),
)

candidates = detect_candidate_boundaries(
    score_image=score_image,
    number_of_boundaries=(
        number_of_boundaries
    ),
    smoothness_penalty=(
        smoothness_penalty
    ),
    maximum_horizontal_step=(
        maximum_horizontal_step
    ),
    suppression_radius=(
        candidate_separation
    ),
    x_min_fraction=(
        search_start_percent
        / 100.0
    ),
    x_max_fraction=(
        search_end_percent
        / 100.0
    ),
    smoothing_window=(
        path_smoothing_window
    ),
    minimum_mean_edge_score=(
        minimum_mean_edge_score
    ),
    minimum_strong_fraction=(
        minimum_strong_fraction
    ),
    strong_edge_threshold=(
        strong_edge_threshold
    ),
)

if len(candidates) < 2:
    st.error(
        """
        Fewer than two acceptable candidate boundaries were detected.

        Try lowering the minimum mean edge score and minimum strong-edge
        fraction. You can also increase local contrast, reduce candidate
        separation, or narrow the horizontal search range to the sclera.
        """
    )

    diagnostics_columns = st.columns(
        3
    )

    with diagnostics_columns[0]:
        st.image(
            crop_rgb,
            caption="Original crop",
            use_container_width=True,
        )

    with diagnostics_columns[1]:
        st.image(
            processed_image,
            caption="Processed image",
            use_container_width=True,
            clamp=True,
        )

    with diagnostics_columns[2]:
        st.image(
            create_score_heatmap(
                score_image
            ),
            caption="Boundary-score heatmap",
            use_container_width=True,
        )

    st.stop()


candidate_names = [
    candidate["name"]
    for candidate in candidates
]


# ============================================================
# SELECT BOUNDARIES
# ============================================================

st.sidebar.header(
    "6. Select boundaries"
)

reference_boundary_name = (
    st.sidebar.selectbox(
        "Reference boundary",
        options=candidate_names,
        index=0,
        help=(
            "Distance lines will be normal, or 90°, "
            "to this boundary."
        ),
    )
)

default_target_index = min(
    1,
    len(candidate_names) - 1,
)

target_boundary_name = (
    st.sidebar.selectbox(
        "Target boundary",
        options=candidate_names,
        index=default_target_index,
    )
)

reference_candidate = next(
    candidate
    for candidate in candidates
    if candidate["name"]
    == reference_boundary_name
)

target_candidate = next(
    candidate
    for candidate in candidates
    if candidate["name"]
    == target_boundary_name
)


# ============================================================
# MEASUREMENT SETTINGS
# ============================================================

st.sidebar.header(
    "7. Distance measurement"
)

measurement_spacing_rows = (
    st.sidebar.slider(
        "Measurement spacing (rows)",
        min_value=1,
        max_value=50,
        value=8,
        step=1,
    )
)

top_exclusion_percent = (
    st.sidebar.slider(
        "Exclude top (%)",
        min_value=0,
        max_value=40,
        value=5,
        step=1,
    )
)

bottom_exclusion_percent = (
    st.sidebar.slider(
        "Exclude bottom (%)",
        min_value=0,
        max_value=40,
        value=5,
        step=1,
    )
)

maximum_distance_pixels = (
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
    reference_boundary_name
    == target_boundary_name
):
    raw_measurements = pd.DataFrame()

else:
    raw_measurements = (
        calculate_normal_distances(
            reference_boundary_x=(
                reference_candidate["x"]
            ),
            target_boundary_x=(
                target_candidate["x"]
            ),
            micrometres_per_pixel=(
                micrometres_per_pixel
            ),
            measurement_spacing_rows=(
                measurement_spacing_rows
            ),
            top_exclusion_fraction=(
                top_exclusion_percent
                / 100.0
            ),
            bottom_exclusion_fraction=(
                bottom_exclusion_percent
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
        lower_outlier_limit,
        upper_outlier_limit,
    ) = filter_distance_outliers(
        measurements=raw_measurements,
        lower_percentile=(
            lower_percentile
        ),
        upper_percentile=(
            upper_percentile
        ),
    )

else:
    measurements = raw_measurements.copy()
    lower_outlier_limit = np.nan
    upper_outlier_limit = np.nan


# ============================================================
# CREATE OUTPUT IMAGES
# ============================================================

candidate_overlay = create_candidate_overlay(
    rgb_image=crop_rgb,
    candidates=candidates,
)

selected_overlay = create_selected_overlay(
    rgb_image=crop_rgb,
    reference_candidate=(
        reference_candidate
    ),
    target_candidate=(
        target_candidate
    ),
    measurements=measurements,
    display_every=display_every,
)

score_heatmap = create_score_heatmap(
    score_image
)


# ============================================================
# CANDIDATE SUMMARY TABLE
# ============================================================

candidate_rows = []

for candidate in candidates:
    candidate_rows.append(
        {
            "Boundary": (
                candidate["name"]
            ),
            "Median x position (px)": (
                candidate["median_x"]
            ),
            "Mean edge score": (
                candidate[
                    "quality"
                ][
                    "mean_score"
                ]
            ),
            "Median edge score": (
                candidate[
                    "quality"
                ][
                    "median_score"
                ]
            ),
            "Minimum edge score": (
                candidate[
                    "quality"
                ][
                    "minimum_score"
                ]
            ),
            "Strong-edge fraction": (
                candidate[
                    "quality"
                ][
                    "strong_fraction"
                ]
            ),
        }
    )

candidate_table = pd.DataFrame(
    candidate_rows
)

numeric_candidate_columns = [
    "Median x position (px)",
    "Mean edge score",
    "Median edge score",
    "Minimum edge score",
    "Strong-edge fraction",
]

candidate_table[
    numeric_candidate_columns
] = candidate_table[
    numeric_candidate_columns
].round(4)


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
        Candidate boundaries are numbered from left to right according
        to their median horizontal position. Select the relevant pair
        using the sidebar.
        """
    )

    st.image(
        candidate_overlay,
        caption=(
            "Automatically detected candidate boundaries"
        ),
        use_container_width=True,
    )

    st.dataframe(
        candidate_table,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        """
        Boundary numbers are not anatomical labels. The application
        detects intensity transitions. Select only boundaries that
        visually follow the tissue interfaces you want to compare.
        """
    )


# ============================================================
# RESULTS TAB
# ============================================================

with results_tab:
    st.header(
        "Distance between selected boundaries"
    )

    st.write(
        f"""
        **Reference boundary:** {reference_boundary_name}  
        **Target boundary:** {target_boundary_name}
        """
    )

    if (
        reference_boundary_name
        == target_boundary_name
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

        st.markdown(
            """
            Try:

            - switching the reference and target boundaries;
            - increasing the maximum plausible distance;
            - reducing the top or bottom exclusions;
            - selecting two more continuous candidate boundaries.
            """
        )

        st.image(
            selected_overlay,
            caption="Selected boundaries",
            use_container_width=True,
        )

    else:
        mean_distance = measurements[
            "distance_um"
        ].mean()

        standard_deviation = measurements[
            "distance_um"
        ].std(
            ddof=1
        )

        median_distance = measurements[
            "distance_um"
        ].median()

        minimum_distance = measurements[
            "distance_um"
        ].min()

        maximum_distance = measurements[
            "distance_um"
        ].max()

        number_of_measurements = len(
            measurements
        )

        coefficient_of_variation = (
            standard_deviation
            / mean_distance
            * 100.0
            if mean_distance != 0
            else np.nan
        )

        average_normal_angle = (
            measurements[
                "normal_to_tangent_angle_deg"
            ].mean()
        )

        metric_columns = st.columns(
            5
        )

        metric_columns[0].metric(
            "Mean distance",
            f"{mean_distance:.1f} µm",
        )

        metric_columns[1].metric(
            "SD",
            f"{standard_deviation:.1f} µm",
        )

        metric_columns[2].metric(
            "Median",
            f"{median_distance:.1f} µm",
        )

        metric_columns[3].metric(
            "Measurements",
            str(
                number_of_measurements
            ),
        )

        metric_columns[4].metric(
            "Mean normal angle",
            f"{average_normal_angle:.1f}°",
        )

        st.success(
            f"""
            **Average distance:
            {mean_distance:.1f} ±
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
                selected_overlay,
                caption=(
                    "Gold = reference boundary; "
                    "magenta = target boundary; "
                    "blue-orange lines = normal distances"
                ),
                use_container_width=Truemn:
            profile_figure = (
                create_distance_profile_plot(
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
            create_distance_histogram(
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
                    "Measurement spacing",
                ],
                "Value": [
                    reference_boundary_name,
                    target_boundary_name,
                    (
                        f"{mean_distance:.3f} "
                        "µm"
                    ),
                    (
                        f"{standard_deviation:.3f} "
                        "µm"
                    ),
                    (
                        f"{median_distance:.3f} "
                        "µm"
                    ),
                    (
                        f"{minimum_distance:.3f} "
                        "µm"
                    ),
                    (
                        f"{maximum_distance:.3f} "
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
                        f"{average_normal_angle:.3f}°"
                    ),
                    (
                        f"{micrometres_per_pixel:.6f} "
                        "µm/pixel"
                    ),
                    (
                        f"{measurement_spacing_rows} "
                        "rows"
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

    diagnostic_column_1, diagnostic_column_2 = (
        st.columns(2)
    )

    with diagnostic_column_1:
        st.image(
            crop_rgb,
            caption="Original analysis crop",
            use_container_width=True,
        )

    with diagnostic_column_2:
        st.image(
            frame_cleaned,
            caption=(
                "Grayscale crop after bright-line removal"
            ),
            use_container_width=True,
            clamp=True,
        )

    diagnostic_column_3, diagnostic_column_4 = (
        st.columns(2)
    )

    with diagnostic_column_3:
        st.image(
            processed_image,
            caption=(
                "Denoised and contrast-enhanced image"
            ),
            use_container_width=True,
            clamp=True,
        )

    with diagnostic_column_4:
        st.image(
            score_heatmap,
            caption=(
                "Boundary-score heatmap"
            ),
            use_container_width=True,
        )

    st.image(
        candidate_overlay,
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
                horizontal_line_groups
            )
        ),
    )

    diagnostic_metrics[2].metric(
        "Vertical line groups removed",
        str(
            len(
                vertical_line_groups
            )
        ),
    )

    st.subheader(
        "Adjustment guide"
    )

    st.markdown(
        """
        **Detected lines jump sideways**

        Increase **Boundary smoothness penalty**, reduce **Maximum
        sideways movement per row**, or increase **Final boundary
        smoothing**.

        **Two candidates follow the same image edge**

        Increase **Minimum candidate separation**.

        **A genuine curved edge is missed**

        Reduce **Boundary smoothness penalty** or increase **Maximum
        sideways movement per row**.

        **Weak but visible tissue interfaces are excluded**

        Lower **Minimum mean edge score** and **Minimum strong-edge
        fraction**.

        **Irrelevant structures on the right are detected**

        Reduce the upper end of **Horizontal search range**.

        **Only one transition direction is relevant**

        Change **Brightness-transition direction** from
        “Both directions” to “Dark to bright” or “Bright to dark.”
        """
    )


# ============================================================
# DATA TAB
# ============================================================

with data_tab:
    st.header(
        "Export measurements"
    )

    if measurements.empty:
        st.info(
            "No measurements are available for export."
        )

    else:
        display_measurements = (
            measurements.copy()
        )

        numeric_columns = [
            "reference_x_px",
            "reference_y_px",
            "target_x_px",
            "target_y_px",
            "normal_x",
            "normal_y",
            "normal_to_tangent_angle_deg",
            "distance_px",
            "distance_um",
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
            label="Download measurements CSV",
            data=measurement_csv,
            file_name=(
                "sclera_boundary_distances.csv"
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
            label="Download summary CSV",
            data=summary_csv,
            file_name=(
                "sclera_boundary_summary.csv"
            ),
            mime="text/csv",
        )

        st.download_button(
            label="Download selected-boundary overlay",
            data=image_to_png_bytes(
                selected_overlay
            ),
            file_name=(
                "sclera_selected_boundaries.png"
            ),
            mime="image/png",
        )

        st.download_button(
            label="Download all candidate boundaries",
            data=image_to_png_bytes(
                candidate_overlay
            ),
            file_name=(
                "sclera_candidate_boundaries.png"
            ),
            mime="image/png",
        )

        boundary_coordinates = pd.DataFrame(
            {
                "y_px": np.arange(
                    crop_height
                )
            }
        )

        for candidate in candidates:
            column_name = (
                candidate["name"]
                .lower()
                .replace(
                    " ",
                    "_",
                )
                + "_x_px"
            )

            boundary_coordinates[
                column_name
            ] = candidate[
                "x"
            ]

        boundary_csv = (
            boundary_coordinates
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )

        st.download_button(
            label="Download candidate coordinates CSV",
            data=boundary_csv,
            file_name=(
                "sclera_candidate_boundary_coordinates.csv"
            ),
            mime="text/csv",
        )

        if remove_outliers:
            st.caption(
                f"""
                Percentile filtering retained distances from
                {lower_outlier_limit:.2f} to
                {upper_outlier_limit:.2f} µm.
                """
            )


# ============================================================
# METHOD TAB
# ============================================================

with method_tab:
    st.header(
        "Measurement method"
    )

    st.markdown(
        """
        ### Automatic boundary detection

        1. The selected crop is converted to grayscale.
        2. Bright horizontal and vertical frame lines can be replaced
           using neighboring image intensities.
        3. Gaussian filtering reduces pixel noise.
        4. CLAHE improves local contrast.
        5. A horizontal Sobel derivative identifies approximately
           vertical intensity transitions.
        6. Dynamic programming traces continuous high-gradient paths.
        7. The detected paths are smoothed as one-dimensional
           \(x(y)\) signals.
        8. Candidate paths are numbered from left to right.

        ### Distance measurement

        After selecting two candidate boundaries, one boundary acts as
        the reference. The application calculates the local tangent and
        then its perpendicular normal:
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
        The normal is extended to its closest intersection with the
        selected target boundary. The local distance is:
        """
    )

    st.latex(
        r"""
        D(s)=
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
        - The normal is exactly 90° to the **reference boundary's local
          tangent**.
        - The measuring line is not necessarily 90° to the target
          boundary.
        - Detected candidates are intensity-transition lines, not
          automatically named anatomical layers.
        - Candidate boundaries should be visually validated before
          accepting the calculated mean.
        - This implementation assumes boundaries are approximately
          vertical across the selected crop.
        """
    )

    st.warning(
        """
        The default 300 µm / 95 pixel calibration is a placeholder.
        Measure the scale bar in the original image or enter the verified
        microscope calibration before interpreting results in µm.
        """
    )
