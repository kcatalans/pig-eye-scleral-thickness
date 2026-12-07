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

BOUNDARY_COLORS_RGB = [
    (255, 215, 0),      # Gold
    (0, 255, 255),      # Cyan
    (255, 0, 255),      # Magenta
    (0, 255, 0),        # Green
    (255, 100, 0),      # Orange
    (100, 150, 255),    # Light blue
    (255, 80, 120),     # Pink
    (180, 80, 255),     # Purple
]

MAX_DISPLAY_WIDTH = 1200


# ============================================================
# IMAGE LOADING AND DISPLAY
# ============================================================

def load_image(uploaded_file):
    """
    Load TIFF, PNG or JPEG image and return RGB and grayscale arrays.
    """
    pil_image = Image.open(uploaded_file).convert("RGB")
    rgb_image = np.array(pil_image)
    gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

    return rgb_image, gray_image


def crop_array(image, x_start, x_end, y_start, y_end):
    """
    Crop NumPy image using pixel coordinates.
    """
    return image[
        int(y_start):int(y_end),
        int(x_start):int(x_end),
    ]


def array_to_png_bytes(rgb_image):
    """
    Convert RGB NumPy image into downloadable PNG bytes.
    """
    output = io.BytesIO()
    Image.fromarray(rgb_image).save(output, format="PNG")
    return output.getvalue()


# ============================================================
# PREPROCESSING
# ============================================================

def remove_frame_lines(
    gray_image,
    remove_horizontal,
    remove_vertical,
    line_brightness_threshold,
    minimum_line_fraction,
    replacement_radius,
):
    """
    Detect and replace very bright horizontal or vertical frame lines.

    A candidate frame line must contain a large fraction of pixels above
    the selected brightness threshold.
    """
    cleaned = gray_image.copy().astype(np.float32)

    height, width = cleaned.shape

    horizontal_lines = []
    vertical_lines = []

    if remove_horizontal:
        bright_fraction_by_row = np.mean(
            cleaned >= line_brightness_threshold,
            axis=1,
        )

        horizontal_lines = np.where(
            bright_fraction_by_row >= minimum_line_fraction
        )[0].tolist()

        for row in horizontal_lines:
            upper_start = max(
                0,
                row - replacement_radius - 2,
            )
            upper_end = max(
                0,
                row - replacement_radius,
            )

            lower_start = min(
                height,
                row + replacement_radius + 1,
            )
            lower_end = min(
                height,
                row + replacement_radius + 3,
            )

            neighboring_rows = []

            if upper_end > upper_start:
                neighboring_rows.append(
                    cleaned[upper_start:upper_end]
                )

            if lower_end > lower_start:
                neighboring_rows.append(
                    cleaned[lower_start:lower_end]
                )

            if neighboring_rows:
                replacement = np.median(
                    np.concatenate(neighboring_rows, axis=0),
                    axis=0,
                )

                row_start = max(
                    0,
                    row - replacement_radius,
                )
                row_end = min(
                    height,
                    row + replacement_radius + 1,
                )

                cleaned[row_start:row_end] = replacement

    if remove_vertical:
        bright_fraction_by_column = np.mean(
            cleaned >= line_brightness_threshold,
            axis=0,
        )

        vertical_lines = np.where(
            bright_fraction_by_column >= minimum_line_fraction
        )[0].tolist()

        for column in vertical_lines:
            left_start = max(
                0,
                column - replacement_radius - 2,
            )
            left_end = max(
                0,
                column - replacement_radius,
            )

            right_start = min(
                width,
                column + replacement_radius + 1,
            )
            right_end = min(
                width,
                column + replacement_radius + 3,
            )

            neighboring_columns = []

            if left_end > left_start:
                neighboring_columns.append(
                    cleaned[:, left_start:left_end]
                )

            if right_end > right_start:
                neighboring_columns.append(
                    cleaned[:, right_start:right_end]
                )

            if neighboring_columns:
                replacement = np.median(
                    np.concatenate(
                        neighboring_columns,
                        axis=1,
                    ),
                    axis=1,
                )

                column_start = max(
                    0,
                    column - replacement_radius,
                )
                column_end = min(
                    width,
                    column + replacement_radius + 1,
                )

                cleaned[:, column_start:column_end] = (
                    replacement[:, None]
                )

    cleaned = np.clip(
        cleaned,
        0,
        255,
    ).astype(np.uint8)

    return (
        cleaned,
        horizontal_lines,
        vertical_lines,
    )


def preprocess_image(
    gray_image,
    gaussian_kernel_size,
    clahe_clip_limit,
    clahe_grid_size,
):
    """
    Apply denoising and local contrast enhancement.
    """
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
        clipLimit=clahe_clip_limit,
        tileGridSize=(
            clahe_grid_size,
            clahe_grid_size,
        ),
    )

    enhanced = clahe.apply(blurred)

    return enhanced


def calculate_boundary_score(
    processed_image,
    sobel_kernel_size,
    vertical_smoothing_size,
    use_signed_gradient,
    gradient_direction,
):
    """
    Calculate a score image for approximately vertical boundaries.

    Horizontal Sobel derivative detects changes from left to right.

    Strong score values indicate likely vertical tissue transitions.
    """
    if sobel_kernel_size not in [1, 3, 5, 7]:
        sobel_kernel_size = 3

    gradient_x = cv2.Sobel(
        processed_image,
        cv2.CV_32F,
        1,
        0,
        ksize=sobel_kernel_size,
    )

    if use_signed_gradient:
        if gradient_direction == "Dark to bright":
            score = np.maximum(
                gradient_x,
                0,
            )
        else:
            score = np.maximum(
                -gradient_x,
                0,
            )
    else:
        score = np.abs(
            gradient_x
        )

    if vertical_smoothing_size > 1:
        score = cv2.blur(
            score,
            (
                1,
                vertical_smoothing_size,
            ),
        )

    score_min = float(
        np.min(score)
    )

    score_max = float(
        np.max(score)
    )

    if score_max > score_min:
        score_normalized = (
            score - score_min
        ) / (
            score_max - score_min
        )
    else:
        score_normalized = np.zeros_like(
            score,
            dtype=np.float32,
        )

    return (
        score_normalized.astype(np.float32),
        gradient_x,
    )


# ============================================================
# DYNAMIC-PROGRAMMING BOUNDARY DETECTION
# ============================================================

def trace_optimal_vertical_path(
    score_image,
    smoothness_penalty,
    maximum_horizontal_step,
    x_min,
    x_max,
):
    """
    Trace one continuous approximately vertical boundary.

    For every row, the algorithm selects one x coordinate. The score
    rewards strong image edges, while the penalty discourages large
    horizontal jumps between neighboring rows.
    """
    height, width = score_image.shape

    x_min = max(
        0,
        int(x_min),
    )

    x_max = min(
        width - 1,
        int(x_max),
    )

    if x_max <= x_min:
        return None, -np.inf

    local_score = score_image[
        :,
        x_min:x_max + 1,
    ]

    local_width = local_score.shape[1]

    accumulated_score = np.full(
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
        dtype=np.int16,
    )

    accumulated_score[0] = (
        local_score[0]
    )

    horizontal_offsets = np.arange(
        -maximum_horizontal_step,
        maximum_horizontal_step + 1,
        dtype=int,
    )

    offset_penalties = (
        smoothness_penalty
        * np.abs(
            horizontal_offsets
        )
    )

    for row in range(
        1,
        height,
    ):
        previous_row = accumulated_score[
            row - 1
        ]

        for x_position in range(
            local_width
        ):
            candidate_positions = (
                x_position
                + horizontal_offsets
            )

            valid = (
                (candidate_positions >= 0)
                &
                (
                    candidate_positions
                    < local_width
                )
            )

            valid_positions = (
                candidate_positions[valid]
            )

            valid_penalties = (
                offset_penalties[valid]
            )

            candidate_scores = (
                previous_row[
                    valid_positions
                ]
                - valid_penalties
            )

            best_candidate_index = int(
                np.argmax(
                    candidate_scores
                )
            )

            best_previous_x = int(
                valid_positions[
                    best_candidate_index
                ]
            )

            accumulated_score[
                row,
                x_position,
            ] = (
                local_score[
                    row,
                    x_position,
                ]
                + candidate_scores[
                    best_candidate_index
                ]
            )

            back_pointer[
                row,
                x_position,
            ] = best_previous_x

    end_x = int(
        np.argmax(
            accumulated_score[-1]
        )
    )

    path_score = float(
        accumulated_score[
            -1,
            end_x,
        ]
        / max(
            height,
            1,
        )
    )

    path_x = np.zeros(
        height,
        dtype=np.float32,
    )

    path_x[-1] = (
        end_x + x_min
    )

    current_x = end_x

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

        path_x[
            row - 1
        ] = (
            current_x + x_min
        )

    return path_x, path_score


def suppress_detected_path(
    score_image,
    path_x,
    suppression_radius,
):
    """
    Suppress a region around an already detected path so that the next
    search finds a different candidate boundary.
    """
    suppressed = score_image.copy()

    height, width = suppressed.shape

    for row in range(height):
        center_x = int(
            round(
                path_x[row]
            )
        )

        start_x = max(
            0,
            center_x - suppression_radius,
        )

        end_x = min(
            width,
            center_x + suppression_radius + 1,
        )

        suppressed[
            row,
            start_x:end_x,
        ] = 0.0

    return suppressed


def smooth_path(
    path_x,
    smoothing_window,
    polynomial_order,
):
    """
    Smooth a detected boundary using a Savitzky-Golay-like local
    polynomial fit implemented with OpenCV-compatible NumPy operations.

    A moving median is applied first, followed by Gaussian smoothing.
    """
    number_of_rows = len(
        path_x
    )

    if number_of_rows < 5:
        return path_x.copy()

    window = int(
        smoothing_window
    )

    if window % 2 == 0:
        window += 1

    window = max(
        3,
        window,
    )

    window = min(
        window,
        number_of_rows
        if number_of_rows % 2 == 1
        else number_of_rows - 1,
    )

    path_float = path_x.astype(
        np.float32
    )

    median_kernel = min(
        window,
        31,
    )

    if median_kernel % 2 == 0:
        median_kernel -= 1

    if median_kernel >= 3:
        median_smoothed = cv2.medianBlur(
            path_float.reshape(
                -1,
                1,
            ),
            median_kernel,
        ).reshape(-1)
    else:
        median_smoothed = path_float

    gaussian_window = max(
        3,
        window,
    )

    if gaussian_window % 2 == 0:
        gaussian_window += 1

    gaussian_smoothed = cv2.GaussianBlur(
        median_smoothed.reshape(
            -1,
            1,
        ),
        (
            1,
            gaussian_window,
        ),
        0,
    ).reshape(-1)

    return gaussian_smoothed


def calculate_path_quality(
    original_score,
    path_x,
):
    """
    Calculate the average edge score along one detected path.
    """
    height, width = original_score.shape

    rows = np.arange(
        height,
        dtype=int,
    )

    columns = np.clip(
        np.round(
            path_x
        ).astype(int),
        0,
        width - 1,
    )

    path_scores = original_score[
        rows,
        columns,
    ]

    return {
        "mean_score": float(
            np.mean(
                path_scores
            )
        ),
        "median_score": float(
            np.median(
                path_scores
            )
        ),
        "minimum_score": float(
            np.min(
                path_scores
            )
        ),
        "strong_fraction": float(
            np.mean(
                path_scores >= 0.25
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
    path_smoothing_window,
):
    """
    Detect multiple candidate boundaries.

    After detecting each boundary, the local score around it is
    suppressed before finding the next one.
    """
    height, width = score_image.shape

    x_min = int(
        width * x_min_fraction
    )

    x_max = int(
        width * x_max_fraction
    )

    working_score = score_image.copy()

    candidates = []

    for candidate_index in range(
        number_of_boundaries
    ):
        path_x, path_score = (
            trace_optimal_vertical_path(
                score_image=working_score,
                smoothness_penalty=smoothness_penalty,
                maximum_horizontal_step=maximum_horizontal_step,
                x_min=x_min,
                x_max=x_max,
            )
        )

        if path_x is None:
            break

        smoothed_path = smooth_path(
            path_x,
            smoothing_window=path_smoothing_window,
            polynomial_order=2,
        )

        quality = calculate_path_quality(
            original_score=score_image,
            path_x=smoothed_path,
        )

        candidates.append(
            {
                "x": smoothed_path,
                "raw_x": path_x,
                "dynamic_score": path_score,
                "quality": quality,
            }
        )

        working_score = suppress_detected_path(
            score_image=working_score,
            path_x=smoothed_path,
            suppression_radius=suppression_radius,
        )

    candidates = sorted(
        candidates,
        key=lambda candidate: float(
            np.median(
                candidate["x"]
            )
        ),
    )

    for index, candidate in enumerate(
        candidates,
        start=1,
    ):
        candidate["name"] = (
            f"Boundary {index}"
        )

        candidate["index"] = index

        candidate["median_x"] = float(
            np.median(
                candidate["x"]
            )
        )

        candidate["color"] = (
            BOUNDARY_COLORS_RGB[
                (index - 1)
                % len(
                    BOUNDARY_COLORS_RGB
                )
            ]
        )

    return candidates


# ============================================================
# BOUNDARY GEOMETRY
# ============================================================

def boundary_to_points(
    boundary_x,
    top_exclusion_fraction=0.0,
    bottom_exclusion_fraction=0.0,
):
    """
    Convert x(y) boundary representation into x, y points.
    """
    height = len(
        boundary_x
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

    rows = np.arange(
        start_row,
        end_row,
        dtype=np.float32,
    )

    columns = boundary_x[
        start_row:end_row
    ].astype(np.float32)

    return np.column_stack(
        [
            columns,
            rows,
        ]
    )


def calculate_boundary_tangents(
    boundary_points,
):
    """
    Calculate normalized tangent vectors along a boundary.
    """
    if len(boundary_points) < 3:
        return np.empty(
            (0, 2),
            dtype=np.float32,
        )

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
    ).astype(
        np.float32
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


def calculate_boundary_normals(
    boundary_points,
):
    """
    Calculate normalized local normal vectors.

    For tangent (tx, ty), one normal is (-ty, tx).
    """
    tangents = calculate_boundary_tangents(
        boundary_points
    )

    if len(tangents) == 0:
        return np.empty(
            (0, 2),
            dtype=np.float32,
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
    Scalar two-dimensional cross product.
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
    Intersect an infinite line with a finite line segment.

    Returns the signed distance parameter and intersection point.
    """
    segment_direction = (
        segment_end
        - segment_start
    )

    denominator = cross_product_2d(
        line_direction,
        segment_direction,
    )

    if abs(
        denominator
    ) < 1e-12:
        return None

    difference = (
        segment_start
        - line_origin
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

    intersection_point = (
        line_origin
        + line_parameter
        * line_direction
    )

    return (
        float(
            line_parameter
        ),
        intersection_point,
    )


def find_closest_normal_intersection(
    line_origin,
    normal_direction,
    target_points,
    maximum_distance_pixels,
):
    """
    Find the closest valid intersection between a normal line and the
    target boundary.
    """
    best_result = None
    best_distance = np.inf

    for segment_index in range(
        len(target_points) - 1
    ):
        result = intersect_line_with_segment(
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

        signed_distance, intersection_point = (
            result
        )

        distance = abs(
            signed_distance
        )

        if distance < 0.5:
            continue

        if distance > maximum_distance_pixels:
            continue

        if distance < best_distance:
            best_distance = distance

            best_result = {
                "signed_distance_px": (
                    signed_distance
                ),
                "distance_px": distance,
                "intersection": (
                    intersection_point
                ),
                "target_segment_index": (
                    segment_index
                ),
            }

    return best_result


def calculate_normal_thickness(
    reference_boundary_x,
    target_boundary_x,
    micrometres_per_pixel,
    measurement_spacing_rows,
    top_exclusion_fraction,
    bottom_exclusion_fraction,
    maximum_distance_pixels,
):
    """
    Measure distance between selected boundaries along local normals to
    the selected reference boundary.
    """
    reference_points = boundary_to_points(
        reference_boundary_x,
        top_exclusion_fraction=0.0,
        bottom_exclusion_fraction=0.0,
    )

    target_points = boundary_to_points(
        target_boundary_x,
        top_exclusion_fraction=0.0,
        bottom_exclusion_fraction=0.0,
    )

    normals = calculate_boundary_normals(
        reference_points
    )

    tangents = calculate_boundary_tangents(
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

    rows = []

    measurement_number = 0

    for row_index in range(
        start_row,
        end_row,
        measurement_spacing_rows,
    ):
        if (
            row_index >= len(
                reference_points
            )
            or row_index >= len(
                normals
            )
        ):
            continue

        reference_point = (
            reference_points[
                row_index
            ]
        )

        normal = normals[
            row_index
        ].copy()

        tangent = tangents[
            row_index
        ].copy()

        intersection = (
            find_closest_normal_intersection(
                line_origin=reference_point,
                normal_direction=normal,
                target_points=target_points,
                maximum_distance_pixels=(
                    maximum_distance_pixels
                ),
            )
        )

        if intersection is None:
            continue

        if (
            intersection[
                "signed_distance_px"
            ]
            < 0
        ):
            normal *= -1.0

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

        angle_degrees = math.degrees(
            math.acos(
                dot_product
            )
        )

        measurement_number += 1

        rows.append(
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
                    target_point[0]
                ),
                "target_y_px": float(
                    target_point[1]
                ),
                "normal_x": float(
                    normal[0]
                ),
                "normal_y": float(
                    normal[1]
                ),
                "normal_to_tangent_angle_deg": (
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
        rows
    )


# ============================================================
# FILTERING
# ============================================================

def filter_measurements_by_percentile(
    measurements,
    lower_percentile,
    upper_percentile,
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
                "thickness_um"
            ],
            lower_percentile,
        )
    )

    upper_limit = float(
        np.percentile(
            measurements[
                "thickness_um"
            ],
            upper_percentile,
        )
    )

    filtered = measurements[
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
    Draw one candidate boundary on an RGB image.
    """
    output = image

    points = []

    for row, column in enumerate(
        boundary_x
    ):
        points.append(
            [
                int(
                    round(
                        column
                    )
                ),
                int(row),
            ]
        )

    points_array = np.asarray(
        points,
        dtype=np.int32,
    ).reshape(
        -1,
        1,
        2,
    )

    cv2.polylines(
        output,
        [
            points_array
        ],
        isClosed=False,
        color=color,
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )

    return output


def create_candidate_overlay(
    rgb_image,
    candidates,
    label_font_scale,
):
    """
    Overlay all automatically detected candidate boundaries.
    """
    overlay = rgb_image.copy()

    height, width = overlay.shape[:2]

    for candidate in candidates:
        color = candidate[
            "color"
        ]

        boundary_x = candidate[
            "x"
        ]

        draw_boundary(
            overlay,
            boundary_x,
            color,
            thickness=2,
        )

        label_row = int(
            min(
                max(
                    20
                    + (
                        candidate["index"]
                        - 1
                    )
                    * 35,
                    20,
                ),
                height - 10,
            )
        )

        label_x = int(
            np.clip(
                boundary_x[
                    min(
                        label_row,
                        len(
                            boundary_x
                        ) - 1,
                    )
                ],
                5,
                width - 120,
            )
        )

        cv2.putText(
            overlay,
            candidate["name"],
            (
                label_x + 5,
                label_row,
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            label_font_scale,
            color,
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
    Draw the selected boundaries and normal measurement lines.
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
        displayed = measurements.iloc[
            ::display_every
        ]

        for _, row in displayed.iterrows():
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
                (
                    0,
                    191,
                    255,
                ),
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
    Convert score image into an RGB heatmap.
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


def create_thickness_plot(
    measurements,
):
    """
    Plot thickness against vertical image position.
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
        "Vertical image position (pixels)"
    )

    axis.set_ylabel(
        "Normal distance (µm)"
    )

    axis.set_title(
        "Thickness profile between selected boundaries"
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
    Plot thickness distribution.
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
        "Normal distance (µm)"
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
    "Automatic Sclera Boundary Analysis"
)

st.write(
    """
    This application automatically finds several long candidate
    boundaries in a scleral profile. You select which two boundaries
    define the tissue region to measure.
    """
)

st.info(
    """
    Candidate boundaries are image-intensity transitions. The program
    labels them Boundary 1, Boundary 2, and so on. You decide which
    boundaries correspond to the anatomical limits relevant to your
    measurement.
    """
)


# ============================================================
# SIDEBAR: FILE UPLOAD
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
# SIDEBAR: CROP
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


crop_rgb = crop_array(
    rgb_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_gray = crop_array(
    gray_image,
    x_start,
    x_end,
    y_start,
    y_end,
)

crop_height, crop_width = (
    crop_gray.shape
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
            "Scale-bar length in original pixels",
            min_value=0.001,
            value=95.0,
            step=1.0,
            format="%.3f",
            help=(
                "Measure this length in the original image, "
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
    "Calibration",
    (
        f"{micrometres_per_pixel:.6f} "
        "µm/pixel"
    ),
)


# ============================================================
# SIDEBAR: FRAME-LINE REMOVAL
# ============================================================

st.sidebar.header(
    "4. Remove image overlays"
)

remove_horizontal_lines = (
    st.sidebar.checkbox(
        "Remove bright horizontal frame lines",
        value=True,
    )
)

remove_vertical_lines = (
    st.sidebar.checkbox(
        "Remove bright vertical frame lines",
        value=True,
    )
)

line_brightness_threshold = (
    st.sidebar.slider(
        "Frame-line brightness threshold",
        min_value=150,
        max_value=255,
        value=225,
        step=1,
    )
)

minimum_line_fraction = (
    st.sidebar.slider(
        "Minimum fraction occupied by frame line",
        min_value=0.20,
        max_value=1.00,
        value=0.60,
        step=0.05,
    )
)

frame_line_radius = st.sidebar.slider(
    "Frame-line replacement radius",
    min_value=1,
    max_value=10,
    value=2,
    step=1,
)


# ============================================================
# SIDEBAR: PREPROCESSING
# ============================================================

st.sidebar.header(
    "5. Boundary detection"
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

clahe_clip_limit = st.sidebar.slider(
    "Local contrast enhancement",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.1,
)

clahe_grid_size = st.sidebar.slider(
    "Local contrast grid",
    min_value=2,
    max_value=32,
    value=8,
    step=1,
)

sobel_kernel_size = st.sidebar.selectbox(
    "Edge-detection scale",
    options=[
        1,
        3,
        5,
        7,
    ],
    index=1,
)

vertical_smoothing_size = (
    st.sidebar.slider(
        "Vertical edge averaging",
        min_value=1,
        max_value=51,
        value=7,
        step=2,
    )
)

use_signed_gradient = (
    st.sidebar.checkbox(
        "Detect only one brightness-transition direction",
        value=False,
    )
)

gradient_direction = (
    st.sidebar.selectbox(
        "Brightness-transition direction",
        options=[
            "Dark to bright",
            "Bright to dark",
        ],
        disabled=not use_signed_gradient,
    )
)

number_of_boundaries = (
    st.sidebar.slider(
        "Number of candidate boundaries",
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
            "Increase if detected boundaries jump sideways. "
            "Decrease if real boundaries curve strongly."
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

suppression_radius = st.sidebar.slider(
    "Minimum separation between candidates",
    min_value=2,
    max_value=100,
    value=15,
    step=1,
)

path_smoothing_window = (
    st.sidebar.slider(
        "Final boundary smoothing",
        min_value=3,
        max_value=101,
        value=21,
        step=2,
    )
)

search_x_start_percent, search_x_end_percent = (
    st.sidebar.slider(
        "Horizontal boundary-search range (%)",
        min_value=0,
        max_value=100,
        value=(
            0,
            100,
        ),
        step=1,
    )
)


# ============================================================
# RUN AUTOMATIC BOUNDARY DETECTION
# ============================================================

(
    frame_cleaned,
    detected_horizontal_lines,
    detected_vertical_lines,
) = remove_frame_lines(
    gray_image=crop_gray,
    remove_horizontal=remove_horizontal_lines,
    remove_vertical=remove_vertical_lines,
    line_brightness_threshold=(
        line_brightness_threshold
    ),
    minimum_line_fraction=(
        minimum_line_fraction
    ),
    replacement_radius=frame_line_radius,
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

score_image, horizontal_gradient = (
    calculate_boundary_score(
        processed_image=processed_image,
        sobel_kernel_size=sobel_kernel_size,
        vertical_smoothing_size=(
            vertical_smoothing_size
        ),
        use_signed_gradient=(
            use_signed_gradient
        ),
        gradient_direction=(
            gradient_direction
        ),
    )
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
        suppression_radius
    ),
    x_min_fraction=(
        search_x_start_percent
        / 100.0
    ),
    x_max_fraction=(
        search_x_end_percent
        / 100.0
    ),
    path_smoothing_window=(
        path_smoothing_window
    ),
)

if len(candidates) < 2:
    st.error(
        """
        Fewer than two candidate boundaries were detected. Increase the
        search range, decrease the smoothness penalty, reduce candidate
        separation, or increase local contrast.
        """
    )

    st.stop()


candidate_names = [
    candidate["name"]
    for candidate in candidates
]


# ============================================================
# SIDEBAR: SELECT BOUNDARIES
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
            "Measurement lines will be normal, or 90°, "
            "to this boundary."
        ),
    )
)

default_target_index = min(
    1,
    len(
        candidate_names
    ) - 1,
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
# SIDEBAR: MEASUREMENT SETTINGS
# ============================================================

st.sidebar.header(
    "7. Measurement settings"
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
# CALCULATE SELECTED-BOUNDARY DISTANCE
# ============================================================

if (
    reference_boundary_name
    == target_boundary_name
):
    raw_measurements = pd.DataFrame()

else:
    raw_measurements = (
        calculate_normal_thickness(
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
        lower_limit,
        upper_limit,
    ) = filter_measurements_by_percentile(
        measurements=raw_measurements,
        lower_percentile=(
            lower_percentile
        ),
        upper_percentile=(
            upper_percentile
        ),
    )
else:
    measurements = (
        raw_measurements.copy()
    )

    lower_limit = np.nan
    upper_limit = np.nan


# ============================================================
# CREATE VISUAL OUTPUTS
# ============================================================

candidate_overlay = create_candidate_overlay(
    rgb_image=crop_rgb,
    candidates=candidates,
    label_font_scale=0.55,
)

selected_overlay = create_selected_overlay(
    rgb_image=crop_rgb,
    reference_candidate=reference_candidate,
    target_candidate=target_candidate,
    measurements=measurements,
    display_every=display_every,
)

score_heatmap = create_score_heatmap(
    score_image
)


# ============================================================
# CANDIDATE TABLE
# ============================================================

candidate_table_rows = []

for candidate in candidates:
    candidate_table_rows.append(
        {
            "Boundary": candidate[
                "name"
            ],
            "Median x position (px)": (
                candidate[
                    "median_x"
                ]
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
    candidate_table_rows
)

numeric_candidate_columns = [
    "Median x position (px)",
    "Mean edge score",
    "Median edge score",
    "Strong-edge fraction",
]

candidate_table[
    numeric_candidate_columns
] = candidate_table[
    numeric_candidate_columns
].round(4)


# ============================================================
# DISPLAY TABS
# ============================================================

(
    selection_tab,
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
# BOUNDARY SELECTION TAB
# ============================================================

with selection_tab:
    st.header(
        "Automatically detected boundaries"
    )

    st.write(
        """
        Select the desired reference and target boundaries in the
        sidebar. Boundaries are numbered from left to right based on
        their median horizontal position.
        """
    )

    st.image(
        candidate_overlay,
        caption=(
            "Automatically detected candidate boundaries. "
            "The colors identify separate intensity-transition paths."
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
        The boundary numbers are not anatomical labels. Confirm visually
        which detected lines correspond to the tissue limits you intend
        to measure.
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
        **Reference:** {reference_boundary_name}  
        **Target:** {target_boundary_name}
        """
    )

    if (
        reference_boundary_name
        == target_boundary_name
    ):
        st.error(
            """
            Select two different boundaries.
            """
        )

    elif measurements.empty:
        st.error(
            """
            No valid normal intersections were found between the selected
            boundaries.
            """
        )

        st.markdown(
            """
            Try:

            - increasing the maximum plausible distance;
            - reducing the top or bottom exclusions;
            - switching the reference and target boundaries;
            - increasing boundary smoothing;
            - choosing a more continuous target boundary.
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
            "normal_to_tangent_angle_deg"
        ].mean()

        metric_columns = st.columns(
            5
        )

        metric_columns[0].metric(
            "Mean distance",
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
            "Measurements",
            str(
                number_of_measurements
            ),
        )

        metric_columns[4].metric(
            "Normal angle",
            f"{mean_angle:.1f}°",
        )

        st.success(
            f"""
            **Average distance:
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
                selected_overlay,
                caption=(
                    "Gold = selected reference boundary; "
                    "magenta = selected target boundary; "
                    "blue-orange lines = normal measurements"
                ),
                use_container_width=True,
            )

        with plot_column:
            thickness_figure = (
                create_thickness_plot(
                    measurements
                )
            )

            st.pyplot(
                thickness_figure
            )

            plt.close(
                thickness_figure
            )

        histogram_figure = create_histogram(
            measurements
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
                    reference_boundary_name,
                    target_boundary_name,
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
                "Grayscale image after frame-line removal"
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
                "Boundary score heatmap: warm colors "
                "indicate strong vertical transitions"
            ),
            use_container_width=True,
        )

    st.image(
        candidate_overlay,
        caption=(
            "Candidate boundaries over original crop"
        ),
        use_container_width=True,
    )

    diagnostic_metrics = st.columns(
        3
    )

    diagnostic_metrics[0].metric(
        "Detected candidates",
        str(
            len(
                candidates
            )
        ),
    )

    diagnostic_metrics[1].metric(
        "Horizontal lines identified",
        str(
            len(
                detected_horizontal_lines
            )
        ),
    )

    diagnostic_metrics[2].metric(
        "Vertical lines identified",
        str(
            len(
                detected_vertical_lines
            )
        ),
    )

    st.subheader(
        "How to improve incorrect candidates"
    )

    st.markdown(
        """
        - **Boundary jumps sideways:** increase the smoothness penalty or
          decrease maximum sideways movement.
        - **Two candidates follow the same interface:** increase minimum
          candidate separation.
        - **A curved interface is missed:** decrease the smoothness
          penalty or increase maximum sideways movement.
        - **Only very bright interfaces are found:** increase local
          contrast or the vertical edge averaging.
        - **A horizontal or vertical white crosshair is detected:** make
          frame-line removal stricter by lowering its minimum occupied
          fraction.
        - **Candidates occur in irrelevant right-hand structures:** reduce
          the horizontal boundary-search range.
        """
    )


# ============================================================
# DATA TAB
# ============================================================

with data_tab:
    st.header(
        "Export results"
    )

    if measurements.empty:
        st.info(
            "No valid measurements are available for export."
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

        measurements_csv = (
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
            data=measurements_csv,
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

        selected_overlay_png = (
            array_to_png_bytes(
                selected_overlay
            )
        )

        st.download_button(
            label="Download selected-boundary overlay",
            data=selected_overlay_png,
            file_name=(
                "sclera_selected_boundaries.png"
            ),
            mime="image/png",
        )

        candidate_overlay_png = (
            array_to_png_bytes(
                candidate_overlay
            )
        )

        st.download_button(
            label="Download all candidate boundaries",
            data=candidate_overlay_png,
            file_name=(
                "sclera_candidate_boundaries.png"
            ),
            mime="image/png",
        )

        boundary_export = pd.DataFrame(
            {
                "y_px": np.arange(
                    crop_height
                )
            }
        )

        for candidate in candidates:
            boundary_export[
                candidate["name"]
                .lower()
                .replace(
                    " ",
                    "_",
                )
                + "_x_px"
            ] = candidate[
                "x"
            ]

        boundary_csv = (
            boundary_export
            .to_csv(
                index=False
            )
            .encode(
                "utf-8"
            )
        )

        st.download_button(
            label="Download candidate boundary coordinates",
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
                {lower_limit:.2f} to {upper_limit:.2f} µm.
                """
            )


# ============================================================
# METHOD TAB
# ============================================================

with method_tab:
    st.header(
        "Automatic boundary-detection method"
    )

    st.markdown(
        """
        ### 1. Preprocessing

        The selected image crop is converted to grayscale. Bright
        horizontal and vertical frame lines can be detected and replaced
        using neighboring image intensities. Gaussian filtering reduces
        pixel noise, and CLAHE improves local contrast.

        ### 2. Boundary score

        A horizontal Sobel derivative detects intensity changes from left
        to right. This emphasizes approximately vertical tissue
        interfaces.

        ### 3. Continuous candidate paths

        Dynamic programming finds a high-gradient path from the top to
        the bottom of the image. The path receives:

        - a reward for following strong intensity transitions;
        - a penalty for horizontal movement between neighboring rows.

        After each path is detected, its surrounding area is suppressed,
        allowing the algorithm to identify additional boundaries.

        ### 4. User selection

        Detected lines are numbered from left to right. The user selects:

        - the reference boundary;
        - the target boundary.

        The boundary numbers are deliberately not assigned anatomical
        names automatically.

        ### 5. Normal-distance measurement

        The local tangent of the selected reference boundary is estimated.
        The normal vector is calculated as:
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
        The normal line is extended until it intersects the selected
        target boundary. The distance between the reference point and the
        intersection is reported as the local thickness.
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
        "Current assumptions and limitations"
    )

    st.markdown(
        """
        - Candidate boundaries should be approximately vertical and
          extend over most of the selected crop height.
        - Crop one profile panel before detection.
        - Strong disconnected internal structures can also produce
          candidate boundaries.
        - The algorithm detects image transitions, not anatomical tissue
          identities.
        - The result must be visually validated using the candidate and
          selected-boundary overlays.
        - If the tissue profile is primarily horizontal, rotate the image
          by 90° before analysis.
        - The calibration must come from the original image or microscope
          metadata.
        """
    )

    st.warning(
        """
        The default value of 95 pixels for a 300 µm scale bar is only a
        placeholder. Measure the scale bar accurately in the original
        image before interpreting the result in micrometres.
        """
    )
