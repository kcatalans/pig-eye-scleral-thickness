import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from PIL import Image, ImageOps
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sclera thickness",
    page_icon="📏",
    layout="wide",
)

st.title("Sclera boundary and thickness measurement")

st.caption(
    "Upload the montage. The upper-left image is cropped automatically. "
    "Select two reconstructed boundaries and the app calculates their "
    "separation."
)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(uploaded_file):
    """
    Load the uploaded image, correct its orientation, and convert it
    to an RGB NumPy array.
    """

    image = Image.open(uploaded_file)
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    return np.asarray(image)


# ============================================================
# UPPER-LEFT PANEL CROPPING
# ============================================================

def darkest_separator(
    profile,
    start_fraction=0.45,
    end_fraction=0.75,
):
    """
    Find a dark separator line inside a one-dimensional intensity
    profile.

    This is used to locate the black separators surrounding the
    upper-left panel of the montage.
    """

    number_of_values = len(profile)

    start = int(number_of_values * start_fraction)
    end = int(number_of_values * end_fraction)

    if end <= start:
        return None

    section = gaussian_filter1d(
        profile[start:end].astype(float),
        sigma=1.0,
    )

    separator_index = start + int(np.argmin(section))

    profile_median = float(np.median(profile))

    if profile[separator_index] < 0.55 * profile_median:
        return separator_index

    return None


def crop_upper_left_panel(rgb_image):
    """
    Automatically extract the upper-left image panel.

    If the black montage separators cannot be found reliably, the
    function uses approximately 62% of the full width and height.
    """

    gray = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY,
    )

    row_profile = gray.mean(axis=1)
    column_profile = gray.mean(axis=0)

    crop_y = darkest_separator(row_profile)
    crop_x = darkest_separator(column_profile)

    if crop_y is None:
        crop_y = int(rgb_image.shape[0] * 0.62)

    if crop_x is None:
        crop_x = int(rgb_image.shape[1] * 0.62)

    crop_y = max(
        100,
        min(crop_y, rgb_image.shape[0]),
    )

    crop_x = max(
        100,
        min(crop_x, rgb_image.shape[1]),
    )

    upper_left_panel = rgb_image[
        0:crop_y,
        0:crop_x,
    ].copy()

    return upper_left_panel, crop_x, crop_y


# ============================================================
# AUTOMATIC SCALE-BAR DETECTION
# ============================================================

def detect_scale_bar(
    rgb_image,
    known_length_um=300.0,
):
    """
    Find the bright horizontal 300 µm scale bar in the lower-left
    part of the montage.

    Returns:
        micrometres_per_pixel, or None when the scale bar is not
        detected reliably.
    """

    gray = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY,
    )

    image_height, image_width = gray.shape

    region_y_start = int(image_height * 0.72)
    region_x_end = int(image_width * 0.45)

    scale_region = gray[
        region_y_start:image_height,
        0:region_x_end,
    ]

    bright_pixels = (
        scale_region >= 235
    ).astype(np.uint8) * 255

    (
        number_of_components,
        _,
        statistics,
        _,
    ) = cv2.connectedComponentsWithStats(
        bright_pixels,
        connectivity=8,
    )

    candidates = []

    for label in range(
        1,
        number_of_components,
    ):
        (
            x,
            y,
            width,
            height,
            area,
        ) = statistics[label]

        is_reasonable_width = (
            35
            <= width
            <= int(image_width * 0.30)
        )

        is_reasonable_height = (
            2 <= height <= 14
        )

        is_horizontal = (
            width / max(height, 1) >= 5
        )

        is_sufficiently_solid = (
            area >= width * 1.5
        )

        if (
            is_reasonable_width
            and is_reasonable_height
            and is_horizontal
            and is_sufficiently_solid
        ):
            candidates.append(
                (
                    width,
                    area,
                    x,
                    y,
                    height,
                )
            )

    if not candidates:
        return None

    best_candidate = max(
        candidates,
        key=lambda item: (
            item[0],
            item[1],
        ),
    )

    scale_bar_width_pixels = best_candidate[0]

    micrometres_per_pixel = (
        known_length_um
        / float(scale_bar_width_pixels)
    )

    return micrometres_per_pixel


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess(panel_rgb):
    """
    Prepare the upper-left panel for boundary detection.

    Because the boundaries run mainly from top to bottom, the
    horizontal image gradient is used. This identifies left-to-right
    intensity changes along vertical tissue interfaces.
    """

    gray = cv2.cvtColor(
        panel_rgb,
        cv2.COLOR_RGB2GRAY,
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced = clahe.apply(gray)

    enhanced = cv2.GaussianBlur(
        enhanced,
        ksize=(0, 0),
        sigmaX=1.8,
    )

    horizontal_gradient = cv2.Sobel(
        enhanced,
        cv2.CV_32F,
        1,
        0,
        ksize=3,
    )

    boundary_strength = np.abs(
        horizontal_gradient
    )

    boundary_strength = cv2.GaussianBlur(
        boundary_strength,
        ksize=(0, 0),
        sigmaX=1.2,
    )

    lower_limit, upper_limit = np.percentile(
        boundary_strength,
        [5, 99.5],
    )

    denominator = max(
        upper_limit - lower_limit,
        1e-6,
    )

    boundary_strength = np.clip(
        (
            boundary_strength
            - lower_limit
        )
        / denominator,
        0,
        1,
    )

    return gray, enhanced, boundary_strength


# ============================================================
# CONTINUOUS BOUNDARY TRACING
# ============================================================

def trace_seam(
    score_image,
    maximum_horizontal_step=8,
    smoothness_penalty=0.045,
):
    """
    Trace one continuous top-to-bottom boundary.

    Dynamic programming is used to find a path that follows strong
    image gradients while avoiding unrealistic horizontal jumps.

    The path can cross short weak or missing regions. Those sections
    are classified and reconstructed later.
    """

    image_height, image_width = (
        score_image.shape
    )

    accumulated_score = np.full(
        (image_height, image_width),
        -np.inf,
        dtype=np.float32,
    )

    path_pointers = np.zeros(
        (image_height, image_width),
        dtype=np.int16,
    )

    accumulated_score[0] = score_image[0]

    possible_offsets = np.arange(
        -maximum_horizontal_step,
        maximum_horizontal_step + 1,
        dtype=np.int16,
    )

    movement_penalties = (
        smoothness_penalty
        * (
            np.abs(
                possible_offsets
            ).astype(np.float32)
            ** 1.35
        )
    )

    x_positions = np.arange(
        image_width
    )

    for y_position in range(
        1,
        image_height,
    ):
        previous_row_scores = (
            accumulated_score[
                y_position - 1
            ]
        )

        best_previous_scores = np.full(
            image_width,
            -np.inf,
            dtype=np.float32,
        )

        best_offsets = np.zeros(
            image_width,
            dtype=np.int16,
        )

        for offset, penalty in zip(
            possible_offsets,
            movement_penalties,
        ):
            source_x = (
                x_positions
                - int(offset)
            )

            valid = (
                (source_x >= 0)
                & (source_x < image_width)
            )

            candidate_scores = np.full(
                image_width,
                -np.inf,
                dtype=np.float32,
            )

            candidate_scores[valid] = (
                previous_row_scores[
                    source_x[valid]
                ]
                - penalty
            )

            better_positions = (
                candidate_scores
                > best_previous_scores
            )

            best_previous_scores[
                better_positions
            ] = candidate_scores[
                better_positions
            ]

            best_offsets[
                better_positions
            ] = offset

        accumulated_score[
            y_position
        ] = (
            score_image[y_position]
            + best_previous_scores
        )

        path_pointers[
            y_position
        ] = best_offsets

    seam_x = np.zeros(
        image_height,
        dtype=np.float32,
    )

    seam_x[-1] = float(
        np.argmax(
            accumulated_score[-1]
        )
    )

    for y_position in range(
        image_height - 1,
        0,
        -1,
    ):
        current_x = int(
            round(
                seam_x[y_position]
            )
        )

        seam_x[y_position - 1] = (
            seam_x[y_position]
            - path_pointers[
                y_position,
                current_x,
            ]
        )

    seam_x = np.clip(
        seam_x,
        0,
        image_width - 1,
    )

    return seam_x


# ============================================================
# RUPTURE DETECTION AND INTERPOLATION
# ============================================================

def reconstruct_seam(
    raw_x,
    boundary_strength,
    minimum_detected_fraction=0.18,
):
    """
    Determine which parts of a boundary have image support.

    Strong sections are retained as detected boundary sections.
    Weak sections are reconstructed using PCHIP interpolation.

    PCHIP is shape-preserving and is less likely than an ordinary
    cubic spline to create unrealistic oscillations across a rupture.
    """

    image_height, image_width = (
        boundary_strength.shape
    )

    y_positions = np.arange(
        image_height
    )

    x_indices = np.clip(
        np.rint(raw_x).astype(int),
        0,
        image_width - 1,
    )

    seam_strength = boundary_strength[
        y_positions,
        x_indices,
    ]

    local_reference = gaussian_filter1d(
        seam_strength,
        sigma=10.0,
    )

    global_strength_floor = max(
        0.10,
        float(
            np.percentile(
                seam_strength,
                35,
            )
        ),
    )

    detected = (
        seam_strength
        >= np.maximum(
            global_strength_floor,
            local_reference * 0.55,
        )
    )

    detected_column = (
        detected
        .astype(np.uint8)
        [:, None]
    )

    closing_kernel = np.ones(
        (9, 1),
        dtype=np.uint8,
    )

    detected_column = cv2.morphologyEx(
        detected_column,
        cv2.MORPH_CLOSE,
        closing_kernel,
    )

    detected = (
        detected_column
        .ravel()
        .astype(bool)
    )

    if (
        detected.mean()
        < minimum_detected_fraction
    ):
        fallback_threshold = float(
            np.percentile(
                seam_strength,
                65,
            )
        )

        detected = (
            seam_strength
            >= fallback_threshold
        )

    known_y = y_positions[detected]
    known_x = raw_x[detected]

    if len(known_y) >= 4:
        interpolator = PchipInterpolator(
            known_y,
            known_x,
            extrapolate=True,
        )

        reconstructed_x = interpolator(
            y_positions
        )

    elif len(known_y) >= 2:
        reconstructed_x = np.interp(
            y_positions,
            known_y,
            known_x,
        )

    else:
        reconstructed_x = raw_x.copy()
        detected[:] = True

    reconstructed_x = gaussian_filter1d(
        reconstructed_x,
        sigma=4.0,
    )

    reconstructed_x = np.clip(
        reconstructed_x,
        0,
        image_width - 1,
    )

    interpolated = ~detected

    return (
        reconstructed_x,
        detected,
        interpolated,
        seam_strength,
    )


# ============================================================
# MULTIPLE BOUNDARY DETECTION
# ============================================================

def suppress_seam(
    score_image,
    seam_x,
    radius=18,
):
    """
    Reduce the score around a detected boundary so the next search
    finds a different boundary.
    """

    suppressed = score_image.copy()

    image_height, image_width = (
        suppressed.shape
    )

    for y_position, x_value in enumerate(
        seam_x
    ):
        x_position = int(
            round(x_value)
        )

        left = max(
            0,
            x_position - radius,
        )

        right = min(
            image_width,
            x_position + radius + 1,
        )

        suppressed[
            y_position,
            left:right,
        ] *= 0.03

    return suppressed


def detect_boundaries(
    boundary_strength,
    number_of_boundaries=7,
):
    """
    Detect several top-to-bottom boundary candidates.

    The boundaries are finally numbered from left to right.
    """

    image_height, image_width = (
        boundary_strength.shape
    )

    working_score = (
        boundary_strength.copy()
    )

    edge_margin = max(
        4,
        int(image_width * 0.015),
    )

    working_score[
        :,
        0:edge_margin,
    ] = 0

    working_score[
        :,
        image_width - edge_margin:
    ] = 0

    boundaries = []

    maximum_attempts = (
        number_of_boundaries * 2
    )

    for _ in range(maximum_attempts):
        raw_x = trace_seam(
            working_score
        )

        (
            reconstructed_x,
            detected,
            interpolated,
            seam_strength,
        ) = reconstruct_seam(
            raw_x,
            boundary_strength,
        )

        candidate_score = float(
            np.mean(seam_strength)
            * (
                0.55
                + 0.45
                * detected.mean()
            )
        )

        candidate = {
            "x": reconstructed_x,
            "raw_x": raw_x,
            "detected": detected,
            "interpolated": interpolated,
            "strength": seam_strength,
            "score": candidate_score,
        }

        is_duplicate = any(
            np.mean(
                np.abs(
                    candidate["x"]
                    - existing["x"]
                )
            )
            < 14
            for existing in boundaries
        )

        if not is_duplicate:
            boundaries.append(
                candidate
            )

        working_score = suppress_seam(
            working_score,
            raw_x,
            radius=18,
        )

        if (
            len(boundaries)
            >= number_of_boundaries
        ):
            break

    boundaries.sort(
        key=lambda boundary: float(
            np.median(
                boundary["x"]
            )
        )
    )

    for index, boundary in enumerate(
        boundaries,
        start=1,
    ):
        boundary["id"] = index
        boundary["name"] = (
            f"Boundary {index}"
        )

    return boundaries


# ============================================================
# DISPLAY HELPERS
# ============================================================

def split_masked_segments(
    y_positions,
    x_positions,
    mask,
):
    """
    Convert masked boundary points into separate continuous segments.

    This allows detected sections to be drawn as solid lines and
    interpolated sections as dashed lines.
    """

    segments = []
    segment_start = None

    for index, active in enumerate(mask):
        if active and segment_start is None:
            segment_start = index

        at_final_position = (
            index == len(mask) - 1
        )

        if (
            segment_start is not None
            and (
                not active
                or at_final_position
            )
        ):
            if active and at_final_position:
                segment_end = index
            else:
                segment_end = index - 1

            if (
                segment_end
                - segment_start
                >= 1
            ):
                segments.append(
                    (
                        y_positions[
                            segment_start:
                            segment_end + 1
                        ],
                        x_positions[
                            segment_start:
                            segment_end + 1
                        ],
                    )
                )

            segment_start = None

    return segments


def create_boundary_figure(
    panel_rgb,
    boundaries,
    selected_boundary_ids,
):
    """
    Display the upper-left panel and all candidate boundaries.

    Solid:
        Boundary is supported by local image information.

    Dashed:
        Weak or interrupted section reconstructed by interpolation.
    """

    image_height = panel_rgb.shape[0]

    y_positions = np.arange(
        image_height
    )

    candidate_colors = [
        "#00E5FF",
        "#FFEA00",
        "#00E676",
        "#FF4081",
        "#7C4DFF",
        "#FF9100",
        "#FFFFFF",
    ]

    figure = go.Figure(
        go.Image(z=panel_rgb)
    )

    for index, boundary in enumerate(
        boundaries
    ):
        is_selected = (
            boundary["id"]
            in selected_boundary_ids
        )

        if is_selected:
            line_color = "#FF1744"
            line_width = 4
        else:
            line_color = candidate_colors[
                index
                % len(candidate_colors)
            ]
            line_width = 2

        detected_segments = (
            split_masked_segments(
                y_positions,
                boundary["x"],
                boundary["detected"],
            )
        )

        for segment_y, segment_x in (
            detected_segments
        ):
            figure.add_trace(
                go.Scatter(
                    x=segment_x,
                    y=segment_y,
                    mode="lines",
                    line=dict(
                        color=line_color,
                        width=line_width,
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        interpolated_segments = (
            split_masked_segments(
                y_positions,
                boundary["x"],
                boundary[
                    "interpolated"
                ],
            )
        )

        for segment_y, segment_x in (
            interpolated_segments
        ):
            figure.add_trace(
                go.Scatter(
                    x=segment_x,
                    y=segment_y,
                    mode="lines",
                    line=dict(
                        color=line_color,
                        width=line_width,
                        dash="dash",
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        label_y = int(
            image_height * 0.08
            + (index % 3) * 24
        )

        label_y = min(
            label_y,
            image_height - 1,
        )

        label_x = float(
            boundary["x"][label_y]
        )

        label_text_color = (
            "white"
            if line_color == "#7C4DFF"
            else "black"
        )

        figure.add_annotation(
            x=label_x,
            y=label_y,
            text=str(
                boundary["id"]
            ),
            showarrow=False,
            bgcolor=line_color,
            bordercolor="black",
            borderwidth=1,
            borderpad=3,
            font=dict(
                color=label_text_color,
                size=13,
            ),
        )

    figure.update_layout(
        title=(
            "Solid = supported by image; "
            "dashed = reconstructed across "
            "weak or ruptured regions"
        ),
        height=720,
        margin=dict(
            left=5,
            right=5,
            top=45,
            bottom=5,
        ),
    )

    figure.update_xaxes(
        visible=False,
        range=[
            0,
            panel_rgb.shape[1],
        ],
    )

    figure.update_yaxes(
        visible=False,
        range=[
            panel_rgb.shape[0],
            0,
        ],
        scaleanchor="x",
        scaleratio=1,
    )

    return figure


# ============================================================
# THICKNESS CALCULATION
# ============================================================

def calculate_thickness(
    first_boundary,
    second_boundary,
    micrometres_per_pixel=None,
):
    """
    Calculate horizontal separation between two boundaries for every
    image row.

    This is appropriate for the uploaded upper-left panel because the
    tissue profile and its boundaries run mainly from top to bottom.
    """

    y_positions = np.arange(
        len(first_boundary["x"])
    )

    thickness_pixels = np.abs(
        second_boundary["x"]
        - first_boundary["x"]
    )

    both_directly_detected = (
        first_boundary["detected"]
        & second_boundary["detected"]
    )

    includes_interpolation = (
        ~both_directly_detected
    )

    results = pd.DataFrame(
        {
            "y_pixel": y_positions,
            "boundary_A_x_pixel": (
                first_boundary["x"]
            ),
            "boundary_B_x_pixel": (
                second_boundary["x"]
            ),
            "thickness_pixel": (
                thickness_pixels
            ),
            "classification": np.where(
                both_directly_detected,
                "measured",
                "includes interpolation",
            ),
        }
    )

    if micrometres_per_pixel is not None:
        results["thickness_um"] = (
            results["thickness_pixel"]
            * micrometres_per_pixel
        )

    return (
        results,
        both_directly_detected,
        includes_interpolation,
    )


def calculate_summary(values):
    """
    Calculate summary statistics.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return None

    if len(values) > 1:
        standard_deviation = float(
            np.std(
                values,
                ddof=1,
            )
        )
    else:
        standard_deviation = 0.0

    return {
        "n": int(len(values)),
        "mean": float(
            np.mean(values)
        ),
        "sd": standard_deviation,
        "median": float(
            np.median(values)
        ),
        "minimum": float(
            np.min(values)
        ),
        "maximum": float(
            np.max(values)
        ),
    }


# ============================================================
# USER INTERFACE
# ============================================================

uploaded_file = st.file_uploader(
    "Upload the montage image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "tif",
        "tiff",
        "bmp",
    ],
)

if uploaded_file is None:
    st.info(
        "Upload the sclera montage image to begin."
    )
    st.stop()


try:
    full_rgb = load_image(
        uploaded_file
    )

except Exception as error:
    st.error(
        "The image could not be opened: "
        f"{error}"
    )
    st.stop()


# ------------------------------------------------------------
# Crop upper-left panel
# ------------------------------------------------------------

(
    upper_left_panel,
    crop_x,
    crop_y,
) = crop_upper_left_panel(
    full_rgb
)


# ------------------------------------------------------------
# Detect the 300 µm scale bar
# ------------------------------------------------------------

automatic_um_per_pixel = (
    detect_scale_bar(
        full_rgb,
        known_length_um=300.0,
    )
)


# ------------------------------------------------------------
# Detect boundaries
# ------------------------------------------------------------

(
    grayscale_image,
    enhanced_image,
    boundary_strength,
) = preprocess(
    upper_left_panel
)

boundaries = detect_boundaries(
    boundary_strength,
    number_of_boundaries=7,
)


if len(boundaries) < 2:
    st.error(
        "The program could not find two usable "
        "boundary candidates in the upper-left panel."
    )
    st.stop()


# ------------------------------------------------------------
# Boundary selection
# ------------------------------------------------------------

boundary_names = [
    boundary["name"]
    for boundary in boundaries
]

selection_column_1, selection_column_2 = (
    st.columns(2)
)

with selection_column_1:
    first_boundary_name = st.selectbox(
        "First boundary",
        boundary_names,
        index=0,
    )

with selection_column_2:
    second_boundary_name = st.selectbox(
        "Second boundary",
        boundary_names,
        index=min(
            1,
            len(boundary_names) - 1,
        ),
    )


first_boundary = boundaries[
    boundary_names.index(
        first_boundary_name
    )
]

second_boundary = boundaries[
    boundary_names.index(
        second_boundary_name
    )
]

selected_boundary_ids = [
    first_boundary["id"],
    second_boundary["id"],
]


# ------------------------------------------------------------
# Show candidate boundaries
# ------------------------------------------------------------

boundary_figure = (
    create_boundary_figure(
        upper_left_panel,
        boundaries,
        selected_boundary_ids,
    )
)

st.plotly_chart(
    boundary_figure,
    use_container_width=True,
)


if (
    first_boundary["id"]
    == second_boundary["id"]
):
    st.warning(
        "Select two different boundaries."
    )
    st.stop()


# ------------------------------------------------------------
# Calibration result
# ------------------------------------------------------------

if automatic_um_per_pixel is not None:
    calibration = (
        automatic_um_per_pixel
    )

    st.success(
        "The 300 µm scale bar was detected "
        "automatically: "
        f"{calibration:.4f} µm/pixel."
    )

else:
    calibration = None

    st.info(
        "The 300 µm scale bar was not detected "
        "reliably. Results are shown in pixels."
    )


# ------------------------------------------------------------
# Calculate thickness
# ------------------------------------------------------------

(
    thickness_results,
    both_boundaries_detected,
    interpolation_used,
) = calculate_thickness(
    first_boundary,
    second_boundary,
    calibration,
)


if calibration is not None:
    result_column = "thickness_um"
    result_unit = "µm"
else:
    result_column = "thickness_pixel"
    result_unit = "pixels"


full_profile_statistics = (
    calculate_summary(
        thickness_results[
            result_column
        ]
    )
)

measured_region_statistics = (
    calculate_summary(
        thickness_results.loc[
            both_boundaries_detected,
            result_column,
        ]
    )
)

interpolated_percentage = float(
    interpolation_used.mean()
    * 100.0
)


# ============================================================
# RESULTS
# ============================================================

st.subheader("Thickness result")

metric_column_1, metric_column_2, metric_column_3 = (
    st.columns(3)
)

with metric_column_1:
    st.metric(
        "Full reconstructed profile",
        (
            f"{full_profile_statistics['mean']:.1f} "
            f"± "
            f"{full_profile_statistics['sd']:.1f} "
            f"{result_unit}"
        ),
    )

with metric_column_2:
    if measured_region_statistics is not None:
        st.metric(
            "Directly supported regions",
            (
                f"{measured_region_statistics['mean']:.1f} "
                f"± "
                f"{measured_region_statistics['sd']:.1f} "
                f"{result_unit}"
            ),
        )
    else:
        st.metric(
            "Directly supported regions",
            "Not enough overlap",
        )

with metric_column_3:
    st.metric(
        "Profile requiring interpolation",
        f"{interpolated_percentage:.1f}%",
    )


# ============================================================
# THICKNESS PROFILE GRAPH
# ============================================================

profile_figure = go.Figure()

profile_figure.add_trace(
    go.Scatter(
        x=thickness_results[
            "y_pixel"
        ],
        y=thickness_results[
            result_column
        ],
        mode="lines",
        name="Thickness",
        line=dict(
            color="#1565C0",
            width=2,
        ),
        hovertemplate=(
            "Vertical position: %{x:.0f} px"
            f"<br>Thickness: %{{y:.2f}} {result_unit}"
            "<extra></extra>"
        ),
    )
)

profile_figure.add_hline(
    y=full_profile_statistics[
        "mean"
    ],
    line_dash="dash",
    line_color="red",
    annotation_text=(
        "Mean "
        f"{full_profile_statistics['mean']:.1f} "
        f"{result_unit}"
    ),
)

profile_figure.update_layout(
    title=(
        "Thickness along the vertical "
        "tissue profile"
    ),
    xaxis_title=(
        "Vertical position in the "
        "upper-left panel (pixels)"
    ),
    yaxis_title=(
        f"Thickness ({result_unit})"
    ),
    height=420,
    margin=dict(
        left=30,
        right=20,
        top=60,
        bottom=40,
    ),
)

st.plotly_chart(
    profile_figure,
    use_container_width=True,
)


# ============================================================
# CSV DOWNLOAD
# ============================================================

csv_data = thickness_results.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download measurements as CSV",
    data=csv_data,
    file_name=(
        "sclera_thickness_measurements.csv"
    ),
    mime="text/csv",
)


# ============================================================
# PROCESSING DETAILS
# ============================================================

with st.expander(
    "Processing details"
):
    st.write(
        "Upper-left crop: "
        f"0:{crop_x} pixels horizontally and "
        f"0:{crop_y} pixels vertically."
    )

    st.write(
        "Solid boundary sections have local "
        "image-gradient support."
    )

    st.write(
        "Dashed boundary sections were reconstructed "
        "using shape-preserving interpolation."
    )

    st.write(
        "Thickness is calculated as the horizontal "
        "distance between the selected boundaries at "
        "each image row. This orientation is used "
        "because the tissue profile in the upper-left "
        "panel runs mainly from top to bottom."
    )
