import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from PIL import Image, ImageOps
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


# ============================================================
# STREAMLIT CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sclera Thickness Analysis",
    page_icon="📏",
    layout="wide"
)

st.title("Sclera Boundary and Thickness Analysis")

st.write(
    "Upload your sclera image. The program automatically detects "
    "candidate boundaries, reconstructs interrupted sections, "
    "and calculates thickness between two selected boundaries."
)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(uploaded_file):

    image = Image.open(uploaded_file)

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    return np.asarray(image)


# ============================================================
# AUTOMATIC UPPER-LEFT PANEL CROPPING
# ============================================================

def crop_upper_left_panel(image):

    height, width = image.shape[:2]

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Search for dark montage separators.

    row_profile = gray.mean(axis=1)

    col_profile = gray.mean(axis=0)

    row_start = int(height * 0.45)
    row_end = int(height * 0.75)

    col_start = int(width * 0.45)
    col_end = int(width * 0.75)

    row_section = gaussian_filter1d(
        row_profile[row_start:row_end],
        sigma=1
    )

    col_section = gaussian_filter1d(
        col_profile[col_start:col_end],
        sigma=1
    )

    crop_y = row_start + np.argmin(row_section)

    crop_x = col_start + np.argmin(col_section)

    # Fallback for images without clear separators.

    if row_profile[crop_y] > 0.55 * np.median(row_profile):
        crop_y = int(height * 0.62)

    if col_profile[crop_x] > 0.55 * np.median(col_profile):
        crop_x = int(width * 0.62)

    crop_y = max(50, min(int(crop_y), height))

    crop_x = max(50, min(int(crop_x), width))

    cropped = image[:crop_y, :crop_x].copy()

    return cropped


# ============================================================
# AUTOMATIC SCALE BAR DETECTION
# ============================================================

def detect_scale_bar(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    height, width = gray.shape

    # The 300 µm scale bar is in the lower-left panel.

    y_start = int(height * 0.72)

    x_end = int(width * 0.45)

    region = gray[y_start:, :x_end]

    binary = (
        region >= 235
    ).astype(np.uint8) * 255

    n_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    candidates = []

    for i in range(1, n_labels):

        x, y, w, h, area = stats[i]

        if (
            w >= 35
            and h >= 2
            and h <= 14
            and w / max(h, 1) >= 5
            and area >= w * 1.5
        ):

            candidates.append(w)

    if not candidates:

        return None

    bar_pixels = max(candidates)

    # The scale bar represents 300 micrometres.

    um_per_pixel = 300.0 / bar_pixels

    return um_per_pixel


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    enhanced = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        sigmaX=1.8
    )

    # Horizontal gradient detects approximately vertical edges.

    gradient = cv2.Sobel(
        enhanced,
        cv2.CV_32F,
        1,
        0,
        ksize=3
    )

    strength = np.abs(gradient)

    strength = cv2.GaussianBlur(
        strength,
        (0, 0),
        sigmaX=1.2
    )

    low, high = np.percentile(
        strength,
        [5, 99.5]
    )

    strength = (
        strength - low
    ) / max(high - low, 1e-6)

    strength = np.clip(
        strength,
        0,
        1
    )

    return strength


# ============================================================
# BOUNDARY TRACING
# ============================================================

def trace_boundary(
    score,
    max_step=8,
    penalty=0.045
):

    height, width = score.shape

    accumulated = np.full(
        (height, width),
        -np.inf,
        dtype=np.float32
    )

    pointers = np.zeros(
        (height, width),
        dtype=np.int16
    )

    accumulated[0] = score[0]

    offsets = np.arange(
        -max_step,
        max_step + 1
    )

    x_positions = np.arange(width)

    for y in range(1, height):

        previous = accumulated[y - 1]

        best = np.full(
            width,
            -np.inf,
            dtype=np.float32
        )

        best_offset = np.zeros(
            width,
            dtype=np.int16
        )

        for offset in offsets:

            source_x = x_positions - offset

            valid = (
                (source_x >= 0)
                & (source_x < width)
            )

            candidate = np.full(
                width,
                -np.inf,
                dtype=np.float32
            )

            movement_penalty = (
                penalty * abs(offset) ** 1.35
            )

            candidate[valid] = (
                previous[source_x[valid]]
                - movement_penalty
            )

            better = candidate > best

            best[better] = candidate[better]

            best_offset[better] = offset

        accumulated[y] = score[y] + best

        pointers[y] = best_offset

    boundary = np.zeros(height)

    boundary[-1] = np.argmax(
        accumulated[-1]
    )

    for y in range(height - 1, 0, -1):

        x = int(round(boundary[y]))

        boundary[y - 1] = (
            boundary[y]
            - pointers[y, x]
        )

    return np.clip(
        boundary,
        0,
        width - 1
    )


# ============================================================
# BOUNDARY RECONSTRUCTION
# ============================================================

def reconstruct_boundary(
    boundary,
    strength
):

    height, width = strength.shape

    rows = np.arange(height)

    x_indices = np.clip(
        np.rint(boundary).astype(int),
        0,
        width - 1
    )

    local_strength = strength[
        rows,
        x_indices
    ]

    reference = gaussian_filter1d(
        local_strength,
        sigma=10
    )

    threshold = max(
        0.10,
        np.percentile(local_strength, 35)
    )

    detected = (
        local_strength
        >= np.maximum(
            threshold,
            reference * 0.55
        )
    )

    # Join very small interruptions.

    mask = detected.astype(
        np.uint8
    ).reshape(-1, 1)

    kernel = np.ones(
        (9, 1),
        dtype=np.uint8
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    detected = mask.ravel().astype(bool)

    known_y = rows[detected]

    known_x = boundary[detected]

    if len(known_y) >= 4:

        interpolator = PchipInterpolator(
            known_y,
            known_x,
            extrapolate=True
        )

        reconstructed = interpolator(rows)

    elif len(known_y) >= 2:

        reconstructed = np.interp(
            rows,
            known_y,
            known_x
        )

    else:

        reconstructed = boundary.copy()

        detected[:] = False

    reconstructed = gaussian_filter1d(
        reconstructed,
        sigma=4
    )

    reconstructed = np.clip(
        reconstructed,
        0,
        width - 1
    )

    interpolated = ~detected

    return (
        reconstructed,
        detected,
        interpolated
    )


# ============================================================
# DETECT MULTIPLE BOUNDARIES
# ============================================================

def detect_boundaries(
    strength,
    number=7
):

    height, width = strength.shape

    working = strength.copy()

    margin = max(
        4,
        int(width * 0.015)
    )

    working[:, :margin] = 0

    working[:, -margin:] = 0

    boundaries = []

    for iteration in range(number * 2):

        raw_boundary = trace_boundary(
            working
        )

        reconstructed, detected, interpolated = (
            reconstruct_boundary(
                raw_boundary,
                strength
            )
        )

        duplicate = False

        for existing in boundaries:

            distance = np.mean(
                np.abs(
                    reconstructed
                    - existing["x"]
                )
            )

            if distance < 14:

                duplicate = True

                break

        if not duplicate:

            boundaries.append(
                {
                    "x": reconstructed,
                    "detected": detected,
                    "interpolated": interpolated
                }
            )

        # Suppress the current boundary before detecting another.

        for y, x in enumerate(raw_boundary):

            x = int(round(x))

            left = max(
                0,
                x - 18
            )

            right = min(
                width,
                x + 19
            )

            working[y, left:right] *= 0.03

        if len(boundaries) >= number:

            break

    # Number boundaries from left to right.

    boundaries.sort(
        key=lambda b: np.median(b["x"])
    )

    for i, boundary in enumerate(boundaries):

        boundary["id"] = i + 1

        boundary["name"] = (
            f"Boundary {i + 1}"
        )

    return boundaries


# ============================================================
# SEPARATE DETECTED AND INTERPOLATED SEGMENTS
# ============================================================

def get_segments(
    x,
    mask
):

    segments = []

    start = None

    for i in range(len(mask)):

        if mask[i] and start is None:

            start = i

        if start is not None:

            is_last = (
                i == len(mask) - 1
            )

            if not mask[i] or is_last:

                end = i if mask[i] else i - 1

                if end > start:

                    segments.append(
                        (
                            x[start:end + 1],
                            np.arange(
                                start,
                                end + 1
                            )
                        )
                    )

                start = None

    return segments


# ============================================================
# DISPLAY DETECTED BOUNDARIES
# ============================================================

def create_boundary_figure(
    image,
    boundaries,
    selected_ids
):

    height, width = image.shape[:2]

    figure = go.Figure()

    figure.add_trace(
        go.Image(z=image)
    )

    colors = [
        "#00E5FF",
        "#FFEA00",
        "#00E676",
        "#FF4081",
        "#7C4DFF",
        "#FF9100",
        "#FFFFFF"
    ]

    for i, boundary in enumerate(boundaries):

        selected = (
            boundary["id"] in selected_ids
        )

        if selected:

            color = "#FF1744"

            line_width = 4

        else:

            color = colors[i % len(colors)]

            line_width = 2

        # Detected sections: solid lines.

        detected_segments = get_segments(
            boundary["x"],
            boundary["detected"]
        )

        for x_segment, y_segment in detected_segments:

            figure.add_trace(
                go.Scatter(
                    x=x_segment,
                    y=y_segment,
                    mode="lines",
                    line=dict(
                        color=color,
                        width=line_width
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

        # Interpolated sections: dashed lines.

        interpolated_segments = get_segments(
            boundary["x"],
            boundary["interpolated"]
        )

        for x_segment, y_segment in interpolated_segments:

            figure.add_trace(
                go.Scatter(
                    x=x_segment,
                    y=y_segment,
                    mode="lines",
                    line=dict(
                        color=color,
                        width=line_width,
                        dash="dash"
                    ),
                    showlegend=False,
                    hoverinfo="skip"
                )
            )

        # Boundary number.

        label_y = min(
            int(height * 0.08 + (i % 3) * 24),
            height - 1
        )

        label_x = boundary["x"][label_y]

        figure.add_annotation(
            x=float(label_x),
            y=float(label_y),
            text=str(boundary["id"]),
            showarrow=False,
            bgcolor=color,
            bordercolor="black",
            font=dict(
                color="black",
                size=13
            )
        )

    # CORRECTED PLOTLY MARGINS

    figure.update_layout(
        title=(
            "Detected boundaries: solid lines | "
            "Interpolated sections: dashed lines"
        ),
        height=720,
        margin=dict(
            l=5,
            r=5,
            t=45,
            b=5
        )
    )

    figure.update_xaxes(
        visible=False,
        range=[0, width]
    )

    figure.update_yaxes(
        visible=False,
        range=[height, 0],
        scaleanchor="x",
        scaleratio=1
    )

    return figure


# ============================================================
# THICKNESS CALCULATION
# ============================================================

def calculate_thickness(
    boundary_a,
    boundary_b,
    calibration=None
):

    x_a = boundary_a["x"]

    x_b = boundary_b["x"]

    # Horizontal separation at every image row.

    thickness_pixels = np.abs(
        x_b - x_a
    )

    measured = (
        boundary_a["detected"]
        & boundary_b["detected"]
    )

    interpolated = ~measured

    results = pd.DataFrame(
        {
            "y_pixel": np.arange(len(x_a)),
            "boundary_A_x": x_a,
            "boundary_B_x": x_b,
            "thickness_pixels": thickness_pixels,
            "interpolated": interpolated
        }
    )

    if calibration is not None:

        results["thickness_um"] = (
            thickness_pixels * calibration
        )

    return results, measured, interpolated


# ============================================================
# STATISTICS
# ============================================================

def calculate_statistics(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:

        return None

    return {
        "mean": float(np.mean(values)),
        "sd": (
            float(np.std(values, ddof=1))
            if len(values) > 1
            else 0.0
        ),
        "median": float(np.median(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "n": len(values)
    }


# ============================================================
# MAIN APPLICATION
# ============================================================

uploaded_file = st.file_uploader(
    "Upload sclera image",
    type=[
        "png",
        "jpg",
        "jpeg",
        "tif",
        "tiff",
        "bmp"
    ]
)

if uploaded_file is None:

    st.info(
        "Upload your image to start."
    )

    st.stop()


# ============================================================
# LOAD AND CROP IMAGE
# ============================================================

try:

    original_image = load_image(
        uploaded_file
    )

except Exception as error:

    st.error(
        f"Could not open image: {error}"
    )

    st.stop()


cropped_image = crop_upper_left_panel(
    original_image
)


# ============================================================
# AUTOMATIC CALIBRATION
# ============================================================

auto_calibration = detect_scale_bar(
    original_image
)


# ============================================================
# BOUNDARY DETECTION
# ============================================================

strength = preprocess_image(
    cropped_image
)

boundaries = detect_boundaries(
    strength,
    number=7
)


if len(boundaries) < 2:

    st.error(
        "Fewer than two boundaries were detected."
    )

    st.stop()


# ============================================================
# BOUNDARY SELECTION
# ============================================================

st.subheader("Select two boundaries")

boundary_names = [
    boundary["name"]
    for boundary in boundaries
]

col1, col2 = st.columns(2)

with col1:

    boundary_a_name = st.selectbox(
        "Boundary A",
        boundary_names,
        index=0
    )

with col2:

    boundary_b_name = st.selectbox(
        "Boundary B",
        boundary_names,
        index=1
    )


boundary_a = boundaries[
    boundary_names.index(
        boundary_a_name
    )
]

boundary_b = boundaries[
    boundary_names.index(
        boundary_b_name
    )
]


# ============================================================
# BOUNDARY VISUALIZATION
# ============================================================

selected_ids = [
    boundary_a["id"],
    boundary_b["id"]
]

figure = create_boundary_figure(
    cropped_image,
    boundaries,
    selected_ids
)

st.plotly_chart(
    figure,
    use_container_width=True
)


if boundary_a["id"] == boundary_b["id"]:

    st.warning(
        "Please select two different boundaries."
    )

    st.stop()


# ============================================================
# CALIBRATION
# ============================================================

st.subheader("Calibration")

if auto_calibration is not None:

    st.success(
        "Possible 300 µm scale bar detected. "
        f"Estimated calibration: "
        f"{auto_calibration:.4f} µm/pixel."
    )

    calibration = st.number_input(
        "Calibration (µm/pixel)",
        min_value=0.000001,
        value=float(auto_calibration),
        format="%.6f"
    )

else:

    st.info(
        "Scale bar not detected automatically. "
        "Enter calibration manually or leave it at zero "
        "to measure in pixels."
    )

    calibration = st.number_input(
        "Calibration (µm/pixel)",
        min_value=0.0,
        value=0.0,
        format="%.6f"
    )


if calibration <= 0:

    calibration = None


# ============================================================
# THICKNESS MEASUREMENT
# ============================================================

results, measured_mask, interpolated_mask = (
    calculate_thickness(
        boundary_a,
        boundary_b,
        calibration
    )
)


if calibration is not None:

    thickness_column = "thickness_um"

    unit = "µm"

else:

    thickness_column = "thickness_pixels"

    unit = "pixels"


full_stats = calculate_statistics(
    results[thickness_column]
)

measured_stats = calculate_statistics(
    results.loc[
        measured_mask,
        thickness_column
    ]
)

interpolated_percentage = (
    np.mean(interpolated_mask) * 100
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

st.subheader("Thickness Results")

col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Average thickness",
        (
            f"{full_stats['mean']:.2f} "
            f"± {full_stats['sd']:.2f} "
            f"{unit}"
        )
    )


with col2:

    if measured_stats is not None:

        st.metric(
            "Detected regions only",
            (
                f"{measured_stats['mean']:.2f} "
                f"± {measured_stats['sd']:.2f} "
                f"{unit}"
            )
        )

    else:

        st.metric(
            "Detected regions only",
            "N/A"
        )


with col3:

    st.metric(
        "Interpolated portion",
        f"{interpolated_percentage:.1f}%"
    )


# ============================================================
# THICKNESS PROFILE
# ============================================================

st.subheader("Thickness Profile")

profile_figure = go.Figure()

profile_figure.add_trace(
    go.Scatter(
        x=results["y_pixel"],
        y=results[thickness_column],
        mode="lines",
        name="Thickness",
        line=dict(
            color="#1565C0",
            width=2
        )
    )
)

profile_figure.add_hline(
    y=full_stats["mean"],
    line_dash="dash",
    line_color="red",
    annotation_text=(
        f"Mean = {full_stats['mean']:.2f} {unit}"
    )
)

# CORRECTED PLOTLY MARGINS

profile_figure.update_layout(
    title="Thickness along the tissue profile",
    xaxis_title="Vertical position (pixels)",
    yaxis_title=f"Thickness ({unit})",
    height=450,
    margin=dict(
        l=30,
        r=20,
        t=60,
        b=40
    )
)

st.plotly_chart(
    profile_figure,
    use_container_width=True
)


# ============================================================
# DOWNLOAD RESULTS
# ============================================================

csv_data = results.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    "Download thickness measurements",
    data=csv_data,
    file_name="sclera_thickness.csv",
    mime="text/csv"
)


# ============================================================
# SUMMARY
# ============================================================

with st.expander("Measurement summary"):

    st.write(
        f"Selected boundaries: "
        f"{boundary_a_name} and {boundary_b_name}"
    )

    st.write(
        f"Mean thickness: "
        f"{full_stats['mean']:.3f} {unit}"
    )

    st.write(
        f"Standard deviation: "
        f"{full_stats['sd']:.3f} {unit}"
    )

    st.write(
        f"Median thickness: "
        f"{full_stats['median']:.3f} {unit}"
    )

    st.write(
        f"Minimum thickness: "
        f"{full_stats['minimum']:.3f} {unit}"
    )

    st.write(
        f"Maximum thickness: "
        f"{full_stats['maximum']:.3f} {unit}"
    )

    st.write(
        f"Interpolated region: "
        f"{interpolated_percentage:.1f}%"
    )
