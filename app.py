import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Sclera thickness",
    layout="wide"
)

st.title("Sclera thickness analysis")


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(file):

    image = Image.open(file)

    image = ImageOps.exif_transpose(image)

    return np.asarray(
        image.convert("RGB")
    )


# ============================================================
# AUTOMATIC UPPER-LEFT PANEL CROPPING
# ============================================================

def crop_panel(rgb):

    h, w = rgb.shape[:2]

    if h < 750 or w < 750:
        return rgb.copy()

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    def separator(profile):

        n = len(profile)

        a = int(n * 0.52)
        b = int(n * 0.70)

        smooth = gaussian_filter1d(
            profile.astype(float),
            2
        )

        pos = a + int(
            np.argmin(smooth[a:b])
        )

        if smooth[pos] < 0.42 * np.median(smooth):
            return pos

        return int(n * 0.62)

    crop_y = separator(
        gray.mean(axis=1)
    )

    crop_x = separator(
        gray.mean(axis=0)
    )

    return rgb[
        :crop_y,
        :crop_x
    ].copy()


# ============================================================
# REMOVE GUIDELINES AND FRAME
# ============================================================

def clean_artifacts(panel):

    gray = cv2.cvtColor(
        panel,
        cv2.COLOR_RGB2GRAY
    )

    h, w = gray.shape

    bright = (
        gray > 185
    ).astype(np.uint8)

    mask = np.zeros(
        (h, w),
        np.uint8
    )

    # Detect long horizontal and vertical lines.

    orientations = [
        (
            cv2.MORPH_RECT,
            (max(60, int(w * 0.45)), 1),
            "horizontal"
        ),
        (
            cv2.MORPH_RECT,
            (1, max(60, int(h * 0.65))),
            "vertical"
        )
    ]

    for shape, size, orientation in orientations:

        kernel = cv2.getStructuringElement(
            shape,
            size
        )

        opened = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            kernel
        )

        n, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                opened,
                8
            )
        )

        for i in range(1, n):

            _, _, cw, ch, _ = stats[i]

            is_horizontal = (
                orientation == "horizontal"
                and cw >= w * 0.45
                and ch <= 7
            )

            is_vertical = (
                orientation == "vertical"
                and ch >= h * 0.65
                and cw <= 7
            )

            if is_horizontal or is_vertical:
                mask[labels == i] = 255

    # Remove the outer frame.

    edge = max(
        3,
        int(min(h, w) * 0.009)
    )

    mask[:edge] = 255
    mask[-edge:] = 255

    mask[:, :edge] = 255
    mask[:, -edge:] = 255

    # Expand the removal mask slightly.

    mask = cv2.dilate(
        mask,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    # Reconstruct the removed regions.

    cleaned = cv2.inpaint(
        panel,
        mask,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned, mask


# ============================================================
# IMAGE GRADIENT
# ============================================================

def gradient_score(clean):

    gray = cv2.cvtColor(
        clean,
        cv2.COLOR_RGB2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    smooth = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        1.7
    )

    grad = np.abs(
        cv2.Sobel(
            smooth,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )
    )

    grad = cv2.GaussianBlur(
        grad,
        (0, 0),
        1.3
    )

    scale = max(
        float(np.percentile(grad, 99)),
        1e-6
    )

    return np.clip(
        grad / scale,
        0,
        1
    )


# ============================================================
# CONTINUITY-CONSTRAINED BOUNDARY TRACING
# ============================================================

def trace(
    score,
    step=5,
    penalty=0.12
):

    h, w = score.shape

    dp = np.empty(
        (h, w),
        np.float32
    )

    back = np.zeros(
        (h, w),
        np.int8
    )

    dp[0] = score[0]

    xs = np.arange(w)

    for y in range(1, h):

        best = np.full(
            w,
            -1e10,
            np.float32
        )

        best_offset = np.zeros(
            w,
            np.int8
        )

        for offset in range(
            -step,
            step + 1
        ):

            source = xs - offset

            valid = (
                (source >= 0)
                & (source < w)
            )

            candidate = np.full(
                w,
                -1e10,
                np.float32
            )

            candidate[valid] = (
                dp[y - 1, source[valid]]
                - penalty * abs(offset) ** 1.5
            )

            improve = candidate > best

            best[improve] = candidate[improve]

            best_offset[improve] = offset

        dp[y] = score[y] + best

        back[y] = best_offset

    path = np.zeros(
        h,
        np.float32
    )

    path[-1] = np.argmax(
        dp[-1]
    )

    for y in range(
        h - 1,
        0,
        -1
    ):

        path[y - 1] = (
            path[y]
            - back[y, int(path[y])]
        )

    return path


# ============================================================
# RECONSTRUCT INTERRUPTED BOUNDARIES
# ============================================================

def reconstruct(
    path,
    score,
    artifact
):

    h, w = score.shape

    rows = np.arange(h)

    xi = np.clip(
        np.rint(path).astype(int),
        0,
        w - 1
    )

    signal = score[
        rows,
        xi
    ]

    threshold = max(
        0.17,
        float(np.percentile(signal, 55)) * 0.65
    )

    supported = (
        (signal >= threshold)
        & (artifact[rows, xi] == 0)
    )

    supported = (
        median_filter(
            supported.astype(np.uint8),
            size=9
        ) > 0
    )

    # Remove short, isolated detections.

    changes = np.diff(
        np.r_[
            False,
            supported,
            False
        ].astype(int)
    )

    starts = np.flatnonzero(
        changes == 1
    )

    ends = np.flatnonzero(
        changes == -1
    )

    for start, end in zip(starts, ends):

        if end - start < 7:
            supported[start:end] = False

    anchors = np.flatnonzero(
        supported
    )

    if len(anchors) < 12:
        return None

    # Interpolate only between supported regions.

    valid = (
        (rows >= anchors[0])
        & (rows <= anchors[-1])
    )

    x = np.full(
        h,
        np.nan
    )

    interpolator = PchipInterpolator(
        anchors,
        path[anchors]
    )

    x[valid] = interpolator(
        rows[valid]
    )

    x[valid] = gaussian_filter1d(
        x[valid],
        2
    )

    return {
        "x": x,
        "supported": supported,
        "valid": valid
    }


# ============================================================
# DETECT MULTIPLE BOUNDARIES
# ============================================================

def detect(
    score,
    artifact,
    maximum=7
):

    h, w = score.shape

    working = score.copy()

    edge = max(
        5,
        int(w * 0.02)
    )

    working[:, :edge] = 0
    working[:, -edge:] = 0

    found = []

    for _ in range(maximum * 3):

        path = trace(working)

        item = reconstruct(
            path,
            score,
            artifact
        )

        if item is not None:

            duplicate = False

            for old in found:

                overlap = (
                    item["valid"]
                    & old["valid"]
                )

                if overlap.sum() > h * 0.2:

                    distance = np.nanmedian(
                        np.abs(
                            item["x"][overlap]
                            - old["x"][overlap]
                        )
                    )

                    if distance < 16:
                        duplicate = True
                        break

            if not duplicate:
                found.append(item)

        # Suppress the detected path.

        for y, x in enumerate(
            path.astype(int)
        ):

            left = max(
                0,
                x - 20
            )

            right = min(
                w,
                x + 21
            )

            working[
                y,
                left:right
            ] = 0

        if len(found) >= maximum:
            break

    found.sort(
        key=lambda b: np.nanmedian(
            b["x"]
        )
    )

    for i, item in enumerate(found, 1):

        item["name"] = (
            f"Boundary {i}"
        )

    return found


# ============================================================
# DISPLAY DETECTED BOUNDARIES
# ============================================================

def plot_boundaries(
    clean,
    boundaries,
    chosen
):

    h, w = clean.shape[:2]

    fig = go.Figure(
        go.Image(z=clean)
    )

    colors = [
        "#00D8FF",
        "#FFE000",
        "#00EA73",
        "#FF3A90",
        "#A269FF",
        "#FF9200",
        "#FFFFFF"
    ]

    for i, b in enumerate(boundaries):

        color = colors[i % len(colors)]

        width = (
            4
            if b["name"] in chosen
            else 2
        )

        for supported, dash in [
            (True, "solid"),
            (False, "dash")
        \]:

            active = (
                b["valid"]
                & np.isfinite(b["x"])
                & (b["supported"] == supported)
            )

            changes = np.diff(
                np.r_[
                    False,
                    active,
                    False
                ].astype(int)
            )

            starts = np.flatnonzero(
                changes == 1
            )

            ends = np.flatnonzero(
                changes == -1
            )

            for start, end in zip(starts, ends):

                if end - start >= 2:

                    fig.add_trace(
                        go.Scatter(
                            x=b["x"][start:end],
                            y=np.arange(start, end),
                            mode="lines",
                            line=dict(
                                color=color,
                                width=width,
                                dash=dash
                            ),
                            showlegend=False,
                            hoverinfo="skip"
                        )
                    )

        valid_rows = np.flatnonzero(
            b["valid"]
        )

        if len(valid_rows):

            y = int(
                valid_rows[
                    min(
                        len(valid_rows) - 1,
                        10 + (i % 4) * 15
                    )
                ]
            )

            fig.add_annotation(
                x=float(b["x"][y]),
                y=y,
                text=str(i + 1),
                showarrow=False,
                bgcolor=color,
                font=dict(
                    color="black",
                    size=12
                )
            )

    # Correct Plotly margin syntax.

    fig.update_layout(
        title=(
            "Solid: image-supported | "
            "Dashed: interpolated"
        ),
        height=680,
        margin=dict(
            l=5,
            r=5,
            t=30,
            b=5
        )
    )

    fig.update_xaxes(
        visible=False,
        range=[0, w]
    )

    fig.update_yaxes(
        visible=False,
        range=[h, 0],
        scaleanchor="x",
        scaleratio=1
    )

    return fig


# ============================================================
# MAIN APPLICATION
# ============================================================

file = st.file_uploader(
    "Upload image",
    type=[
        "png",
        "jpg",
        "jpeg",
        "tif",
        "tiff",
        "bmp"
    ]
)

if file is None:
    st.stop()


try:

    original = load_image(file)

    panel = crop_panel(original)

    clean, mask = clean_artifacts(panel)

    score = gradient_score(clean)

    boundaries = detect(
        score,
        mask
    )

except Exception as exc:

    st.error(
        f"Image processing failed: {exc}"
    )

    st.stop()


# ============================================================
# IMAGE CLEANING PREVIEW
# ============================================================

with st.expander(
    "Check removal of guidelines and frame",
    expanded=True
):

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            panel,
            caption="Original panel",
            use_container_width=True
        )

    with c2:

        st.image(
            clean,
            caption="Cleaned panel",
            use_container_width=True
        )

    with c3:

        st.image(
            mask,
            caption="Removal mask (white = removed)",
            use_container_width=True
        )


# ============================================================
# BOUNDARY SELECTION
# ============================================================

if len(boundaries) < 2:

    st.warning(
        "Fewer than two candidate boundaries were found."
    )

    st.stop()


options = [
    b["name"]
    for b in boundaries
]

c1, c2 = st.columns(2)

with c1:

    a_name = st.selectbox(
        "Boundary A",
        options,
        index=0
    )

with c2:

    b_name = st.selectbox(
        "Boundary B",
        options,
        index=1
    )


st.plotly_chart(
    plot_boundaries(
        clean,
        boundaries,
        {a_name, b_name}
    ),
    use_container_width=True
)


if a_name == b_name:

    st.warning(
        "Choose two different boundaries."
    )

    st.stop()


a = boundaries[
    options.index(a_name)
]

b = boundaries[
    options.index(b_name)
]


# ============================================================
# VALID MEASUREMENT REGION
# ============================================================

separation = (
    b["x"] - a["x"]
)

valid = (
    a["valid"]
    & b["valid"]
    & np.isfinite(separation)
)

if options.index(a_name) < options.index(b_name):

    valid &= separation > 3

else:

    valid &= separation < -3


supported = (
    valid
    & a["supported"]
    & b["supported"]
)


if valid.sum() < 10:

    st.warning(
        "No reliable common region, or the "
        "selected boundaries cross."
    )

    st.stop()


# ============================================================
# CALIBRATION
# ============================================================

calibration = st.number_input(
    "Calibration (µm/pixel; 0 = pixels)",
    min_value=0.0,
    value=0.0,
    step=0.1,
    format="%.4f"
)

unit = (
    "µm"
    if calibration > 0
    else "pixels"
)

scale = (
    calibration
    if calibration > 0
    else 1.0
)


# ============================================================
# THICKNESS CALCULATION
# ============================================================

rows = np.flatnonzero(
    valid
)

values = (
    np.abs(separation[valid])
    * scale
)

measured = (
    np.abs(separation[supported])
    * scale
)


results = pd.DataFrame(
    {
        "row_pixel": rows,

        "boundary_A_x_pixel": (
            a["x"][valid]
        ),

        "boundary_B_x_pixel": (
            b["x"][valid]
        ),

        "thickness": values,

        "unit": unit,

        "both_image_supported": (
            supported[valid]
        )
    }
)


# ============================================================
# STATISTICS
# ============================================================

def describe(values):

    if len(values) == 0:
        return "Not available"

    if len(values) > 1:

        sd = np.std(
            values,
            ddof=1
        )

    else:
        sd = 0.0

    return (
        f"{np.mean(values):.1f} "
        f"± {sd:.1f} {unit}"
    )


# ============================================================
# RESULTS
# ============================================================

c1, c2, c3 = st.columns(3)

with c1:

    st.metric(
        "Full reconstructed mean ± SD",
        describe(values)
    )

with c2:

    st.metric(
        "Image-supported mean ± SD",
        describe(measured)
    )

with c3:

    interpolated_percentage = (
        100
        * (
            1
            - supported[valid].mean()
        )
    )

    st.metric(
        "Positions involving interpolation",
        f"{interpolated_percentage:.1f}%"
    )


# ===========================================================
# THICKNESS PROFILE
# ============================================================

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=rows,
        y=values,
        mode="lines",
        name="Thickness"
    )
)

fig.add_hline(
    y=float(np.mean(values)),
    line_dash="dash",
    line_color="red"
)

fig.update_layout(
    title="Thickness profile",
    xaxis_title="Vertical position (pixels)",
    yaxis_title=f"Thickness ({unit})",
    height=380,
    margin=dict(
        l=40,
        r=20,
        t=45,
        b=40
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# DOWNLOAD
# ============================================================

st.download_button(
    "Download thickness CSV",
    results.to_csv(index=False).encode("utf-8"),
    file_name="sclera_thickness.csv",
    mime="text/csv"
)


st.caption(
    "Check the artifact mask and boundary identities "
    "before interpreting thickness values. "
    "Interpolated portions are estimates."
)
