import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator


st.set_page_config(
    page_title="Sclera thickness",
    layout="wide"
)

st.title("Sclera thickness analysis")

st.caption(
    "Upload a montage, inspect artifact removal, "
    "select two boundaries, and measure their separation."
)


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image(file):

    image = Image.open(file)

    image = ImageOps.exif_transpose(image)

    return np.array(
        image.convert("RGB")
    )


# ============================================================
# AUTOMATIC PANEL CROPPING
# ============================================================

def crop_panel(rgb):

    h, w = rgb.shape[:2]

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    # Small images are treated as already cropped.

    if w < 750 or h < 750:

        return rgb.copy(), False

    # Find dark montage separators.

    def cut(profile, lo, hi, fallback):

        a = int(len(profile) * lo)
        b = int(len(profile) * hi)

        sm = gaussian_filter1d(
            profile.astype(float),
            2
        )

        pos = a + int(
            np.argmin(sm[a:b])
        )

        if sm[pos] < 0.42 * np.median(sm):

            return pos

        return int(
            len(profile) * fallback
        )

    x = cut(
        gray.mean(axis=0),
        0.52,
        0.70,
        0.62
    )

    y = cut(
        gray.mean(axis=1),
        0.52,
        0.70,
        0.62
    )

    return rgb[:y, :x].copy(), True


# ============================================================
# REMOVE GUIDELINES AND FRAME
# ============================================================

def artifact_mask(panel):

    gray = cv2.cvtColor(
        panel,
        cv2.COLOR_RGB2GRAY
    )

    h, w = gray.shape

    mask = np.zeros(
        (h, w),
        np.uint8
    )

    # Identify bright pixels.

    bright = (
        gray > 185
    ).astype(np.uint8)

    # Long horizontal structures.

    horizontal_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                max(60, int(w * 0.45)),
                1
            )
        )
    )

    # Long vertical structures.

    vertical_kernel = (
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (
                1,
                max(60, int(h * 0.65))
            )
        )
    )

    horizontal = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    vertical = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        vertical_kernel
    )

    # Only accept long, narrow structures.
    # This helps protect bright tissue regions.

    for binary, orientation in [
        (horizontal, "h"),
        (vertical, "v")
    \]:

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary,
                8
            )
        )

        for i in range(1, count):

            x, y, cw, ch, area = stats[i]

            if orientation == "h":

                if (
                    cw >= w * 0.45
                    and ch <= 7
                ):

                    mask[labels == i] = 255

            if orientation == "v":

                if (
                    ch >= h * 0.65
                    and cw <= 7
                ):

                    mask[labels == i] = 255

    # Remove the outer frame region.

    edge = max(
        3,
        int(min(h, w) * 0.009)
    )

    mask[:edge, :] = 255
    mask[-edge:, :] = 255

    mask[:, :edge] = 255
    mask[:, -edge:] = 255

    # Expand mask slightly.

    mask = cv2.dilate(
        mask,
        np.ones(
            (3, 3),
            np.uint8
        ),
        iterations=1
    )

    # Reconstruct removed regions.

    cleaned = cv2.inpaint(
        panel,
        mask,
        3,
        cv2.INPAINT_TELEA
    )

    return cleaned, mask


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def strength_map(clean):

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

    # Horizontal gradient for vertical boundaries.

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
        float(
            np.percentile(
                grad,
                99
            )
        ),
        1e-6
    )

    return np.clip(
        grad / scale,
        0,
        1
    )


# ============================================================
# CONTINUITY-CONSTRAINED BOUNDARY TRACKING
# ============================================================

def track(
    score,
    step=5,
    jump_cost=0.12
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

        for off in range(
            -step,
            step + 1
        ):

            source = xs - off

            valid = (
                (source >= 0)
                & (source < w)
            )

            cand = np.full(
                w,
                -1e10,
                np.float32
            )

            cand[valid] = (
                dp[y - 1, source[valid]]
                - jump_cost * abs(off) ** 1.5
            )

            improve = cand > best

            best[improve] = cand[improve]

            best_offset[improve] = off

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
            - back[
                y,
                int(path[y])
            ]
        )

    return path


# ============================================================
# BOUNDARY RECONSTRUCTION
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

    # Require sufficient image-gradient support.

    threshold = max(
        0.17,
        float(
            np.percentile(
                signal,
                55
            )
        ) * 0.65
    )

    supported = (
        (signal >= threshold)
        & (artifact[rows, xi] == 0)
    )

    # Remove isolated detections.

    supported = (
        median_filter(
            supported.astype(np.uint8),
            size=9
        ) > 0
    )

    # Require continuous detected sections.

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

    for a, b in zip(starts, ends):

        if b - a < 7:

            supported[a:b] = False

    anchors = np.flatnonzero(
        supported
    )

    if len(anchors) < 12:

        return None

    # Only interpolate between supported sections.
    # Do not extrapolate outside the detected region.

    valid = (
        (rows >= anchors[0])
        & (rows <= anchors[-1])
    )

    result = np.full(
        h,
        np.nan
    )

    interpolator = PchipInterpolator(
        anchors,
        path[anchors]
    )

    result[valid] = interpolator(
        rows[valid]
    )

    result[valid] = gaussian_filter1d(
        result[valid],
        2
    )

    return {
        "x": result,
        "supported": supported,
        "valid": valid,
        "confidence": float(
            np.mean(signal[supported])
        ),
        "coverage": float(
            supported.mean()
        )
    }


# ============================================================
# DETECT MULTIPLE BOUNDARIES
# ============================================================

def candidates(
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

        path = track(working)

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

        # Suppress the current path before
        # searching for another candidate.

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

    # Sort from left to right.

    found.sort(
        key=lambda b: np.nanmedian(
            b["x"]
        )
    )

    for i, b in enumerate(
        found,
        1
    ):

        b["name"] = (
            f"Boundary {i}"
        )

    return found


# ============================================================
# DRAW BOUNDARY SEGMENTS
# ============================================================

def add_segments(
    fig,
    b,
    mask,
    color,
    dashed,
    width
):

    active = (
        mask
        & b["valid"]
        & np.isfinite(b["x"])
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

    for a, e in zip(starts, ends):

        if e - a < 2:

            continue

        fig.add_trace(
            go.Scatter(
                x=b["x"][a:e],
                y=np.arange(a, e),
                mode="lines",
                line=dict(
                    color=color,
                    width=width,
                    dash=(
                        "dash"
                        if dashed
                        else "solid"
                    )
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )


# ============================================================
# BOUNDARY VISUALIZATION
# ============================================================

def plot_boundaries(
    clean,
    found,
    chosen
):

    h, w = clean.shape[:2]

    fig = go.Figure(
        go.Image(z=clean)
    )

    palette = [
        "#00D8FF",
        "#FFE000",
        "#00EA73",
        "#FF3A90",
        "#A269FF",
        "#FF9200",
        "#FFFFFF"
    ]

    for i, b in enumerate(found):

        color = palette[
            i % len(palette)
        ]

        width = (
            4
            if b["name"] in chosen
            else 2
        )

        # Solid sections.

        add_segments(
            fig,
            b,
            b["supported"],
            color,
            False,
            width
        )

        # Dashed reconstructed sections.

        add_segments(
            fig,
            b,
            ~b["supported"],
            color,
            True,
            width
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

    # Correct Plotly margin properties.

    fig.update_layout(
        height=680,
        margin=dict(
            l=5,
            r=5,
            t=30,
            b=5
        ),
        title=(
            "Solid: image-supported | "
            "Dashed: interpolated"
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

    panel, was_cropped = crop_panel(
        original
    )

    # Remove guidelines and frame first.

    clean, mask = artifact_mask(
        panel
    )

    # Only then detect boundaries.

    score = strength_map(
        clean
    )

    found = candidates(
        score,
        mask
    )

except Exception as error:

    st.error(
        f"Image processing failed: {error}"
    )

    st.stop()


# ============================================================
# IMAGE CLEANING PREVIEW
# ============================================================

with st.expander(
    "Check automatic removal of guidelines and frame",
    expanded=True
):

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            panel,
            caption="Original upper-left panel",
            use_container_width=True
        )

    with c2:

        st.image(
            clean,
            caption="Cleaned before detection",
            use_container_width=True
        )

    with c3:

        st.image(
            mask,
            caption=(
                "White pixels were removed "
                "and inpainted"
            ),
            use_container_width=True
        )

    st.caption(
        "Check that the mask includes guide lines "
        "but does not remove real tissue boundaries."
    )


# ============================================================
# SELECT BOUNDARIES
# ============================================================

if len(found) < 2:

    st.warning(
        "Fewer than two credible boundary candidates "
        "were found. Check the cleanup preview."
    )

    st.stop()


c1, c2 = st.columns(2)

options = [
    b["name"]
    for b in found
]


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
        found,
        {a_name, b_name}
    ),
    use_container_width=True
)


if a_name == b_name:

    st.warning(
        "Choose two different boundaries."
    )

    st.stop()


a = found[
    options.index(a_name)
]

b = found[
    options.index(b_name)
]


# ============================================================
# VALID MEASUREMENT REGION
# ============================================================

valid = (
    a["valid"]
    & b["valid"]
    & np.isfinite(a["x"])
    & np.isfinite(b["x"])
)

separation = (
    b["x"] - a["x"]
)

# Exclude crossings and near-zero separation.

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
        "These boundaries do not have a usable "
        "common region, or they cross. "
        "Try another pair."
    )

    st.stop()


# ============================================================
# CALIBRATION
# ============================================================

st.subheader("Calibration")

st.caption(
    "Enter µm per pixel from the 300 µm scale bar. "
    "Leave at zero for pixels."
)

cal = st.number_input(
    "µm per pixel",
    min_value=0.0,
    value=0.0,
    step=0.1,
    format="%.4f"
)


if cal > 0:

    unit = "µm"
    scale = cal

else:

    unit = "pixels"
    scale = 1.0


# ============================================================
# THICKNESS CALCULATION
# ============================================================

rows = np.flatnonzero(
    valid
)

values = (
    np.abs(
        separation[valid]
    )
    * scale
)

measured = (
    np.abs(
        separation[supported]
    )
    * scale
)


frame = pd.DataFrame(
    {
        "row_pixel": rows,

        "boundary_A_x_pixel": (
            a["x"][valid]
        ),

        "boundary_B_x_pixel": (
            b["x"][valid]
        ),

        "thickness_" + unit: values,

        "both_image_supported": (
            supported[valid]
        )
    }
)


# ============================================================
# STATISTICS
# ============================================================

def fmt(values):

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

st.subheader("Thickness results")

c1, c2, c3 = st.columns(3)


with c1:

    st.metric(
        "Full reconstructed mean ± SD",
        fmt(values)
    )


with c2:

    st.metric(
        "Image-supported mean ± SD",
        fmt(measured)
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
        "Interpolated measurement positions",
        f"{interpolated_percentage:.1f}%"
    )


# ============================================================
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
    y=float(
        np.mean(values)
    ),
    line_dash="dash",
    line_color="red"
)

fig.update_layout(
    title="Thickness profile",
    xaxis_title=(
        "Vertical position (pixels)"
    ),
    yaxis_title=(
        f"Thickness ({unit})"
    ),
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
# DOWNLOAD RESULTS
# ============================================================

st.download_button(
    "Download thickness CSV",
    frame.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="sclera_thickness.csv",
    mime="text/csv"
)


st.caption(
    "Research prototype: the reconstruction is "
    "an estimate. Check boundary identity and "
    "the artifact mask before using thickness results."
)
