import io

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
    page_title="Sclera Thickness Analysis",
    page_icon="🔬",
    layout="wide",
)


# ============================================================
# IMAGE FUNCTIONS
# ============================================================

def load_image(uploaded_file):
    """
    Load uploaded image and return RGB and grayscale versions.
    """
    image = Image.open(uploaded_file).convert("RGB")
    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return rgb, gray


def crop_image(image, x_start, x_end, y_start, y_end):
    """
    Crop image using pixel coordinates.
    """
    return image[y_start:y_end, x_start:x_end]


def preprocess_image(
    gray_image,
    blur_size,
    clahe_clip_limit,
    clahe_grid_size,
):
    """
    Reduce noise and improve local contrast.
    """
    processed = gray_image.copy()

    if blur_size > 1:
        if blur_size % 2 == 0:
            blur_size += 1

        processed = cv2.GaussianBlur(
            processed,
            (blur_size, blur_size),
            0,
        )

    clahe = cv2.createCLAHE(
        clipLimit=clahe_clip_limit,
        tileGridSize=(clahe_grid_size, clahe_grid_size),
    )

    processed = clahe.apply(processed)

    return processed


def apply_threshold(processed_image, threshold_value):
    """
    Convert the processed image to a binary tissue mask.

    Lower thresholds include more of the darker scleral tissue.
    """
    _, mask = cv2.threshold(
        processed_image,
        threshold_value,
        255,
        cv2.THRESH_BINARY,
    )

    return mask


def clean_binary_mask(
    mask,
    close_kernel_size,
    close_iterations,
    open_kernel_size,
    open_iterations,
):
    """
    Morphological closing joins nearby tissue regions.
    Opening removes small isolated bright objects.
    """
    cleaned = mask.copy()

    if close_kernel_size > 1:
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (close_kernel_size, close_kernel_size),
        )

        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_CLOSE,
            close_kernel,
            iterations=close_iterations,
        )

    if open_kernel_size > 1:
        open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (open_kernel_size, open_kernel_size),
        )

        cleaned = cv2.morphologyEx(
            cleaned,
            cv2.MORPH_OPEN,
            open_kernel,
            iterations=open_iterations,
        )

    return cleaned


def keep_tissue_component(
    mask,
    left_fraction,
    minimum_area,
):
    """
    Identify connected components and retain the largest component
    that intersects the left-side search region.

    This is intended to keep the continuous scleral structure while
    rejecting disconnected structures farther to the right.
    """
    number_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
    )

    result = np.zeros_like(mask)

    if number_labels <= 1:
        return result, None

    height, width = mask.shape

    left_limit = max(
        1,
        int(width * left_fraction),
    )

    candidates = []

    for label in range(1, number_labels):

        area = stats[label, cv2.CC_STAT_AREA]

        if area < minimum_area:
            continue

        component = labels == label

        touches_left = np.any(
            component[:, :left_limit]
        )

        if touches_left:
            candidates.append(
                {
                    "label": label,
                    "area": int(area),
                    "x": int(
                        stats[label, cv2.CC_STAT_LEFT]
                    ),
                    "y": int(
                        stats[label, cv2.CC_STAT_TOP]
                    ),
                    "width": int(
                        stats[label, cv2.CC_STAT_WIDTH]
                    ),
                    "height": int(
                        stats[label, cv2.CC_STAT_HEIGHT]
                    ),
                    "centroid_x": float(
                        centroids[label][0]
                    ),
                    "centroid_y": float(
                        centroids[label][1]
                    ),
                }
            )

    if not candidates:
        return result, None

    selected = max(
        candidates,
        key=lambda item: item["area"],
    )

    result[
        labels == selected["label"]
    ] = 255

    return result, selected


def fill_internal_holes(mask):
    """
    Fill enclosed gaps inside the selected tissue component.
    """
    if np.count_nonzero(mask) == 0:
        return mask

    flood = mask.copy()

    flood_mask = np.zeros(
        (
            mask.shape[0] + 2,
            mask.shape[1] + 2,
        ),
        dtype=np.uint8,
    )

    cv2.floodFill(
        flood,
        flood_mask,
        (0, 0),
        255,
    )

    inverted = cv2.bitwise_not(flood)

    filled = mask | inverted

    return filled


# ============================================================
# THICKNESS MEASUREMENT
# ============================================================

def measure_thickness(
    mask,
    microns_per_pixel,
    row_step,
    top_exclusion_fraction,
    bottom_exclusion_fraction,
):
    """
    Measure horizontal scleral thickness at multiple vertical positions.

    This first version assumes the tissue profile is approximately
    vertical, as in the example image.
    """
    height, width = mask.shape

    start_row = int(
        height * top_exclusion_fraction
    )

    end_row = int(
        height * (
            1.0 - bottom_exclusion_fraction
        )
    )

    measurements = []

    for y in range(
        start_row,
        end_row,
        row_step,
    ):

        x_coordinates = np.where(
            mask[y] > 0
        )[0]

        if len(x_coordinates) < 2:
            continue

        left_x = int(
            x_coordinates[0]
        )

        right_x = int(
            x_coordinates[-1]
        )

        thickness_pixels = (
            right_x - left_x + 1
        )

        thickness_microns = (
            thickness_pixels
            * microns_per_pixel
        )

        measurements.append(
            {
                "y_position_px": y,
                "outer_boundary_x_px": left_x,
                "inner_boundary_x_px": right_x,
                "thickness_px": thickness_pixels,
                "thickness_um": thickness_microns,
            }
        )

    return pd.DataFrame(measurements)


# ============================================================
# OUTLIER FILTER
# ============================================================

def filter_outliers(
    dataframe,
    lower_percentile,
    upper_percentile,
):
    """
    Remove extreme thickness measurements using percentiles.
    """
    if dataframe.empty:
        return dataframe, np.nan, np.nan

    lower = np.percentile(
        dataframe["thickness_um"],
        lower_percentile,
    )

    upper = np.percentile(
        dataframe["thickness_um"],
        upper_percentile,
    )

    filtered = dataframe[
        (
            dataframe["thickness_um"]
            >= lower
        )
        &
        (
            dataframe["thickness_um"]
            <= upper
        )
    ].copy()

    return filtered, lower, upper


# ============================================================
# OVERLAY
# ============================================================

def create_overlay(
    rgb_image,
    mask,
    measurements,
    display_every,
):
    """
    Create visual validation image.

    Green:
        detected continuous tissue

    Yellow:
        outer boundary measurement point

    Magenta:
        inner boundary measurement point

    Blue:
        local thickness measurement
    """
    overlay = rgb_image.copy()

    green = np.zeros_like(
        overlay
    )

    green[:, :, 1] = mask

    overlay = cv2.addWeighted(
        overlay,
        1.0,
        green,
        0.30,
        0,
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )

    cv2.drawContours(
        overlay,
        contours,
        -1,
        (0, 255, 0),
        2,
    )

    if not measurements.empty:

        rows = measurements.iloc[
            ::display_every
        ]

        for _, measurement in rows.iterrows():

            y = int(
                measurement[
                    "y_position_px"
                ]
            )

            left_x = int(
                measurement[
                    "outer_boundary_x_px"
                ]
            )

            right_x = int(
                measurement[
                    "inner_boundary_x_px"
                ]
            )

            cv2.line(
                overlay,
                (left_x, y),
                (right_x, y),
                (0, 100, 255),
                1,
            )

            cv2.circle(
                overlay,
                (left_x, y),
                3,
                (255, 255, 0),
                -1,
            )

            cv2.circle(
                overlay,
                (right_x, y),
                3,
                (255, 0, 255),
                -1,
            )

    return overlay


# ============================================================
# PROFILE PLOT
# ============================================================

def create_profile_plot(
    measurements,
):

    fig, ax = plt.subplots(
        figsize=(8, 4.5)
    )

    if not measurements.empty:

        ax.plot(
            measurements[
                "y_position_px"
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

        ax.axhline(
            mean_value,
            linestyle="--",
            linewidth=1.5,
            label=(
                f"Mean = "
                f"{mean_value:.1f} µm"
            ),
        )

        ax.legend()

    ax.set_xlabel(
        "Vertical position (pixels)"
    )

    ax.set_ylabel(
        "Thickness (µm)"
    )

    ax.set_title(
        "Scleral thickness profile"
    )

    ax.grid(
        alpha=0.25
    )

    fig.tight_layout()

    return fig


# ============================================================
# DOWNLOADABLE IMAGE
# ============================================================

def image_to_bytes(
    image,
):

    pil_image = Image.fromarray(
        image
    )

    buffer = io.BytesIO()

    pil_image.save(
        buffer,
        format="PNG",
    )

    return buffer.getvalue()


# ============================================================
# INTERFACE
# ============================================================

st.title(
    "Sclera Thickness Analysis"
)

st.write(
    """
    This application measures the thickness of the
    **continuous bright and darker-grey scleral structure**.

    Disconnected structures farther from the main tissue
    are excluded from the measurement.
    """
)

st.warning(
    """
    Always inspect the segmentation overlay before accepting
    the calculated thickness. The green region should correspond
    to the continuous tissue structure that you want to measure.
    """
)


# ============================================================
# FILE UPLOAD
# ============================================================

st.sidebar.header(
    "1. Upload image"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload image",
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
        "Upload an image to begin."
    )

    st.stop()


rgb_image, gray_image = load_image(
    uploaded_file
)

image_height, image_width = (
    gray_image.shape
)


# ============================================================
# IMAGE INFORMATION
# ============================================================

st.sidebar.write(
    f"Image size: "
    f"{image_width} × "
    f"{image_height} pixels"
)


# ============================================================
# CROP
# ============================================================

st.sidebar.header(
    "2. Select analysis region"
)

use_full_image = st.sidebar.checkbox(
    "Use full image",
    value=False,
)

if use_full_image:

    x_start = 0
    x_end = image_width

    y_start = 0
    y_end = image_height

else:

    default_x_end = max(
        1,
        int(
            image_width * 0.62
        ),
    )

    default_y_end = max(
        1,
        int(
            image_height * 0.62
        ),
    )

    x_start, x_end = (
        st.sidebar.slider(
            "Horizontal crop",
            0,
            image_width,
            (
                0,
                default_x_end,
            ),
        )
    )

    y_start, y_end = (
        st.sidebar.slider(
            "Vertical crop",
            0,
            image_height,
            (
                0,
                default_y_end,
            ),
        )
    )


if (
    x_end <= x_start
    or
    y_end <= y_start
):

    st.error(
        "Invalid crop."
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
            "µm per pixel",
        ],
    )
)


if calibration_method == "Scale bar":

    scale_um = st.sidebar.number_input(
        "Scale bar length (µm)",
        min_value=0.01,
        value=300.0,
        step=1.0,
    )

    scale_pixels = (
        st.sidebar.number_input(
            "Scale bar length (pixels)",
            min_value=1.0,
            value=95.0,
            step=1.0,
        )
    )

    microns_per_pixel = (
        scale_um
        / scale_pixels
    )

else:

    microns_per_pixel = (
        st.sidebar.number_input(
            "µm per pixel",
            min_value=0.000001,
            value=1.0,
            step=0.01,
            format="%.6f",
        )
    )


st.sidebar.metric(
    "Calibration",
    (
        f"{microns_per_pixel:.4f} "
        "µm/pixel"
    ),
)


# ============================================================
# SEGMENTATION SETTINGS
# ============================================================

st.sidebar.header(
    "4. Tissue detection"
)


threshold_value = (
    st.sidebar.slider(
        "Brightness threshold",
        0,
        255,
        65,
        1,
        help=(
            "Decrease this value to include "
            "more of the darker-grey sclera."
        ),
    )
)


blur_size = st.sidebar.slider(
    "Noise reduction",
    1,
    21,
    5,
    2,
)


clahe_strength = (
    st.sidebar.slider(
        "Contrast enhancement",
        0.5,
        10.0,
        2.0,
        0.1,
    )
)


clahe_grid_size = (
    st.sidebar.slider(
        "Contrast grid size",
        2,
        32,
        8,
        1,
    )
)


close_kernel = (
    st.sidebar.slider(
        "Connect tissue regions",
        1,
        51,
        15,
        2,
        help=(
            "Increase if the white and "
            "darker-grey portions are "
            "not connected."
        ),
    )
)


close_iterations = (
    st.sidebar.slider(
        "Connection strength",
        1,
        5,
        2,
        1,
    )
)


open_kernel = (
    st.sidebar.slider(
        "Remove small bright objects",
        1,
        31,
        3,
        2,
    )
)


open_iterations = (
    st.sidebar.slider(
        "Noise removal strength",
        1,
        5,
        1,
        1,
    )
)


left_region_percent = (
    st.sidebar.slider(
        "Left search region (%)",
        5,
        50,
        25,
        1,
    )
)


minimum_area = (
    st.sidebar.number_input(
        "Minimum tissue area (pixels)",
        min_value=1,
        value=500,
        step=100,
    )
)


fill_holes = st.sidebar.checkbox(
    "Fill internal tissue gaps",
    value=True,
)


# ============================================================
# THICKNESS SETTINGS
# ============================================================

st.sidebar.header(
    "5. Thickness measurement"
)


row_step = st.sidebar.slider(
    "Measure every nth row",
    1,
    30,
    5,
    1,
)


top_exclusion = (
    st.sidebar.slider(
        "Exclude top (%)",
        0,
        40,
        5,
        1,
    )
)


bottom_exclusion = (
    st.sidebar.slider(
        "Exclude bottom (%)",
        0,
        40,
        5,
        1,
    )
)


display_every = (
    st.sidebar.slider(
        "Display every nth line",
        1,
        20,
        3,
        1,
    )
)


# ============================================================
# OUTLIER SETTINGS
# ============================================================

st.sidebar.header(
    "6. Result filtering"
)


remove_outliers = (
    st.sidebar.checkbox(
        "Remove extreme measurements",
        value=True,
    )
)


if remove_outliers:

    lower_percentile = (
        st.sidebar.slider(
            "Lower percentile",
            0.0,
            20.0,
            2.5,
            0.5,
        )
    )

    upper_percentile = (
        st.sidebar.slider(
            "Upper percentile",
            80.0,
            100.0,
            97.5,
            0.5,
        )
    )

else:

    lower_percentile = 0.0
    upper_percentile = 100.0


# ============================================================
# PROCESS IMAGE
# ============================================================

processed = preprocess_image(
    crop_gray,
    blur_size,
    clahe_strength,
    clahe_grid_size,
)


binary_mask = apply_threshold(
    processed,
    threshold_value,
)


cleaned_mask = clean_binary_mask(
    binary_mask,
    close_kernel,
    close_iterations,
    open_kernel,
    open_iterations,
)


tissue_mask, component = (
    keep_tissue_component(
        cleaned_mask,
        left_region_percent / 100,
        minimum_area,
    )
)


if fill_holes:

    tissue_mask = fill_internal_holes(
        tissue_mask
    )


# ============================================================
# MEASURE
# ============================================================

raw_measurements = (
    measure_thickness(
        tissue_mask,
        microns_per_pixel,
        row_step,
        top_exclusion / 100,
        bottom_exclusion / 100,
    )
)


if (
    remove_outliers
    and
    not raw_measurements.empty
):

    measurements, lower_limit, upper_limit = (
        filter_outliers(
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
# CREATE OVERLAY
# ============================================================

overlay = create_overlay(
    crop_rgb,
    tissue_mask,
    measurements,
    display_every,
)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Results",
        "Segmentation",
        "Measurements",
        "Method",
    ]
)


# ============================================================
# RESULTS
# ============================================================

with tab1:

    st.header(
        "Thickness result"
    )

    if measurements.empty:

        st.error(
            """
            No valid tissue measurements
            were detected.

            Try decreasing the brightness
            threshold or increasing the
            tissue connection setting.
            """
        )

    else:

        mean_thickness = (
            measurements[
                "thickness_um"
            ].mean()
        )

        sd_thickness = (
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

        n_measurements = len(
            measurements
        )


        col1, col2, col3, col4 = (
            st.columns(4)
        )


        col1.metric(
            "Mean thickness",
            f"{mean_thickness:.1f} µm",
        )


        col2.metric(
            "SD",
            f"{sd_thickness:.1f} µm",
        )


        col3.metric(
            "Median",
            f"{median_thickness:.1f} µm",
        )


        col4.metric(
            "Measurements",
            str(n_measurements),
        )


        st.success(
            f"""
            Average thickness =
            **{mean_thickness:.1f} ±
            {sd_thickness:.1f} µm**
            (mean ± SD)
            """
        )


        left, right = st.columns(
            [1.3, 1]
        )


        with left:

            st.image(
                overlay,
                caption=(
                    "Detected tissue and "
                    "thickness measurements"
                ),
                use_container_width=True,
            )


        with right:

            figure = (
                create_profile_plot(
                    measurements
                )
            )

            st.pyplot(
                figure
            )

            plt.close(
                figure
            )


        summary = pd.DataFrame(
            {
                "Parameter": [
                    "Mean thickness",
                    "Standard deviation",
                    "Median thickness",
                    "Minimum thickness",
                    "Maximum thickness",
                    "Number of measurements",
                    "Calibration",
                ],
                "Value": [
                    f"{mean_thickness:.2f} µm",
                    f"{sd_thickness:.2f} µm",
                    f"{median_thickness:.2f} µm",
                    f"{minimum_thickness:.2f} µm",
                    f"{maximum_thickness:.2f} µm",
                    str(n_measurements),
                    (
                        f"{microns_per_pixel:.6f} "
                        "µm/pixel"
                    ),
                ],
            }
        )


        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# SEGMENTATION
# ============================================================

with tab2:

    st.header(
        "Check tissue detection"
    )

    st.write(
        """
        **This is the most important part
        to check.**

        The detected region should contain
        the continuous white + darker-grey
        scleral structure.

        The separated structures farther
        to the right should remain excluded.
        """
    )


    col1, col2 = st.columns(2)


    with col1:

        st.image(
            crop_rgb,
            caption="Original crop",
            use_container_width=True,
        )


    with col2:

        st.image(
            processed,
            caption=(
                "Contrast-enhanced image"
            ),
            use_container_width=True,
            clamp=True,
        )


    col3, col4 = st.columns(2)


    with col3:

        st.image(
            binary_mask,
            caption=(
                "Initial threshold mask"
            ),
            use_container_width=True,
            clamp=True,
        )


    with col4:

        st.image(
            tissue_mask,
            caption=(
                "Final selected tissue"
            ),
            use_container_width=True,
            clamp=True,
        )


    st.subheader(
        "Final measurement overlay"
    )


    st.image(
        overlay,
        use_container_width=True,
    )


    st.caption(
        """
        Green = selected tissue

        Yellow = outer measurement point

        Magenta = inner measurement point

        Orange/blue line = local thickness
        """
    )


    if component is not None:

        st.write(
            "**Selected tissue component:**"
        )

        component_table = (
            pd.DataFrame(
                {
                    "Parameter": [
                        "Area",
                        "Width",
                        "Height",
                        "Centroid X",
                        "Centroid Y",
                    ],
                    "Value": [
                        (
                            f"{component['area']} "
                            "pixels"
                        ),
                        (
                            f"{component['width']} "
                            "pixels"
                        ),
                        (
                            f"{component['height']} "
                            "pixels"
                        ),
                        (
                            f"{component['centroid_x']:.1f}"
                        ),
                        (
                            f"{component['centroid_y']:.1f}"
                        ),
                    ],
                }
            )
        )


        st.dataframe(
            component_table,
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# MEASUREMENTS
# ============================================================

with tab3:

    st.header(
        "Individual measurements"
    )


    if measurements.empty:

        st.info(
            "No measurements available."
        )

    else:

        measurement_display = (
            measurements.copy()
        )


        measurement_display[
            "thickness_um"
        ] = (
            measurement_display[
                "thickness_um"
            ].round(3)
        )


        st.dataframe(
            measurement_display,
            use_container_width=True,
            hide_index=True,
        )


        csv_data = (
            measurement_display
            .to_csv(index=False)
            .encode("utf-8")
        )


        st.download_button(
            "Download measurements CSV",
            csv_data,
            "sclera_thickness_measurements.csv",
            "text/csv",
        )


        overlay_png = (
            image_to_bytes(
                overlay
            )
        )


        st.download_button(
            "Download annotated image",
            overlay_png,
            "sclera_thickness_overlay.png",
            "image/png",
        )


        summary_csv = (
            summary
            .to_csv(index=False)
            .encode("utf-8")
        )


        st.download_button(
            "Download summary CSV",
            summary_csv,
            "sclera_thickness_summary.csv",
            "text/csv",
        )


        if remove_outliers:

            st.write(
                f"""
                Thickness values retained
                between approximately
                **{lower_limit:.1f} and
                {upper_limit:.1f} µm**.
                """
            )


# ============================================================
# METHOD
# ============================================================

with tab4:

    st.header(
        "Measurement method"
    )


    st.subheader(
        "What is considered tissue?"
    )

    st.write(
        """
        For this first version, the scleral
        region is defined as the
        **continuous white and darker-grey
        structure**.

        Structures that are spatially
        separated farther from this region
        are excluded.
        """
    )


    st.subheader(
        "Processing"
    )

    st.markdown(
        """
        1. Crop the region containing the
           scleral profile.

        2. Convert the image to grayscale.

        3. Apply Gaussian noise reduction.

        4. Enhance local contrast using
           CLAHE.

        5. Apply a brightness threshold.

        6. Join neighboring bright and
           darker-grey regions using
           morphological closing.

        7. Remove small isolated objects.

        8. Retain the largest continuous
           tissue region intersecting the
           left side of the image.

        9. Measure the local horizontal
           width of that tissue.

        10. Convert pixel measurements to
            micrometres using the image
            calibration.
        """
    )


    st.subheader(
        "How to adjust the segmentation"
    )

    st.markdown(
        """
        **If part of the darker sclera is
        missing:**

        Decrease the **Brightness
        threshold**.

        **If the white and dark-grey
        portions are detected but are not
        connected:**

        Increase **Connect tissue regions**
        gradually.

        **If separated structures on the
        right become included:**

        Reduce **Connect tissue regions**
        again or slightly increase the
        brightness threshold.

        The correct settings are the ones
        where the final tissue mask follows
        the structure that you actually
        intend to measure.
        """
    )


    st.subheader(
        "Current limitation"
    )

    st.warning(
        """
        Thickness is currently measured
        horizontally.

        This works best for approximately
        vertical scleral profiles like the
        example image.

        If the tissue curves strongly,
        horizontal width is not the same as
        true perpendicular thickness.

        A later version can identify the
        two tissue boundaries separately
        and calculate thickness locally
        perpendicular to the scleral
        surface.
        """
    )
