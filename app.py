import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator

st.set_page_config(page_title='Sclera thickness', layout='wide')
st.title('Sclera thickness analysis')


def load_image(upload):
    return np.asarray(ImageOps.exif_transpose(Image.open(upload)).convert('RGB'))


def crop_panel(rgb):
    h, w = rgb.shape[:2]
    if h < 750 or w < 750:
        return rgb.copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    def cut(profile):
        n = len(profile)
        sm = gaussian_filter1d(profile.astype(float), 2)
        a, b = int(n * .45), int(n * .70)
        p = a + int(np.argmin(sm[a:b]))
        return p if sm[p] < .45 * np.median(sm) else n // 2
    return rgb[:cut(gray.mean(axis=1)), :cut(gray.mean(axis=0))].copy()


def clean_artifacts(panel):
    gray = cv2.cvtColor(panel, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8)
    edges = cv2.Canny(gray, 90, 190)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=65,
                            minLineLength=max(55, int(min(h, w) * .20)), maxLineGap=28)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if dx > .24 * w and dy <= 3:
                yy = int(round((y1 + y2) / 2))
                if 3 <= yy < h - 3:
                    xx = np.linspace(max(3, min(x1, x2)), min(w - 4, max(x1, x2)), 25).astype(int)
                    contrast = gray[yy, xx].astype(float) - .5 * (gray[yy - 3, xx].astype(float) + gray[yy + 3, xx].astype(float))
                    if np.percentile(contrast, 60) > 18:
                        cv2.line(mask, (0, yy), (w - 1, yy), 255, 3)
            elif dy > .35 * h and dx <= 3:
                xx = int(round((x1 + x2) / 2))
                if 3 <= xx < w - 3:
                    yy = np.linspace(max(3, min(y1, y2)), min(h - 4, max(y1, y2)), 25).astype(int)
                    contrast = gray[yy, xx].astype(float) - .5 * (gray[yy, xx - 3].astype(float) + gray[yy, xx + 3].astype(float))
                    if np.percentile(contrast, 60) > 18:
                        cv2.line(mask, (xx, 0), (xx, h - 1), 255, 3)
    for axis in (0, 1):
        profile = gray.astype(float).mean(axis=axis)
        baseline = median_filter(profile, size=17)
        for idx in np.flatnonzero(profile - baseline > 10):
            if idx < 5 or idx >= len(profile) - 5:
                continue
            if axis == 0:
                cv2.line(mask, (int(idx), 0), (int(idx), h - 1), 255, 2)
            else:
                cv2.line(mask, (0, int(idx)), (w - 1, int(idx)), 255, 2)
    border = max(4, int(min(h, w) * .012))
    mask[:border, :] = 255
    mask[-border:, :] = 255
    mask[:, :border] = 255
    mask[:, -border:] = 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.inpaint(panel, mask, 3, cv2.INPAINT_TELEA), mask


def gradient_score(clean, mask):
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    smooth = cv2.GaussianBlur(enhanced, (0, 0), 1.7)
    score = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3))
    score = cv2.GaussianBlur(score, (0, 0), 1.3)
    score = np.clip(score / max(float(np.percentile(score, 99)), 1e-6), 0, 1)
    score[mask > 0] = 0
    return score


def trace_with_fence(score, fence=None, spacing=8, step=5, penalty=.10):
    h, w = score.shape
    allowed = np.ones((h, w), bool)
    if fence is not None:
        for y in range(h):
            if np.isfinite(fence[y]):
                stop = min(w, max(0, int(np.ceil(fence[y] + spacing))))
                allowed[y, :stop] = False
    margin = max(5, int(w * .02))
    allowed[:, :margin] = False
    allowed[:, -margin:] = False
    dp = np.full((h, w), -1e9, np.float32)
    back = np.zeros((h, w), np.int8)
    dp[0, allowed[0]] = score[0, allowed[0]]
    xs = np.arange(w)
    for y in range(1, h):
        best = np.full(w, -1e9, np.float32)
        best_offset = np.zeros(w, np.int8)
        for offset in range(-step, step + 1):
            source = xs - offset
            good = (source >= 0) & (source < w)
            candidate = np.full(w, -1e9, np.float32)
            candidate[good] = dp[y - 1, source[good]] - penalty * abs(offset) ** 1.5
            better = candidate > best
            best[better] = candidate[better]
            best_offset[better] = offset
        dp[y, allowed[y]] = score[y, allowed[y]] + best[allowed[y]]
        back[y] = best_offset
    if np.max(dp[-1]) < -1e8:
        return None
    path = np.zeros(h, np.float32)
    path[-1] = int(np.argmax(dp[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] - back[y, int(path[y])]
    if np.any(~allowed[np.arange(h), np.clip(path.astype(int), 0, w - 1)]):
        return None
    return path


def reconstruct(path, score, artifact):
    h, w = score.shape
    rows = np.arange(h)
    xi = np.clip(np.rint(path).astype(int), 0, w - 1)
    signal = score[rows, xi]
    threshold = max(.15, float(np.percentile(signal, 55)) * .65)
    supported = (signal >= threshold) & (artifact[rows, xi] == 0)
    supported = median_filter(supported.astype(np.uint8), size=9) > 0
    changes = np.diff(np.r_[False, supported, False].astype(int))
    for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        if b - a < 7:
            supported[a:b] = False
    anchors = np.flatnonzero(supported)
    if len(anchors) < 12:
        return None
    valid = (rows >= anchors[0]) & (rows <= anchors[-1])
    x = np.full(h, np.nan)
    x[valid] = PchipInterpolator(anchors, path[anchors])(rows[valid])
    x[valid] = gaussian_filter1d(x[valid], 2)
    return {'x': x, 'valid': valid, 'supported': supported, 'path': path}


def detect_non_crossing(score, artifact, maximum=7, spacing=8):
    h, w = score.shape
    found = []
    fence = np.full(h, -spacing - 1, dtype=float)
    for _ in range(maximum):
        working = score.copy()
        for y in range(h):
            start = max(0, int(np.ceil(fence[y] + spacing)))
            if start < w:
                distance = np.arange(w - start)
                working[y, start:] *= .68 + .32 * np.exp(-distance / 90.0)
        path = trace_with_fence(working, fence, spacing=spacing)
        if path is None:
            break
        item = reconstruct(path, score, artifact)
        fence = path.astype(float)
        if item is not None:
            found.append(item)
    for i, item in enumerate(found):
        if i:
            safe = np.isfinite(item['x']) & (item['x'] >= found[i - 1]['path'] + spacing * .5)
            item['valid'] &= safe
            item['supported'] &= item['valid']
        item['name'] = f'Boundary {i + 1}'
    return found


def detect_sensitive_segments(clean, artifact, primary, maximum=18):
    """Independent detector: finds only local segments and never edits main lines."""
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    enhanced = cv2.GaussianBlur(clahe, (0, 0), 1.1)
    edges = cv2.Canny(enhanced, 18, 55, L2gradient=True)
    edges[cv2.dilate(artifact, np.ones((7, 7), np.uint8)) > 0] = 0
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 1), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(edges, 8)
    candidates = []
    for label in range(1, count):
        left, top, width, height, area = [int(v) for v in stats[label]]
        if height < max(28, int(h * .055)) or area < 24:
            continue
        if width > max(26, int(height * .32)):
            continue
        ys, xs = np.where(labels[top:top + height, left:left + width] == label)
        ys = ys + top
        xs = xs + left
        if len(ys) < 24:
            continue
        y_unique = np.unique(ys)
        if len(y_unique) < 22:
            continue
        med_x = np.array([np.median(xs[ys == y]) for y in y_unique])
        if np.max(np.abs(np.diff(med_x))) > 9:
            continue
        x = np.full(h, np.nan)
        supported = np.zeros(h, dtype=bool)
        x[y_unique] = med_x
        supported[y_unique] = True
        for ya, yb in zip(y_unique[:-1], y_unique[1:]):
            if 1 < yb - ya <= 4:
                x[ya + 1:yb] = np.linspace(x[ya], x[yb], yb - ya + 1)[1:-1]
        valid = np.isfinite(x)
        if valid.sum() < 22:
            continue
        duplicate = False
        for old in primary:
            overlap = valid & old['valid'] & np.isfinite(old['x'])
            if overlap.sum() >= min(20, int(valid.sum() * .5)):
                if np.nanmedian(np.abs(x[overlap] - old['x'][overlap])) < 9:
                    duplicate = True
                    break
        if duplicate:
            continue
        candidates.append({'x': x, 'valid': valid, 'supported': supported,
                           'length': int(valid.sum()), 'center': float(np.nanmedian(x))})
    accepted = []
    for item in sorted(candidates, key=lambda c: c['length'], reverse=True):
        duplicate = False
        for old in accepted:
            overlap = item['valid'] & old['valid']
            if overlap.sum() > min(15, item['length'] * .35):
                if np.nanmedian(np.abs(item['x'][overlap] - old['x'][overlap])) < 10:
                    duplicate = True
                    break
        if not duplicate:
            accepted.append(item)
        if len(accepted) >= maximum:
            break
    accepted.sort(key=lambda c: c['center'])
    for i, item in enumerate(accepted, 1):
        item['name'] = f'Fine {i}'
    return accepted


def plot_boundaries(clean, found, selected):
    h, w = clean.shape[:2]
    fig = go.Figure(go.Image(z=clean))
    colors = ['#00D8FF', '#FFE000', '#00EA73', '#FF3A90', '#A269FF', '#FF9200', '#FFFFFF']
    for i, b in enumerate(found):
        fine = b['name'].startswith('Fine')
        color = '#E040FB' if fine else colors[i % len(colors)]
        for supported, dash in [(True, 'solid'), (False, 'dash')]:
            active = b['valid'] & np.isfinite(b['x']) & (b['supported'] == supported)
            changes = np.diff(np.r_[False, active, False].astype(int))
            for a, e in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
                if e - a > 1:
                    fig.add_trace(go.Scatter(x=b['x'][a:e], y=np.arange(a, e), mode='lines',
                        line=dict(color=color, width=3 if b['name'] in selected else (1.5 if fine else 2), dash=dash),
                        showlegend=False, hoverinfo='skip'))
        rows = np.flatnonzero(b['valid'])
        if len(rows):
            y = int(rows[min(len(rows) - 1, 10 + (i % 5) * 8)])
            fig.add_annotation(x=float(b['x'][y]), y=y,
                text=b['name'].replace('Boundary ', '').replace('Fine ', 'F'),
                showarrow=False, bgcolor=color, font=dict(color='black', size=12))
    fig.update_layout(height=690, title='Main lines: colored | Fine segments: purple | Dashed: interpolated',
                      margin=dict(l=5, r=5, t=35, b=5))
    fig.update_xaxes(visible=False, range=[0, w])
    fig.update_yaxes(visible=False, range=[h, 0], scaleanchor='x', scaleratio=1)
    return fig


uploaded = st.file_uploader('Upload sclera image or montage', type=['png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'])
if uploaded is None:
    st.stop()
try:
    panel = crop_panel(load_image(uploaded))
    cleaned, artifact = clean_artifacts(panel)
    score = gradient_score(cleaned, artifact)
    primary = detect_non_crossing(score, artifact)
    fine = detect_sensitive_segments(cleaned, artifact, primary)
    boundaries = primary + fine
except Exception as exc:
    st.error(f'Processing failed: {exc}')
    st.stop()
with st.expander('Inspect guideline removal', expanded=True):
    c1, c2, c3 = st.columns(3)
    c1.image(panel, caption='Original panel', use_container_width=True)
    c2.image(cleaned, caption='Cleaned image', use_container_width=True)
    c3.image(artifact, caption='Mask: white = removed', use_container_width=True)
st.caption(f'Main boundaries: {len(primary)} | Additional fine segments: {len(fine)}. Fine segments are not extended through missing tissue.')
if len(boundaries) < 2:
    st.warning('Not enough boundary candidates. Inspect the cleaned image and mask.')
    st.stop()
options = [b['name'] for b in boundaries]
c1, c2 = st.columns(2)
with c1:
    a_name = st.selectbox('Boundary A', options, index=0)
with c2:
    b_name = st.selectbox('Boundary B', options, index=1)
st.plotly_chart(plot_boundaries(cleaned, boundaries, {a_name, b_name}), use_container_width=True)
if a_name == b_name:
    st.warning('Select two different boundaries.')
    st.stop()
a = boundaries[options.index(a_name)]
b = boundaries[options.index(b_name)]
separation = np.abs(b['x'] - a['x'])
valid = a['valid'] & b['valid'] & np.isfinite(separation) & (separation >= 3)
supported = valid & a['supported'] & b['supported']
if valid.sum() < 10:
    st.warning('Selected segments do not overlap sufficiently. Choose longer segments or main boundaries.')
    st.stop()
cal = st.number_input('Calibration (µm/pixel; 0 = pixels)', min_value=0.0, value=0.0, step=.1, format='%.4f')
scale = cal if cal > 0 else 1.0
unit = 'µm' if cal > 0 else 'pixels'
rows = np.flatnonzero(valid)
values = separation[valid] * scale
measured = separation[supported] * scale

def describe(data):
    if len(data) == 0:
        return 'Not available'
    sd = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0
    return f'{np.mean(data):.1f} ± {sd:.1f} {unit}'

c1, c2, c3 = st.columns(3)
c1.metric('Full profile mean ± SD', describe(values))
c2.metric('Image-supported mean ± SD', describe(measured))
c3.metric('Positions with interpolation', f'{100 * (1 - supported[valid].mean()):.1f}%')
fig = go.Figure(go.Scatter(x=rows, y=values, mode='lines', name='Thickness'))
fig.add_hline(y=float(np.mean(values)), line_dash='dash', line_color='red')
fig.update_layout(title='Thickness profile', xaxis_title='Vertical image position (pixels)',
                  yaxis_title=f'Thickness ({unit})', height=380, margin=dict(l=40, r=20, t=45, b=40))
st.plotly_chart(fig, use_container_width=True)
results = pd.DataFrame({'row_pixel': rows, 'boundary_A_x_pixel': a['x'][valid],
                        'boundary_B_x_pixel': b['x'][valid], 'thickness': values,
                        'unit': unit, 'both_image_supported': supported[valid]})
st.download_button('Download measurements CSV', results.to_csv(index=False).encode('utf-8'),
                   file_name='sclera_thickness.csv', mime='text/csv')
st.caption('Main boundaries are unchanged. Fine segments are independent candidates, not forced continuations. Verify the overlay before using measurements.')
