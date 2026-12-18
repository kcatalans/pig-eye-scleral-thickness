import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

st.set_page_config(page_title='Sclera thickness', layout='wide')
st.title('Sclera thickness analysis')
st.caption('Primary boundary tracking is preserved. Localized secondary candidates are shown separately.')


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


def detect_primary(score, artifact, maximum=7, spacing=8):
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


def sensitive_score(clean, mask):
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8)).apply(gray)
    maps = []
    for sigma in (1.5, 3.5):
        blurred = cv2.GaussianBlur(clahe, (0, 0), sigma)
        gradient = np.abs(cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3))
        gradient = cv2.GaussianBlur(gradient, (0, 0), 1.0)
        maps.append(np.clip(gradient / max(float(np.percentile(gradient, 99)), 1e-6), 0, 1))
    result = .55 * maps[0] + .45 * maps[1]
    result[cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0] = 0
    return result


def local_track(score, center, half_width=13, max_step=2, penalty=.12):
    """Local tracking inside a narrow marker corridor, not global edge chasing."""
    h, w = score.shape
    x0 = max(0, int(round(center)) - half_width)
    x1 = min(w, int(round(center)) + half_width + 1)
    band = score[:, x0:x1]
    if band.shape[1] < 5:
        return None
    width = band.shape[1]
    xs = np.arange(width)
    dp = np.empty((h, width), np.float32)
    back = np.zeros((h, width), np.int8)
    anchor = int(np.clip(round(center) - x0, 0, width - 1))
    dp[0] = band[0] - .025 * np.abs(xs - anchor)
    for y in range(1, h):
        best = np.full(width, -1e9, np.float32)
        steps = np.zeros(width, np.int8)
        for offset in range(-max_step, max_step + 1):
            source = xs - offset
            ok = (source >= 0) & (source < width)
            candidate = np.full(width, -1e9, np.float32)
            candidate[ok] = dp[y - 1, source[ok]] - penalty * abs(offset) ** 1.5
            better = candidate > best
            best[better] = candidate[better]
            steps[better] = offset
        dp[y] = best + band[y] - .025 * np.abs(xs - anchor)
        back[y] = steps
    path = np.empty(h, np.float32)
    path[-1] = int(np.argmax(dp[-1]))
    for y in range(h - 1, 0, -1):
        path[y - 1] = path[y] - back[y, int(path[y])]
    return path + x0


def detect_secondary(clean, mask, primary, maximum=12):
    score = sensitive_score(clean, mask)
    h, w = score.shape
    # Find persistent faint interface markers across a central reference window.
    top, bottom = int(h * .12), int(h * .88)
    profile = .6 * np.median(score[top:bottom], axis=0) + .4 * np.mean(score[top:bottom], axis=0)
    profile = gaussian_filter1d(profile, 3)
    margin = max(8, int(w * .025))
    profile[:margin] = 0
    profile[-margin:] = 0
    peaks, _ = find_peaks(profile, distance=max(10, int(w * .025)), prominence=max(.012, float(np.max(profile)) * .065))
    seeds = sorted(peaks, key=lambda x: profile[x], reverse=True)
    found = []
    for seed in seeds:
        if len(found) >= maximum:
            break
        path = local_track(score, int(seed))
        if path is None:
            continue
        rows = np.arange(h)
        indices = np.clip(np.rint(path).astype(int), 0, w - 1)
        local_strength = score[rows, indices]
        threshold = max(.15, float(np.percentile(local_strength, 65)) * .7)
        supported = (local_strength > threshold) & (mask[rows, indices] == 0)
        supported = median_filter(supported.astype(np.uint8), size=7) > 0
        # Require sustained evidence. Long missing sections remain absent.
        transitions = np.diff(np.r_[False, supported, False].astype(int))
        for a, b in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
            if b - a < 12:
                supported[a:b] = False
        if supported.sum() < max(45, int(h * .15)):
            continue
        x = np.full(h, np.nan)
        x[supported] = path[supported]
        anchors = np.flatnonzero(supported)
        for a, b in zip(anchors[:-1], anchors[1:]):
            if 1 < b - a <= 45:
                x[a + 1:b] = np.linspace(x[a], x[b], b - a + 1)[1:-1]
        valid = np.isfinite(x)
        if valid.sum() < max(50, int(h * .2)):
            continue
        # Reject candidates duplicating main or other secondary tracks.
        duplicate = False
        for old in primary + found:
            overlap = valid & old['valid'] & np.isfinite(old['x'])
            if overlap.sum() >= 25 and np.nanmedian(np.abs(x[overlap] - old['x'][overlap])) < 12:
                duplicate = True
                break
        if duplicate:
            continue
        # Reject secondary lines crossing a primary interface where both exist.
        crossing = False
        for old in primary:
            overlap = valid & old['valid'] & np.isfinite(old['x'])
            if overlap.sum() >= 15:
                diff = x[overlap] - old['x'][overlap]
                if np.any(diff < -4) and np.any(diff > 4):
                    crossing = True
                    break
        if crossing:
            continue
        found.append({'x': x, 'valid': valid, 'supported': supported, 'center': float(np.nanmedian(x))})
    found.sort(key=lambda t: t['center'])
    for i, item in enumerate(found, 1):
        item['name'] = f'Fine {i}'
    return found


def plot_boundaries(rgb, tracks, selected):
    h, w = rgb.shape[:2]
    fig = go.Figure(go.Image(z=rgb))
    colors = ['#00D8FF', '#FFE000', '#00E676', '#FF4081', '#B388FF', '#FF9100', '#FFFFFF']
    for i, track in enumerate(tracks):
        fine = track['name'].startswith('Fine')
        color = '#E040FB' if fine else colors[i % len(colors)]
        for state, dash in [(True, 'solid'), (False, 'dot')]:
            active = track['valid'] & np.isfinite(track['x']) & (track['supported'] == state)
            transitions = np.diff(np.r_[False, active, False].astype(int))
            for a, b in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
                if b - a < 2:
                    continue
                fig.add_trace(go.Scatter(x=track['x'][a:b], y=np.arange(a, b), mode='lines',
                    line=dict(color=color, dash=dash, width=3 if track['name'] in selected else (1.5 if fine else 2)),
                    showlegend=False, hoverinfo='skip'))
        rows = np.flatnonzero(track['valid'])
        if len(rows):
            y = int(rows[min(8, len(rows) - 1)])
            fig.add_annotation(x=float(track['x'][y]), y=y,
                text=track['name'].replace('Boundary ', '').replace('Fine ', 'F'),
                showarrow=False, bgcolor=color, font=dict(color='black', size=12))
    fig.update_layout(height=690, title='Main boundaries: colored | Fine candidates: purple | Dotted: interpolated',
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
    primary = detect_primary(gradient_score(cleaned, artifact), artifact)
    secondary = detect_secondary(cleaned, artifact, primary)
    tracks = primary + secondary
except Exception as exc:
    st.error(f'Processing failed: {exc}')
    st.stop()
with st.expander('Inspect guideline removal', expanded=True):
    a, b, c = st.columns(3)
    a.image(panel, caption='Original panel', use_container_width=True)
    b.image(cleaned, caption='Cleaned image', use_container_width=True)
    c.image(artifact, caption='Mask: white = removed', use_container_width=True)
st.caption(f'{len(primary)} original main boundaries; {len(secondary)} additional marker-guided candidates.')
if len(tracks) < 2:
    st.warning('Fewer than two candidate boundaries were found.')
    st.stop()
names = [t['name'] for t in tracks]
a, b = st.columns(2)
with a:
    first = st.selectbox('Boundary A', names, index=0)
with b:
    second = st.selectbox('Boundary B', names, index=1)
st.plotly_chart(plot_boundaries(cleaned, tracks, {first, second}), use_container_width=True)
if first == second:
    st.warning('Choose different boundaries.')
    st.stop()
left = tracks[names.index(first)]
right = tracks[names.index(second)]
difference = right['x'] - left['x']
valid = left['valid'] & right['valid'] & np.isfinite(difference) & (np.abs(difference) >= 4)
# Do not use rows where the selected curves have reversed their relative order.
expected = np.sign(np.nanmedian(difference[valid])) if np.any(valid) else 0
valid &= difference * expected > 0
supported = valid & left['supported'] & right['supported']
if valid.sum() < 10:
    st.warning('Selected boundaries do not overlap sufficiently for thickness measurement.')
    st.stop()
cal = st.number_input('Calibration (µm/pixel; 0 = pixels)', min_value=0.0, value=0.0, step=.1, format='%.4f')
scale = cal if cal > 0 else 1.0
unit = 'µm' if cal > 0 else 'pixels'
rows = np.flatnonzero(valid)
values = np.abs(difference[valid]) * scale
measured = np.abs(difference[supported]) * scale

def describe(data):
    if len(data) == 0:
        return 'Not available'
    sd = float(np.std(data, ddof=1)) if len(data) > 1 else 0.0
    return f'{np.mean(data):.1f} ± {sd:.1f} {unit}'

c1, c2, c3 = st.columns(3)
c1.metric('Full mean ± SD', describe(values))
c2.metric('Image-supported mean ± SD', describe(measured))
c3.metric('Positions involving interpolation', f'{100 * (1 - supported[valid].mean()):.1f}%')
fig = go.Figure(go.Scatter(x=rows, y=values, mode='lines', name='Thickness'))
fig.add_hline(y=float(np.mean(values)), line_dash='dash', line_color='red')
fig.update_layout(title='Thickness profile', xaxis_title='Vertical image position (pixels)',
                  yaxis_title=f'Thickness ({unit})', height=380, margin=dict(l=40, r=20, t=45, b=40))
st.plotly_chart(fig, use_container_width=True)
results = pd.DataFrame({'row_pixel': rows, 'boundary_A_x_pixel': left['x'][valid],
                        'boundary_B_x_pixel': right['x'][valid], 'thickness': values,
                        'unit': unit, 'both_image_supported': supported[valid]})
st.download_button('Download thickness CSV', results.to_csv(index=False).encode('utf-8'),
                   file_name='sclera_thickness.csv', mime='text/csv')
st.caption('Main tracking is unchanged. Fine candidates are localized to narrow marker corridors and are not extrapolated through long missing regions.')
