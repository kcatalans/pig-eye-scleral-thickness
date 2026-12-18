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
st.caption('Clean guidelines, trace non-crossing boundaries, select two, and measure thickness.')


def load_image(upload):
    return np.asarray(ImageOps.exif_transpose(Image.open(upload)).convert('RGB'))


def crop_panel(rgb):
    h, w = rgb.shape[:2]
    if h < 750 or w < 750:
        return rgb.copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    def separator(profile):
        n = len(profile)
        sm = gaussian_filter1d(profile.astype(float), 2)
        a, b = int(n * .45), int(n * .70)
        pos = a + int(np.argmin(sm[a:b]))
        return pos if sm[pos] < .45 * np.median(sm) else n // 2
    return rgb[:separator(gray.mean(axis=1)), :separator(gray.mean(axis=0))].copy()


def clean_artifacts(panel):
    gray = cv2.cvtColor(panel, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mask = np.zeros((h, w), np.uint8)
    # Detect long, nearly straight bright guide lines, including lines broken by tissue.
    edges = cv2.Canny(gray, 90, 190)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=65,
                            minLineLength=max(55, int(min(h, w) * .20)), maxLineGap=28)
    if lines is not None:

        # Normalize OpenCV output to one row per line.
        lines = np.asarray(lines).reshape(-1, 4)
    
        for line in lines:
            x1, y1, x2, y2 = map(int, line)
                dx, dy = abs(x2-x1), abs(y2-y1)
                # A straight guideline must be near-horizontal or near-vertical.
                if dx > .24*w and dy <= 3:
                    yy = int(round((y1+y2)/2))
                    # Confirm thin bright center against adjacent background at several points.
                    sample_x = np.linspace(max(3,min(x1,x2)), min(w-4,max(x1,x2)), 25).astype(int)
                    if len(sample_x) and 3 <= yy < h-3:
                        contrast = gray[yy,sample_x].astype(float) - .5*(gray[yy-3,sample_x].astype(float)+gray[yy+3,sample_x].astype(float))
                        if np.percentile(contrast, 60) > 18:
                            cv2.line(mask, (0,yy), (w-1,yy), 255, 3)
                elif dy > .35*h and dx <= 3:
                    xx = int(round((x1+x2)/2))
                    sample_y = np.linspace(max(3,min(y1,y2)), min(h-4,max(y1,y2)), 25).astype(int)
                    if len(sample_y) and 3 <= xx < w-3:
                        contrast = gray[sample_y,xx].astype(float) - .5*(gray[sample_y,xx-3].astype(float)+gray[sample_y,xx+3].astype(float))
                        if np.percentile(contrast, 60) > 18:
                            cv2.line(mask, (xx,0), (xx,h-1), 255, 3)
    # Also find faint thin lines by row/column statistics. Only mask narrow peaks.
    for axis in (0, 1):
        profile = gray.astype(float).mean(axis=axis)
        baseline = median_filter(profile, size=17)
        contrast = profile-baseline
        indices = np.flatnonzero(contrast > 10)
        for idx in indices:
            if idx < 5 or idx >= len(profile)-5:
                continue
            if axis == 0:
                cv2.line(mask, (int(idx),0), (int(idx),h-1), 255, 2)
            else:
                cv2.line(mask, (0,int(idx)), (w-1,int(idx)), 255, 2)
    # Mask outside border to keep it from being selected as a boundary.
    border = max(4, int(min(h,w)*.012))
    mask[:border,:] = 255
    mask[-border:,:] = 255
    mask[:,:border] = 255
    mask[:,-border:] = 255
    mask = cv2.dilate(mask, np.ones((3,3),np.uint8), iterations=1)
    return cv2.inpaint(panel, mask, 3, cv2.INPAINT_TELEA), mask


def gradient_score(clean, mask):
    gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    smooth = cv2.GaussianBlur(enhanced, (0,0), 1.7)
    grad = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3))
    grad = cv2.GaussianBlur(grad, (0,0), 1.3)
    grad = np.clip(grad/max(float(np.percentile(grad,99)),1e-6),0,1)
    grad[mask>0] = 0
    return grad


def trace_with_fence(score, fence=None, spacing=8, max_step=5, penalty=.10):
    """DP path constrained to the right of the previous boundary at EVERY row."""
    h,w = score.shape
    allowed = np.ones((h,w),bool)
    if fence is not None:
        for y in range(h):
            if np.isfinite(fence[y]):
                allowed[y,:min(w,max(0,int(np.ceil(fence[y]+spacing))))] = False
    margin = max(5,int(w*.02))
    allowed[:,:margin] = False
    allowed[:,-margin:] = False
    dp = np.full((h,w),-1e9,np.float32)
    back = np.zeros((h,w),np.int8)
    dp[0,allowed[0]] = score[0,allowed[0]]
    xs = np.arange(w)
    for y in range(1,h):
        best = np.full(w,-1e9,np.float32)
        offset_best = np.zeros(w,np.int8)
        for offset in range(-max_step,max_step+1):
            source = xs-offset
            good = (source>=0)&(source<w)
            candidate = np.full(w,-1e9,np.float32)
            candidate[good] = dp[y-1,source[good]]-penalty*abs(offset)**1.5
            better = candidate>best
            best[better] = candidate[better]
            offset_best[better] = offset
        dp[y,allowed[y]] = score[y,allowed[y]]+best[allowed[y]]
        back[y] = offset_best
    if np.max(dp[-1]) < -1e8:
        return None
    path = np.zeros(h,np.float32)
    path[-1] = int(np.argmax(dp[-1]))
    for y in range(h-1,0,-1):
        path[y-1] = path[y]-back[y,int(path[y])]
    if np.any(~allowed[np.arange(h),np.clip(path.astype(int),0,w-1)]):
        return None
    return path


def reconstruct(path, score, artifact):
    h,w = score.shape
    rows = np.arange(h)
    xi = np.clip(np.rint(path).astype(int),0,w-1)
    signal = score[rows,xi]
    threshold = max(.15,float(np.percentile(signal,55))*.65)
    supported = (signal>=threshold)&(artifact[rows,xi]==0)
    supported = median_filter(supported.astype(np.uint8),size=9)>0
    changes = np.diff(np.r_[False,supported,False].astype(int))
    for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        if b-a<7:
            supported[a:b]=False
    anchors = np.flatnonzero(supported)
    if len(anchors)<12:
        return None
    valid = (rows>=anchors[0])&(rows<=anchors[-1])
    x = np.full(h,np.nan)
    x[valid] = PchipInterpolator(anchors,path[anchors])(rows[valid])
    x[valid] = gaussian_filter1d(x[valid],2)
    return {'x':x,'valid':valid,'supported':supported}


def detect_non_crossing(score, artifact, maximum=7, spacing=8):
    """Find boundaries from left to right, using each path as a hard fence.
    The fence uses the full tracked path, including rows with weak contrast.
    """
    h,w = score.shape
    # Find a series of candidates; each successive candidate must stay to the right.
    # Initial left-to-right seeding uses a left-side search window.
    found=[]
    fence = np.full(h,-spacing-1,dtype=float)
    for _ in range(maximum):
        # Encourage earliest plausible boundary on the right of the fence.
        working = score.copy()
        for y in range(h):
            start = max(0,int(np.ceil(fence[y]+spacing)))
            if start < w:
                distance = np.arange(w-start)
                working[y,start:] *= (0.68+0.32*np.exp(-distance/90.0))
        path = trace_with_fence(working,fence,spacing=spacing)
        if path is None:
            break
        item = reconstruct(path,score,artifact)
        # Update the fence even if candidate is too weak: never allow a later path to cross it.
        fence = path.astype(float)
        if item is not None:
            item['path'] = path
            found.append(item)
    # Check all reconstructed tracks against the hard fences and keep only safe rows.
    for i,item in enumerate(found):
        if i:
            left = found[i-1]['path']
            safe = np.isfinite(item['x']) & (item['x'] >= left+spacing*.5)
            item['valid'] &= safe
            item['supported'] &= item['valid']
        item['name'] = f'Boundary {i+1}'
    return found


def plot_boundaries(clean, found, selected):
    h,w = clean.shape[:2]
    fig = go.Figure(go.Image(z=clean))
    colors = ['#00D8FF','#FFE000','#00EA73','#FF3A90','#A269FF','#FF9200','#FFFFFF']
    for i,b in enumerate(found):
        color = colors[i%len(colors)]
        for supported,dash in [(True,'solid'),(False,'dash')]:
            active = b['valid']&np.isfinite(b['x'])&(b['supported']==supported)
            changes = np.diff(np.r_[False,active,False].astype(int))
            for a,e in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
                if e-a>1:
                    fig.add_trace(go.Scatter(x=b['x'][a:e],y=np.arange(a,e),mode='lines',
                        line=dict(color=color,width=4 if b['name'] in selected else 2,dash=dash),showlegend=False,hoverinfo='skip'))
        rows = np.flatnonzero(b['valid'])
        if len(rows):
            y=int(rows[min(len(rows)-1,10+i*8)])
            fig.add_annotation(x=float(b['x'][y]),y=y,text=str(i+1),showarrow=False,
                               bgcolor=color,font=dict(color='black',size=12))
    fig.update_layout(height=690,title='Solid: image-supported | Dashed: interpolated',margin=dict(l=5,r=5,t=35,b=5))
    fig.update_xaxes(visible=False,range=[0,w])
    fig.update_yaxes(visible=False,range=[h,0],scaleanchor='x',scaleratio=1)
    return fig


uploaded = st.file_uploader('Upload sclera image or montage',type=['png','jpg','jpeg','tif','tiff','bmp'])
if uploaded is None:
    st.stop()
try:
    panel = crop_panel(load_image(uploaded))
    cleaned, artifact = clean_artifacts(panel)
    score = gradient_score(cleaned,artifact)
    boundaries = detect_non_crossing(score,artifact)
except Exception as exc:
    st.error(f'Processing failed: {exc}')
    st.stop()

with st.expander('Inspect guideline removal',expanded=True):
    c1,c2,c3=st.columns(3)
    c1.image(panel,caption='Original panel',use_container_width=True)
    c2.image(cleaned,caption='Cleaned image',use_container_width=True)
    c3.image(artifact,caption='Mask: white = removed',use_container_width=True)
if len(boundaries)<2:
    st.warning('Not enough boundary candidates. Inspect the cleaned image and mask.')
    st.stop()
options=[b['name'] for b in boundaries]
c1,c2=st.columns(2)
with c1:
    a_name=st.selectbox('Boundary A',options,index=0)
with c2:
    b_name=st.selectbox('Boundary B',options,index=1)
st.plotly_chart(plot_boundaries(cleaned,boundaries,{a_name,b_name}),use_container_width=True)
if a_name==b_name:
    st.warning('Select two different boundaries.')
    st.stop()
a=boundaries[options.index(a_name)]
b=boundaries[options.index(b_name)]
separation=np.abs(b['x']-a['x'])
valid=a['valid']&b['valid']&np.isfinite(separation)&(separation>=3)
supported=valid&a['supported']&b['supported']
if valid.sum()<10:
    st.warning('No sufficiently long shared region between these boundaries.')
    st.stop()
cal=st.number_input('Calibration (µm/pixel; 0 = pixels)',min_value=0.0,value=0.0,step=.1,format='%.4f')
scale=cal if cal>0 else 1.0
unit='µm' if cal>0 else 'pixels'
rows=np.flatnonzero(valid)
values=separation[valid]*scale
measured=separation[supported]*scale

def describe(values):
    if not len(values):
        return 'Not available'
    sd=float(np.std(values,ddof=1)) if len(values)>1 else 0.0
    return f'{np.mean(values):.1f} ± {sd:.1f} {unit}'

c1,c2,c3=st.columns(3)
c1.metric('Full profile mean ± SD',describe(values))
c2.metric('Image-supported mean ± SD',describe(measured))
c3.metric('Positions with interpolation',f'{100*(1-supported[valid].mean()):.1f}%')
fig=go.Figure(go.Scatter(x=rows,y=values,mode='lines',name='Thickness'))
fig.add_hline(y=float(np.mean(values)),line_dash='dash',line_color='red')
fig.update_layout(title='Thickness profile',xaxis_title='Vertical image position (pixels)',yaxis_title=f'Thickness ({unit})',height=380,margin=dict(l=40,r=20,t=45,b=40))
st.plotly_chart(fig,use_container_width=True)
results=pd.DataFrame({'row_pixel':rows,'boundary_A_x_pixel':a['x'][valid],
                      'boundary_B_x_pixel':b['x'][valid],'thickness':values,'unit':unit,
                      'both_image_supported':supported[valid]})
st.download_button('Download measurements CSV',results.to_csv(index=False).encode('utf-8'),file_name='sclera_thickness.csv',mime='text/csv')
st.caption('Non-crossing is enforced during tracing. Candidate lines are not guaranteed to be anatomical boundaries; inspect the overlay and cleaning mask.')
