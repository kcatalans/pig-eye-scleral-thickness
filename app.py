import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator

st.set_page_config(page_title='Sclera thickness', layout='wide')
st.title('Sclera thickness: binary-gradient boundary detection')


def read_image(upload):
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


def remove_guides(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    mask = np.zeros_like(gray)
    edges = cv2.Canny(gray, 75, 175)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 65,
                            minLineLength=max(45, int(min(h, w) * .20)), maxLineGap=30)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            if abs(x2-x1) > .25*w and abs(y2-y1) <= 3:
                y = (y1+y2)//2
                if 4 <= y < h-4:
                    xx = np.linspace(max(4,min(x1,x2)), min(w-5,max(x1,x2)), 25).astype(int)
                    contrast = gray[y,xx].astype(float)-.5*(gray[y-4,xx].astype(float)+gray[y+4,xx].astype(float))
                    if np.percentile(contrast, 60)>16:
                        cv2.line(mask,(0,y),(w-1,y),255,4)
            if abs(y2-y1) > .32*h and abs(x2-x1) <= 3:
                x = (x1+x2)//2
                if 4 <= x < w-4:
                    yy = np.linspace(max(4,min(y1,y2)), min(h-5,max(y1,y2)), 25).astype(int)
                    contrast = gray[yy,x].astype(float)-.5*(gray[yy,x-4].astype(float)+gray[yy,x+4].astype(float))
                    if np.percentile(contrast, 60)>16:
                        cv2.line(mask,(x,0),(x,h-1),255,4)
    edge = max(4, int(min(h,w)*.012))
    mask[:edge] = 255
    mask[-edge:] = 255
    mask[:,:edge] = 255
    mask[:,-edge:] = 255
    mask = cv2.dilate(mask,np.ones((3,3),np.uint8))
    return cv2.inpaint(rgb,mask,3,cv2.INPAINT_TELEA),mask


def binary_edges(rgb,mask):
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.6,tileGridSize=(8,8)).apply(gray)
    blur = cv2.GaussianBlur(enhanced,(0,0),1.25)
    # Threshold the HORIZONTAL GRADIENT, not the raw intensity.
    gradient = np.abs(cv2.Sobel(blur,cv2.CV_32F,1,0,ksize=3))
    gradient = cv2.GaussianBlur(gradient,(0,0),1.0)
    valid = gradient[mask==0]
    threshold = max(7.0,float(np.percentile(valid,76))) if valid.size else 7.0
    binary = (gradient>=threshold).astype(np.uint8)*255
    binary[cv2.dilate(mask,np.ones((7,7),np.uint8))>0]=0
    # Join only very short vertical interruptions.
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,1),np.uint8))
    return binary,gradient


def extract_segments(binary,gradient):
    h,w=binary.shape
    count,labels,stats,_=cv2.connectedComponentsWithStats(binary,8)
    segments=[]
    for label in range(1,count):
        x0,y0,cw,ch,area=[int(v) for v in stats[label]]
        if ch<max(22,int(h*.045)) or area<20:
            continue
        if cw>max(30,int(ch*.45)):
            continue
        yy,xx=np.where(labels[y0:y0+ch,x0:x0+cw]==label)
        yy=yy+y0
        xx=xx+x0
        rows=np.unique(yy)
        if len(rows)<20:
            continue
        xs=np.array([np.median(xx[yy==row]) for row in rows],dtype=float)
        # Reject branched and sharply zig-zagging components.
        if np.percentile(np.abs(np.diff(xs)),95)>5:
            continue
        fit=np.polyfit(rows,xs,1)
        residual=float(np.median(np.abs(xs-np.polyval(fit,rows))))
        if residual>max(8,ch*.085):
            continue
        strength=float(np.mean(gradient[rows,np.clip(np.rint(xs).astype(int),0,w-1)]))
        segments.append({'y':rows,'x':xs,'slope':float(fit[0]),
                         'strength':strength,'start':int(rows[0]),'end':int(rows[-1])})
    return sorted(segments,key=lambda s:(s['start'],float(np.median(s['x']))))


def join_segments(segments,h,w):
    # Associate segments only if their end points and slopes agree.
    # No path is invented through an unrelated tissue interface.
    tracks=[]
    for seg in segments:
        choices=[]
        for i,track in enumerate(tracks):
            last=track[-1]
            gap=seg['start']-last['end']
            if gap < 1 or gap > min(110,int(h*.22)):
                continue
            predicted=last['x'][-1]+last['slope']*gap
            lateral=abs(predicted-seg['x'][0])
            if lateral>min(24,5+gap*.15):
                continue
            if abs(last['slope']-seg['slope'])>.40:
                continue
            # Prevent a link that would intersect any existing track segment.
            cost=lateral+gap*.025+abs(last['slope']-seg['slope'])*8
            choices.append((cost,i))
        if choices:
            _,index=min(choices)
            tracks[index].append(seg)
        else:
            tracks.append([seg])
    result=[]
    for track in tracks:
        observed=np.full(h,np.nan)
        for seg in track:
            observed[seg['y']]=seg['x']
        rows=np.flatnonzero(np.isfinite(observed))
        if len(rows)<30:
            continue
        x=np.full(h,np.nan)
        x[rows]=observed[rows]
        supported=np.isfinite(observed)
        # Interpolate only internal gaps, preserving dashed/solid classification.
        for a,b in zip(rows[:-1],rows[1:]):
            if 1<b-a<=min(110,int(h*.22)):
                x[a+1:b]=np.linspace(x[a],x[b],b-a+1)[1:-1]
        valid=np.isfinite(x)
        if valid.sum()<35:
            continue
        result.append({'x':x,'valid':valid,'supported':supported,
                       'center':float(np.nanmedian(x)),'length':int(supported.sum())})
    # Prefer long supported tracks. Reject tracks that cross any accepted track.
    accepted=[]
    for candidate in sorted(result,key=lambda t:t['length'],reverse=True):
        conflict=False
        for old in accepted:
            overlap=candidate['valid']&old['valid']
            if overlap.sum()<12:
                continue
            diff=candidate['x'][overlap]-old['x'][overlap]
            if np.nanmin(np.abs(diff))<4 or (np.any(diff<0) and np.any(diff>0)):
                conflict=True
                break
        if not conflict:
            accepted.append(candidate)
    accepted.sort(key=lambda t:t['center'])
    for i,track in enumerate(accepted,1):
        track['name']=f'Boundary {i}'
    return accepted


def plot_image(rgb,tracks,chosen):
    h,w=rgb.shape[:2]
    fig=go.Figure(go.Image(z=rgb))
    palette=['#00E5FF','#FFD600','#00E676','#FF4081','#B388FF','#FF9100','#FFFFFF']
    for i,track in enumerate(tracks):
        color=palette[i%len(palette)]
        for state,dash in [(True,'solid'),(False,'dot')]:
            active=track['valid']&(track['supported']==state)
            transitions=np.diff(np.r_[False,active,False].astype(int))
            for start,end in zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1)):
                if end-start<2:
                    continue
                fig.add_trace(go.Scatter(x=track['x'][start:end],y=np.arange(start,end),mode='lines',
                    line=dict(color=color,dash=dash,width=4 if track['name'] in chosen else 2),showlegend=False,hoverinfo='skip'))
        rows=np.flatnonzero(track['valid'])
        if len(rows):
            row=int(rows[min(8,len(rows)-1)])
            fig.add_annotation(x=float(track['x'][row]),y=row,text=str(i+1),showarrow=False,
                               bgcolor=color,font=dict(color='black',size=12))
    fig.update_layout(height=690,title='Solid: detected edge | Dotted: reconstructed gap',margin=dict(l=5,r=5,t=35,b=5))
    fig.update_xaxes(visible=False,range=[0,w])
    fig.update_yaxes(visible=False,range=[h,0],scaleanchor='x',scaleratio=1)
    return fig


uploaded=st.file_uploader('Upload sclera image or montage',type=['png','jpg','jpeg','tif','tiff','bmp'])
if uploaded is None:
    st.stop()
try:
    panel=crop_panel(read_image(uploaded))
    cleaned,mask=remove_guides(panel)
    binary,gradient=binary_edges(cleaned,mask)
    segments=extract_segments(binary,gradient)
    tracks=join_segments(segments,cleaned.shape[0],cleaned.shape[1])
except Exception as exc:
    st.error(f'Processing failed: {exc}')
    st.stop()
with st.expander('Check preprocessing and binarization',expanded=True):
    a,b,c,d=st.columns(4)
    a.image(panel,caption='Original',use_container_width=True)
    b.image(cleaned,caption='Guidelines removed',use_container_width=True)
    c.image(binary,caption='Binarized gradient edges',use_container_width=True)
    d.image(mask,caption='Artifact mask',use_container_width=True)
if len(tracks)<2:
    st.warning('Fewer than two non-crossing boundary candidates were found. The binary edge preview shows what was detected.')
    st.stop()
names=[t['name'] for t in tracks]
a,b=st.columns(2)
with a:
    first=st.selectbox('Boundary A',names,index=0)
with b:
    second=st.selectbox('Boundary B',names,index=1)
st.plotly_chart(plot_image(cleaned,tracks,{first,second}),use_container_width=True)
if first==second:
    st.warning('Choose different boundaries.')
    st.stop()
left=tracks[names.index(first)]
right=tracks[names.index(second)]
difference=right['x']-left['x']
valid=left['valid']&right['valid']&np.isfinite(difference)&(np.abs(difference)>=4)
# Reject rows where the selected boundaries have reversed their relative order.
expected=1 if left['center']<right['center'] else -1
valid &= difference*expected>0
if valid.sum()<10:
    st.warning('Selected boundaries have insufficient shared non-crossing coverage.')
    st.stop()
supported=valid&left['supported']&right['supported']
cal=st.number_input('Calibration (µm/pixel; 0 = pixels)',min_value=0.0,value=0.0,step=.1,format='%.4f')
unit='µm' if cal>0 else 'pixels'
scale=cal if cal>0 else 1.0
rows=np.flatnonzero(valid)
values=np.abs(difference[valid])*scale
measured=np.abs(difference[supported])*scale

def describe(v):
    if len(v)==0:
        return 'Not available'
    sd=float(np.std(v,ddof=1)) if len(v)>1 else 0.0
    return f'{np.mean(v):.1f} ± {sd:.1f} {unit}'

c1,c2,c3=st.columns(3)
c1.metric('Full mean ± SD',describe(values))
c2.metric('Detected-only mean ± SD',describe(measured))
c3.metric('Interpolated positions',f'{100*(1-supported[valid].mean()):.1f}%')
fig=go.Figure(go.Scatter(x=rows,y=values,mode='lines',name='Thickness'))
fig.add_hline(y=float(np.mean(values)),line_color='red',line_dash='dash')
fig.update_layout(title='Thickness profile',xaxis_title='Image row (pixels)',yaxis_title=f'Thickness ({unit})',
                  height=380,margin=dict(l=40,r=20,t=45,b=40))
st.plotly_chart(fig,use_container_width=True)
results=pd.DataFrame({'row_pixel':rows,'boundary_A_x_pixel':left['x'][valid],
                      'boundary_B_x_pixel':right['x'][valid], 'thickness':values,
                      'unit':unit,'both_detected':supported[valid]})
st.download_button('Download thickness CSV',results.to_csv(index=False).encode('utf-8'),
                   file_name='sclera_thickness.csv',mime='text/csv')
st.caption('Experimental method: binary gradient segmentation plus line-segment association. Dotted gaps are estimates; verify anatomical identity before using measurements.')
