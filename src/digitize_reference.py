"""Digitize the three Fig. 2 inset curves from the bundled article PDF.

Only validation reference data are extracted. Pixels never feed the theory
solver. Requires pymupdf and Pillow in addition to the core scipy stack.
Calibration is from the visible inset axes (nu ticks 0.2,0.4,0.6,0.8 and
concurrence ticks 0.810,...,0.830); extracted pixel paths and calibrated values
are written to results/reference_fig2_inset_digitized.csv.
"""
from __future__ import annotations
import csv,glob,os
import fitz
import numpy as np
from PIL import Image
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF=glob.glob(os.path.join(ROOT,'*.pdf'))[0]
OUT=os.path.join(ROOT,'results','reference_fig2_inset_digitized.csv')
# Figure 2 is on PDF page 3 (zero-based index 2). Render at 2x for the pixel
# trace; fixed chart pixel bounds are documented so extraction is repeatable.
page=fitz.open(PDF)[2]
pix=page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False)
image=np.asarray(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
# Inner plot bounds in the rendered PDF image; tick-calibrated linear axes.
x0,x1=837.5,1044.0
y_at_083,y_at_0805=166.0,283.5
# Color masks match the three line/marker colors in the inset: red/orange,
# ochre, and blue-green. The legend overlays part of the graph; it is excluded.
R,G,B=[image[:,:,i].astype(int) for i in range(3)]
masks={
 'kFr_1.005':(R>140)&(R-G>50)&(G<170)&(B<130),
 'kFr_1.000':(R>150)&(G>80)&(G-B>20)&(R-G>15)&(B<150),
 'kFr_0.995':(R<140)&(G>65)&(B>65)&(G-R>15)&(np.abs(G-B)<55),
}
# Cover only inset data area and remove the legend patch (x 945..1025,
# y 171..215 in full-page 2x pixels). Curves obscured by the legend are omitted.
Y,X=np.indices(R.shape)
inside=(X>=840)&(X<=1042)&(Y>=166)&(Y<=283)
legend=(X>=910)&(X<=1032)&(Y>=164)&(Y<=220)
rows=[]
for label,mask in masks.items():
    yy,xx=np.where(mask&inside&~legend)
    # Median color-pixel center in each one-pixel x column; this suppresses
    # marker thickness while retaining the plotted line. Keep the extracted
    # coordinate and calibrated value for auditability.
    for x in np.unique(xx):
        ys=yy[xx==x]
        if len(ys)<1:continue
        y=float(np.median(ys))
        nu=(float(x)-x0)/(x1-x0)
        C=.830-(y-y_at_083)*(.830-.805)/(y_at_0805-y_at_083)
        if 0<=nu<=1 and .805<=C<=.830:
            rows.append([label,nu,C,int(x),y,'PDF pixel color mask; axis-linear calibration'])
os.makedirs(os.path.dirname(OUT),exist_ok=True)
with open(OUT,'w',newline='') as f:
    w=csv.writer(f);w.writerow(['curve','nu','C_digitized','pixel_x','pixel_y','method']);w.writerows(rows)
print(f'Wrote {len(rows)} digitized points to {OUT}')
for label in masks:
    part=[x for x in rows if x[0]==label]
    print(label,len(part), 'nu range', (min(x[1] for x in part),max(x[1] for x in part)) if part else None)
