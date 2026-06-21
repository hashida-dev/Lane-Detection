import cv2
import numpy as np

img = cv2.imread("sample_input.jpg")
img_gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
height,width = img_gray.shape
# マスク作成
ymin,ymax = int(height * 0.4),height
xmin,xmax = 0,width
mask = np.zeros_like(img_gray)
mask[ymin:ymax,xmin:xmax] = img_gray[ymin:ymax,xmin:xmax]

# ガウシアンフィルタによりノイズ除去
blr = cv2.GaussianBlur(mask,(3,3),0)
# エッジ検出,ROI
edge_img = cv2.Canny(blr,50,200)
roi_img = edge_img[ymin:ymax,xmin:xmax]
# 検出した点の中を直線として検出
lines = cv2.HoughLinesP(roi_img,1,np.pi/180,30,minLineLength=60,maxLineGap=30)
# 角度によって条件を絞り描画
for line in lines:
    x1,y1,x2,y2 = line[0]
    arg = abs(np.degrees(np.arctan2(y2-y1,x2-x1)))
    if(arg > 60):
        cv2.line(img,(x1+xmin,y1+ymin),(x2+xmin,y2+ymin),(0,255,0),3)

cv2.imwrite("sample_result.jpg",img)
cv2.imshow("Lane",img)
cv2.waitKey(0)
cv2.destroyAllWindows()