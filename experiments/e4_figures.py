"""E4. 그림 한 장 안에서는 세 쌍에 같은 색 범위를 적용한다."""
from math import sqrt

from PIL import Image, ImageDraw
from .e1a_figures import font, INK, MUTED
from .E4 import STEPS, THRESHOLDS, PAIRS


def charts(folder, summary):
    folder.mkdir(parents=True, exist_ok=True)
    for key, title, unit in [
        ("final_inliers_mean", "Mean inlier count after refitting", "matches"),
        ("final_inliers_var", "Inlier count variance", "squared counts"),
        ("cp_mean_px_mean", "Mean check point error", "px"),
        ("cp_mean_px_var", "Variance of mean check point error", "px squared"),
        ("ransac_ms_mean", "Mean RANSAC time including refit", "ms"),
    ]:
        data = {(r["pair"], r["iterations"], r["threshold"]): r[key] for r in summary}
        peak = max((v for v in data.values() if v is not None), default=0) or 1
        image = Image.new("RGB", (1600, 735), "white")
        d = ImageDraw.Draw(image)
        d.text((56, 38), title, INK, font(43, True))
        statistic = "Sample variance (ddof = 1)" if key.endswith("var") else "Mean"
        d.text((58, 106), f"Set 1   /   {statistic} across 10 seeds   /   Units: {unit}",
               MUTED, font(25))
        d.text((44, 275), "Trials", INK, font(24, True), anchor="lm")
        for i, n in enumerate(STEPS):
            d.text((112, 352+111*i), str(n), INK, font(27, True), anchor="rm")
        for j, pair in enumerate(PAIRS):
            x = 150+484*j
            d.text((x+220, 204), "Frame "+pair, INK, font(31, True), anchor="mm")
            for k, t in enumerate(THRESHOLDS):
                a = x+148*k
                d.text((a+72, 275), f"{t} px", MUTED, font(25, True), anchor="mm")
                for i, n in enumerate(STEPS):
                    b = 301+111*i
                    v = data[pair,n,t]
                    level = sqrt((v or 0)/peak)
                    color = tuple(round(u+(w-u)*level) for u,w in zip((240,248,251),(7,74,112)))
                    d.rounded_rectangle((a,b,a+143,b+104), 7, color)
                    label = "N/A" if v is None else f"{v:,.3f}" if v<10000 else f"{v:.2e}"
                    d.text((a+72,b+52), label, "white" if level>.61 else INK,
                           font(23, True), anchor="mm")
        d.text((58, 672), "Rows: RANSAC iterations     /     Columns: inlier threshold     /     Darker cells indicate larger values (square-root color scale).",
               MUTED, font(22))
        image.save(folder/(key+".png"))
