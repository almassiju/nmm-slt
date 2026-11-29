"""Render fig_arch.svg to vector PDF and PNG preview with Chromium (Playwright)."""
import os
from playwright.sync_api import sync_playwright
HERE = os.path.dirname(os.path.abspath(__file__))
svg = open(os.path.join(HERE, "fig_arch.svg")).read()
W, H = 2000, 800
html = f"""<html><head><style>@page{{size:{W}px {H}px;margin:0}} html,body{{margin:0;padding:0;background:#fff}}</style></head><body>{svg}</body></html>"""
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": W, "height": H}, device_scale_factor=1.5)
    pg.set_content(html); pg.wait_for_timeout(300)
    pg.screenshot(path=os.path.join(HERE, "fig_arch_preview.png"))
    pg.pdf(path=os.path.join(HERE, "fig_arch.pdf"), width=f"{W}px", height=f"{H}px",
           print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    b.close()
print("rendered fig_arch.pdf and fig_arch_preview.png")
