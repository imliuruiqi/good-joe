"""Generate 1920x1080 GUI grounding benchmarks (standard + dense small-target UI)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent / "data"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_standard_ui(out_dir: Path) -> None:
    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), (243, 245, 249))
    draw = ImageDraw.Draw(img)

    f_title = _font(28)
    f_med = _font(20)
    f_sm = _font(16)

    # Top bar
    draw.rectangle([0, 0, w, 64], fill=(24, 30, 42))
    draw.text((28, 16), "Iris Studio - Project Settings", fill=(245, 247, 250), font=f_title)

    # Top-right close X button (40x40)
    close_box = [1860, 12, 1900, 52]
    draw.rounded_rectangle(close_box, radius=6, fill=(220, 53, 69))
    draw.text((1872, 16), "X", fill=(255, 255, 255), font=f_med)

    # Top search bar
    search_box = [680, 14, 1220, 50]
    draw.rounded_rectangle(
        search_box, radius=8, fill=(44, 52, 68), outline=(90, 104, 130), width=2
    )
    draw.text((698, 21), "Search settings...", fill=(165, 177, 194), font=f_sm)

    # Left sidebar
    draw.rectangle([0, 64, 280, h], fill=(255, 255, 255), outline=(220, 226, 235), width=1)
    sidebar_items = [
        ("General", 100, False),
        ("Appearance", 160, False),
        ("Network & Proxy", 220, True),
        ("Keyboard Shortcuts", 280, False),
        ("Extensions", 340, False),
    ]
    network_box: list[int] = []
    for label, y, active in sidebar_items:
        box = [16, y, 264, y + 46]
        if active:
            draw.rounded_rectangle(
                box, radius=8, fill=(232, 240, 254), outline=(26, 115, 232), width=2
            )
            network_box = box
        draw.text(
            (34, y + 11),
            label,
            fill=(26, 115, 232) if active else (55, 65, 81),
            font=f_med,
        )

    # Main card
    draw.rounded_rectangle(
        [340, 110, 1520, 860],
        radius=14,
        fill=(255, 255, 255),
        outline=(218, 224, 234),
        width=2,
    )
    draw.text((380, 142), "Proxy Configuration", fill=(17, 24, 39), font=f_title)

    # Tiny checkbox (26x26)
    cb_box = [380, 220, 406, 246]
    draw.rounded_rectangle(
        cb_box, radius=4, fill=(255, 255, 255), outline=(100, 116, 139), width=2
    )
    draw.text((420, 221), "Enable automatic proxy detection", fill=(31, 41, 55), font=f_med)

    # Text input
    draw.text((380, 290), "Proxy Server Host", fill=(75, 85, 99), font=f_sm)
    host_box = [380, 320, 920, 368]
    draw.rounded_rectangle(
        host_box, radius=6, fill=(249, 250, 251), outline=(156, 163, 175), width=2
    )
    draw.text((396, 333), "127.0.0.1:7890", fill=(17, 24, 39), font=f_med)

    # Dropdown
    draw.text((980, 290), "Protocol", fill=(75, 85, 99), font=f_sm)
    proto_box = [980, 320, 1260, 368]
    draw.rounded_rectangle(
        proto_box, radius=6, fill=(249, 250, 251), outline=(156, 163, 175), width=2
    )
    draw.text((996, 333), "SOCKS5", fill=(17, 24, 39), font=f_med)
    draw.text((1230, 333), "v", fill=(75, 85, 99), font=f_med)

    # Bottom action buttons
    save_box = [380, 760, 580, 816]
    draw.rounded_rectangle(save_box, radius=8, fill=(22, 163, 74))
    draw.text((420, 776), "Save Changes", fill=(255, 255, 255), font=f_med)

    reset_box = [610, 760, 790, 816]
    draw.rounded_rectangle(
        reset_box, radius=8, fill=(229, 231, 235), outline=(156, 163, 175), width=1
    )
    draw.text((645, 776), "Reset Default", fill=(31, 41, 55), font=f_med)

    delete_box = [1320, 760, 1480, 816]
    draw.rounded_rectangle(delete_box, radius=8, fill=(220, 38, 38))
    draw.text((1348, 776), "Clear Cache", fill=(255, 255, 255), font=f_med)

    targets: list[dict[str, Any]] = [
        {"name": "save_btn", "prompt": "the green Save Changes button", "box": save_box},
        {"name": "delete_btn", "prompt": "the red Clear Cache button", "box": delete_box},
        {"name": "close_x", "prompt": "the red X close button in the top right corner", "box": close_box},
        {"name": "search_bar", "prompt": "the Search settings input box at the top", "box": search_box},
        {"name": "checkbox", "prompt": "the checkbox next to Enable automatic proxy detection", "box": cb_box},
        {"name": "host_input", "prompt": "the Proxy Server Host text input field", "box": host_box},
        {"name": "protocol_dropdown", "prompt": "the SOCKS5 Protocol dropdown menu", "box": proto_box},
        {"name": "sidebar_network", "prompt": "the Network & Proxy item in the left sidebar", "box": network_box},
    ]

    img.save(out_dir / "standard_ui.png", format="PNG")
    (out_dir / "standard_ui_gt.json").write_text(
        json.dumps({"width": w, "height": h, "targets": targets}, indent=2),
        encoding="utf-8",
    )


def build_dense_ide_ui(out_dir: Path) -> None:
    """Dense dark-mode IDE layout with small tabs, tiny toolbar icons, and status bar items."""
    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    f_sm = _font(14)
    f_xs = _font(12)

    # Top menu bar (30px tall)
    draw.rectangle([0, 0, w, 30], fill=(50, 50, 51))
    menus = ["File", "Edit", "Selection", "View", "Go", "Run", "Terminal", "Help"]
    run_menu_box: list[int] = []
    mx = 12
    for m in menus:
        bw = len(m) * 9 + 16
        box = [mx, 3, mx + bw, 27]
        draw.text((mx + 8, 7), m, fill=(204, 204, 204), font=f_sm)
        if m == "Run":
            run_menu_box = box
        mx += bw + 4

    # Window controls top-right (36x30 each)
    min_box = [1808, 0, 1844, 30]
    max_box = [1844, 0, 1880, 30]
    cls_box = [1880, 0, 1920, 30]
    draw.text((1822, 6), "-", fill=(204, 204, 204), font=f_sm)
    draw.rectangle([1857, 10, 1867, 20], outline=(204, 204, 204), width=1)
    draw.rectangle(cls_box, fill=(196, 43, 28))
    draw.text((1895, 6), "X", fill=(255, 255, 255), font=f_sm)
    _ = (min_box, max_box)

    # Activity bar (48px wide)
    draw.rectangle([0, 30, 48, h - 24], fill=(51, 51, 51))
    # Explorer (top), Search, Git, Debug, Settings (bottom)
    search_icon_box = [8, 92, 40, 124]
    draw.ellipse([14, 98, 30, 114], outline=(200, 200, 200), width=2)
    draw.line([28, 112, 36, 120], fill=(200, 200, 200), width=2)

    settings_gear_box = [8, h - 72, 40, h - 40]
    draw.ellipse([13, h - 67, 35, h - 45], outline=(200, 200, 200), width=2)
    draw.ellipse([20, h - 60, 28, h - 52], fill=(200, 200, 200))

    # File explorer sidebar (240px wide)
    draw.rectangle([48, 30, 288, h - 24], fill=(37, 37, 38))
    draw.text((60, 40), "EXPLORER", fill=(187, 187, 187), font=f_xs)
    files = [
        "src/",
        "  iris/",
        "    agent.py",
        "    config.py",
        "    molmo.py",
        "    zoom.py",
        "tests/",
        "  test_serving.py",
        "pyproject.toml",
        "README.md",
    ]
    molmo_file_box: list[int] = []
    for idx, fname in enumerate(files):
        fy = 66 + idx * 24
        box = [54, fy, 280, fy + 22]
        if fname.strip() == "molmo.py":
            molmo_file_box = box
            draw.rectangle(box, fill=(55, 55, 61))
        draw.text((62, fy + 3), fname, fill=(212, 212, 212), font=f_sm)

    # Editor tabs
    draw.rectangle([288, 30, w, 64], fill=(37, 37, 38))
    tabs = [("agent.py", False), ("molmo.py", True), ("config.py", False), ("README.md", False)]
    config_tab_box: list[int] = []
    tx = 288
    for tname, active in tabs:
        tw = 132
        box = [tx, 30, tx + tw, 64]
        draw.rectangle(
            box,
            fill=(30, 30, 30) if active else (45, 45, 45),
            outline=(37, 37, 38),
            width=1,
        )
        draw.text((tx + 14, 40), tname, fill=(255, 255, 255) if active else (150, 150, 150), font=f_sm)
        if tname == "config.py":
            config_tab_box = box
        tx += tw

    # Small green "Run" play button in top-right of editor tab bar (28x24)
    run_play_box = [1840, 35, 1868, 59]
    draw.polygon([(1848, 39), (1848, 55), (1862, 47)], fill=(78, 201, 176))

    # Bottom status bar (24px tall)
    draw.rectangle([0, h - 24, w, h], fill=(0, 122, 204))
    branch_box = [8, h - 22, 110, h - 2]
    draw.text((14, h - 20), "main*", fill=(255, 255, 255), font=f_xs)
    py_env_box = [1560, h - 22, 1710, h - 2]
    draw.text((1566, h - 20), "Python 3.12.8 (.venv)", fill=(255, 255, 255), font=f_xs)

    targets: list[dict[str, Any]] = [
        {"name": "run_menu", "prompt": "the Run menu item in the top menu bar", "box": run_menu_box},
        {"name": "close_win", "prompt": "the red X window close button at the top right", "box": cls_box},
        {"name": "search_icon", "prompt": "the magnifying glass search icon in the left activity bar", "box": search_icon_box},
        {"name": "settings_gear", "prompt": "the settings gear icon at the bottom left", "box": settings_gear_box},
        {"name": "molmo_file", "prompt": "molmo.py in the left file explorer", "box": molmo_file_box},
        {"name": "config_tab", "prompt": "the config.py editor tab", "box": config_tab_box},
        {"name": "run_play", "prompt": "the small green play triangle button on the top right of the editor bar", "box": run_play_box},
        {"name": "git_branch", "prompt": "the main* git branch indicator at the bottom left status bar", "box": branch_box},
        {"name": "python_env", "prompt": "the Python 3.12.8 (.venv) selector in the bottom right status bar", "box": py_env_box},
    ]

    img.save(out_dir / "dense_ide.png", format="PNG")
    (out_dir / "dense_ide_gt.json").write_text(
        json.dumps({"width": w, "height": h, "targets": targets}, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_standard_ui(OUT_DIR)
    build_dense_ide_ui(OUT_DIR)
    print(f"Generated benchmarks in {OUT_DIR}")


if __name__ == "__main__":
    main()
