import argparse
import json
import os
import cv2
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotate ground-truth minutiae (x, y).")
    parser.add_argument("--image", required=True, help="Path to fingerprint image")
    parser.add_argument(
        "--out-dir", default="data/ground_truth", help="Directory to save JSON annotations"
    )
    args = parser.parse_args()

    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    points: list[dict] = []
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(gray, cmap="gray")

    def refresh_title() -> None:
        ax.set_title(
            f"{os.path.basename(args.image)} | Pts: {len(points)} | L-Click: Ending | R-Click: Bifurc | u: Undo"
        )

    refresh_title()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        if fig.canvas.manager and getattr(fig.canvas.manager.toolbar, "mode", ""):
            return

        x, y = int(round(event.xdata)), int(round(event.ydata))
        if event.button == 1:
            m_type, color = "ending", "red"
        elif event.button == 3:
            m_type, color = "bifurcation", "cyan"
        else:
            return

        points.append({"x": x, "y": y, "type": m_type})
        ax.scatter([x], [y], c=color, s=30)
        refresh_title()
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "u" and points:
            points.pop()
            ax.clear()
            ax.imshow(gray, cmap="gray")
            for p in points:
                c = "red" if p["type"] == "ending" else "cyan"
                ax.scatter([p["x"]], [p["y"]], c=c, s=30)
            refresh_title()
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    plt.show()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.out_dir, f"{stem}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=2)
    print(f"Saved {len(points)} points to {out_path}")


if __name__ == "__main__":
    main()