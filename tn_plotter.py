import re
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.path import Path
import numpy as np
import textwrap


plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})


def format_math_label(text):
    if not text:
        return ""
    text = str(text).strip()
    if text.startswith("$") and text.endswith("$"):
        return text
    if any(c in text for c in [r"\\", "_", "^"]):
        return f"${text}$"
    return f"$\\mathit{{{text}}}$"


# =========================================================================
# 1. 2D Tensor Network Engine
# =========================================================================
class TensorNetwork:
    """Universal 2D Tensor Network diagram builder."""

    def __init__(self, figsize=(5, 4), ax=None):
        self.figsize = figsize
        self.ax = ax
        self.tensors = {}
        self.bonds = []
        self.legs = []
        self.trace_loops = []
        self.lines = []

    def add_tensor(
        self,
        name_or_tensor,
        x=0.0,
        y=0.0,
        label=None,
        shape=None,
        color="#c2cffe",
        size=0.35,
        rotation=0,
        font_size=18,
        edge_color="black",
        line_width=1.5,
        include_legs=False,
        show_labels=False,
    ):
        if isinstance(name_or_tensor, Tensor):
            name = (
                name_or_tensor.name
                if name_or_tensor.name
                else f"T_{id(name_or_tensor)}"
            )
            t_shape = shape if shape is not None else name_or_tensor.shape
            t_rot = rotation if rotation != 0 else name_or_tensor.rotation
            raw_label = (
                label
                if label is not None
                else (name_or_tensor.name if show_labels else "")
            )
            if include_legs and name_or_tensor.indices:
                name_or_tensor.plot_trace(
                    show_labels=show_labels,
                    plotter=self,
                    x=x,
                    y=y,
                    shape=t_shape,
                    rotation=t_rot,
                    unique_id=name,
                )
                return name
        else:
            name = str(name_or_tensor)
            t_shape = shape if shape is not None else "circle"
            t_rot = rotation
            raw_label = label if label is not None else name

        self.tensors[name] = {
            "x": x,
            "y": y,
            "label": format_math_label(raw_label),
            "shape": t_shape,
            "color": color,
            "size": size,
            "rotation": t_rot,
            "font_size": font_size,
            "edge_color": edge_color,
            "line_width": line_width,
        }
        return name

    def add_leg(
        self,
        tensor,
        direction,
        length=0.45,
        label=None,
        style="-",
        line_width=1.5,
        color="black",
        font_size=16,
    ):
        t_name = tensor.name if isinstance(tensor, Tensor) else str(tensor)
        dir_map = {
            "right": 0, "east": 0, "r": 0,
            "up-right": 45, "ne": 45,
            "up": 90, "top": 90, "north": 90, "u": 90,
            "up-left": 135, "nw": 135,
            "left": 180, "west": 180, "l": 180,
            "down-left": 225, "sw": 225,
            "down": 270, "bottom": 270, "south": 270, "d": 270,
            "down-right": 315, "se": 315,
        }
        deg = (
            dir_map.get(str(direction).lower(), 0)
            if isinstance(direction, str)
            else float(direction)
        )
        self.legs.append(
            {
                "tensor": t_name,
                "angle": deg,
                "length": length,
                "label": label,
                "style": style,
                "line_width": line_width,
                "color": color,
                "font_size": font_size,
            }
        )

    def add_bond(
        self,
        t1,
        t2,
        curve=None,
        label=None,
        style="-",
        line_width=1.5,
        color="black",
        font_size=14,
    ):
        n1 = t1.name if isinstance(t1, Tensor) else str(t1)
        n2 = t2.name if isinstance(t2, Tensor) else str(t2)
        self.bonds.append(
            {
                "t1": n1,
                "t2": n2,
                "curve": curve,
                "label": label,
                "style": style,
                "line_width": line_width,
                "color": color,
                "font_size": font_size,
            }
        )

    def add_trace_loop(
        self,
        tensor,
        angle1_deg,
        angle2_deg,
        label=None,
        line_width=1.5,
        color="black",
        loop_idx=0,
        font_size=14,
    ):
        t_name = tensor.name if isinstance(tensor, Tensor) else str(tensor)
        self.trace_loops.append(
            {
                "tensor": t_name,
                "angle1": angle1_deg,
                "angle2": angle2_deg,
                "label": label,
                "line_width": line_width,
                "color": color,
                "loop_idx": loop_idx,
                "font_size": font_size,
            }
        )

    def add_line(
        self,
        p1,
        p2,
        style="--",
        line_width=1.3,
        color="black",
        dashes=(6, 6),
        zorder=3.5,
    ):
        """Draws an arbitrary line segment (e.g., partition/cut lines)."""
        self.lines.append(
            {
                "p1": p1,
                "p2": p2,
                "style": style,
                "line_width": line_width,
                "color": color,
                "dashes": dashes,
                "zorder": zorder,
            }
        )

    def add_bisection(
        self,
        tensor,
        angle=90,
        length=0.95,
        style="--",
        line_width=1.3,
        color="black",
        dashes=(6, 6),
        zorder=3.5,
    ):
        """Draws a dashed bisection line centered on a tensor."""
        t_name = tensor.name if isinstance(tensor, Tensor) else str(tensor)
        t = self.tensors[t_name]
        rad = np.radians(angle)
        dx, dy = length * np.cos(rad), length * np.sin(rad)
        self.add_line(
            (t["x"] - dx, t["y"] - dy),
            (t["x"] + dx, t["y"] + dy),
            style=style,
            line_width=line_width,
            color=color,
            dashes=dashes,
            zorder=zorder,
        )

    @property
    def width_ratio(self):
        if not self.tensors:
            return 1.8
        xs = [t["x"] for t in self.tensors.values()]
        span = max(xs) - min(xs)
        return max(1.6, span * 1.3 + 1.4)

    def render(self, ax):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor("none")
        ax.patch.set_visible(False)

        all_x, all_y = [], []
        for t in self.tensors.values():
            all_x.extend([t["x"] - t["size"], t["x"] + t["size"]])
            all_y.extend([t["y"] - t["size"], t["y"] + t["size"]])

        # 1. Multi-Bond Distribution
        standard_bonds = {}
        explicit_bonds = []
        self_loops = {}

        for b in self.bonds:
            n1, n2 = b["t1"], b["t2"]
            if n1 == n2:
                self_loops.setdefault(n1, []).append(b)
            elif b.get("curve") is not None:
                explicit_bonds.append(b)
            else:
                pair = tuple(sorted([n1, n2]))
                standard_bonds.setdefault(pair, []).append(b)

        def get_bond_offsets(n, base_spacing=0.22):
            if n == 1:
                return [0.0]
            if n % 2 == 0:
                offsets = []
                for i in range(n // 2):
                    val = (i + 0.8) * base_spacing
                    offsets.extend([val, -val])
                return sorted(offsets)
            else:
                offsets = [0.0]
                for i in range(1, (n // 2) + 1):
                    val = (i * 1.2) * base_spacing
                    offsets.extend([val, -val])
                return sorted(offsets)

        for (nA, nB), b_list in standard_bonds.items():
            t1, t2 = self.tensors[nA], self.tensors[nB]
            P0 = np.array([t1["x"], t1["y"]], dtype=float)
            P3 = np.array([t2["x"], t2["y"]], dtype=float)
            d_vec = P3 - P0
            dist = np.hypot(d_vec[0], d_vec[1])
            if dist == 0:
                continue
            u_vec = d_vec / dist
            n_vec = np.array([-u_vec[1], u_vec[0]])
            offsets = get_bond_offsets(len(b_list))

            for b, h in zip(b_list, offsets):
                if abs(h) < 1e-5:
                    ax.plot(
                        [P0[0], P3[0]],
                        [P0[1], P3[1]],
                        linestyle=b["style"],
                        color=b["color"],
                        lw=b["line_width"],
                        zorder=2,
                        clip_on=False,
                    )
                else:
                    P1 = P0 + (1.0 / 3.0) * d_vec + h * n_vec
                    P2 = P0 + (2.0 / 3.0) * d_vec + h * n_vec
                    verts = [P0, P1, P2, P3]
                    codes = [
                        Path.MOVETO,
                        Path.CURVE4,
                        Path.CURVE4,
                        Path.CURVE4,
                    ]
                    ax.add_patch(
                        patches.PathPatch(
                            Path(verts, codes),
                            fc="none",
                            ec=b["color"],
                            lw=b["line_width"],
                            linestyle=b["style"],
                            zorder=2,
                            clip_on=False,
                        )
                    )
                    peak = 0.5 * (P0 + P3) + 0.75 * h * n_vec
                    all_x.append(peak[0])
                    all_y.append(peak[1])

                if b["label"]:
                    mid = (
                        0.5 * (P0 + P3)
                        + (0.75 * h if abs(h) >= 1e-5 else 0) * n_vec
                    )
                    lbl_pos = mid + 0.12 * (n_vec if h >= 0 else -n_vec)
                    ax.text(
                        lbl_pos[0],
                        lbl_pos[1],
                        format_math_label(b["label"]),
                        ha="center",
                        va="center",
                        fontsize=b["font_size"],
                        zorder=5,
                        clip_on=False,
                    )

        # Draw Self-Loops
        for n, s_bonds in self_loops.items():
            t = self.tensors[n]
            sz = t["size"]
            for loop_i, b in enumerate(s_bonds):
                clearance = 0.28 + loop_i * 0.18
                bulge = 0.20 + loop_i * 0.12
                y_arch = t["y"] + sz + clearance

                # Left side start (p0) and right side end (p3)
                p0 = (t["x"] - sz, t["y"])
                p3 = (t["x"] + sz, t["y"])

                # Smooth rounded rectangular arch
                c1 = (t["x"] - sz - bulge, t["y"])
                c2 = (t["x"] - sz - bulge, y_arch)
                p1 = (t["x"] - 0.08, y_arch)

                p2 = (t["x"] + 0.08, y_arch)
                c3 = (t["x"] + sz + bulge, y_arch)
                c4 = (t["x"] + sz + bulge, t["y"])

                verts = [p0, c1, c2, p1, p2, c3, c4, p3]
                codes = [
                    Path.MOVETO,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.LINETO,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.CURVE4,
                ]
                ax.add_patch(
                    patches.PathPatch(
                        Path(verts, codes),
                        fc="none",
                        ec=b["color"],
                        lw=b["line_width"],
                        linestyle=b["style"],
                        zorder=2,
                        clip_on=False,
                    )
                )
                all_x.extend([t["x"] - sz - bulge, t["x"] + sz + bulge])
                all_y.append(y_arch)

        # Draw Explicit Curve Bonds
        for b in explicit_bonds:
            t1, t2 = self.tensors[b["t1"]], self.tensors[b["t2"]]
            curve = b["curve"]
            if curve in ("top", "up", True):
                l_t, r_t = (
                    (t1, t2) if t1["x"] <= t2["x"] else (t2, t1)
                )
                y_top = max(l_t["y"], r_t["y"]) + 0.58
                p0 = (l_t["x"] - l_t["size"], l_t["y"])
                p3 = (r_t["x"] + r_t["size"], r_t["y"])
                c1 = (p0[0] - 0.42, l_t["y"])
                c2 = (p0[0] - 0.42, y_top)
                p1 = (l_t["x"], y_top)
                p2 = (r_t["x"], y_top)
                c3 = (p3[0] + 0.42, y_top)
                c4 = (p3[0] + 0.42, r_t["y"])
                verts = [p0, c1, c2, p1, p2, c3, c4, p3]
                codes = [
                    Path.MOVETO,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.LINETO,
                    Path.CURVE4,
                    Path.CURVE4,
                    Path.CURVE4,
                ]
                ax.add_patch(
                    patches.PathPatch(
                        Path(verts, codes),
                        fc="none",
                        ec=b["color"],
                        lw=b["line_width"],
                        zorder=2,
                        clip_on=False,
                    )
                )
                all_y.append(y_top)
            elif curve in ("left", "west"):
                b_t, top_t = (
                    (t1, t2) if t1["y"] <= t2["y"] else (t2, t1)
                )
                p0 = (b_t["x"] - b_t["size"], b_t["y"])
                p3 = (top_t["x"] - top_t["size"], top_t["y"])
                x_left = min(p0[0], p3[0]) - 0.45
                c1, c2 = (x_left, p0[1]), (x_left, p3[1])
                ax.add_patch(
                    patches.PathPatch(
                        Path(
                            [p0, c1, c2, p3],
                            [
                                Path.MOVETO,
                                Path.CURVE4,
                                Path.CURVE4,
                                Path.CURVE4,
                            ],
                        ),
                        fc="none",
                        ec=b["color"],
                        lw=b["line_width"],
                        zorder=2,
                        clip_on=False,
                    )
                )
                all_x.append(x_left)
            elif curve in ("right", "east"):
                b_t, top_t = (
                    (t1, t2) if t1["y"] <= t2["y"] else (t2, t1)
                )
                p0 = (b_t["x"] + b_t["size"], b_t["y"])
                p3 = (top_t["x"] + top_t["size"], top_t["y"])
                x_right = max(p0[0], p3[0]) + 0.45
                c1, c2 = (x_right, p0[1]), (x_right, p3[1])
                ax.add_patch(
                    patches.PathPatch(
                        Path(
                            [p0, c1, c2, p3],
                            [
                                Path.MOVETO,
                                Path.CURVE4,
                                Path.CURVE4,
                                Path.CURVE4,
                            ],
                        ),
                        fc="none",
                        ec=b["color"],
                        lw=b["line_width"],
                        zorder=2,
                        clip_on=False,
                    )
                )
                all_x.append(x_right)

        # 2. Draw Legs (with automatic angular spreading)
        leg_groups = {}
        for leg in self.legs:
            key = (leg["tensor"], round(float(leg["angle"]) % 360, 2))
            leg_groups.setdefault(key, []).append(leg)

        for (t_name, base_angle), group in leg_groups.items():
            t = self.tensors[t_name]
            n_legs = len(group)
            if n_legs == 1:
                effective_angles = [base_angle]
            else:
                span = min(60.0, max(32.0, 20.0 * (n_legs - 1)))
                step = span / (n_legs - 1)
                raw_offsets = [-span / 2.0 + i * step for i in range(n_legs)]
                raw_angles = [base_angle + off for off in raw_offsets]
                rad_base = np.radians(base_angle)
                if abs(np.cos(rad_base)) >= abs(np.sin(rad_base)):
                    effective_angles = sorted(
                        raw_angles, key=lambda a: -np.sin(np.radians(a))
                    )
                else:
                    effective_angles = sorted(
                        raw_angles, key=lambda a: np.cos(np.radians(a))
                    )

            for leg, eff_deg in zip(group, effective_angles):
                rad = np.radians(eff_deg)
                p_start = np.array([t["x"], t["y"]])
                p_end = p_start + (t["size"] + leg["length"]) * np.array(
                    [np.cos(rad), np.sin(rad)]
                )
                ax.plot(
                    [p_start[0], p_end[0]],
                    [p_start[1], p_end[1]],
                    linestyle=leg["style"],
                    color=leg["color"],
                    lw=leg["line_width"],
                    zorder=2,
                    clip_on=False,
                )
                all_x.append(p_end[0])
                all_y.append(p_end[1])

                if leg["label"]:
                    p_lbl = p_start + (
                        t["size"] + leg["length"] + 0.16
                    ) * np.array([np.cos(rad), np.sin(rad)])
                    lbl = format_math_label(leg["label"])
                    ax.text(
                        p_lbl[0],
                        p_lbl[1],
                        lbl,
                        fontsize=leg["font_size"],
                        ha="center",
                        va="center",
                        zorder=4,
                        clip_on=False,
                    )
                    all_x.append(p_lbl[0])
                    all_y.append(p_lbl[1])

        # 3. Draw Trace Loops
        for lp in self.trace_loops:
            t = self.tensors[lp["tensor"]]
            a1, a2 = np.radians(lp["angle1"]), np.radians(lp["angle2"])
            p0 = np.array(
                [
                    t["x"] + t["size"] * np.cos(a1),
                    t["y"] + t["size"] * np.sin(a1),
                ]
            )
            p3 = np.array(
                [
                    t["x"] + t["size"] * np.cos(a2),
                    t["y"] + t["size"] * np.sin(a2),
                ]
            )
            x_bulge = t["x"] + t["size"] + 0.55 + 0.45 * lp["loop_idx"]
            v1 = (
                (0.35 + 0.25 * lp["loop_idx"])
                if np.sin(a1) >= 0
                else -(0.35 + 0.25 * lp["loop_idx"])
            )
            v2 = (
                (0.35 + 0.25 * lp["loop_idx"])
                if np.sin(a2) >= 0
                else -(0.35 + 0.25 * lp["loop_idx"])
            )
            p1, p2 = np.array([x_bulge, p0[1] + v1]), np.array(
                [x_bulge, p3[1] + v2]
            )
            ax.add_patch(
                patches.PathPatch(
                    Path(
                        [p0, p1, p2, p3],
                        [
                            Path.MOVETO,
                            Path.CURVE4,
                            Path.CURVE4,
                            Path.CURVE4,
                        ],
                    ),
                    fc="none",
                    ec=lp["color"],
                    lw=lp["line_width"],
                    zorder=2,
                    clip_on=False,
                )
            )
            all_x.append(x_bulge)
            if lp["label"]:
                p_mid = 0.125 * p0 + 0.375 * p1 + 0.375 * p2 + 0.125 * p3
                ax.text(
                    p_mid[0],
                    p_mid[1],
                    format_math_label(lp["label"]),
                    fontsize=lp["font_size"],
                    ha="center",
                    va="center",
                    zorder=5,
                    clip_on=False,
                    bbox=dict(
                        boxstyle="round,pad=0.15",
                        fc="white",
                        ec="none",
                        alpha=0.85,
                    ),
                )

        # 4. Draw Tensors
        for t in self.tensors.values():
            sz = t["size"]
            if t["shape"] == "circle":
                patch = patches.Circle(
                    (t["x"], t["y"]),
                    sz,
                    facecolor=t["color"],
                    edgecolor=t["edge_color"],
                    lw=t["line_width"],
                    zorder=3,
                    clip_on=False,
                )
            else:
                patch = patches.Rectangle(
                    (t["x"] - sz, t["y"] - sz),
                    2 * sz,
                    2 * sz,
                    angle=t["rotation"],
                    rotation_point="center",
                    facecolor=t["color"],
                    edgecolor=t["edge_color"],
                    lw=t["line_width"],
                    zorder=3,
                    clip_on=False,
                )
            ax.add_patch(patch)
            if t["label"]:
                ax.text(
                    t["x"],
                    t["y"],
                    t["label"],
                    fontsize=t["font_size"],
                    ha="center",
                    va="center",
                    rotation=t["rotation"],
                    zorder=4,
                    clip_on=False,
                )

        # 4.5. Draw Cut / Bisection Lines
        for ln in self.lines:
            p1, p2 = ln["p1"], ln["p2"]
            kwargs = dict(
                color=ln["color"],
                lw=ln["line_width"],
                zorder=ln["zorder"],
                clip_on=False,
            )
            if ln["dashes"] is not None:
                kwargs["dashes"] = ln["dashes"]
            else:
                kwargs["linestyle"] = ln["style"]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], **kwargs)
            all_x.extend([p1[0], p2[0]])
            all_y.extend([p1[1], p2[1]])

        # 5. Framing and Bounds
        if not all_x:
            all_x = [-1, 1]
        if not all_y:
            all_y = [-1, 1]
        min_x, max_x = min(all_x), max(all_x)
        min_y, max_y = min(all_y), max(all_y)
        pad_x = max(0.35, (max_x - min_x) * 0.12)
        pad_y = max(0.35, (max_y - min_y) * 0.12)
        ax.set_xlim(min_x - pad_x, max_x + pad_x)
        ax.set_ylim(min_y - pad_y, max_y + pad_y)

    def show(self):
        fig, ax = plt.subplots(figsize=self.figsize)
        self.render(ax)
        plt.show()


TensorNetworkPlotter = TensorNetwork


# =========================================================================
# 2. Tensor Object
# =========================================================================
class Tensor:

    def __init__(
        self,
        name="",
        np_array=None,
        indices=None,
        data=None,
        shape="circle",
        rotation=0,
    ):
        self.name = name
        self.data = np_array if np_array is not None else data
        self.indices = indices if indices is not None else []
        self.shape = shape
        self.rotation = rotation

    def _compute_slot_angles(self):
        i_contra = [sym for sym, type_id in self.indices if type_id == 0]
        i_co = [sym for sym, type_id in self.indices if type_id == 1]
        pos_contra, pos_co = [], []

        if len(i_contra) == 1:
            pos_contra.append(30)
        elif len(i_contra) > 1:
            d = 60 / (len(i_contra) - 1)
            for j in range(len(i_contra)):
                pos_contra.append(j * d)

        if len(i_co) == 1:
            pos_co.append(30)
        elif len(i_co) > 1:
            d = 60 / (len(i_co) - 1)
            for j in range(len(i_co)):
                pos_co.append(j * d)

        upper_angles = [60 + p for p in pos_contra]
        lower_angles = [240 + p for p in reversed(pos_co)]
        return upper_angles, lower_angles

    def plot_trace(
        self,
        trace_pairs=None,
        show_labels=False,
        plotter=None,
        ax=None,
        x=0,
        y=0,
        shape=None,
        rotation=None,
        unique_id=None,
    ):
        net = plotter if plotter is not None else TensorNetwork()
        t_id = (
            unique_id
            if unique_id is not None
            else (self.name if self.name else f"T_{id(self)}")
        )
        t_shape = shape if shape is not None else self.shape
        t_rot = rotation if rotation is not None else self.rotation

        net.add_tensor(
            t_id,
            x=x,
            y=y,
            label=self.name,
            shape=t_shape,
            rotation=t_rot,
            size=0.35 if t_shape == "square" else 0.4,
        )
        upper_slots, lower_slots = self._compute_slot_angles()

        if trace_pairs is None:
            trace_pairs = []
        elif (
            isinstance(trace_pairs, tuple)
            and len(trace_pairs) == 2
            and not isinstance(trace_pairs[0], (tuple, list))
        ):
            trace_pairs = [trace_pairs]

        def resolve_idx(ref):
            if isinstance(ref, int):
                return ref
            for idx, (sym, _) in enumerate(self.indices):
                if sym == ref:
                    return idx
            raise ValueError(f"Index '{ref}' not found in tensor.")

        resolved_pairs = []
        traced_indices = set()
        for p1, p2 in trace_pairs:
            i1, i2 = resolve_idx(p1), resolve_idx(p2)
            resolved_pairs.append((i1, i2))
            traced_indices.add(i1)
            traced_indices.add(i2)

        angle_map = {}
        for i1, i2 in resolved_pairs:
            for idx in (i1, i2):
                _, type_id = self.indices[idx]
                angle_map[idx] = (
                    upper_slots.pop(0) if type_id == 0 else lower_slots.pop(0)
                )

        for idx, (_, type_id) in enumerate(self.indices):
            if idx not in traced_indices:
                if type_id == 0 and upper_slots:
                    angle_map[idx] = upper_slots.pop(0)
                elif type_id == 1 and lower_slots:
                    angle_map[idx] = lower_slots.pop(0)
                elif type_id == "l":
                    angle_map[idx] = 180
                elif type_id == "r":
                    angle_map[idx] = 0
                else:
                    angle_map[idx] = 180  # Default horizontal leg for -1

        for idx, (sym, _) in enumerate(self.indices):
            if idx not in traced_indices:
                net.add_leg(
                    t_id,
                    direction=angle_map[idx],
                    length=0.45,
                    label=sym if show_labels else None,
                )

        for loop_idx, (i1, i2) in enumerate(resolved_pairs):
            sym1, sym2 = self.indices[i1][0], self.indices[i2][0]
            trace_label = (
                (f"${sym1}$" if sym1 == sym2 else f"${sym1},{sym2}$")
                if show_labels
                else None
            )
            net.add_trace_loop(
                t_id,
                angle1_deg=angle_map[i1],
                angle2_deg=angle_map[i2],
                label=trace_label,
                loop_idx=loop_idx,
            )

        if ax is not None:
            net.render(ax)
        elif plotter is None:
            net.show()

    def draw(
        self,
        show_labels=False,
        plotter=None,
        ax=None,
        x=0,
        y=0,
        shape=None,
        rotation=None,
        unique_id=None,
    ):
        self.plot_trace(
            trace_pairs=[],
            show_labels=show_labels,
            plotter=plotter,
            ax=ax,
            x=x,
            y=y,
            shape=shape,
            rotation=rotation,
            unique_id=unique_id,
        )

    def multiply(self, other, name=None):
        if name is None:
            name = f"{self.name}\\otimes {other.name}"
        new_data = None
        if self.data is not None and other.data is not None:
            new_data = np.tensordot(self.data, other.data, axes=0)
        new_indices = list(self.indices) + list(other.indices)
        return Tensor(name, new_data, new_indices)

    def __mul__(self, other):
        return self.multiply(other)

    def __matmul__(self, other):
        """Allows using A @ B to automatically produce a contracted TensorNetwork."""
        return contract(self, other)


# =========================================================================
# 3. High-Level Automatic Diagram Generators
# =========================================================================
def _get_shared_indices(t1, t2):
    """Finds named indices shared between two tensors."""
    names1 = [idx[0] if isinstance(idx, (list, tuple)) else idx for idx in t1.indices]
    names2 = [idx[0] if isinstance(idx, (list, tuple)) else idx for idx in t2.indices]
    shared = []
    for sym in names1:
        if sym and sym in names2 and sym not in shared:
            shared.append(sym)
    return shared


def contract(*tensors, show_labels=False, leg_length=0.45, keep_leg_positions=False):
    """Creates a contracted network from 2 tensors, a list of tensors, or a 2D grid."""
    # Allow passing a list or 2D grid directly: contract(grid, ...)
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tensors[0]

    # Flatten if a 2D grid [[T11, T12], [T21, T22]] is passed, computing (x, y) coordinates
    flat_tensors, coords = [], []
    if isinstance(tensors[0], (list, tuple)):
        R = len(tensors)
        C = max(len(r) for r in tensors)
        for r, row in enumerate(tensors):
            for c, t in enumerate(row):
                if t is not None:
                    flat_tensors.append(t)
                    coords.append((c - (C - 1) / 2.0, (R - 1) / 2.0 - r))
    else:
        flat_tensors = list(tensors)
        N = len(flat_tensors)
        spacing = 0.9 if N == 2 else 1.0
        coords = [((i - (N - 1) / 2.0) * spacing, 0.0) for i in range(N)]

    net = TensorNetwork()
    ids = []
    for idx, (t, (x, y)) in enumerate(zip(flat_tensors, coords)):
        base = id(t) if t.name else f"T{idx}"
        t_id = net.add_tensor(
            f"{base}_{idx}",
            x=x,
            y=y,
            label=t.name if show_labels else "",
            shape=t.shape,
            rotation=t.rotation,
            size=0.35,
        )
        ids.append(t_id)

    # Find all shared indices across every pair of tensors in the network
    shared_all = set()
    for i in range(len(flat_tensors)):
        for j in range(i + 1, len(flat_tensors)):
            shared = _get_shared_indices(flat_tensors[i], flat_tensors[j])
            for sym in shared:
                shared_all.add(sym)
                net.add_bond(ids[i], ids[j], label=sym if show_labels else None)

    dir_map = {0: "up", 1: "down", "u": "up", "d": "down", "l": "left", "r": "right"}
    for idx, (t, t_id) in enumerate(zip(flat_tensors, ids)):
        default_dir = "left" if idx == 0 else "right"
        for item in t.indices:
            sym, type_id = item if isinstance(item, (list, tuple)) else (item, None)
            if sym not in shared_all:
                direction = (
                    dir_map.get(type_id, type_id)
                    if (keep_leg_positions and type_id is not None)
                    else default_dir
                )
                net.add_leg(
                    t_id,
                    direction=direction,
                    length=leg_length,
                    label=sym if show_labels else None,
                )

    return net

def open_product(t1, t2, show_labels=False, leg_length=0.38):
    """Creates a separated pair of tensors where matching indices face each

    other with labels, and uncontracted legs point outward.
    """
    net = TensorNetwork()
    id1 = net.add_tensor(t1, x=-0.80, label=t1.name, size=0.35)
    id2 = net.add_tensor(t2, x=0.80, label=t2.name, size=0.35)

    shared = _get_shared_indices(t1, t2)
    n_shared = len(shared)

    # Angular distribution facing inward
    if n_shared == 1:
        angles1 = [0]
        angles2 = [180]
    elif n_shared == 2:
        angles1 = [36, -36]
        angles2 = [144, 216]
    else:
        span = 70
        step = span / max(n_shared - 1, 1)
        angles1 = [span / 2 - i * step for i in range(n_shared)]
        angles2 = [180 - a for a in angles1]

    # Shared legs facing each other
    for sym, a1, a2 in zip(shared, angles1, angles2):
        net.add_leg(id1, a1, length=leg_length, label=sym if show_labels else None)
        net.add_leg(id2, a2, length=leg_length, label=sym if show_labels else None)

    # Free legs pointing outward
    t1_indices = [idx[0] if isinstance(idx, (list, tuple)) else idx for idx in t1.indices]
    free1 = [s for s in t1_indices if s not in shared]
    for sym in free1:
        net.add_leg(id1, "left", length=leg_length + 0.05, label=sym if show_labels else None)

    t2_indices = [idx[0] if isinstance(idx, (list, tuple)) else idx for idx in t2.indices]
    free2 = [s for s in t2_indices if s not in shared]
    for sym in free2:
        net.add_leg(id2, "right", length=leg_length + 0.05, label=sym if show_labels else None)

    return net


# =========================================================================
# 4. Diagram Equation & 2D Wrappers
# =========================================================================
def plot_trace(tensor, trace_pairs=None, show_labels=False, ax=None, **kwargs):
    tensor.plot_trace(
        trace_pairs=trace_pairs, show_labels=show_labels, ax=ax, **kwargs
    )


def plot_tensor_product(t1, t2, show_labels=False):
    net = TensorNetwork(figsize=(8, 4))
    t1.draw(show_labels=show_labels, plotter=net, x=-0.75, y=0, unique_id="t1")
    t2.draw(show_labels=show_labels, plotter=net, x=0.75, y=0, unique_id="t2")
    net.show()


def plot_diagram_equation(
    *items,
    text_size=28,
    paren_size=72,
    tensor_ratio=1.4,
    wspace=-0.08,
    fig_height=3.2,
    show_labels=False
):
    delimiters = {"(", ")", "[", "]", "{", "}"}
    parsed_items = []

    for item in items:
        if isinstance(item, TensorNetwork):
            parsed_items.append(("network", item))
            continue
        if callable(item):
            parsed_items.append(("custom", item))
            continue
        if not isinstance(item, str):
            parsed_items.append(("tensor", item))
            continue

        s = re.sub(r"\\[bB]igg?[lrm]?|\\left|\\right", "", item).strip().strip("$")

        if s in delimiters:
            parsed_items.append(("delim", s))
            continue

        lead = re.match(r"^([\)\}\]])\s*(.*)$", s)
        if lead:
            bracket, rest = lead.groups()
            parsed_items.append(("delim", bracket))
            if rest.strip():
                parsed_items.append(("text", rest.strip()))
            continue

        trail = re.match(r"^(.*?)\s*([\(\{\[])$", s)
        if trail:
            rest, bracket = trail.groups()
            if rest.strip():
                parsed_items.append(("text", rest.strip()))
            parsed_items.append(("delim", bracket))
            continue

        if s:
            parsed_items.append(("text", s))

    def visual_len(val):
        clean = re.sub(r"\\[a-zA-Z]+|\$|\{|\}|\^|_", "", val)
        return max(len(clean), 1)

    ratios = []
    for kind, val in parsed_items:
        if kind == "network":
            ratios.append(val.width_ratio)
        elif kind == "custom":
            ratios.append(getattr(val, "width_ratio", 2.2))
        elif kind == "tensor":
            ratios.append(tensor_ratio)
        elif kind == "delim":
            ratios.append(0.35)
        else:
            ratios.append(max(0.6, visual_len(val) * 0.18))

    fig = plt.figure(figsize=(sum(ratios) * 1.5, fig_height))
    gs = fig.add_gridspec(
        1, len(parsed_items), width_ratios=ratios, wspace=wspace
    )
    sym_map = {"otimes": r"\otimes", "x": r"\times", "*": r"\times"}

    for idx, (kind, val) in enumerate(parsed_items):
        ax = fig.add_subplot(gs[idx])
        ax.axis("off")
        ax.set_facecolor("none")
        ax.patch.set_visible(False)

        if kind == "network":
            val.render(ax)
        elif kind == "custom":
            val(ax)
        elif kind == "delim":
            ax.text(
                0.5,
                0.48,
                f"${val}$",
                fontsize=paren_size,
                ha="center",
                va="center",
                color="#1c2833",
            )
        elif kind == "text":
            math_val = sym_map.get(val.lower(), val)
            ax.text(
                0.5,
                0.5,
                f"${math_val}$",
                fontsize=text_size,
                ha="center",
                va="center",
                color="#1c2833",
            )
        elif kind == "tensor":
            if isinstance(val, tuple):
                tensor, traces = val
                plot_trace(tensor, trace_pairs=traces, show_labels=show_labels, ax=ax)
            else:
                plot_trace(val, show_labels=show_labels, ax=ax)

    plt.show()


def trace_diagram(
    t1="A",
    t2="B",
    layout="horizontal",
    rotation=0,
    shape="square",
    size=0.24,
    color="#c2cffe",
    edge_color="black",
    line_width=1.5,
    font_size=20,
):
    rot1, rot2 = (
        (rotation, rotation)
        if isinstance(rotation, (int, float))
        else rotation
    )

    def draw(ax):
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_facecolor("none")
        ax.patch.set_visible(False)
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-0.85, 0.85)

        def draw_box(cx, cy, label, rot):
            if shape == "circle":
                patch = patches.Circle(
                    (cx, cy),
                    size,
                    facecolor=color,
                    edgecolor=edge_color,
                    lw=line_width,
                    zorder=3,
                    clip_on=False,
                )
            else:
                patch = patches.Rectangle(
                    (cx - size, cy - size),
                    2 * size,
                    2 * size,
                    angle=rot,
                    rotation_point="center",
                    facecolor=color,
                    edgecolor=edge_color,
                    lw=line_width,
                    zorder=3,
                    clip_on=False,
                )
            ax.add_patch(patch)
            if label:
                ax.text(
                    cx,
                    cy,
                    f"$\\mathit{{{label}}}$",
                    fontsize=font_size,
                    ha="center",
                    va="center",
                    rotation=rot,
                    zorder=4,
                    clip_on=False,
                )

        if layout == "horizontal":
            d = 0.50
            y_b = -0.15
            y_top = 0.48
            draw_box(-d, y_b, t1, rot1)
            draw_box(d, y_b, t2, rot2)
            ax.plot(
                [-d + size, d - size],
                [y_b, y_b],
                color=edge_color,
                lw=line_width,
                zorder=2,
                clip_on=False,
            )
            p0 = (-d - size, y_b)
            p1 = (-d, y_top)
            p2 = (d, y_top)
            p3 = (d + size, y_b)
            c1 = (p0[0] - 0.38, y_b)
            c2 = (p0[0] - 0.38, y_top)
            c3 = (p3[0] + 0.38, y_top)
            c4 = (p3[0] + 0.38, y_b)
            verts = [p0, c1, c2, p1, p2, c3, c4, p3]
            codes = [
                Path.MOVETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
                Path.LINETO,
                Path.CURVE4,
                Path.CURVE4,
                Path.CURVE4,
            ]
            ax.add_patch(
                patches.PathPatch(
                    Path(verts, codes),
                    facecolor="none",
                    edgecolor=edge_color,
                    lw=line_width,
                    zorder=2,
                    clip_on=False,
                )
            )
        elif layout == "vertical":
            h = 0.35
            draw_box(0, h, t1, rot1)
            draw_box(0, -h, t2, rot2)
            p0 = (-size, -h)
            p1 = (-size, h)
            c1 = (-size - 0.48, -h)
            c2 = (-size - 0.48, h)
            ax.add_patch(
                patches.PathPatch(
                    Path([p0, c1, c2, p1], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                    facecolor="none",
                    edgecolor=edge_color,
                    lw=line_width,
                    zorder=2,
                    clip_on=False,
                )
            )
            p2 = (size, -h)
            p3 = (size, h)
            c3 = (size + 0.48, -h)
            c4 = (size + 0.48, h)
            ax.add_patch(
                patches.PathPatch(
                    Path([p2, c3, c4, p3], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                    facecolor="none",
                    edgecolor=edge_color,
                    lw=line_width,
                    zorder=2,
                    clip_on=False,
                )
            )

    draw.width_ratio = 2.2 if layout == "horizontal" else 1.6
    return draw

def labeled_arrow(
    label="",
    direction="right",
    width_ratio=1.1,
    font_size=24,
    line_width=1.5,
    color="#1c2833",
):
    """Draws a crisp arrow with a label above it for plot_diagram_equation."""
    def draw(ax):
        ax.axis("off")
        ax.set_facecolor("none")
        ax.patch.set_visible(False)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        start, end = ((0.08, 0.46), (0.92, 0.46)) if direction == "right" else ((0.92, 0.46), (0.08, 0.46))
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops=dict(
                arrowstyle="->,head_width=0.32,head_length=0.32",
                lw=line_width,
                color=color,
            ),
        )
        if label:
            ax.text(
                0.5,
                0.56,
                f"$\\mathrm{{{label}}}$",
                fontsize=font_size,
                ha="center",
                va="bottom",
                color=color,
            )

    draw.width_ratio = width_ratio
    return draw

# =========================================================================
# 5. 3D Voxel Cubes & 3D Equation Layout
# =========================================================================
def plot_tensor(tensor, solid_cubes=True, ax=None):
    if hasattr(tensor, "data") and tensor.data is not None:
        tensor = tensor.data
    tensor = np.asarray(tensor)
    rank = tensor.ndim
    standalone = ax is None

    if rank > 3:
        if standalone:
            fig, ax = plt.subplots(figsize=(6, 6))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            f"Rank {rank} tensor\n(cannot draw > 3D)",
            ha="center",
            va="center",
            fontsize=14,
            weight="bold",
            color="#c0392b",
        )
        if standalone:
            plt.tight_layout()
            plt.show()
        return

    while tensor.ndim < 3:
        tensor = tensor[np.newaxis, ...]

    D0, D1, D2 = tensor.shape
    if standalone:
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "3d"})

    ax.set_box_aspect((D2, D0, D1))
    ax.axis("off")
    padding = 0.5
    ax.set_xlim(-padding, D2 + padding)
    ax.set_ylim(-padding, D0 + padding)
    ax.set_zlim(-padding, D1 + padding)

    for i in range(D0):
        for j in range(D1):
            for k in range(D2):
                letter = str(tensor[i, j, k])
                z_mid = D1 - 0.5 - j
                face_color = "#c2cffe" if solid_cubes else (0, 0, 0, 0)
                alpha_val = 1.0 if solid_cubes else 0.0

                ax.bar3d(
                    k,
                    i,
                    D1 - 1 - j,
                    1,
                    1,
                    1,
                    color=face_color,
                    edgecolor="#2c3e50",
                    alpha=alpha_val,
                    shade=solid_cubes,
                )
                lbl = {
                    "zorder": 99,
                    "fs": 16 if not standalone else 20,
                    "w": "bold",
                    "ha": "center",
                    "va": "center",
                }
                offset = 0.12
                if i == 0:
                    ax.text(
                        k + 0.5,
                        -offset,
                        z_mid,
                        letter,
                        fontsize=lbl["fs"],
                        weight=lbl["w"],
                        ha=lbl["ha"],
                        va=lbl["va"],
                        zorder=lbl["zorder"],
                        clip_on=False,
                    )
                if k == D2 - 1:
                    ax.text(
                        D2 + offset,
                        i + 0.5,
                        z_mid,
                        letter,
                        fontsize=lbl["fs"],
                        weight=lbl["w"],
                        ha=lbl["ha"],
                        va=lbl["va"],
                        zorder=lbl["zorder"],
                        clip_on=False,
                    )
                if j == 0:
                    ax.text(
                        k + 0.5,
                        i + 0.5,
                        D1 + offset,
                        letter,
                        fontsize=lbl["fs"],
                        weight=lbl["w"],
                        ha=lbl["ha"],
                        va=lbl["va"],
                        zorder=lbl["zorder"],
                        clip_on=False,
                    )

    ax.view_init(elev=25, azim=-55)
    if standalone:
        plt.tight_layout()
        plt.show()


def plot_tensor_equation(*items, solid_cubes=True):
    ratios = [0.5 if isinstance(x, str) else 3.0 for x in items]
    fig = plt.figure(figsize=(sum(ratios) * 1.4, 4.5))
    gs = fig.add_gridspec(1, len(items), width_ratios=ratios)

    symbol_map = {"x": r"$\times$", "*": r"$\times$", "otimes": r"$\otimes$"}
    for idx, item in enumerate(items):
        if isinstance(item, str):
            ax = fig.add_subplot(gs[idx])
            ax.axis("off")
            sym = symbol_map.get(item.strip("$").lower(), item)
            ax.text(
                0.5,
                0.5,
                sym,
                fontsize=28,
                ha="center",
                va="center",
                weight="bold",
                color="#2c3e50",
            )
        else:
            ax = fig.add_subplot(gs[idx], projection="3d")
            plot_tensor(item, solid_cubes=solid_cubes, ax=ax)

    plt.tight_layout()
    plt.show()


def plot_table(
    data,
    headers=None,
    col_widths=None,
    row_heights=None,
    figsize=None,
    row_dividers=False,
    border_color="black",
    border_lw=1.2,
    header_font_size=20,
    text_font_size=22,
    desc_font_size=17,
    wrap_width=14,
    diagram_bounds=(-1.15, 1.15, -0.65, 0.65),
):
    """Plots a table containing text, LaTeX math, and TensorNetwork diagrams

    with automatic multi-line wrapping and robust border alignment.
    """
    has_header = headers is not None
    table_grid = [headers] + list(data) if has_header else list(data)

    n_rows = len(table_grid)
    n_cols = max(len(row) for row in table_grid)

    # 1. Smart Column Widths
    if col_widths is None:
        col_widths = []
        for c in range(n_cols):
            is_diagram_col = any(
                isinstance(row[c], (TensorNetwork, Tensor)) or callable(row[c])
                for row in table_grid
                if c < len(row) and row[c] is not None
            )
            max_text_len = max(
                len(str(row[c]))
                for row in table_grid
                if c < len(row) and row[c] is not None
            )
            if is_diagram_col:
                col_widths.append(1.5)
            elif max_text_len > 14:
                col_widths.append(1.45)  # Extra room for descriptive text
            else:
                col_widths.append(1.15)

    if row_heights is None:
        row_heights = (
            [0.85] + [1.0] * (n_rows - 1) if has_header else [1.0] * n_rows
        )

    if figsize is None:
        figsize = (sum(col_widths) * 1.9, sum(row_heights) * 1.05)

    fig = plt.figure(figsize=figsize)
    left, right, bottom, top = 0.06, 0.94, 0.05, 0.95

    # 2. Draw Background Border Grid
    ax_table = fig.add_axes(
        [left, bottom, right - left, top - bottom], zorder=0
    )
    ax_table.set_xlim(0, 1)
    ax_table.set_ylim(0, 1)
    ax_table.axis("off")

    cw = np.array(col_widths, dtype=float)
    x_edges = np.concatenate([[0.0], np.cumsum(cw / cw.sum())])

    rh = np.array(row_heights, dtype=float)
    y_edges = np.concatenate([[1.0], 1.0 - np.cumsum(rh / rh.sum())])

    # Outer perimeter
    ax_table.plot(
        [0, 1, 1, 0, 0],
        [0, 0, 1, 1, 0],
        color=border_color,
        lw=border_lw,
        clip_on=False,
    )

    # Vertical column dividers
    for x in x_edges[1:-1]:
        ax_table.plot(
            [x, x], [0, 1], color=border_color, lw=border_lw, clip_on=False
        )

    # Header horizontal divider
    if has_header:
        y_hdr = y_edges[1]
        ax_table.plot(
            [0, 1],
            [y_hdr, y_hdr],
            color=border_color,
            lw=border_lw,
            clip_on=False,
        )

    # Row dividers
    if row_dividers:
        start_idx = 2 if has_header else 1
        for y in y_edges[start_idx:-1]:
            ax_table.plot(
                [0, 1], [y, y], color=border_color, lw=border_lw, clip_on=False
            )

    # 3. Render Cells
    gs = fig.add_gridspec(
        n_rows,
        n_cols,
        width_ratios=col_widths,
        height_ratios=row_heights,
        hspace=0,
        wspace=0,
        left=left,
        right=right,
        bottom=bottom,
        top=top,
    )

    for r_idx, row in enumerate(table_grid):
        for c_idx in range(n_cols):
            val = row[c_idx] if c_idx < len(row) else ""
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.axis("off")
            ax.set_facecolor("none")
            ax.patch.set_visible(False)

            if isinstance(val, TensorNetwork):
                val.render(ax)
                ax.axis("off")
                if diagram_bounds is not None:
                    ax.set_aspect("equal")
                    ax.set_xlim(diagram_bounds[0], diagram_bounds[1])
                    ax.set_ylim(diagram_bounds[2], diagram_bounds[3])
            elif isinstance(val, Tensor):
                val.draw(show_labels=True, ax=ax)
                ax.axis("off")
                if diagram_bounds is not None:
                    ax.set_aspect("equal")
                    ax.set_xlim(diagram_bounds[0], diagram_bounds[1])
                    ax.set_ylim(diagram_bounds[2], diagram_bounds[3])
            elif isinstance(val, tuple) and isinstance(val[0], Tensor):
                tensor, traces = val
                tensor.plot_trace(trace_pairs=traces, show_labels=True, ax=ax)
                ax.axis("off")
                if diagram_bounds is not None:
                    ax.set_aspect("equal")
                    ax.set_xlim(diagram_bounds[0], diagram_bounds[1])
                    ax.set_ylim(diagram_bounds[2], diagram_bounds[3])
            elif callable(val):
                val(ax)
                ax.axis("off")
            else:
                is_hdr = has_header and r_idx == 0
                raw_str = str(val).strip() if val is not None else ""

                # Strip \text{...} wrappers to permit multi-line wrapping
                if raw_str.startswith(r"\text{") and raw_str.endswith("}"):
                    raw_str = raw_str[6:-1].strip()

                is_math = (
                    raw_str.startswith("$") and raw_str.endswith("$")
                ) or ("$" in raw_str)

                # Check if this is a descriptive text label
                if not is_math and (
                    " " in raw_str or "\n" in raw_str or len(raw_str) > 6
                ):
                    if "\n" not in raw_str and len(raw_str) > wrap_width:
                        raw_str = textwrap.fill(raw_str, width=wrap_width)
                    fsize = header_font_size if is_hdr else desc_font_size
                    ax.text(
                        0.5,
                        0.5,
                        raw_str,
                        ha="center",
                        va="center",
                        fontsize=fsize,
                        linespacing=1.2,
                        transform=ax.transAxes,
                        color="#1c2833",
                    )
                else:
                    fsize = header_font_size if is_hdr else text_font_size
                    text_str = format_math_label(raw_str) if raw_str else ""
                    ax.text(
                        0.5,
                        0.5,
                        text_str,
                        ha="center",
                        va="center",
                        fontsize=fsize,
                        transform=ax.transAxes,
                        color="#1c2833",
                    )

    plt.show()