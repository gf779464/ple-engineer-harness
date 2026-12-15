"""Meridian Data Center Phase 1 — Data Hall 1 (hall_seed000_d000)
Coordinated 3D IFC4 model and clash-free MEP routing.

Self-contained generator using only Python stdlib, ifcopenshell==0.8.4, and numpy.
All dimensions baked as literals from sheets A-101, A-301, A-601, A-602, M-101, E-101, F-101.
"""
import math
import os
import sys
import numpy as np
import ifcopenshell
import ifcopenshell.api


DEFAULT_OUT = "/filesystem/dc_model__hall_seed000_d000__mep_routing/output/model.ifc"

# =============================================================================
# 1. HALL GEOMETRY & VERTICAL DATUMS (mm) — A-101, A-301, A-602 (A-602 governs)
# =============================================================================
HALL_X = 27000.0
HALL_Y = 21000.0
TILE_SIZE = 600.0

Z_STRUCT_SLAB_TOP = -900.0
Z_STRUCT_SLAB_THK = 200.0
Z_ACCESS_FLOOR_TOP = 0.0
Z_ACCESS_FLOOR_THK = 35.0
Z_CEILING_SOFFIT = 3600.0
Z_CEILING_SLAB_THK = 200.0
WALL_THK = 200.0

Z_MIN_CLEAR_HEIGHT = 2600.0
Z_CEIL_DEFLECTOR = 3574.6       # 25.4 mm below 3600 mm soffit (A-301)
SPRINKLER_STANDOFF = 460.0      # ANSI/TIA-942 / F-101 Note 5
SPRINKLER_RADIUS = 25.0         # 50 mm diameter head body

# Structural columns: 600 x 600 mm, Z in [0, 3600] (A-101, A-301 Note 4)
COL_W = 600.0
COL_D = 600.0
COL_GRID_X = [8400.0, 16800.0, 25200.0]
COL_GRID_Y = [8400.0, 16800.0]
COL_GRID_X_LABELS = ["A", "B", "C"]
COL_GRID_Y_LABELS = ["1", "2"]

# =============================================================================
# 2. EQUIPMENT SCHEDULES — A-101, A-601, A-602, M-101, E-101, F-101
# =============================================================================
CAB_C1_W = 600.0
CAB_N1_W = 800.0
CAB_D = 1200.0
CAB_H = 2000.0
ROW_WEST_X = 1800.0             # Tile column D (col index 3 * 600)
CROSS_AISLE_EAST_X = 11400.0    # Common east edge of cross aisle (A-101 Note 5)

# Bay sequences from A-601 Cabinet Schedule (West to East):
# C1=600mm cabinet, N1=800mm distributor, CU=600mm in-row CRAH,
# SP=600mm spare (empty), OM600=600mm omitted for structure, CA=cross aisle break
ROWS_SPEC = [
    ("A", 3000.0, "SOUTH",
     [("C1", 4), ("CU", 1), ("C1", 3), ("N1", 1), ("C1", 3), ("CU", 1)],
     [("C1", 6), ("SP", 1), ("CU", 1), ("C1", 5)]),
    ("B", 6000.0, "NORTH",
     [("C1", 4), ("CU", 1), ("C1", 5), ("N1", 2), ("CU", 1)],
     [("C1", 7), ("SP", 1), ("CU", 1), ("C1", 5)]),
    ("C", 8400.0, "SOUTH",
     [("C1", 3), ("CU", 1), ("C1", 6), ("OM600", 2), ("CU", 1)],
     [("N1", 1), ("C1", 4), ("CU", 1), ("SP", 1), ("C1", 1), ("OM600", 2), ("C1", 3)]),
    ("D", 11400.0, "NORTH",
     [("C1", 4), ("CU", 1), ("C1", 3), ("N1", 2), ("C1", 2), ("CU", 1)],
     [("C1", 7), ("SP", 1), ("CU", 1), ("C1", 5)]),
    ("E", 13800.0, "SOUTH",
     [("C1", 4), ("CU", 1), ("C1", 5), ("N1", 1), ("C1", 1), ("CU", 1)],
     [("C1", 6), ("SP", 1), ("CU", 1), ("C1", 5)]),
    ("F", 16800.0, "NORTH",
     [("C1", 4), ("CU", 1), ("C1", 5), ("OM600", 2), ("CU", 1)],
     [("N1", 2), ("C1", 5), ("SP", 1), ("OM600", 1), ("CU", 1), ("C1", 4)]),
]

# Perimeter CRAHs (A-601 CRAH Schedule): B01, P01, AC01, AQ01
PERIM_CRAH_W = 1200.0
PERIM_CRAH_D = 900.0
PERIM_CRAH_H = 2000.0
PERIM_CRAHS = [
    ("CRAH-01", 600.0, 0.0, "B01"),
    ("CRAH-02", 9000.0, 0.0, "P01"),
    ("CRAH-03", 16800.0, 0.0, "AC01"),
    ("CRAH-04", 25200.0, 0.0, "AQ01"),
]

# PDUs (A-601 PDU Schedule + A-101 Note 8: front flush with row front, X = row_x_max + 1800)
PDU_W = 762.0
PDU_D = 813.0
PDU_H = 1959.0
PDUS = [
    ("PDU-01", "A", "AJ05", 21000.0, 2400.0, "SOUTH"),
    ("PDU-02", "B", "AK10", 21600.0, 5787.0, "NORTH"),
    ("PDU-03", "C", "AJ14", 21200.0, 7800.0, "SOUTH"),
    ("PDU-04", "D", "AK19", 21600.0, 11187.0, "NORTH"),
    ("PDU-05", "E", "AJ23", 21000.0, 13200.0, "SOUTH"),
    ("PDU-06", "F", "AK28", 22000.0, 16587.0, "NORTH"),
]

# Cold-Aisle Containment (A-602 Containment Schedule + A-101 Detail 2)
CAC_ROOF_W = 1400.0
CAC_ROOF_THK = 55.5
CAC_ROOF_Z_BOT = 2000.0
CAC_DOOR_THK = 60.0
CAC_DOOR_W = 1200.0
CAC_DOOR_H = 2055.5
CAC_AISLES = [
    ("CAC-BC", "ROWS B / C", 7200.0, (1800.0, 10000.0), (11400.0, 19800.0)),
    ("CAC-DE", "ROWS D / E", 12600.0, (1800.0, 10000.0), (11400.0, 19800.0)),
]

# Sprinkler Heads (F-101 + A-301 Detail 3)
# 63 Ceiling heads: 9 x 7 grid at 1500 + 3000*i, with 2 relocated clear of columns B2 & C2
CEIL_SPK_RELOC = {
    (16500.0, 16500.0): (16400.0, 16500.0),
    (25500.0, 16500.0): (25500.0, 16400.0),
}
# 16 In-aisle heads (8 per contained cold aisle, deflector at +1890 mm)
IN_AISLE_SPK_XS = [
    2300.0, 4766.7, 7233.3, 9700.0,
    11900.0, 14366.7, 16833.3, 19300.0,
]
IN_AISLE_DEFLECTOR_Z = 1890.0

# =============================================================================
# 3. MEP SERVICE SECTIONS & COORDINATED ROUTES (mm) — A-602, M-101, E-101
# =============================================================================
# All three enter at West wall (0, 9900) per E-101 & M-101.
# - CT-1 (Telecom Cable Tray, 683 W x 127 H): Under-floor Z_cl = -150 mm (Z in [-213.5, -86.5])
#   -> 51.5 mm clear below -35 mm floor panel underside (>= 20 mm per ANSI/TIA-942-B 8.6.2)
# - BW-1 (Power Busway, 128 W x 147 H): Overhead Z_cl = 2700 mm (Z in [2626.5, 2773.5])
#   -> 2626.5 mm >= 2600 mm clear height; 801.1 mm below ceiling deflectors (>= 460 mm);
#      2713.0 mm vertical separation from CT-1 (>= 300 mm everywhere!)
# - CHW-1 (Chilled-Water Pipe, OD 168.3 mm jacketed over 25.4 mm insul on DN100):
#   Under-floor Z_cl = -500 mm (Z in [-584.15, -415.85])
#   -> 202.35 mm clear below CT-1; 315.85 mm above structural slab; zero conflict with PDU 1800 mm space.
CT_W, CT_H, CT_Z = 683.0, 127.0, -150.0
BW_W, BW_H, BW_Z = 128.0, 147.0, 2700.0
CHW_OD, CHW_Z = 168.3, -500.0
CHW_R = CHW_OD / 2.0

TRUNK_X = 1800.0


# =============================================================================
# 4. IFC4 GEOMETRY & PROPERTY HELPERS
# =============================================================================
def _pt2(f, x, y):
    return f.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y)))


def _pt3(f, x, y, z):
    return f.create_entity("IfcCartesianPoint", Coordinates=(float(x), float(y), float(z)))


def _dir3(f, dx, dy, dz):
    return f.create_entity("IfcDirection", DirectionRatios=(float(dx), float(dy), float(dz)))


def _placement_matrix(cx_mm, cy_mm, z_mm, rot_z_rad=0.0):
    """4x4 placement matrix with translations in METRES (ifcopenshell.api convention)."""
    c = math.cos(rot_z_rad)
    s = math.sin(rot_z_rad)
    M = np.eye(4, dtype=float)
    M[0, 0] = c
    M[0, 1] = -s
    M[1, 0] = s
    M[1, 1] = c
    M[0, 3] = cx_mm / 1000.0
    M[1, 3] = cy_mm / 1000.0
    M[2, 3] = z_mm / 1000.0
    return M


def _make_box_rep(f, body_ctx, w_mm, d_mm, h_mm):
    """Extruded centered rectangle (2D profile points only) extruded +Z by h_mm."""
    pos2d = f.create_entity("IfcAxis2Placement2D", Location=_pt2(f, 0.0, 0.0))
    prof = f.create_entity(
        "IfcRectangleProfileDef",
        ProfileType="AREA",
        Position=pos2d,
        XDim=float(w_mm),
        YDim=float(d_mm),
    )
    pos3d = f.create_entity("IfcAxis2Placement3D", Location=_pt3(f, 0.0, 0.0, 0.0))
    solid = f.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=prof,
        Position=pos3d,
        ExtrudedDirection=_dir3(f, 0.0, 0.0, 1.0),
        Depth=float(h_mm),
    )
    rep = f.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    return f.create_entity("IfcProductDefinitionShape", Representations=[rep])


def _make_cyl_rep(f, body_ctx, radius_mm, length_mm, axis="Z"):
    """Extruded circle (2D profile) along +Z, +X, or +Y."""
    pos2d = f.create_entity("IfcAxis2Placement2D", Location=_pt2(f, 0.0, 0.0))
    prof = f.create_entity(
        "IfcCircleProfileDef",
        ProfileType="AREA",
        Position=pos2d,
        Radius=float(radius_mm),
    )
    if axis == "Z":
        pos3d = f.create_entity("IfcAxis2Placement3D", Location=_pt3(f, 0.0, 0.0, 0.0))
    elif axis == "X":
        # Local Z = +X, Local X = +Y
        pos3d = f.create_entity(
            "IfcAxis2Placement3D",
            Location=_pt3(f, 0.0, 0.0, 0.0),
            Axis=_dir3(f, 1.0, 0.0, 0.0),
            RefDirection=_dir3(f, 0.0, 1.0, 0.0),
        )
    elif axis == "Y":
        # Local Z = +Y, Local X = -X
        pos3d = f.create_entity(
            "IfcAxis2Placement3D",
            Location=_pt3(f, 0.0, 0.0, 0.0),
            Axis=_dir3(f, 0.0, 1.0, 0.0),
            RefDirection=_dir3(f, -1.0, 0.0, 0.0),
        )
    else:
        raise ValueError(f"Unsupported axis {axis}")

    solid = f.create_entity(
        "IfcExtrudedAreaSolid",
        SweptArea=prof,
        Position=pos3d,
        ExtrudedDirection=_dir3(f, 0.0, 0.0, 1.0),
        Depth=float(length_mm),
    )
    rep = f.create_entity(
        "IfcShapeRepresentation",
        ContextOfItems=body_ctx,
        RepresentationIdentifier="Body",
        RepresentationType="SweptSolid",
        Items=[solid],
    )
    return f.create_entity("IfcProductDefinitionShape", Representations=[rep])


def _add_pset(f, elem, pset_name, props):
    pset = ifcopenshell.api.run("pset.add_pset", f, product=elem, name=pset_name)
    ifcopenshell.api.run("pset.edit_pset", f, pset=pset, properties=props)


def _create_placed_box(f, storey, body_ctx, ifc_class, predefined_type, name,
                       cx, cy, z_bot, w, d, h, rot_z=0.0, object_type=None,
                       pset_name=None, pset_props=None):
    elem = ifcopenshell.api.run(
        "root.create_entity", f,
        ifc_class=ifc_class,
        predefined_type=predefined_type,
        name=name,
    )
    if object_type is not None:
        elem.ObjectType = object_type
    ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[elem])
    elem.Representation = _make_box_rep(f, body_ctx, w, d, h)
    ifcopenshell.api.run(
        "geometry.edit_object_placement", f,
        product=elem,
        matrix=_placement_matrix(cx, cy, z_bot, rot_z),
    )
    if pset_name and pset_props:
        _add_pset(f, elem, pset_name, pset_props)
    return elem


def _create_placed_cyl(f, storey, body_ctx, ifc_class, predefined_type, name,
                       x0, y0, z0, radius, length, axis="Z", object_type=None,
                       pset_name=None, pset_props=None):
    elem = ifcopenshell.api.run(
        "root.create_entity", f,
        ifc_class=ifc_class,
        predefined_type=predefined_type,
        name=name,
    )
    if object_type is not None:
        elem.ObjectType = object_type
    ifcopenshell.api.run("spatial.assign_container", f, relating_structure=storey, products=[elem])
    elem.Representation = _make_cyl_rep(f, body_ctx, radius, length, axis=axis)
    ifcopenshell.api.run(
        "geometry.edit_object_placement", f,
        product=elem,
        matrix=_placement_matrix(x0, y0, z0, 0.0),
    )
    if pset_name and pset_props:
        _add_pset(f, elem, pset_name, pset_props)
    return elem


def _tile_label(x_mm, y_mm):
    col_idx = int(x_mm // TILE_SIZE)
    row_num = int(y_mm // TILE_SIZE) + 1
    if col_idx < 26:
        col_str = chr(ord("A") + col_idx)
    else:
        col_str = chr(ord("A") + (col_idx // 26) - 1) + chr(ord("A") + (col_idx % 26))
    return f"{col_str}{row_num:02d}"


# =============================================================================
# 5. MAIN MODEL BUILDER
# =============================================================================
def build_model(out_path):
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    project = ifcopenshell.api.run(
        "root.create_entity", f, ifc_class="IfcProject", name="Meridian Data Center Phase 1"
    )
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "MILLIMETRES"})

    model_ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body_ctx = ifcopenshell.api.run(
        "context.add_context", f,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=model_ctx,
    )

    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name="Meridian Site")
    building = ifcopenshell.api.run(
        "root.create_entity", f, ifc_class="IfcBuilding", name="Meridian Data Center"
    )
    storey = ifcopenshell.api.run(
        "root.create_entity", f, ifc_class="IfcBuildingStorey", name="Data Hall 1"
    )
    storey.Elevation = 0.0

    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[building])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=building, products=[storey])

    # -------------------------------------------------------------------------
    # A. ROOM ENVELOPE: ACCESS FLOOR, STRUCTURAL SLAB, CEILING SLAB, WALLS
    # -------------------------------------------------------------------------
    _create_placed_box(
        f, storey, body_ctx, "IfcSlab", "FLOOR", "AccessFloor",
        HALL_X / 2.0, HALL_Y / 2.0, -Z_ACCESS_FLOOR_THK,
        HALL_X, HALL_Y, Z_ACCESS_FLOOR_THK,
        pset_name="Pset_DCM_AccessFloor",
        pset_props={
            "PanelThickness_mm": Z_ACCESS_FLOOR_THK,
            "TileSize_mm": TILE_SIZE,
            "FinishedFloorElevation_mm": 0.0,
            "PlenumClearDepth_mm": 865.0,
        },
    )
    _create_placed_box(
        f, storey, body_ctx, "IfcSlab", "BASESLAB", "StructuralSlab",
        HALL_X / 2.0, HALL_Y / 2.0, Z_STRUCT_SLAB_TOP - Z_STRUCT_SLAB_THK,
        HALL_X, HALL_Y, Z_STRUCT_SLAB_THK,
    )
    _create_placed_box(
        f, storey, body_ctx, "IfcSlab", "ROOF", "CeilingSlab",
        HALL_X / 2.0, HALL_Y / 2.0, Z_CEILING_SOFFIT,
        HALL_X, HALL_Y, Z_CEILING_SLAB_THK,
    )
    # 4 non-overlapping perimeter walls outside [0..HALL_X] x [0..HALL_Y], Z in [-900, 3600]
    wall_h = Z_CEILING_SOFFIT - Z_STRUCT_SLAB_TOP
    _create_placed_box(
        f, storey, body_ctx, "IfcWall", "SOLIDWALL", "Wall-West",
        -WALL_THK / 2.0, HALL_Y / 2.0, Z_STRUCT_SLAB_TOP,
        WALL_THK, HALL_Y, wall_h,
    )
    _create_placed_box(
        f, storey, body_ctx, "IfcWall", "SOLIDWALL", "Wall-East",
        HALL_X + WALL_THK / 2.0, HALL_Y / 2.0, Z_STRUCT_SLAB_TOP,
        WALL_THK, HALL_Y, wall_h,
    )
    _create_placed_box(
        f, storey, body_ctx, "IfcWall", "SOLIDWALL", "Wall-South",
        HALL_X / 2.0, -WALL_THK / 2.0, Z_STRUCT_SLAB_TOP,
        HALL_X + 2.0 * WALL_THK, WALL_THK, wall_h,
    )
    _create_placed_box(
        f, storey, body_ctx, "IfcWall", "SOLIDWALL", "Wall-North",
        HALL_X / 2.0, HALL_Y + WALL_THK / 2.0, Z_STRUCT_SLAB_TOP,
        HALL_X + 2.0 * WALL_THK, WALL_THK, wall_h,
    )

    # -------------------------------------------------------------------------
    # B. STRUCTURAL COLUMNS (6) — Z in [0, 3600] per A-301 Note 4
    # -------------------------------------------------------------------------
    for xi, gx in enumerate(COL_GRID_X):
        for yi, gy in enumerate(COL_GRID_Y):
            cname = f"COL-{COL_GRID_X_LABELS[xi]}{COL_GRID_Y_LABELS[yi]}"
            _create_placed_box(
                f, storey, body_ctx, "IfcColumn", "COLUMN", cname,
                gx, gy, 0.0, COL_W, COL_D, Z_CEILING_SOFFIT,
                pset_name="Pset_DCM_Column",
                pset_props={
                    "GridX": COL_GRID_X_LABELS[xi],
                    "GridY": COL_GRID_Y_LABELS[yi],
                    "Width_mm": COL_W,
                    "Depth_mm": COL_D,
                    "Height_mm": Z_CEILING_SOFFIT,
                },
            )

    # -------------------------------------------------------------------------
    # C. SERVER / DISTRIBUTOR CABINETS (128) & IN-ROW CRAHs (18)
    # -------------------------------------------------------------------------
    bay_widths = {"C1": CAB_C1_W, "N1": CAB_N1_W, "CU": 600.0, "SP": 600.0, "OM600": 600.0}
    for row_name, y_cl, facing, west_seq, east_seq in ROWS_SPEC:
        rot_z = 0.0 if facing == "NORTH" else math.pi
        cab_num = 0
        cu_num = 0
        for half_start_x, seq in [(ROW_WEST_X, west_seq), (CROSS_AISLE_EAST_X, east_seq)]:
            x_cur = half_start_x
            for kind, cnt in seq:
                w = bay_widths[kind]
                for _ in range(cnt):
                    cx = x_cur + w / 2.0
                    sw_y = y_cl - CAB_D / 2.0
                    if kind in ("C1", "N1"):
                        cab_num += 1
                        tag = f"RACK-{row_name}{cab_num:02d}"
                        _create_placed_box(
                            f, storey, body_ctx,
                            "IfcFurniture", "USERDEFINED", tag,
                            cx, y_cl, 0.0, w, CAB_D, CAB_H,
                            rot_z=rot_z, object_type="Rack",
                            pset_name="Pset_DCM_Rack",
                            pset_props={
                                "Row": row_name,
                                "CabinetType": kind,
                                "Width_mm": w,
                                "Depth_mm": CAB_D,
                                "Height_mm": CAB_H,
                                "RackUnits": 42,
                                "FrontFaces": facing,
                                "Power_kW": 8.0,
                                "Load_kg": 1363.0,
                                "Tile": _tile_label(x_cur, sw_y),
                            },
                        )
                    elif kind == "CU":
                        cu_num += 1
                        tag = f"CRAH-{row_name}{cu_num:02d}"
                        _create_placed_box(
                            f, storey, body_ctx,
                            "IfcUnitaryEquipment", "AIRCONDITIONINGUNIT", tag,
                            cx, y_cl, 0.0, w, CAB_D, CAB_H,
                            rot_z=rot_z,
                            pset_name="Pset_DCM_CRAH",
                            pset_props={
                                "Placement": "IN-ROW",
                                "Row": row_name,
                                "Width_mm": w,
                                "Depth_mm": CAB_D,
                                "Height_mm": CAB_H,
                                "Capacity_kW": 50.0,
                                "Airflow_m3h": 9000.0,
                                "FrontFaces": facing,
                                "Service": "CHILLED WATER, DN50",
                                "Tile": _tile_label(x_cur, sw_y),
                            },
                        )
                    x_cur += w

    # -------------------------------------------------------------------------
    # D. PERIMETER CRAH UNITS (4)
    # -------------------------------------------------------------------------
    for tag, x0, y0, tile in PERIM_CRAHS:
        _create_placed_box(
            f, storey, body_ctx,
            "IfcUnitaryEquipment", "AIRCONDITIONINGUNIT", tag,
            x0 + PERIM_CRAH_W / 2.0, y0 + PERIM_CRAH_D / 2.0, 0.0,
            PERIM_CRAH_W, PERIM_CRAH_D, PERIM_CRAH_H,
            rot_z=0.0,
            pset_name="Pset_DCM_CRAH",
            pset_props={
                "Placement": "PERIMETER",
                "Row": "PERIMETER",
                "Width_mm": PERIM_CRAH_W,
                "Depth_mm": PERIM_CRAH_D,
                "Height_mm": PERIM_CRAH_H,
                "Capacity_kW": 100.0,
                "Airflow_m3h": 20000.0,
                "FrontFaces": "NORTH",
                "Service": "CHILLED WATER, DN100",
                "Tile": tile,
            },
        )

    # -------------------------------------------------------------------------
    # E. POWER DISTRIBUTION UNITS (6)
    # -------------------------------------------------------------------------
    for tag, serves_row, tile, x0, y0, facing in PDUS:
        rot_z = 0.0 if facing == "NORTH" else math.pi
        _create_placed_box(
            f, storey, body_ctx,
            "IfcElectricDistributionBoard", "USERDEFINED", tag,
            x0 + PDU_W / 2.0, y0 + PDU_D / 2.0, 0.0,
            PDU_W, PDU_D, PDU_H,
            rot_z=rot_z, object_type="PDU",
            pset_name="Pset_DCM_PDU",
            pset_props={
                "ServesRow": serves_row,
                "Tile": tile,
                "Width_mm": PDU_W,
                "Depth_mm": PDU_D,
                "Height_mm": PDU_H,
                "Rating_kVA": 225.0,
                "FrontFaces": facing,
                "WorkingSpace_mm": 900.0,
                "DedicatedSpaceAbove_mm": 1800.0,
            },
        )

    # -------------------------------------------------------------------------
    # F. COLD-AISLE CONTAINMENT (4 ROOF PANELS + 8 END DOORS)
    # -------------------------------------------------------------------------
    for tag, contains, y_cl, (wx0, wx1), (ex0, ex1) in CAC_AISLES:
        # West & East Roof Panels (Z in [2000, 2055.5])
        for side, x0, x1 in [("W", wx0, wx1), ("E", ex0, ex1)]:
            _create_placed_box(
                f, storey, body_ctx,
                "IfcCovering", "USERDEFINED", f"{tag}-ROOF-{side}",
                (x0 + x1) / 2.0, y_cl, CAC_ROOF_Z_BOT,
                x1 - x0, CAC_ROOF_W, CAC_ROOF_THK,
                object_type="ContainmentRoof",
                pset_name="Pset_DCM_Containment",
                pset_props={
                    "Tag": tag,
                    "Contains": contains,
                    "Component": "ROOF",
                    "PanelSide": side,
                    "RoofWidth_mm": CAC_ROOF_W,
                    "RoofThickness_mm": CAC_ROOF_THK,
                    "RoofUnderside_mm": CAC_ROOF_Z_BOT,
                },
            )
        # 4 End Doors per aisle (placed flush outside roof ends, Z in [0, 2055.5], zero overlap)
        door_xs = [
            ("D1", wx0 - CAC_DOOR_THK / 2.0),
            ("D2", wx1 + CAC_DOOR_THK / 2.0),
            ("D3", ex0 - CAC_DOOR_THK / 2.0),
            ("D4", ex1 + CAC_DOOR_THK / 2.0),
        ]
        for dlabel, dcx in door_xs:
            _create_placed_box(
                f, storey, body_ctx,
                "IfcDoor", "USERDEFINED", f"{tag}-{dlabel}",
                dcx, y_cl, 0.0,
                CAC_DOOR_THK, CAC_DOOR_W, CAC_DOOR_H,
                object_type="ContainmentDoor",
                pset_name="Pset_DCM_Containment",
                pset_props={
                    "Tag": tag,
                    "Contains": contains,
                    "Component": "END_DOOR",
                    "DoorThickness_mm": CAC_DOOR_THK,
                    "DoorWidth_mm": CAC_DOOR_W,
                    "DoorHeight_mm": CAC_DOOR_H,
                },
            )

    # -------------------------------------------------------------------------
    # G. SPRINKLER HEADS (63 CEILING + 16 IN-AISLE = 79)
    # -------------------------------------------------------------------------
    spk_idx = 0
    for j in range(7):
        gy = 1500.0 + 3000.0 * j
        for i in range(9):
            gx = 1500.0 + 3000.0 * i
            sx, sy = CEIL_SPK_RELOC.get((gx, gy), (gx, gy))
            spk_idx += 1
            _create_placed_cyl(
                f, storey, body_ctx,
                "IfcFireSuppressionTerminal", "SPRINKLER", f"SPK-C{spk_idx:02d}",
                sx, sy, Z_CEIL_DEFLECTOR,
                SPRINKLER_RADIUS, Z_CEILING_SOFFIT - Z_CEIL_DEFLECTOR, axis="Z",
                pset_name="Pset_DCM_Sprinkler",
                pset_props={
                    "Location": "CEILING",
                    "DeflectorElevation_mm": Z_CEIL_DEFLECTOR,
                    "StandoffClear_mm": SPRINKLER_STANDOFF,
                    "Relocated": (sx != gx or sy != gy),
                },
            )

    ia_idx = 0
    for tag, _, y_cl, _, _ in CAC_AISLES:
        for sx in IN_AISLE_SPK_XS:
            ia_idx += 1
            _create_placed_cyl(
                f, storey, body_ctx,
                "IfcFireSuppressionTerminal", "SPRINKLER", f"SPK-A{ia_idx:02d}",
                sx, y_cl, IN_AISLE_DEFLECTOR_Z,
                SPRINKLER_RADIUS, CAC_ROOF_Z_BOT - IN_AISLE_DEFLECTOR_Z, axis="Z",
                pset_name="Pset_DCM_Sprinkler",
                pset_props={
                    "Location": "IN-AISLE",
                    "ContainmentTag": tag,
                    "DeflectorElevation_mm": IN_AISLE_DEFLECTOR_Z,
                    "StandoffClear_mm": SPRINKLER_STANDOFF,
                },
            )

    # -------------------------------------------------------------------------
    # H. MEP SERVICE 1: TELECOM CABLE TRAY (CT-1, 683 x 127 mm, UNDER-FLOOR)
    # -------------------------------------------------------------------------
    # Flush-butt junctions: 0.0 mm overlap, 0.0 mm gap, 1 connected network reaching (0, 9900)
    ct_hw = CT_W / 2.0
    ct_z_bot = CT_Z - CT_H / 2.0
    ct_segments = [
        # (name, x0, x1, y0, y1, axis_dir)
        ("CT-HDR-CD", 0.0, 17100.0, 9900.0 - ct_hw, 9900.0 + ct_hw, "X"),
        ("CT-TRK-S", TRUNK_X - ct_hw, TRUNK_X + ct_hw, 4500.0 - ct_hw, 9900.0 - ct_hw, "Y"),
        ("CT-TRK-N", TRUNK_X - ct_hw, TRUNK_X + ct_hw, 9900.0 + ct_hw, 15300.0 + ct_hw, "Y"),
        ("CT-HDR-AB", TRUNK_X + ct_hw, 17100.0, 4500.0 - ct_hw, 4500.0 + ct_hw, "X"),
        ("CT-HDR-EF", TRUNK_X + ct_hw, 17500.0, 15300.0 - ct_hw, 15300.0 + ct_hw, "X"),
    ]
    for name, x0, x1, y0, y1, adir in ct_segments:
        length = (x1 - x0) if adir == "X" else (y1 - y0)
        _create_placed_box(
            f, storey, body_ctx,
            "IfcCableCarrierSegment", "CABLETRAYSEGMENT", name,
            (x0 + x1) / 2.0, (y0 + y1) / 2.0, ct_z_bot,
            x1 - x0, y1 - y0, CT_H,
            pset_name="Pset_DCM_Pathway",
            pset_props={
                "Service": "TELECOM",
                "Tag": "CT-1",
                "Width_mm": CT_W,
                "Height_mm": CT_H,
                "Zone": "UNDERFLOOR",
                "Elevation_FF_mm": CT_Z,
                "BottomZ_mm": ct_z_bot,
                "TopZ_mm": ct_z_bot + CT_H,
                "Length_mm": round(length, 2),
            },
        )

    # -------------------------------------------------------------------------
    # I. MEP SERVICE 2: POWER BUSWAY (BW-1, 128 x 147 mm, OVERHEAD)
    # -------------------------------------------------------------------------
    bw_hw = BW_W / 2.0
    bw_z_bot = BW_Z - BW_H / 2.0
    bw_segments = [
        ("BW-HDR-CD", 0.0, 17100.0, 9900.0 - bw_hw, 9900.0 + bw_hw, "X"),
        ("BW-TRK-S", TRUNK_X - bw_hw, TRUNK_X + bw_hw, 4500.0 - bw_hw, 9900.0 - bw_hw, "Y"),
        ("BW-TRK-N", TRUNK_X - bw_hw, TRUNK_X + bw_hw, 9900.0 + bw_hw, 15300.0 + bw_hw, "Y"),
        ("BW-HDR-AB", TRUNK_X + bw_hw, 17100.0, 4500.0 - bw_hw, 4500.0 + bw_hw, "X"),
        ("BW-HDR-EF", TRUNK_X + bw_hw, 17500.0, 15300.0 - bw_hw, 15300.0 + bw_hw, "X"),
    ]
    for name, x0, x1, y0, y1, adir in bw_segments:
        length = (x1 - x0) if adir == "X" else (y1 - y0)
        _create_placed_box(
            f, storey, body_ctx,
            "IfcCableSegment", "BUSBARSEGMENT", name,
            (x0 + x1) / 2.0, (y0 + y1) / 2.0, bw_z_bot,
            x1 - x0, y1 - y0, BW_H,
            pset_name="Pset_DCM_Pathway",
            pset_props={
                "Service": "POWER",
                "Tag": "BW-1",
                "Width_mm": BW_W,
                "Height_mm": BW_H,
                "Zone": "OVERHEAD",
                "Elevation_FF_mm": BW_Z,
                "BottomZ_mm": bw_z_bot,
                "TopZ_mm": bw_z_bot + BW_H,
                "Length_mm": round(length, 2),
            },
        )

    # -------------------------------------------------------------------------
    # J. MEP SERVICE 3: CHILLED-WATER PIPE (CHW-1, OD 168.3 mm, UNDER-FLOOR)
    # -------------------------------------------------------------------------
    chw_segments = [
        # (name, x0, y0, z0, length, axis)
        ("CHW-ENTRY", 0.0, 9900.0, CHW_Z, TRUNK_X - CHW_R, "X"),
        ("CHW-TRK-W", TRUNK_X, 1800.0 - CHW_R, CHW_Z, (15600.0 + CHW_R) - (1800.0 - CHW_R), "Y"),
        ("CHW-HDR-A-PERIM", TRUNK_X + CHW_R, 1800.0, CHW_Z, 24600.0 - (TRUNK_X + CHW_R), "X"),
        ("CHW-HDR-BC", TRUNK_X + CHW_R, 7200.0, CHW_Z, 17100.0 - (TRUNK_X + CHW_R), "X"),
        ("CHW-HDR-DE", TRUNK_X + CHW_R, 12600.0, CHW_Z, 17100.0 - (TRUNK_X + CHW_R), "X"),
        ("CHW-HDR-F", TRUNK_X + CHW_R, 15600.0, CHW_Z, 17500.0 - (TRUNK_X + CHW_R), "X"),
    ]
    for name, x0, y0, z0, length, axis in chw_segments:
        _create_placed_cyl(
            f, storey, body_ctx,
            "IfcPipeSegment", "RIGIDSEGMENT", name,
            x0, y0, z0, CHW_R, length, axis=axis,
            pset_name="Pset_DCM_Pathway",
            pset_props={
                "Service": "CHILLED_WATER",
                "Tag": "CHW-1",
                "BareOD_mm": 114.3,
                "Insulation_mm": 25.4,
                "JacketedOD_mm": CHW_OD,
                "Zone": "UNDERFLOOR",
                "Elevation_FF_mm": CHW_Z,
                "BottomZ_mm": CHW_Z - CHW_R,
                "TopZ_mm": CHW_Z + CHW_R,
                "Length_mm": round(length, 2),
            },
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    f.write(out_path)
    return f


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    build_model(out_file)
