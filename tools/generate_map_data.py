#!/usr/bin/env python3
"""Writes libs/proc_plots_snapstats/src/map_data.cpp: region outlines and city coordinates for the map procedures.

Usage:  python tools/generate_map_data.py <folder with the downloads> [<output file>]

The output is checked in, so a normal build needs neither this script nor the downloads.
Needs shapely >= 2.1 (coverage_simplify keeps shared borders identical). The archives are read in memory, not unpacked.

Sources (retrieved 2026-12-29):
  cb_2023_us_state_20m.zip              U.S. Census Bureau, Cartographic Boundary Files 2023, 1:20,000,000
      https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip
  2023_Gaz_place_national.zip           U.S. Census Bureau, 2023 Gazetteer Files, Places
      https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2023_Gazetteer/2023_Gaz_place_national.zip
  sub-est2023.csv                       U.S. Census Bureau, City and Town Population Totals 2020-2023
      https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/cities/totals/sub-est2023.csv
      Census: "free to use in a product or publication, however acknowledgement must be given to the
      U.S. Census Bureau as the source."
  ne_50m_admin_0_countries.zip          Natural Earth, countries 1:50,000,000 (de facto boundaries)
      https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip
  ne_10m_admin_1_states_provinces.zip   Natural Earth, states and provinces 1:10,000,000 (French departments)
      https://naciscdn.org/naturalearth/10m/cultural/ne_10m_admin_1_states_provinces.zip
  ne_10m_populated_places.zip           Natural Earth, populated places 1:10,000,000
      https://naciscdn.org/naturalearth/10m/cultural/ne_10m_populated_places.zip
      Natural Earth: public domain, https://www.naturalearthdata.com/about/terms-of-use/
The department codes and capital-letter names are those of the reference documentation (Demographic Map).
"""
import collections
import csv
import io
import pathlib
import re
import struct
import sys
import unicodedata
import zipfile

import shapely
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import polylabel

US_CITY_MIN_POPULATION = 25_000
WORLD_CITY_MIN_POPULATION = 100_000

DEPARTMENTS = """01 AIN|02 AISNE|03 ALLIER|04 ALPES-DE-HAUTE-PROVENCE|05 HAUTES-ALPES|06 ALPES-MARITIMES|07 ARDECHE|08 ARDENNES
|09 ARIEGE|10 AUBE|11 AUDE|12 AVEYRON|13 BOUCHES-DU-RHONE|14 CALVADOS|15 CANTAL|16 CHARENTE|17 CHARENTE-MARITIME|18 CHER
|19 CORREZE|21 COTE-D'OR|22 COTES-D'ARMOR|23 CREUSE|24 DORDOGNE|25 DOUBS|26 DROME|27 EURE|28 EURE-ET-LOIR|29 FINISTERE
|2A CORSE-DU-SUD|2B HAUTE-CORSE|30 GARD|31 HAUTE-GARONNE|32 GERS|33 GIRONDE|34 HERAULT|35 ILLE-ET-VILAINE|36 INDRE
|37 INDRE-ET-LOIRE|38 ISERE|39 JURA|40 LANDES|41 LOIR-ET-CHER|42 LOIRE|43 HAUTE-LOIRE|44 LOIRE-ATLANTIQUE|45 LOIRET|46 LOT
|47 LOT-ET-GARONNE|48 LOZERE|49 MAINE-ET-LOIRE|50 MANCHE|51 MARNE|52 HAUTE-MARNE|53 MAYENNE|54 MEURTHE-ET-MOSELLE|55 MEUSE
|56 MORBIHAN|57 MOSELLE|58 NIEVRE|59 NORD|60 OISE|61 ORNE|62 PAS-DE-CALAIS|63 PUY-DE-DOME|64 PYRENEES-ATLANTIQUES
|65 HAUTES-PYRENEES|66 PYRENEES-ORIENTALES|67 BAS-RHIN|68 HAUT-RHIN|69 RHONE|70 HAUTE-SAONE|71 SAONE-ET-LOIRE|72 SARTHE
|73 SAVOIE|74 HAUTE-SAVOIE|75 PARIS|76 SEINE-MARITIME|77 SEINE-ET-MARNE|78 YVELINES|79 DEUX-SEVRES|80 SOMME|81 TARN
|82 TARN-ET-GARONNE|83 VAR|84 VAUCLUSE|85 VENDEE|86 VIENNE|87 HAUTE-VIENNE|88 VOSGES|89 YONNE|90 TERRITOIRE DE BELFORT
|91 ESSONNE|92 HAUTS-DE-SEINE|93 SEINE-SAINT-DENIS|94 VAL-DE-MARNE|95 VAL-D'OISE"""


# ---- Reading ----------------------------------------------------------------------------------------------------
def member(archive, suffix):
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith(suffix))
        return z.read(name)


def read_dbf(data):
    count, header, size = struct.unpack("<IHH", data[4:12])
    fields, p = [], 32
    while data[p] != 0x0D:
        fields.append((data[p:p + 11].split(b"\0")[0].decode("ascii"), data[p + 16]))
        p += 32
    rows = []
    for i in range(count):
        q = header + i * size + 1
        row = {}
        for name, width in fields:
            row[name] = data[q:q + width].decode("utf-8").strip(" \0")
            q += width
        rows.append(row)
    return rows


def read_polygons(data):
    out, p = [], 100
    while p < len(data):
        length = struct.unpack(">i", data[p + 4:p + 8])[0] * 2
        body = data[p + 8:p + 8 + length]
        p += 8 + length
        kind = struct.unpack("<i", body[:4])[0]
        if kind == 0:
            out.append(None)
            continue
        assert kind == 5, f"shape type {kind}"
        parts, points = struct.unpack("<ii", body[36:44])
        starts = list(struct.unpack(f"<{parts}i", body[44:44 + 4 * parts])) + [points]
        xy = struct.unpack(f"<{2 * points}d", body[44 + 4 * parts:44 + 4 * parts + 16 * points])
        rings = [[(xy[2 * i], xy[2 * i + 1]) for i in range(a, b)] for a, b in zip(starts, starts[1:])]
        shells = [r for r in rings if Polygon(r).exterior.is_ccw is False]  # outer rings run clockwise
        holes = [r for r in rings if Polygon(r).exterior.is_ccw]
        polys = []
        for s in shells:
            area = Polygon(s)
            polys.append(Polygon(s, [h for h in holes if area.contains(Polygon(h).representative_point())]))
        out.append(MultiPolygon(polys))
    return out


# ---- Geometry ---------------------------------------------------------------------------------------------------
def simplify(shapes, tolerance, smallest_area, digits):
    """Simplified rings per region; islands below smallest_area are dropped unless a region has nothing larger."""
    out = []
    for original, s in zip(shapes, shapely.coverage_simplify(shapes, tolerance)):
        polys = [g for g in getattr(s, "geoms", [s]) if not g.is_empty]
        if not polys:  # simplified away: keep the original
            polys = list(original.geoms)
        largest = max(p.area for p in polys)
        rings = []
        for p in polys:
            if p.area < smallest_area and p.area < largest:
                continue
            for r in [p.exterior, *p.interiors]:
                pts = [(round(x, digits), round(y, digits)) for x, y in r.coords]
                pts = [q for i, q in enumerate(pts) if i == 0 or q != pts[i - 1]]
                if len(pts) < 4 and r is p.exterior and p.area == largest:
                    pts = list(r.coords)  # a tiny country: keep all digits
                if len(pts) >= 4:
                    rings.append(pts[:-1])
        assert rings
        out.append(rings)
    return out


def label_point(shape):
    big = max(shape.geoms, key=lambda g: g.area)
    p = polylabel(big, max(big.bounds[2] - big.bounds[0], big.bounds[3] - big.bounds[1]) / 200)
    return p.x, p.y


# ---- Names ------------------------------------------------------------------------------------------------------
def norm(name):
    """The comparison key of maps.cpp (normalized_name), good enough to look for namesakes here."""
    s = "".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c)).upper()
    s = re.sub(r"['’.]", "", s).replace("&", " AND ")
    words = re.sub(r"[^\w]+", " ", s).split()
    short = {"SAINT": "ST", "SAINTE": "STE", "FORT": "FT", "MOUNT": "MT"}
    return " ".join(short.get(w, w) for w in words)


def us_place_names(name):
    """'Nashville-Davidson metropolitan government (balance)' -> ['Nashville-Davidson', 'Nashville']"""
    s = name.replace(" (balance)", "")
    alias = re.search(r" \((.+)\)", s)  # San Buenaventura (Ventura) city
    if alias:
        s = s.replace(alias.group(0), "")
    joint = re.search(r" (metropolitan government|unified government|consolidated government|metro government|urban county|metro township)$", s)
    if joint:
        s = s[:joint.start()]
    else:
        s = re.sub(r" (city and borough|city|town|village|borough|municipality|CDP|corporation|comunidad|zona urbana)$", "", s)
    names = [s] if s != "Urban Honolulu" else ["Honolulu", s]
    if joint and re.search(r"[-/]", s):
        names.append(re.split(r"[-/]", s)[0])
        if s.endswith(" County"):
            names.append(s[:-7])
    if alias:
        names.append(alias.group(1))
    return names


# ---- Output -----------------------------------------------------------------------------------------------------
def c_string(s):
    out = ['"']
    hex_before = False
    for b in s.encode("utf-8"):
        ch = chr(b)
        if ch in '"\\':
            out.append("\\" + ch)
            hex_before = False
        elif 32 <= b < 127:
            out.append('""' + ch if hex_before and ch in "0123456789abcdefABCDEF" else ch)
            hex_before = False
        else:
            out.append(f"\\x{b:02X}")
            hex_before = True
    return "".join(out) + '"'


def write_map(f, name, regions):
    points, rings, rows = [], [], []
    for r in regions:
        first_ring = len(rings)
        for ring in r["rings"]:
            rings.append((len(points), len(ring)))
            points += ring
        lx, ly = r["label"]
        rows.append(f"    {{{c_string('|'.join(r['ids']))}, {c_string('|'.join(r['aliases']))}, "
                    f"{lx:.3f}, {ly:.3f}, {first_ring}, {len(rings) - first_ring}}},")
    numbers = [str(round(v * 10000)) for p in points for v in p]
    f.write(f"constexpr std::int32_t k{name}Points[] = {{  // 1e-4 degrees: longitude, latitude\n")
    for i in range(0, len(numbers), 24):
        f.write(",".join(numbers[i:i + 24]) + ",\n")
    f.write(f"}};\nconstexpr MapRingData k{name}Rings[] = {{\n")
    for i in range(0, len(rings), 12):
        f.write("".join(f"{{{a},{b}}}," for a, b in rings[i:i + 12]) + "\n")
    f.write(f"}};\nconstexpr MapRegionData k{name}Regions[] = {{\n" + "\n".join(rows) + "\n};\n\n")
    print(f"{name}: {len(regions)} regions, {len(rings)} rings, {len(points)} points")


def drop_shared_aliases(regions, what):
    seen = collections.defaultdict(set)
    for i, r in enumerate(regions):
        for a in r["ids"] + r["aliases"]:
            seen[norm(a)].add(i)
    for i, r in enumerate(regions):
        keep = []
        for a in r["aliases"]:
            if len(seen[norm(a)]) > 1:
                print(f"{what}: '{a}' is not unique and is dropped from {r['ids'][0]}")
            elif norm(a) not in {norm(x) for x in r["ids"] + keep}:
                keep.append(a)
        r["aliases"] = keep


def main():
    src = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else (
        pathlib.Path(__file__).resolve().parents[1] / "libs/proc_plots_snapstats/src/map_data.cpp")

    def load(name):
        found = sorted(src.rglob(name))
        assert found, f"{name} is missing below {src}"
        return found[0]

    def layer(name, wanted):
        rows, shapes = read_dbf(member(load(name), ".dbf")), read_polygons(member(load(name), ".shp"))
        return [(r, s) for r, s in zip(rows, shapes, strict=True) if s is not None and wanted(r)]

    # U.S. states and the District of Columbia
    states = sorted(layer("cb_2023_us_state_20m.zip", lambda r: r["STUSPS"] != "PR"), key=lambda t: t[0]["STUSPS"])
    assert len(states) == 51
    # The Aleutian Islands cross the date line.
    shapes = [shapely.transform(s, lambda xy: xy - (xy[:, :1] > 0) * [360.0, 0.0]) for _, s in states]
    us = [{"ids": [r["STUSPS"], r["NAME"]], "aliases": ["Washington DC"] if r["STUSPS"] == "DC" else re.findall(r"^[NSW] .+", re.sub(r"^(N|S|W)(orth|outh|est) ", r"\1 ", r["NAME"])),
           "label": label_point(s), "rings": rings}
          for (r, _), s, rings in zip(states, shapes, simplify(shapes, 0.05, 0.004, 3))]

    # French departments; the names come from the reference documentation
    codes = dict(d.strip().split(" ", 1) for d in DEPARTMENTS.replace("\n", "").split("|"))
    french = sorted(layer("ne_10m_admin_1_states_provinces.zip",
                          lambda r: r["adm0_a3"] == "FRA" and r["iso_3166_2"][3:] in codes), key=lambda t: t[0]["iso_3166_2"])
    assert len(french) == 96
    france = [{"ids": [r["iso_3166_2"][3:], codes[r["iso_3166_2"][3:]]], "aliases": [r["iso_3166_2"], r["name_fr"]],
               "label": label_point(s), "rings": rings}
              for (r, s), rings in zip(french, simplify([s for _, s in french], 0.02, 0.0005, 3))]
    drop_shared_aliases(france, "France")

    # Countries. Dependencies share the ISO code of their owner in some records; those keep Natural Earth's own code.
    countries = sorted(layer("ne_50m_admin_0_countries.zip", lambda r: True), key=lambda t: t[0]["NAME_EN"])
    iso2 = {r["ISO_A2_EH"] for r, _ in countries}
    world = []
    for (r, s), rings in zip(countries, simplify([s for _, s in countries], 0.2, 0.05, 2)):
        own = r["TYPE"] != "Dependency"
        a3 = r["ISO_A3"] if r["ISO_A3"] != "-99" else (r["ISO_A3_EH"] if own and r["ISO_A3_EH"] != "-99" else r["ADM0_A3"])
        a2 = r["ISO_A2"] if r["ISO_A2"] != "-99" else (r["ISO_A2_EH"] if own else "-99")
        names = [a2, r["ADM0_A3"]] + [r[k] for k in ("NAME", "NAME_LONG", "ADMIN", "FORMAL_EN", "NAME_CIAWF", "NAME_SORT", "NAME_ALT",
                                                     "BRK_NAME", "GEOUNIT", "NAME_FR")]
        if re.fullmatch(r"([A-Z]\.){2,}", r["ABBREV"]) and norm(r["ABBREV"]) not in iso2:  # U.K., U.S.A.
            names.append(r["ABBREV"])
        world.append({"ids": [a3, r["NAME_EN"]], "aliases": [n for n in dict.fromkeys(names) if n and n != "-99" and len(n) > 1],
                      "label": (float(r["LABEL_X"]), float(r["LABEL_Y"])), "rings": rings})
    drop_shared_aliases(world, "World")
    a2_of = {r["ADM0_A3"]: w["ids"][0] for (r, _), w in zip(countries, world)}

    # U.S. cities: every gazetteer place is read to find namesakes, incorporated places of some size are kept.
    population = {}
    with open(load("sub-est2023.csv"), encoding="latin-1", newline="") as f:
        for r in csv.DictReader(f):
            if r["SUMLEV"] in ("162", "170", "172"):
                key = r["STATE"] + r["PLACE"]
                population[key] = max(population.get(key, 0), int(r["POPESTIMATE2023"]))
    state_of = {r["NAME"]: r["STUSPS"] for r, _ in states}
    places, bare = [], collections.Counter()
    text = member(load("2023_Gaz_place_national.zip"), ".txt").decode("utf-8")
    for r in csv.DictReader(io.StringIO(text), delimiter="\t"):
        r = {k.strip(): v.strip() for k, v in r.items()}
        if r["USPS"] not in state_of.values():
            continue
        names = us_place_names(r["NAME"])
        for n in {norm(n) for n in names}:
            bare[n] += 1
        places.append((names, r["USPS"], float(r["INTPTLONG"]), float(r["INTPTLAT"]), population.get(r["GEOID"], 0)))
    by_name = collections.defaultdict(list)
    for p in places:
        for n in p[0]:
            by_name[norm(n), p[1]].append(p)
    ne = [r for r in read_dbf(member(load("ne_10m_populated_places.zip"), ".dbf"))]

    def ne_names(r):
        names = [r["NAME"], r["NAMEASCII"], *r["NAMEALT"].split("|"), r["NAME_EN"], r["NAME_FR"]]
        unique = {}
        for n in names:
            if n.strip():
                unique.setdefault(norm(n), n.strip())
        if norm(r["ADM1NAME"]) != norm(r["NAME"]):
            unique.pop(norm(r["ADM1NAME"]), None)  # 'West Yorkshire' is listed as another name of Leeds
        return list(unique.values())

    cities = {id(p): (p[0], p[1], "USA", p[2], p[3], p[4]) for p in places if p[4] >= US_CITY_MIN_POPULATION}
    extra = []
    for r in ne:  # adds Honolulu, Arlington and other places without a government of their own
        state = state_of.get(r["ADM1NAME"])
        if r["ADM0_A3"] != "USA" or not state:
            continue
        found = {id(p): p for n in ne_names(r) for p in by_name.get((norm(n), state), [])}
        near = [p for p in found.values() if abs(p[2] - float(r["LONGITUDE"])) < 0.8 and abs(p[3] - float(r["LATITUDE"])) < 0.3]
        if len(near) == 1:
            p = near[0]
            cities[id(p)] = (p[0], p[1], "USA", p[2], p[3], p[4] or float(r["POP_MIN"]))
        elif not near:
            extra.append((ne_names(r)[:1], state, "USA", float(r["LONGITUDE"]), float(r["LATITUDE"]), float(r["POP_MIN"])))
    world_names = collections.Counter(n for r in ne if r["ADM0_A3"] != "USA" for n in {norm(n) for n in ne_names(r)})
    for r in ne:
        if r["ADM0_A3"] == "USA" or r["ADM0_A3"] not in a2_of:
            continue
        if float(r["POP_MAX"]) >= WORLD_CITY_MIN_POPULATION or "Admin-0 capital" in r["FEATURECLA"] or r["ADM0_A3"] == "FRA":
            extra.append((ne_names(r), r["ADM1NAME"], a2_of[r["ADM0_A3"]], float(r["LONGITUDE"]), float(r["LATITUDE"]), float(r["POP_MAX"])))
    rows = []
    for names, admin, country, lon, lat, people in [*cities.values(), *extra]:
        own, other = (bare, world_names) if country == "USA" else (world_names, bare)
        # 1: only place of this name in its own source; 2: in both sources
        scope = min((2 if other[norm(n)] == 0 else 1) if own[norm(n)] <= 1 else 0 for n in names)
        rows.append((country != "USA", country, admin, names, lon, lat, scope, max(0, round(people / 1000))))
    rows.sort(key=lambda r: (r[0], r[1], r[2], norm(r[3][0]), r[4]))
    print(f"{len(rows)} cities, {sum(1 for r in rows if not r[0])} in the U.S.")

    folds = []
    special = {"ß": "SS", "Æ": "AE", "æ": "AE", "Ø": "O", "ø": "O", "Œ": "OE", "œ": "OE", "Ł": "L", "ł": "L", "Đ": "D", "đ": "D",
               "Ð": "D", "ð": "D", "Þ": "TH", "þ": "TH", "ı": "I", "ħ": "H", "Ħ": "H", "ə": "E", "Ə": "E"}
    for cp in [*range(0xC0, 0x250), 0x259, *range(0x1E00, 0x1F00)]:
        ch = chr(cp)
        base = special.get(ch) or "".join(c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c)).upper()
        if base.isascii() and base.isalpha():
            folds.append((cp, base))

    buffer = io.StringIO()
    buffer.write('''// Generated by tools/generate_map_data.py. Do not edit.
//
// Region outlines and city coordinates for the map procedures, simplified for small-scale display only.
// - U.S. states: U.S. Census Bureau, Cartographic Boundary Files 2023 (1:20,000,000); free to use with acknowledgement.
// - Countries and French departments: Natural Earth 1:50m and 1:10m, public domain. Boundaries are de facto.
// - Cities: U.S. Census Bureau, 2023 Gazetteer Files and Population Estimates 2023; Natural Earth populated places 1:10m.
// Addresses and terms are listed in the script.
#include "maps.hpp"

namespace st::proc::maps {
namespace {

''')
    write_map(buffer, "Us", us)
    write_map(buffer, "World", world)
    write_map(buffer, "France", france)
    buffer.write("constexpr CityData kCities[] = {\n")
    for _, country, admin, names, lon, lat, scope, people in rows:
        buffer.write(f"    {{{c_string('|'.join(names))}, {c_string(admin)}, {c_string(country)}, {lon:.4f}, {lat:.4f}, {scope}, {people}}},\n")
    buffer.write("};\n\n// Latin letters without their accents (Unicode canonical decomposition)\nconstexpr LetterFold kFolds[] = {\n")
    for i in range(0, len(folds), 8):
        buffer.write("    " + "".join(f'{{0x{cp:04X}, "{b}"}}, ' for cp, b in folds[i:i + 8]).rstrip() + "\n")
    buffer.write('''};

}  // namespace

MapData us_states_data() { return {kUsRegions, kUsRings, kUsPoints}; }
MapData world_data() { return {kWorldRegions, kWorldRings, kWorldPoints}; }
MapData france_data() { return {kFranceRegions, kFranceRings, kFrancePoints}; }
std::span<const CityData> city_data() { return kCities; }
std::span<const LetterFold> letter_folds() { return kFolds; }

}  // namespace st::proc::maps
''')
    out.write_text(buffer.getvalue(), encoding="ascii", newline="\n")
    print(f"{out}: {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
