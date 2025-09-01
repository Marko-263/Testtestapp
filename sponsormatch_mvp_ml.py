# SponsorMatch – Auto + ML + pydeck-karta + robust koordinatfix + förbättrade företagsnamn
# Kör: streamlit run sponsormatch_mvp_ml.py
from pathlib import Path
import re
import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk  # karta

# ---- ML (unsupervised) imports ----
ML_AVAILABLE = True
ML_IMPORT_ERROR = ""
try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
except Exception as _e:
    ML_AVAILABLE = False
    ML_IMPORT_ERROR = str(_e)

# ---- Projektion (valfritt, för SWEREF/RT90 → WGS84) ----
PROJ_AVAILABLE = True
PROJ_ERR = ""
try:
    from pyproj import Transformer
except Exception as _e:
    PROJ_AVAILABLE = False
    PROJ_ERR = str(_e)

# ================== KONSTANTER ==================
TOP_N = 10                                # hur många som visas
ML_WEIGHT = 0.35 if ML_AVAILABLE else 0.0 # vikt för ML-score i hybrid
TARGET_MIN_CANDIDATES = 25                # minst så många kandidater inom auto-radie
RADIUS_STEPS = [25, 50, 75, 100, 150, 200]  # km
KMIN, KMAX = 6, 24                        # klusterintervall

# ================== Hjälpare ==================
def _clean_coords(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    if "latitude" in df.columns:  df["latitude"]  = pd.to_numeric(df["latitude"], errors="coerce")
    if "longitude" in df.columns: df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["latitude", "longitude"])
    df = df[df["latitude"].between(-90, 90) & df["longitude"].between(-180, 180)]
    dropped = before - len(df)
    if dropped > 0:
        st.caption(f"⚠️ {dropped} rad(er) med ogiltiga koordinater togs bort i **{label}**.")
    return df

def is_latlon_in_sweden(lat: float, lon: float) -> bool:
    try:
        return (55.0 <= float(lat) <= 69.5) and (10.5 <= float(lon) <= 24.5)
    except Exception:
        return False

def maybe_swap_latlon(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """Byt plats på lat/lon om majoriteten ser ut att vara omkastad."""
    if not {"latitude", "longitude"} <= set(df.columns):
        return df
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    ok = np.mean([is_latlon_in_sweden(a, b) for a, b in zip(lat, lon)])
    ok_swapped = np.mean([is_latlon_in_sweden(b, a) for a, b in zip(lat, lon)])
    if np.nan_to_num(ok_swapped) > np.nan_to_num(ok) + 0.3:
        df = df.copy()
        df[["latitude", "longitude"]] = df[["longitude", "latitude"]]
        st.warning(f"↔️ Upptäckte omkastade koordinater i **{label}** och bytte latitude/longitude.")
    return df

def try_convert_projected_to_wgs(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """För data där lat/lon egentligen är projicerade X/Y (SWEREF/RT90)."""
    if not PROJ_AVAILABLE or not {"latitude","longitude"} <= set(df.columns):
        if not PROJ_AVAILABLE:
            st.info(f"🧭 {label}: Installera 'pyproj' för att auto-konvertera SWEREF/RT90 → WGS84.")
        return df
    d = df.copy()
    lat = pd.to_numeric(d["latitude"], errors="coerce")
    lon = pd.to_numeric(d["longitude"], errors="coerce")
    many_big = ((lat.abs() > 1000).mean() > 0.6) or ((lon.abs() > 1000).mean() > 0.6)
    if not many_big:
        return d

    # Vanliga EPSG för Sverige
    candidates = [3006, 3011, 3012, 3013, 3014, 3015, 3016, 3017, 3018, 3021]

    def score_solution(lat_try, lon_try):
        in_se = np.array([is_latlon_in_sweden(a, b) for a, b in zip(lat_try, lon_try)])
        return in_se.mean()

    best = -1.0
    best_lat, best_lon, best_epsg, best_order = None, None, None, None
    for epsg in candidates:
        try:
            tf = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)  # (E,N) -> (lon,lat)
            # Antag A: lon-kolumn ~ E, lat-kolumn ~ N
            lon1, lat1 = tf.transform(lon.values, lat.values)
            sc1 = score_solution(lat1, lon1)
            if sc1 > best:
                best = sc1; best_lat, best_lon = lat1, lon1; best_epsg = epsg; best_order = "lon=E, lat=N"

            # Antag B: lat-kolumn ~ E, lon-kolumn ~ N
            lon2, lat2 = tf.transform(lat.values, lon.values)
            sc2 = score_solution(lat2, lon2)
            if sc2 > best:
                best = sc2; best_lat, best_lon = lat2, lon2; best_epsg = epsg; best_order = "lat=E, lon=N"
        except Exception:
            continue

    if best >= 0.6:  # minst 60% hamnar rimligt i Sverige
        d["latitude"] = best_lat
        d["longitude"] = best_lon
        st.warning(f"🗺️ Konverterade projicerade koordinater till WGS84 i **{label}** (EPSG:{best_epsg}, {best_order}).")
    return d

# Geokodning (cache: undviker upprepade anrop)
@st.cache_data(show_spinner=False)
def geocode_association(name: str, address: str|None, postal: str|None, city: str|None, municipality: str|None):
    try:
        from geopy.geocoders import Nominatim
        geolocator = Nominatim(user_agent="sponsormatch-geo/1.0")
        parts = []
        if address: parts.append(str(address))
        if postal:  parts.append(str(postal))
        if city:    parts.append(str(city))
        if municipality and str(municipality).strip().lower() != str(city).strip().lower():
            parts.append(str(municipality))
        parts.append("Sweden")
        if len([p for p in [address, city, municipality] if p]) <= 1:
            parts.insert(0, name)
        query = ", ".join([p for p in parts if p and str(p).strip()])
        res = geolocator.geocode(query, exactly_one=True, country_codes="se", timeout=10)
        if not res and municipality:
            res = geolocator.geocode(f"{name}, {municipality}, Sweden", exactly_one=True, country_codes="se", timeout=10)
        if not res:
            return None, None, None
        return float(res.latitude), float(res.longitude), res.address
    except Exception:
        return None, None, None

def maybe_geocode_invalid_assocs(df: pd.DataFrame) -> pd.DataFrame:
    """Geokoda föreningar som saknar eller har orimliga koordinater (begränsad mängd per körning)."""
    MAX_GEOCODE = 30
    need_idx = df[
        ~df[["latitude","longitude"]].apply(lambda r: is_latlon_in_sweden(r["latitude"], r["longitude"]), axis=1)
    ].index.tolist()[:MAX_GEOCODE]
    fixed = 0
    for i in need_idx:
        row = df.loc[i]
        lat, lon, _ = geocode_association(
            str(row.get("name", "")),
            row.get("address"), row.get("postal_code"), row.get("city"), row.get("municipality")
        )
        if lat is not None and lon is not None:
            df.at[i, "latitude"] = lat
            df.at[i, "longitude"] = lon
            fixed += 1
    if fixed > 0:
        st.info(f"📍 Geokodade {fixed} förening(ar) med saknade/ogiltiga koordinater (max {MAX_GEOCODE} per körning).")
    return df

def _normalize_companies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mappar vanliga svenska kolumner -> name/lat/lon/size_bucket/district
    och ersätter platshållarnamn som 'companies123' med bästa tillgängliga namnkolumn.
    """
    df = df.copy()

    # 1) name: välj bästa kända kandidat om 'name' saknas
    if "name" not in df.columns:
        for cand in ["Företagsnamn", "Bolagsnamn", "Company name", "Company", "Namn", "Företag", "Org.namn"]:
            if cand in df.columns:
                df["name"] = df[cand].astype(str).str.strip()
                break

    # Om fortfarande saknas: ta första textkolumn som fallback
    if "name" not in df.columns:
        text_cols = [c for c in df.columns
                     if c not in ["latitude","longitude","size_bucket","district"]
                     and df[c].dtype == object]
        df["name"] = df[text_cols[0]].astype(str).str.strip() if text_cols else "Okänt företag"

    # 2) lat/lon måste finnas
    if "latitude" not in df.columns or "longitude" not in df.columns:
        raise ValueError("Kunde inte hitta 'latitude' och/eller 'longitude' i företagsfilen.")

    # 3) size_bucket (från Anställda om det finns)
    if "size_bucket" not in df.columns:
        size_col = None
        for cand in ["Anställda", "anställda", "Employees", "Employee_count"]:
            if cand in df.columns:
                size_col = cand; break
        if size_col:
            emp = pd.to_numeric(df[size_col], errors="coerce")
            def bucket(n):
                if pd.isna(n): return "unknown"
                n = float(n)
                if n < 10: return "small"
                if n < 50: return "medium"
                if n < 250: return "large"
                return "enterprise"
            df["size_bucket"] = emp.map(bucket)
        else:
            df["size_bucket"] = "unknown"

    # 4) district (valfritt)
    if "district" not in df.columns:
        for cand in ["Postort", "Kommun", "kommun", "Ort", "Stad", "Region", "Län", "City", "Municipality"]:
            if cand in df.columns:
                df["district"] = df[cand].astype(str).str.strip().replace({"": "Unknown"})
                break
        if "district" not in df.columns:
            df["district"] = "Unknown"

    # 5) Rensa typer
    df["latitude"]  = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df["size_bucket"] = df["size_bucket"].astype(str).str.strip().str.lower()

    # 6) Upptäck och ersätt platshållarnamn som 'companies123'
    PLACEHOLDER_PAT = re.compile(r"^\s*(companies?|company|comp)\s*\d+\s*$", re.I)

    def is_placeholder(s: str) -> bool:
        s = str(s or "").strip()
        return (s == "" or s.lower() == "nan" or bool(PLACEHOLDER_PAT.match(s)))

    share_placeholder = df["name"].astype(str).map(is_placeholder).mean()

    if share_placeholder >= 0.5:
        # Försök hitta bättre kolumn
        preferred = [c for c in ["Företagsnamn", "Bolagsnamn", "Company name", "Company", "Namn"] if c in df.columns]
        candidate_cols = preferred + [
            c for c in df.columns
            if c not in ["latitude","longitude","size_bucket","district","name"]
        ]

        best_col, best_score = None, -1.0
        for c in candidate_cols:
            vals = df[c].astype(str)
            numeric_ratio = pd.to_numeric(vals, errors="coerce").notna().mean()
            if numeric_ratio > 0.3:
                continue
            uniq_ratio = (vals.nunique() / max(len(vals), 1))
            avg_len = vals.str.len().mean()
            placeholder_ratio = vals.map(is_placeholder).mean()
            score = uniq_ratio + (avg_len / 30.0) - placeholder_ratio
            if score > best_score:
                best_score, best_col = score, c

        if best_col:
            df["name"] = df[best_col].astype(str).str.strip()

    return df[["name", "latitude", "longitude", "size_bucket", "district"]]

# Vectoriserad haversine
def haversine_km(lat1, lon1, lat2v, lon2v) -> np.ndarray:
    R = 6371.0
    φ1 = np.radians(lat1); λ1 = np.radians(lon1)
    φ2 = np.radians(lat2v); λ2 = np.radians(lon2v)
    dφ = φ2 - φ1; dλ = λ2 - λ1
    a = np.sin(dφ/2)**2 + np.cos(φ1) * np.cos(φ2) * np.sin(dλ/2)**2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

# ================== Data-laddning ==================
@st.cache_data
def load_data():
    base = Path(__file__).resolve().parent
    assoc_candidates = [base / "associations_prepared.csv", base / "data" / "associations_prepared.csv"]
    comp_candidates  = [base / "bolag_geokodade.xlsx",    base / "data" / "bolag_geokodade.xlsx"]

    assoc_path = next((p for p in assoc_candidates if p.exists()), None)
    comp_path  = next((p for p in comp_candidates  if p.exists()), None)

    if not assoc_path:
        st.error("❌ Hittar inte **associations_prepared.csv** i samma mapp eller i **data/**.")
        st.write("Sökta sökvägar:", [str(p) for p in assoc_candidates]); st.stop()
    if not comp_path:
        st.error("❌ Hittar inte **bolag_geokodade.xlsx** i samma mapp eller i **data/**.")
        st.write("Sökta sökvägar:", [str(p) for p in comp_candidates]); st.stop()

    # Läs
    assoc_df = pd.read_csv(assoc_path)
    required_assoc = ['name', 'latitude', 'longitude', 'size_bucket']
    miss_assoc = [c for c in required_assoc if c not in assoc_df.columns]
    if miss_assoc:
        st.error(f"❌ Följande kolumner saknas i associations_prepared.csv: {', '.join(miss_assoc)}"); st.stop()
    assoc_df["size_bucket"] = assoc_df["size_bucket"].astype(str).str.strip().str.lower()

    try:
        comp_raw = pd.read_excel(comp_path)
    except Exception as e:
        st.error(f"Misslyckades läsa {comp_path.name}: {e}\nTips: installera 'openpyxl'."); st.stop()
    comp_df = _normalize_companies(comp_raw)

    # ---- Koordinatfix: Företag ----
    comp_df = try_convert_projected_to_wgs(comp_df, "företag")
    comp_df = maybe_swap_latlon(comp_df, "företag")
    comp_df = comp_df.dropna(subset=["latitude","longitude"])

    # ---- Koordinatfix: Föreningar ----
    # 1) konvertera ev. projicerade koordinater
    assoc_df = try_convert_projected_to_wgs(assoc_df, "föreningar")
    # 2) swap omkastade lat/lon
    assoc_df = maybe_swap_latlon(assoc_df, "föreningar")
    # 3) se till att dessa kolumner finns för geokodning (om inte i CSV)
    for col in ["address", "postal_code", "city", "municipality"]:
        if col not in assoc_df.columns:
            assoc_df[col] = None
    # 4) geokoda saknade/orimliga (begränsad mängd per körning)
    assoc_df = maybe_geocode_invalid_assocs(assoc_df)
    # 5) filtrera bort rader som fortfarande inte är i Sverige
    before = len(assoc_df)
    assoc_df = assoc_df[
        assoc_df[["latitude","longitude"]].apply(lambda r: is_latlon_in_sweden(r["latitude"], r["longitude"]), axis=1)
    ].copy()
    dropped = before - len(assoc_df)
    if dropped > 0:
        st.warning(f"🚫 Tog bort {dropped} förening(ar) utan giltiga Sverige-koordinater.")

    return assoc_df, comp_df

associations, companies = load_data()

# ================== Baslinje-score (regler) ==================
def baseline_score(assoc_row: pd.Series, comps: pd.DataFrame, max_km: float) -> pd.DataFrame:
    lat_a, lon_a = float(assoc_row["latitude"]), float(assoc_row["longitude"])
    assoc_size = str(assoc_row["size_bucket"]).lower()

    dists = haversine_km(lat_a, lon_a, comps["latitude"].to_numpy(dtype=float), comps["longitude"].to_numpy(dtype=float))
    within = dists <= max_km
    c = comps.loc[within].copy()
    if c.empty:
        return pd.DataFrame(columns=["company","distance_km","size_bucket","district","score"])

    c["distance_km"] = np.round(dists[within], 1)
    size_match = (c["size_bucket"].astype(str).str.lower() == assoc_size).astype(float)
    size_score = np.where(size_match == 1.0, 1.0, 0.5)
    dist_part = 1.0 - (c["distance_km"].to_numpy(dtype=float) / max_km)
    score = dist_part * 0.6 + size_score * 0.4

    out = pd.DataFrame({
        "company": c["name"].values,
        "distance_km": c["distance_km"].values,
        "size_bucket": c["size_bucket"].values,
        "district": c["district"].values,
        "score": np.round(score, 3),
    }).sort_values("score", ascending=False).reset_index(drop=True)
    return out

# ================== Unsupervised ML (KMeans) ==================
SIZE_ORDER = {"unknown":0, "small":1, "medium":2, "large":3, "enterprise":4}
def _size_to_int(s) -> int:
    return SIZE_ORDER.get(str(s).strip().lower(), 0)

@st.cache_resource
def fit_unsup_model(full_companies: pd.DataFrame):
    """Träna KMeans en gång på hela företagsdatan (lat, lon, size_int)."""
    if not ML_AVAILABLE:
        raise RuntimeError(f"scikit-learn saknas: {ML_IMPORT_ERROR}")

    size_int = full_companies["size_bucket"].astype(str).str.lower().map(SIZE_ORDER).fillna(0).astype(int)
    X = np.column_stack([
        full_companies["latitude"].astype(float).to_numpy(),
        full_companies["longitude"].astype(float).to_numpy(),
        size_int.to_numpy(),
    ])

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    k_auto = int(np.sqrt(max(2, len(full_companies))))
    k = int(np.clip(k_auto, KMIN, KMAX))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)  # kompatibel n_init
    km.fit(Xs)
    centers = km.cluster_centers_
    return scaler, km, centers, k

def unsup_score_assoc_on_subset(assoc_row: pd.Series, subset: pd.DataFrame, scaler, km, centers) -> np.ndarray:
    size_int_comp = subset["size_bucket"].astype(str).str.lower().map(SIZE_ORDER).fillna(0).astype(int)
    Xc = np.column_stack([
        subset["latitude"].astype(float).to_numpy(),
        subset["longitude"].astype(float).to_numpy(),
        size_int_comp.to_numpy(),
    ])
    Xcs = scaler.transform(Xc)

    assoc_vec = np.array([[float(assoc_row["latitude"]),
                           float(assoc_row["longitude"]),
                           _size_to_int(assoc_row["size_bucket"])]])
    assoc_vec_s = scaler.transform(assoc_vec)

    cluster_idx = km.predict(assoc_vec_s)[0]
    centroid = centers[cluster_idx]
    d = np.linalg.norm(Xcs - centroid, axis=1)
    p95 = np.percentile(d, 95) if len(d) > 0 else 1.0
    p95 = max(p95, 1e-6)
    return 1.0 - np.clip(d / p95, 0.0, 1.0)  # 0..1

# ================== UI ==================
st.set_page_config(page_title="SponsorMatch (Auto)", layout="centered")
st.title("🌟 SponsorMatch")
st.caption("Automatisk matchning – välj förening och (om du vill) justera storlek.")

# Välj förening
assoc_names = associations["name"].dropna().sort_values().tolist()
selected_assoc = st.selectbox("Välj förening", assoc_names)
assoc_row = associations.loc[associations["name"] == selected_assoc].iloc[0]

# Välj/ändra föreningens storlek (override)
size_options = ["unknown", "small", "medium", "large", "enterprise"]
default_size = str(assoc_row.get("size_bucket", "unknown")).strip().lower()
if default_size not in size_options:
    default_size = "unknown"
sel_idx = size_options.index(default_size)
selected_size = st.selectbox("Välj storlek för föreningen", size_options, index=sel_idx, help="Påverkar matchningen.")

# Använd override: kopia med vald storlek
assoc_row_use = assoc_row.copy()
assoc_row_use["size_bucket"] = selected_size

st.write(
    f"**Storlek (vald):** {selected_size.capitalize()}  |  "
    f"**Koordinater:** ({assoc_row_use['latitude']}, {assoc_row_use['longitude']})"
)

# 1) Auto-radie som når TARGET_MIN_CANDIDATES
lat_a, lon_a = float(assoc_row_use["latitude"]), float(assoc_row_use["longitude"])
all_d = haversine_km(
    lat_a, lon_a,
    companies["latitude"].to_numpy(dtype=float),
    companies["longitude"].to_numpy(dtype=float),
)
chosen_radius = None
for r in RADIUS_STEPS:
    if np.sum(all_d <= r) >= TARGET_MIN_CANDIDATES:
        chosen_radius = r
        break
if chosen_radius is None:
    chosen_radius = RADIUS_STEPS[-1]

# 2) Baslinje (regler)
base_df = baseline_score(assoc_row_use, companies, max_km=chosen_radius)

# 3) ML (osupervised) – hybridpoäng
if ML_WEIGHT > 0.0:
    try:
        scaler, km, centers, k_used = fit_unsup_model(companies)
        subset = companies.merge(base_df[["company"]], left_on="name", right_on="company", how="inner")
        u = unsup_score_assoc_on_subset(assoc_row_use, subset, scaler, km, centers)
        subset = subset.assign(_unsup=u)[["name", "_unsup"]].rename(columns={"name": "company"})
        hybrid = base_df.merge(subset, on="company", how="left")
        hybrid["_unsup"] = hybrid["_unsup"].fillna(0.0)
        hybrid["score"] = (1 - ML_WEIGHT) * hybrid["score"] + ML_WEIGHT * hybrid["_unsup"]
        show = hybrid.sort_values("score", ascending=False).reset_index(drop=True)
        st.caption(
            f"Auto-radie: **{chosen_radius} km** • ML aktiv (KMeans k≈{k_used}, vikt {ML_WEIGHT:.2f}) • "
            f"Storlek vald: **{selected_size}**"
        )
    except Exception as e:
        st.caption(
            f"Auto-radie: **{chosen_radius} km** • ML av (skäl: {e}) • Storlek vald: **{selected_size}**"
        )
        show = base_df
else:
    st.caption(
        f"Auto-radie: **{chosen_radius} km** • ML av "
        f"{'(scikit-learn saknas)' if not ML_AVAILABLE else f'(vikt {ML_WEIGHT:.2f})'} • "
        f"Storlek vald: **{selected_size}**"
    )
    show = base_df

# 4) Visa resultat + förbättrad karta
if show.empty:
    st.warning("Inga matchande sponsorer hittades.")
else:
    st.success(f"Hittade {len(show)} kandidater inom {chosen_radius} km")
    st.dataframe(show.head(TOP_N), use_container_width=True)

    # ---- Bättre karta med pydeck (säker färgmap + inga *_x/*_y) ----
    try:
        top = companies.merge(
            show.head(TOP_N)[["company", "score", "distance_km"]],
            left_on="name", right_on="company", how="inner"
        ).copy()

        if "district" not in top.columns:
            top["district"] = "Unknown"
        top["size_bucket"] = top["size_bucket"].astype(str).str.lower().fillna("unknown")

        BUCKET_COLOR = {
            "small":      [33, 158, 188],
            "medium":     [103, 169, 207],
            "large":      [251, 128, 114],
            "enterprise": [227,  26,  28],
            "unknown":    [160, 160, 160],
        }
        # Viktigt: default med get() (fillna accepterar inte listor)
        top["color"] = top["size_bucket"].map(lambda k: BUCKET_COLOR.get(k, [120, 120, 120]))
        top["radius_m"] = (top["score"].astype(float) * 800.0 + 250.0).clip(lower=200.0, upper=2000.0)

        assoc_lat = float(assoc_row_use["latitude"])
        assoc_lon = float(assoc_row_use["longitude"])

        companies_layer = pdk.Layer(
            "ScatterplotLayer",
            data=top,
            get_position='[longitude, latitude]',
            get_fill_color='color',
            get_radius='radius_m',
            pickable=True,
            auto_highlight=True,
            stroked=True,
            get_line_color=[255,255,255],
            line_width_min_pixels=1,
        )

        assoc_layer = pdk.Layer(
            "ScatterplotLayer",
            data=[{"latitude": assoc_lat, "longitude": assoc_lon, "name": selected_assoc}],
            get_position='[longitude, latitude]',
            get_fill_color=[255, 215, 0],
            get_radius=350,
            pickable=False,
            stroked=True,
            get_line_color=[120, 100, 0],
            line_width_min_pixels=1,
        )

        lines_df = pd.DataFrame({
            "from_lon": assoc_lon, "from_lat": assoc_lat,
            "to_lon": top["longitude"].astype(float),
            "to_lat": top["latitude"].astype(float),
        })
        lines_layer = pdk.Layer(
            "LineLayer",
            data=lines_df,
            get_source_position='[from_lon, from_lat]',
            get_target_position='[to_lon, to_lat]',
            get_color=[130,130,130,140],
            get_width=2,
            pickable=False,
        )

        radius_layer = pdk.Layer(
            "ScatterplotLayer",
            data=[{"latitude": assoc_lat, "longitude": assoc_lon}],
            get_position='[longitude, latitude]',
            get_radius=int(chosen_radius * 1000),  # km -> meter
            get_fill_color=[0,0,0,0],
            stroked=True,
            get_line_color=[50, 120, 200, 140],
            line_width_min_pixels=2,
            pickable=False,
        )

        view_state = pdk.ViewState(
            latitude=assoc_lat, longitude=assoc_lon,
            zoom=9, min_zoom=4, max_zoom=16, pitch=0, bearing=0
        )

        tooltip = {
            "html": (
                "<b>{company}</b>"
                "<br/>Distans: {distance_km} km"
                "<br/>Storlek: {size_bucket}"
                "<br/>Score: {score}"
                "<br/>Distrikt: {district}"
            ),
            "style": {"backgroundColor": "#2c3e50", "color": "white"}
        }

        deck = pdk.Deck(
            initial_view_state=view_state,
            map_style="light",
            layers=[radius_layer, lines_layer, companies_layer, assoc_layer],
            tooltip=tooltip,
        )
        st.pydeck_chart(deck, use_container_width=True)

    except Exception as e:
        st.info(f"Kartvisning hoppades över (detalj: {e})")

    # Export
    csv_bytes = show.head(TOP_N).to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Ladda ned resultat (CSV)", data=csv_bytes,
                       file_name="sponsormatch_resultat.csv", mime="text/csv")
