"""Curated open-access scientific & Earth Observation documentation corpus for Hybrid RAG."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DocChunk:
    doc_id: str
    title: str
    category: str
    source_url: str
    text: str


OPEN_EO_CORPUS: tuple[DocChunk, ...] = (
    DocChunk(
        doc_id="s1-iw-01",
        title="Sentinel-1 Interferometric Wide (IW) Swath Mode",
        category="sentinel-1",
        source_url="https://sentinels.copernicus.eu/web/sentinel/user-guides/sentinel-1-sar",
        text=(
            "Sentinel-1 C-band SAR (5.405 GHz, wavelength ~5.55 cm) acquires land imagery primarily in "
            "Interferometric Wide (IW) swath mode using TOPSAR with 250 km swath width, 5 m x 20 m "
            "single-look complex (SLC) resolution, and dual VV+VH polarization."
        ),
    ),
    DocChunk(
        doc_id="s1-insar-02",
        title="C-Band Interferometric Coherence & Decorrelation",
        category="insar",
        source_url="https://sentinels.copernicus.eu/web/sentinel/user-guides/sentinel-1-sar/product-overview/interferometry",
        text=(
            "Interferometric coherence measures phase stability between two SAR passes. Over vegetated wetlands "
            "and snow-covered fens, C-band temporal decorrelation increases rapidly beyond 6 to 12 days; "
            "wet snow, freeze-thaw crusts, and standing surface water break phase continuity and cause unwrapping errors."
        ),
    ),
    DocChunk(
        doc_id="s1-hyp3-03",
        title="ASF HyP3 & MintPy Small Baseline Subset (SBAS)",
        category="insar",
        source_url="https://hyp3-docs.asf.alaska.edu/",
        text=(
            "ASF HyP3 generates on-demand Sentinel-1 InSAR pairs with GAMMA processing and SNAPHU phase unwrapping. "
            "MintPy inverts networks of unwrapped interferograms via Small Baseline Subset (SBAS), applying "
            "ERA5 tropospheric delay correction and temporal coherence masking."
        ),
    ),
    DocChunk(
        doc_id="s1-isce3-04",
        title="OPERA COMPASS & ISCE3 Geocoded SLC Processing",
        category="insar",
        source_url="https://github.com/opera-adt/COMPASS",
        text=(
            "OPERA COMPASS builds on NASA/JPL ISCE3 to produce coregistered Sentinel-1 burst geocoded SLC (CSLC) "
            "products aligned to a fixed UTM grid, simplifying burst-level interferometry and multi-temporal stacking."
        ),
    ),
    DocChunk(
        doc_id="s1-rvi-05",
        title="Dual-Pol Radar Vegetation Index (RVI)",
        category="sentinel-1",
        source_url="https://sentinels.copernicus.eu/web/sentinel/user-guides/sentinel-1-sar",
        text=(
            "For dual-polarization Sentinel-1 RTC backscatter in linear power (gamma0 or sigma0), the Radar "
            "Vegetation Index is approximated as RVI = 4 * VH / (VV + VH). Unlike optical NDVI, RVI provides "
            "all-weather canopy structure monitoring through persistent European cloud cover."
        ),
    ),
    DocChunk(
        doc_id="s2-scl-06",
        title="Sentinel-2 L2A Scene Classification Layer (SCL)",
        category="sentinel-2",
        source_url="https://sentinels.copernicus.eu/web/sentinel/technical-guides/sentinel-2-msi/level-2a/algorithm-overview",
        text=(
            "Sen2Cor produces the 20 m Scene Classification Layer (SCL) for Sentinel-2 Level-2A products. "
            "Standard cloud masking excludes classes 0 (NoData), 1 (Saturated/Defective), 3 (Cloud Shadow), "
            "8 (Cloud Medium Probability), 9 (Cloud High Probability), 10 (Thin Cirrus), and 11 (Snow/Ice)."
        ),
    ),
    DocChunk(
        doc_id="s2-indices-07",
        title="Sentinel-2 Spectral Vegetation & Water Indices",
        category="sentinel-2",
        source_url="https://sentinels.copernicus.eu/web/sentinel/technical-guides/sentinel-2-msi",
        text=(
            "Sentinel-2 MSI combines 10 m visible/NIR bands (B02 Blue, B03 Green, B04 Red, B08 NIR) with "
            "20 m SWIR bands (B11, B12). Key wetland indices include NDVI = (B08 - B04)/(B08 + B04), "
            "McFeeters NDWI = (B03 - B08)/(B03 + B08), and NDMI = (B08 - B11)/(B08 + B11)."
        ),
    ),
    DocChunk(
        doc_id="cng-stac-08",
        title="SpatioTemporal Asset Catalog (STAC) Specification",
        category="cloud-eo",
        source_url="https://stacspec.org/",
        text=(
            "STAC standardizes geospatial asset discovery via JSON Collections and Items containing bounding boxes, "
            "acquisition timestamps, eo:cloud_cover properties, and direct cloud asset hrefs. Clients like pystac-client "
            "query Microsoft Planetary Computer or Copernicus Data Space Ecosystem (CDSE) without downloading scenes first."
        ),
    ),
    DocChunk(
        doc_id="cng-cog-09",
        title="Cloud-Optimized GeoTIFF (COG) vs Zarr Cubes",
        category="cloud-eo",
        source_url="https://guide.cloudnativegeo.org/",
        text=(
            "Cloud-Optimized GeoTIFFs (COGs) combine internal tiling, DEFLATE/ZSTD compression, and overview pyramids "
            "so TiTiler and QGIS /vsicurl/ fetch only visible viewport tiles via HTTP Range requests. "
            "Zarr excels at N-dimensional (time, y, x) chunked xarray cubes for fast multi-date temporal slicing."
        ),
    ),
    DocChunk(
        doc_id="gis-postgis-10",
        title="PostGIS Spatial Indexing & Geodesic Area (EPSG:4326 vs UTM)",
        category="gis",
        source_url="https://postgis.net/documentation/",
        text=(
            "In PostGIS, GiST indexes accelerate ST_Intersects and bounding-box queries on GEOMETRY(Polygon, 4326). "
            "Computing accurate surface area requires casting to geography via ST_Area(geom::geography) or projecting "
            "into a local equal-area/UTM zone such as EPSG:32634 (Poland) or EPSG:32631 (Netherlands)."
        ),
    ),
    DocChunk(
        doc_id="gis-geoid-11",
        title="EGM2008 Vertical Datum & Spaceborne Elevation Models",
        category="gis",
        source_url="https://proj.org/en/stable/usage/transformation.html",
        text=(
            "Satellite altimeters (ICESat-2) and ellipsoidal GNSS heights reference WGS84 ellipsoid height, whereas "
            "orthometric elevation models like Copernicus GLO-30 DEM reference the EGM2008 geoid. Failing to apply "
            "the geoid undulation offset introduces systematic multi-meter vertical bias in 3D building reconstruction."
        ),
    ),
    DocChunk(
        doc_id="ml-rag-12",
        title="Hybrid Retrieval: BM25 + Vector Search + Reciprocal Rank Fusion",
        category="ai-evals",
        source_url="https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf",
        text=(
            "Dense vector embeddings capture semantic paraphrase but frequently miss exact alphanumeric codes such as "
            "EPSG:32634, SCL class 9, SNAPHU, or ISCE3. Combining lexical BM25 with pgvector cosine similarity via "
            "Reciprocal Rank Fusion (RRF: sum 1 / (k + rank)) followed by reranking lifts Recall@5 and MRR."
        ),
    ),
    DocChunk(
        doc_id="ml-eval-13",
        title="Grounded Citation Verification & Agentic Guardrails",
        category="ai-evals",
        source_url="https://mlflow.org/docs/latest/llms/llm-evaluate/index.html",
        text=(
            "Production agent evaluation measures tool selection accuracy, retrieval Recall@k/MRR, citation grounding "
            "(verifying every [doc_id] exists in retrieved tool outputs), prompt-injection refusal precision, and step-count "
            "bounds tracked across prompt and retriever versions in MLflow."
        ),
    ),
    DocChunk(
        doc_id="ml-mcp-14",
        title="Model Context Protocol (MCP) Decoupled Tool Servers",
        category="ai-evals",
        source_url="https://modelcontextprotocol.io/",
        text=(
            "The Model Context Protocol (MCP) separates typed tool execution from agent orchestration using JSON-RPC "
            "schemas. Exposing stac_search, openalex_search, and knowledge_retrieve through an MCP server lets the same "
            "tools serve LangGraph agents, FastAPI APIs, and desktop IDE clients identically."
        ),
    ),
)
