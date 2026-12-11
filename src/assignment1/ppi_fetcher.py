from datetime import date
import json
from pathlib import Path
import time
from typing import Any
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

STRING_BASE_URL = "https://string-db.org/api/json"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"

TARGET_SPECIES: dict[str, int] = {
    "human": 9606,
    "mouse": 10090,
    "rat": 10116,
    "bovine": 9913,
    "chicken": 9031,
    "african_clawed_frog": 8355,
    "zebrafish": 7955,
    "fruit_fly": 7227,
}


def build_http_session(retries: int = 5, backoff_factor: float = 1.0) -> requests.Session:
    """Create a requests Session with retries for transient connection resets/rate limits."""
    retry_strategy = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        backoff_factor=backoff_factor,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "SECB3103-MAPK1-Pipeline/1.0"})
    return session


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, Any],
    pause_seconds: float = 0.5,
    max_attempts: int = 4,
) -> Any:
    """GET JSON with extra fallback retries for WinError 10054 connection resets."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            time.sleep(pause_seconds)
            return resp.json()
        except Exception as exc:
            last_exc = exc
            sleep_for = pause_seconds * (2 ** (attempt - 1))
            print(f"  [retry {attempt}/{max_attempts}] Request failed ({exc}); sleeping {sleep_for:.1f}s...")
            time.sleep(sleep_for)
    assert last_exc is not None
    raise last_exc


def retrieve_ppi_string(
    target_protein: str,
    species: int = 9606,
    min_score: float = 0.7,
    limit: int = 500,
    caller_identity: str = "secb3103_mapk1_app",
    pause_seconds: float = 1.0,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Return human STRING interaction partners with combined score >= min_score, highest first."""
    http = session or build_http_session()
    params = {
        "identifiers": target_protein,
        "species": species,
        "required_score": int(round(min_score * 1000)),
        "limit": limit,
        "caller_identity": caller_identity,
    }
    rows = _get_json_with_retry(
        http,
        f"{STRING_BASE_URL}/interaction_partners",
        params=params,
        pause_seconds=pause_seconds,
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    target_upper = target_protein.upper()
    partner_names: list[str] = []
    for _, row in df.iterrows():
        name_a = str(row.get("preferredName_A", ""))
        name_b = str(row.get("preferredName_B", ""))
        if name_a.upper() == target_upper and name_b.upper() != target_upper:
            partner_names.append(name_b)
        elif name_b.upper() == target_upper and name_a.upper() != target_upper:
            partner_names.append(name_a)
        else:
            partner_names.append(name_b or name_a)

    df["partner_gene"] = partner_names
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df[df["score"] >= min_score].copy()
    df = df.sort_values(by="score", ascending=False, kind="mergesort").reset_index(drop=True)
    return df


def fetch_reviewed_uniprot_family(
    gene_name: str,
    species_map: dict[str, int] | None = None,
    pause_seconds: float = 0.5,
    session: requests.Session | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch reviewed UniProt entries matching gene_name across target species."""
    if species_map is None:
        species_map = TARGET_SPECIES
    http = session or build_http_session()

    family: dict[str, dict[str, Any]] = {}
    for common_name, tax_id in species_map.items():
        query = f"(gene_exact:{gene_name}) AND (taxonomy_id:{tax_id}) AND (reviewed:true)"
        params = {
            "query": query,
            "format": "json",
            "size": 10,
            "fields": "accession,gene_primary,organism_name,sequence,length",
        }
        payload = _get_json_with_retry(
            http,
            UNIPROT_SEARCH_URL,
            params=params,
            pause_seconds=pause_seconds,
        )
        results = payload.get("results", [])
        chosen = None
        for item in results:
            primary_gene = (
                item.get("genes", [{}])[0]
                .get("geneName", {})
                .get("value", "")
            )
            if primary_gene.upper() == gene_name.upper():
                chosen = item
                break
        if chosen is None and results:
            chosen = results[0]

        if chosen is not None:
            seq_value = chosen.get("sequence", {}).get("value", "")
            seq_length = chosen.get("sequence", {}).get("length", len(seq_value))
            if seq_value:
                family[common_name] = {
                    "tax_id": tax_id,
                    "accession": chosen.get("primaryAccession", ""),
                    "organism": chosen.get("organism", {}).get("scientificName", common_name),
                    "length": int(seq_length),
                    "sequence": seq_value,
                }
    return family


def select_qualifying_partners(
    partners_df: pd.DataFrame,
    target_protein: str = "MAPK1",
    max_partners: int = 20,
    min_species: int = 3,
    max_human_length: int = 1000,
    session: requests.Session | None = None,
) -> tuple[list[str], dict[str, dict[str, dict[str, Any]]], list[dict[str, Any]]]:
    """Select first max_partners meeting UniProt species & human length criteria."""
    http = session or build_http_session()
    selected_genes: list[str] = []
    families: dict[str, dict[str, dict[str, Any]]] = {}
    audit_log: list[dict[str, Any]] = []

    seen_genes = {target_protein.upper()}
    for _, row in partners_df.iterrows():
        gene = str(row.get("partner_gene", "")).strip()
        if not gene or gene.upper() in seen_genes:
            continue
        seen_genes.add(gene.upper())

        fam = fetch_reviewed_uniprot_family(gene, session=http)
        human_entry = fam.get("human")
        human_len = human_entry["length"] if human_entry else None
        species_count = len(fam)

        qualifies = (
            human_entry is not None
            and species_count >= min_species
            and human_len is not None
            and human_len <= max_human_length
        )

        audit_log.append(
            {
                "gene": gene,
                "string_score": float(row["score"]),
                "species_count": species_count,
                "human_accession": human_entry["accession"] if human_entry else None,
                "human_length": human_len,
                "qualified": qualifies,
            }
        )

        if qualifies:
            selected_genes.append(gene)
            families[gene] = fam
            print(
                f"  [{len(selected_genes)}/{max_partners}] Accepted {gene} "
                f"(score={row['score']}, species={species_count}, human_len={human_len})"
            )
            if len(selected_genes) >= max_partners:
                break
        else:
            print(f"  Skipped {gene} (species={species_count}, human_len={human_len})")

    return selected_genes, families, audit_log


def retrieve_subnetwork_string(
    proteins: list[str],
    species: int = 9606,
    min_score: float = 0.7,
    caller_identity: str = "secb3103_mapk1_app",
    pause_seconds: float = 1.0,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Retrieve all STRING interactions among the 21 proteins at min_score."""
    http = session or build_http_session()
    params = {
        "identifiers": "%0d".join(proteins),
        "species": species,
        "required_score": int(round(min_score * 1000)),
        "caller_identity": caller_identity,
    }
    rows = _get_json_with_retry(
        http,
        f"{STRING_BASE_URL}/network",
        params=params,
        pause_seconds=pause_seconds,
    )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        df = df[df["score"] >= min_score].sort_values(
            by="score", ascending=False, kind="mergesort"
        ).reset_index(drop=True)
    return df


def build_and_cache_dataset(
    seed_protein: str = "MAPK1",
    cache_dir: str | Path = "data/mapk1_assignment1",
    caller_identity: str = "secb3103_mapk1_app",
) -> dict[str, Any]:
    """Run Task 1 end-to-end and save all artifacts with the retrieval date."""
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retrieval_date = date.today().isoformat()
    session = build_http_session()

    print(f"Fetching STRING interaction partners for {seed_protein}...")
    partners_df = retrieve_ppi_string(
        target_protein=seed_protein,
        species=9606,
        min_score=0.7,
        limit=500,
        caller_identity=caller_identity,
        session=session,
    )
    print(f"Found {len(partners_df)} partner rows with score >= 0.7.")

    print(f"Fetching reviewed UniProt family for seed {seed_protein}...")
    seed_family = fetch_reviewed_uniprot_family(seed_protein, session=session)
    print("Screening candidate partners in UniProt...")
    selected_partners, partner_families, audit_log = select_qualifying_partners(
        partners_df=partners_df,
        target_protein=seed_protein,
        max_partners=20,
        min_species=3,
        max_human_length=1000,
        session=session,
    )

    twenty_one_proteins = [seed_protein] + selected_partners
    all_families = {seed_protein: seed_family, **partner_families}

    print("Fetching STRING subnetwork among the 21 proteins...")
    subnetwork_df = retrieve_subnetwork_string(
        proteins=twenty_one_proteins,
        species=9606,
        min_score=0.7,
        caller_identity=caller_identity,
        session=session,
    )

    partners_df.to_csv(out_dir / "seed_partners_raw.csv", index=False)
    pd.DataFrame(audit_log).to_csv(out_dir / "partner_selection_audit.csv", index=False)
    subnetwork_df.to_csv(out_dir / "subnetwork_21_interactions.csv", index=False)

    bundle = {
        "retrieval_date": retrieval_date,
        "seed_protein": seed_protein,
        "proteins_21": twenty_one_proteins,
        "families": all_families,
    }
    with (out_dir / "dataset_bundle.json").open("w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2)

    return bundle


if __name__ == "__main__":
    try:
        result = build_and_cache_dataset("MAPK1")
        print("Retrieval date:", result["retrieval_date"])
        print("Count of proteins:", len(result["proteins_21"]))
        print("21 proteins:", result["proteins_21"])
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}")
        raise