import time
import pandas as pd
import requests
import streamlit as st

SAMPLE_GENOMES = {
    "Escherichia phage lambda (NC_001416.1)": "NC_001416.1",
    "Escherichia phage phiX174 (NC_001422.1)": "NC_001422.1",
}


# -----------------------------
# Core Bioinformatics Functions
# -----------------------------
@st.cache_data(show_spinner=False)
def fetch_genome(accession: str):
    """Fetch a genome sequence from NCBI E-utilities in FASTA format."""
    accession = accession.strip()
    if not accession:
        return None, None, "Please enter a valid NCBI accession number."

    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "nuccore",
        "id": accession,
        "rettype": "fasta",
        "retmode": "text",
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        if resp.status_code != 200 or not resp.text.startswith(">"):
            return None, None, f"Accession '{accession}' not found or could not be retrieved."
        lines = resp.text.strip().splitlines()
        description = lines[0][1:].strip()  # Remove leading '>'
        sequence = "".join(line.strip().upper() for line in lines[1:])
        if not sequence:
            return None, None, f"No sequence data returned for '{accession}'."
        return description, sequence, None
    except requests.RequestException as e:
        return None, None, f"Network error while fetching '{accession}': {e}"


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    complement = str.maketrans("ACGTNacgtn", "TGCANtgcan")
    return seq.translate(complement)[::-1]


def naive(p: str, t: str) -> list[int]:
    """Naive exact pattern matching. Returns list of 0-based match offsets."""
    occurrences = []
    n, m = len(t), len(p)
    if m == 0 or m > n:
        return occurrences
    for i in range(n - m + 1):
        match = True
        for j in range(m):
            if t[i + j] != p[j]:
                match = False
                break
        if match:
            occurrences.append(i)
    return occurrences


def _build_bad_char_table(p: str) -> dict[str, int]:
    """Preprocess pattern for Boyer-Moore bad character rule."""
    table = {}
    for i, ch in enumerate(p):
        table[ch] = i
    return table


def boyer_moore(p: str, t: str) -> list[int]:
    """Boyer-Moore exact pattern matching using the bad character rule."""
    occurrences = []
    n, m = len(t), len(p)
    if m == 0 or m > n:
        return occurrences

    bad_char = _build_bad_char_table(p)
    s = 0  # Shift of the pattern relative to text
    while s <= n - m:
        j = m - 1
        while j >= 0 and p[j] == t[s + j]:
            j -= 1
        if j < 0:
            occurrences.append(s)
            if s + m < n:
                s += m - bad_char.get(t[s + m], -1)
            else:
                s += 1
        else:
            shift = j - bad_char.get(t[s + j], -1)
            s += max(1, shift)
    return occurrences


def parse_fastq(uploaded_file, limit: int):
    """Parse up to `limit` reads from an uploaded FASTQ file."""
    content = uploaded_file.getvalue().decode("utf-8").splitlines()
    reads = []
    for i in range(0, len(content) - 3, 4):
        if len(reads) >= limit:
            break
        name = content[i].strip().lstrip("@").split()[0]
        seq = content[i + 1].strip().upper()
        reads.append((name, seq))
    return reads


def run_matching(reads, genome, algo_name):
    """Match all reads (forward and reverse complement) against the genome."""
    algo_fn = naive if algo_name == "Naive" else boyer_moore
    results = []
    start = time.perf_counter()

    for name, seq in reads:
        fwd_offsets = algo_fn(seq, genome)
        rev_seq = revcomp(seq)
        rev_offsets = algo_fn(rev_seq, genome)

        if fwd_offsets and rev_offsets:
            strand = "Both"
            offsets = sorted(fwd_offsets + rev_offsets)
        elif fwd_offsets:
            strand = "Forward"
            offsets = fwd_offsets
        elif rev_offsets:
            strand = "Reverse"
            offsets = rev_offsets
        else:
            strand = "None"
            offsets = []

        results.append({
            "name": name,
            "seq": seq,
            "rev_seq": rev_seq,
            "matched": len(offsets) > 0,
            "count": len(offsets),
            "strand": strand,
            "offsets": offsets,
        })

    elapsed = time.perf_counter() - start
    return results, elapsed


# -----------------------------
# Streamlit Page UI Function
# -----------------------------
def show_sequence_matching():
    st.title("Sequence Matching")

    tab1, tab2, tab3 = st.tabs(["1. Genome", "2. Matching", "3. Report"])

    # =============================
    # TAB 1: GENOME
    # =============================
    with tab1:
        st.header("Retrieve Genome")
        source_choice = st.radio(
            "Select genome source:",
            ["Sample genome", "Custom NCBI accession"],
            horizontal=True,
        )

        if source_choice == "Sample genome":
            selected_label = st.selectbox("Choose a sample genome:", list(SAMPLE_GENOMES.keys()))
            accession = SAMPLE_GENOMES[selected_label]
        else:
            accession = st.text_input("Enter NCBI accession (e.g. NC_001416.1):", value="NC_001416.1")

        if st.button("Fetch Genome", type="primary"):
            with st.spinner(f"Fetching {accession} from NCBI..."):
                desc, seq, err = fetch_genome(accession)
            if err:
                st.error(err)
            else:
                st.session_state["genome_acc"] = accession.strip()
                st.session_state["genome_desc"] = desc
                st.session_state["genome_seq"] = seq
                st.success("Genome retrieved and saved for Matching and Report tabs.")

        if "genome_seq" in st.session_state:
            seq = st.session_state["genome_seq"]
            gc_count = seq.count("G") + seq.count("C")
            gc_content = (gc_count / len(seq)) * 100 if len(seq) > 0 else 0.0

            st.subheader("Loaded Genome")
            st.write(f"**Description:** {st.session_state['genome_desc']}")
            c1, c2 = st.columns(2)
            c1.metric("Length (bases)", f"{len(seq):,}")
            c2.metric("GC Content", f"{gc_content:.2f}%")

    # =============================
    # TAB 2: MATCHING
    # =============================
    with tab2:
        st.header("Match Reads to Genome")
        if "genome_seq" not in st.session_state:
            st.warning("Please fetch a genome in **Tab 1 (Genome)** first.")
        else:
            genome_seq = st.session_state["genome_seq"]
            uploaded_file = st.file_uploader("Upload FASTQ reads file", type=["fastq", "fq", "txt"])
            num_reads = st.number_input("Number of reads to match:", min_value=1, max_value=15000, value=100, step=10)
            algo_choice = st.radio("Algorithm:", ["Naive", "Boyer-Moore", "Both"], horizontal=True)

            if uploaded_file is not None and st.button("Run Matching", type="primary"):
                reads = parse_fastq(uploaded_file, int(num_reads))
                st.session_state["reads_count"] = len(reads)
                st.session_state["algo_choice"] = algo_choice

                if algo_choice in ("Naive", "Both"):
                    res_naive, t_naive = run_matching(reads, genome_seq, "Naive")
                    st.session_state["res_naive"] = res_naive
                    st.session_state["t_naive"] = t_naive
                else:
                    st.session_state.pop("res_naive", None)
                    st.session_state.pop("t_naive", None)

                if algo_choice in ("Boyer-Moore", "Both"):
                    res_bm, t_bm = run_matching(reads, genome_seq, "Boyer-Moore")
                    st.session_state["res_bm"] = res_bm
                    st.session_state["t_bm"] = t_bm
                else:
                    st.session_state.pop("res_bm", None)
                    st.session_state.pop("t_bm", None)

                st.success(f"Finished matching {len(reads)} reads.")

            def _display_table(res, elapsed, label):
                st.subheader(label)
                st.metric("Execution Time", f"{elapsed:.4f} s")
                df = pd.DataFrame([
                    {
                        "Read": r["name"],
                        "Matched": r["matched"],
                        "Count": r["count"],
                        "Strand": r["strand"],
                        "Offsets": ", ".join(map(str, r["offsets"])),
                    }
                    for r in res
                ])
                st.dataframe(df, use_container_width=True, height=300)

            if "res_naive" in st.session_state and "res_bm" in st.session_state:
                col1, col2 = st.columns(2)
                with col1:
                    _display_table(st.session_state["res_naive"], st.session_state["t_naive"], "Naive")
                with col2:
                    _display_table(st.session_state["res_bm"], st.session_state["t_bm"], "Boyer-Moore")
                active_res = st.session_state["res_bm"]
            elif "res_naive" in st.session_state:
                _display_table(st.session_state["res_naive"], st.session_state["t_naive"], "Naive")
                active_res = st.session_state["res_naive"]
            elif "res_bm" in st.session_state:
                _display_table(st.session_state["res_bm"], st.session_state["t_bm"], "Boyer-Moore")
                active_res = st.session_state["res_bm"]
            else:
                active_res = None

            if active_res:
                matched_reads = [r for r in active_res if r["matched"]]
                if matched_reads:
                    st.subheader("Alignment Viewer")
                    chosen_name = st.selectbox("Select a matched read to view:", [r["name"] for r in matched_reads])
                    r = next(x for x in matched_reads if x["name"] == chosen_name)
                    offset = r["offsets"][0]
                    aligned_seq = r["seq"] if r["strand"] in ("Forward", "Both") else r["rev_seq"]
                    genome_slice = genome_seq[offset : offset + len(aligned_seq)]
                    match_bars = "|" * len(aligned_seq)

                    st.write(f"**Read:** `{r['name']}` | **Strand:** {r['strand']} | **Offset:** {offset}")
                    st.code(
                        f"Genome [{offset}..{offset + len(aligned_seq)}]:\n"
                        f"{genome_slice}\n"
                        f"{match_bars}\n"
                        f"{aligned_seq}",
                        language="text",
                    )

    # =============================
    # TAB 3: REPORT
    # =============================
    with tab3:
        st.header("Matching Report")
        if "genome_seq" not in st.session_state or (
            "res_naive" not in st.session_state and "res_bm" not in st.session_state
        ):
            st.info("Run a match in **Tab 2 (Matching)** to view the report.")
        else:
            report_res = st.session_state.get("res_bm", st.session_state.get("res_naive"))
            total = len(report_res)
            matched = sum(1 for r in report_res if r["matched"])
            unmatched = total - matched
            fwd_only = sum(1 for r in report_res if r["strand"] == "Forward")
            rev_only = sum(1 for r in report_res if r["strand"] == "Reverse")

            st.write(f"**Genome:** {st.session_state['genome_desc']} (`{st.session_state['genome_acc']}`)")
            st.write(f"**Reads Matched:** {total} | **Algorithm:** {st.session_state.get('algo_choice')}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Matched", f"{matched} ({matched/total*100:.1f}%)")
            c2.metric("Unmatched", f"{unmatched} ({unmatched/total*100:.1f}%)")
            c3.metric("Forward Strand", f"{fwd_only}")
            c4.metric("Reverse Complement Only", f"{rev_only}")

            if "t_naive" in st.session_state:
                st.write(f"**Naive Execution Time:** {st.session_state['t_naive']:.4f} s")
            if "t_bm" in st.session_state:
                st.write(f"**Boyer-Moore Execution Time:** {st.session_state['t_bm']:.4f} s")

            report_df = pd.DataFrame([
                {
                    "name": r["name"],
                    "strand": r["strand"],
                    "offsets": ", ".join(map(str, r["offsets"])),
                }
                for r in report_res
            ])
            st.dataframe(report_df, use_container_width=True)

            csv_bytes = report_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Report as CSV",
                data=csv_bytes,
                file_name=f"sequence_matching_{st.session_state['genome_acc']}.csv",
                mime="text/csv",
            )