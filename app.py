
import streamlit as st
import math
from typing import List, Dict, Tuple
import numpy as np

st.set_page_config(page_title="CCO Analyzer (MVP)", page_icon="🧭", layout="centered")

# -------------------------------
# CCO CONFIG (neutral & generic)
# -------------------------------

# Circular order (neutral): 0..36 laid out on a circle in numeric order.
CIRCULAR_ORDER = list(range(37))

# 8 clusters with organic sizes (5 or 4), summing 37. Neutral distribution.
CLUSTERS = {
    "C1": [0, 1, 2, 3, 4],
    "C2": [5, 6, 7, 8, 9],
    "C3": [10, 11, 12, 13, 14],
    "C4": [15, 16, 17, 18, 19],
    "C5": [20, 21, 22, 23, 24],
    "C6": [25, 26, 27, 28],
    "C7": [29, 30, 31, 32],
    "C8": [33, 34, 35, 36],
}
CLUSTER_RING = ["C1","C2","C3","C4","C5","C6","C7","C8"]

def cluster_neighbors(cid: str) -> Tuple[str,str]:
    idx = CLUSTER_RING.index(cid)
    left = CLUSTER_RING[(idx-1) % len(CLUSTER_RING)]
    right = CLUSTER_RING[(idx+1) % len(CLUSTER_RING)]
    return left, right

def element_cluster(x: int) -> str:
    for cid, members in CLUSTERS.items():
        if x in members:
            return cid
    return "?"

def guide_of(cid: str) -> int:
    m = CLUSTERS[cid]
    return m[len(m)//2]

def idx_in_circle(x: int) -> int:
    return CIRCULAR_ORDER.index(x)

def orbitals(center: int, k_each_side: int = 4) -> List[int]:
    n = len(CIRCULAR_ORDER)
    ci = idx_in_circle(center)
    res_left = [(ci - i) % n for i in range(1, k_each_side+1)]
    res_right = [(ci + i) % n for i in range(1, k_each_side+1)]
    left_vals = [CIRCULAR_ORDER[i] for i in reversed(res_left)]
    right_vals = [CIRCULAR_ORDER[i] for i in res_right]
    return left_vals + [center] + right_vals

# -------------------------------
# STATS ENGINE
# -------------------------------

def recency_weights(n: int, half_life: int = 10) -> np.ndarray:
    if n <= 0:
        return np.array([])
    decay = math.log(2) / max(half_life,1)
    raw = np.array([math.exp(-decay*(n-1-i)) for i in range(n)])
    raw /= raw.sum() if raw.sum() > 0 else 1.0
    return raw

def z_score(actual: float, expected: float, std: float) -> float:
    if std <= 1e-9:
        return 0.0
    return (actual - expected) / std

def cluster_counts(seq: List[int]) -> Dict[str,int]:
    d = {cid: 0 for cid in CLUSTERS}
    for x in seq:
        cid = element_cluster(x)
        if cid in d:
            d[cid] += 1
    return d

def neighbor_coherence(active_counts: Dict[str,int]) -> float:
    tot = 0.0
    pairs = 0
    for cid in CLUSTERS.keys():
        left,right = cluster_neighbors(cid)
        base = active_counts[cid]
        tot += 0.5*((active_counts[left]+active_counts[right])/2.0) + 0.5*base
        pairs += 1
    if pairs == 0:
        return 0.0
    maxc = max(active_counts.values()) if active_counts else 1
    denom = pairs * max(1,maxc)
    return min(1.0, tot/denom) if denom>0 else 0.0

def alt_pressure(seq: List[int]) -> float:
    if len(seq) < 2:
        return 0.0
    changes = 0
    total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur != prev:
                changes += 1
            total += 1
            prev = cur
    return changes/total if total>0 else 0.0

def sequence_pressure(seq: List[int]) -> float:
    if len(seq) < 2:
        return 0.0
    stays = 0
    total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur == prev:
                stays += 1
            total += 1
            prev = cur
    return stays/total if total>0 else 0.0

def expected_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    return {cid: n*(len(CLUSTERS[cid])/total) for cid in CLUSTERS}

def std_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    res = {}
    for cid in CLUSTERS:
        p = len(CLUSTERS[cid])/total
        var = n*p*(1-p)
        res[cid] = math.sqrt(max(var, 1e-9))
    return res

def pick_focal_cluster(seq: List[int], weights: np.ndarray) -> str:
    n = len(seq)
    if n == 0:
        return "C1"
    wcounts = {cid: 0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid = element_cluster(x)
        if cid in wcounts:
            wcounts[cid] += weights[i]
    scale = n
    wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
    exp = expected_counts(n)
    std = std_counts(n)
    best_cid = "C1"
    best_z = 1e9
    for cid in CLUSTERS:
        z = z_score(wcounts_scaled[cid], exp[cid], std[cid])
        if z < best_z:
            best_z = z
            best_cid = cid
    return best_cid

def level1_confidence(seq: List[int]) -> Tuple[float, str, Dict[str,float], Dict[str,float]]:
    n = len(seq)
    if n == 0:
        return 0.0, "SEM DADOS", {}, {}
    w = recency_weights(n, half_life=10)
    counts = cluster_counts(seq)
    altp = alt_pressure(seq)
    seqp = sequence_pressure(seq)
    coherence = neighbor_coherence(counts)
    scale = n
    wcounts = {cid: 0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid = element_cluster(x)
        if cid in wcounts:
            wcounts[cid] += w[i]
    wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
    exp = expected_counts(n)
    std = std_counts(n)
    z_vals = {cid: z_score(wcounts_scaled[cid], exp[cid], std[cid]) for cid in CLUSTERS}
    min_z = min(z_vals.values()) if z_vals else 0.0
    z_component = 1.0/(1.0 + math.exp( min_z + 0.5 ))
    coh_component = coherence
    alt_score = math.exp(-((altp-0.5)**2)/0.08)
    seq_score = math.exp(-((seqp-0.3)**2)/0.08)
    w_z, w_coh, w_alt, w_seq = 0.35, 0.30, 0.20, 0.15
    raw = w_z*z_component + w_coh*coh_component + w_alt*alt_score + w_seq*seq_score
    raw = max(0.0, min(1.0, raw))
    pct = round(100.0*raw, 1)
    status = "FRACO"
    if pct >= 75: status = "FORTE"
    elif pct >= 55: status = "BOM"
    elif pct >= 40: status = "REGULAR"
    debug = {"z_component": z_component, "coherence": coherence, "altp": altp, "seqp": seqp}
    z_debug = z_vals
    return pct, status, debug, z_debug

def level2_confirmation(prev_focal: int, new_value: int) -> Tuple[bool, float]:
    if prev_focal is None:
        return False, 0.0
    window = set(orbitals(prev_focal, 4))
    ok = new_value in window
    if ok:
        di = abs(idx_in_circle(new_value) - idx_in_circle(prev_focal))
        di = min(di, len(CIRCULAR_ORDER)-di)
        conf = max(0.0, 1.0 - (di/5.0))
    else:
        conf = 0.0
    return ok, round(100.0*conf, 1)

# -------------------------------
# STATE
# -------------------------------

if "sequence" not in st.session_state:
    st.session_state.sequence = []
if "last_focal" not in st.session_state:
    st.session_state.last_focal = None
if "last_level2" not in st.session_state:
    st.session_state.last_level2 = None

# -------------------------------
# UI
# -------------------------------

st.title("🧭 CCO Analyzer — MVP (neutral)")
st.caption("Análise de padrão numérico em anel de 8 clusters (0–36), com Elemento Focal + orbitais.")

with st.expander("🔧 Configurações rápidas", expanded=False):
    init_window = st.slider("Janela inicial (20–50)", 20, 50, 40, 1)
    show_debug = st.checkbox("Mostrar depuradores (z, coerência etc.)", value=False)

st.markdown("### 1) Carregar base inicial")
bulk = st.text_area("Cole de 20 a 50 valores (0–36), separados por espaço/linha:", height=120, placeholder="ex.: 9 15 4 2 4 34 21 ...")
col1, col2 = st.columns(2)
with col1:
    if st.button("Carregar base"):
        vals = []
        for tok in bulk.replace(","," ").split():
            try:
                v = int(tok)
                if 0 <= v <= 36:
                    vals.append(v)
            except:
                pass
        if len(vals) < 20:
            st.error("Insira pelo menos 20 valores válidos (0–36).")
        else:
            st.session_state.sequence = vals[-max(init_window,20):]
            st.session_state.last_focal = None
            st.session_state.last_level2 = None
            st.success(f"Base carregada com {len(st.session_state.sequence)} valores.")
with col2:
    if st.button("Limpar tudo"):
        st.session_state.sequence = []
        st.session_state.last_focal = None
        st.session_state.last_level2 = None
        st.warning("Sequência limpa.")

st.markdown("---")
st.markdown("### 2) Inserir novo valor (rápido)")
new_val = st.text_input("Novo valor (0–36)", value="", max_chars=2)
colA, colB = st.columns([1,1])
with colA:
    if st.button("Adicionar valor"):
        try:
            v = int(new_val.strip())
            if 0 <= v <= 36:
                st.session_state.sequence.append(v)
                st.success(f"Adicionado: {v}")
                ok, pct = level2_confirmation(st.session_state.last_focal, v)
                st.session_state.last_level2 = (ok, pct)
            else:
                st.error("Valor fora do intervalo 0–36.")
        except:
            st.error("Digite um inteiro entre 0 e 36.")

st.markdown("---")
st.markdown("### 3) Painel de Análise")

seq = st.session_state.sequence
if len(seq) < 5:
    st.info("Carregue a base (≥20) e/ou insira novos valores para ver a análise.")
else:
    n = len(seq)
    w = recency_weights(n, half_life=10)
    focal_cluster = pick_focal_cluster(seq, w)
    focal_center = guide_of(focal_cluster)
    window9 = orbitals(focal_center, 4)

    pct, status, debug, z_debug = level1_confidence(seq)

    st.markdown(f"**🔹 Elemento Focal:** `{focal_center}`  \n"
                f"**Orbitais:** `{window9[0]} {window9[1]} {window9[2]} {window9[3]} | {window9[4]} | {window9[5]} {window9[6]} {window9[7]} {window9[8]}`")

    st.markdown(f"**⭐ NÍVEL 1 – Confiança Primária:** **{pct}%**  (`{status}`)")

    with st.expander("Motivos (Nível 1)", expanded=True):
        zc = round(debug.get("z_component",0.0),3)
        coh = round(debug.get("coherence",0.0),3)
        altp = round(debug.get("altp",0.0),3)
        seqp = round(debug.get("seqp",0.0),3)
        st.write(f"Sub/over-representação (z-component): {zc}")
        st.write(f"Coerência de vizinhos: {coh}")
        st.write(f"Alternância: {altp}")
        st.write(f"Sequência: {seqp}")

    lvl2 = st.session_state.last_level2
    if lvl2 is None:
        st.markdown("**🧠 NÍVEL 2 – Confirmação:** *Aguardando próximo dado*")
    else:
        ok, pct2 = lvl2
        mark = "✅ Confirmado" if ok else "❌ Não confirmado"
        st.markdown(f"**🧠 NÍVEL 2 – Confirmação:** {mark}  |  **{pct2}%**")

    st.session_state.last_focal = focal_center

st.markdown("---")
st.caption("MVP neutro. Este aplicativo não sugere ação; fornece apenas análise numérica genérica.")
